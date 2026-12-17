"""A benchmark v3 run's saved samples by kind of limit (window, floor, ceiling) and by instrument: which way did
the trained advantages push each restricted part, and does the part follow its own request?

  python bench/rl/range_by_kind.py bench/rl/runs/RUN [--spans 1-56,61-146,151-206] [--out FILE]

The samples of each saved step are scored again with the run's settings (args.json) and scales (log.jsonl), as in
replay_range_v3.py. Rows are restricted parts with at least 8 notes in the longest cut, over the samples that pass
the gate. Columns:
  met / kind ch   the part keeps its range / the chance that it keeps a range of the same kind drawn for its
                  instrument (credit.INST_RANGES). Following the request = met above the kind's chance.
  push up         mean advantage of the part's notes above its median pitch minus that of the notes below it,
                  averaged over parts weighted by notes. Positive = the step pushed the part up. An instrument's
                  "all" row is the net push over all its prompts: zero if floors and ceilings balance.
  mean pitch      mean MIDI pitch of the parts
The +- is a rough standard error: the samples of a prompt share its request, so parts / (samples per prompt,
--group) is used as the count.
Last lines per span: for windows, how far the parts with a high request sit above those with a low request.
"""
import argparse
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def kind_of(p):
    return "window" if p.get("low") and p.get("high") else ("floor" if p.get("low") else "ceiling")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--spans", default="1-56,61-146,151-206")
    ap.add_argument("--out")
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "args.json").read_text())
    os.environ["MIDI_RL_GUARD_CREDIT"] = "1" if cfg.get("guard_credit") else "0"
    os.environ["MIDI_RL_NARROW_CHARGE"] = str(cfg.get("narrow_charge", 0))
    os.environ["MIDI_RL_NARROW_FROM"] = str(cfg.get("narrow_from", 1))
    os.environ["MIDI_RL_MISS_COST"] = str(cfg.get("miss_cost", 1.0))
    import credit as C
    import grpo as G
    import reward_rl as RL
    R = RL.R
    log = {r["step"]: r for r in map(json.loads, open(run / "log.jsonl"))}
    only = G.credit_fams(cfg["credit_fams"])
    stops = G.stop_times(cfg["stops"])
    args = Namespace(group=cfg["group"], credit=cfg["credit"], w_seq=cfg["w_seq"], w_tok=cfg["w_tok"],
                     adv_clip=cfg["adv_clip"], scale_ema=cfg["scale_ema"], credit_fams=cfg["credit_fams"],
                     stops=cfg["stops"])

    def kind_chance(inst, kind, lowest, highest):
        rs = [(lo, hi, p) for lo, hi, p in C.INST_RANGES[inst]
              if (kind == "window" and lo > 0 and hi < 127) or (kind == "floor" and hi == 127)
              or (kind == "ceiling" and lo == 0)]
        z = sum(p for _, _, p in rs)
        return sum(p for lo, hi, p in rs if lo <= lowest and highest <= hi) / z if z else float("nan")

    recs = []      # step, instrument, kind, notes, push, met, kind chance, mean pitch, requested centre
    for f in sorted(run.glob("step_*.jsonl")):
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        step = int(f.stem.split("_")[1])
        g = cfg["group"]
        its = [{"params": rows[k]["params"], "prompt": rows[k]["prompt"], "id": rows[k]["id"]}
               for k in range(0, len(rows), g)]
        scored = [G._score((r["tokens"], its[k // g], None, cfg["credit"], cfg["pair_second"], cfg["chance_cap"],
                            only, stops)) for k, r in enumerate(rows)]
        lg = log[step]
        sc = {k: v for k, v in (("seq", lg.get("scale_seq")), ("tok_key", lg.get("tok_key_scale")),
                                ("tok_range", lg.get("tok_range_scale"))) if v}
        col = lambda i: [s[i] for s in scored]
        adv, _, _ = G.step_advantages(col(0), col(2), its, col(1), args, sc)
        for k, s in enumerate(scored):
            info, pens = s[1], s[2]
            if pens is None or "gate_why" in info["stops"][f"{stops[-1]:g}"] or "range" not in pens[-1]:
                continue
            r = pens[-1]["range"]
            if "part" not in r:
                continue
            n = len(adv[k])
            tk, ad = np.asarray(rows[k]["tokens"][:n]), np.asarray(adv[k])
            for j, p in enumerate(its[k // g]["params"]["range"]["parts"]):
                sel = (r["part"][:n] == j) & (r["cls"][:n] == C.NOTE)
                if sel.sum() < 8:
                    continue
                pitch, av = (tk[sel] - 11000) % 128, ad[sel]
                med = np.median(pitch)
                up, dn = av[pitch > med], av[pitch < med]
                lo = R.v1.parse_pitch(p["low"]) if p.get("low") else 0
                hi = R.v1.parse_pitch(p["high"]) if p.get("high") else 127
                recs.append((step, p["instrument"], kind_of(p), int(sel.sum()),
                             float(up.mean() - dn.mean()) if len(up) and len(dn) else 0.0,
                             bool(lo <= pitch.min() and pitch.max() <= hi),
                             kind_chance(p["instrument"], kind_of(p), int(pitch.min()), int(pitch.max())),
                             float(pitch.mean()), (lo + hi) / 2))

    lines = []
    for span in a.spans.split(","):
        s0, s1 = (int(x) for x in span.split("-"))
        rs = [x for x in recs if s0 <= x[0] <= s1]
        lines.append(f"== {a.run} steps {span}: {len(rs)} restricted parts with at least 8 notes ({stops[-1]:g} s cut)")
        lines.append(f"{'group':28s} {'parts':>6s} {'notes':>8s}   {'met':>6s} / {'kind ch':>7s}   {'push up':>16s}   {'mean pitch':>10s}")

        def line(name, sel):
            if len(sel) < 20:
                return
            w, pu = np.array([x[3] for x in sel], dtype=float), np.array([x[4] for x in sel])
            se = pu.std(ddof=1) / np.sqrt(max(len(sel) / cfg["group"], 1))
            lines.append(f"{name:28s} {len(sel):6d} {int(w.sum()):8d}   {100 * np.mean([x[5] for x in sel]):5.1f}% / "
                         f"{100 * np.nanmean([x[6] for x in sel]):6.1f}%   {(w * pu).sum() / w.sum():+8.3f} +- {se:.3f}   "
                         f"{np.mean([x[7] for x in sel]):10.1f}")

        for k in ("window", "floor", "ceiling"):
            line(k, [x for x in rs if x[2] == k])
        line("all", rs)
        insts = sorted({x[1] for x in rs})
        for i in insts:
            for k in ("window", "floor", "ceiling"):
                line(f"  {i} {k}", [x for x in rs if x[1] == i and x[2] == k])
            line(f"{i} all", [x for x in rs if x[1] == i])
        for i in insts:
            w = [x for x in rs if x[1] == i and x[2] == "window"]
            if len(w) < 40:
                continue
            mid = np.median([x[8] for x in w])
            lo_w, hi_w = [x for x in w if x[8] < mid], [x for x in w if x[8] >= mid]
            d = np.mean([x[7] for x in hi_w]) - np.mean([x[7] for x in lo_w])
            se = np.sqrt(np.var([x[7] for x in hi_w], ddof=1) / (len(hi_w) / cfg["group"])
                         + np.var([x[7] for x in lo_w], ddof=1) / (len(lo_w) / cfg["group"]))
            req = np.mean([x[8] for x in hi_w]) - np.mean([x[8] for x in lo_w])
            lines.append(f"  {i} windows: parts with a high request sit {d:+.2f} +- {se:.2f} semitones above those with a low "
                         f"request (the requests differ by {req:.1f})")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
