"""Replay the advantages of a benchmark v3 run on its saved samples and report what the notes of the restricted
instruments were trained with: the mean advantage of the notes inside and outside the requested range.

  python bench/rl/replay_range_v3.py bench/rl/runs/RUN [--block 6] [--out FILE]

The samples of each saved step are scored again with the run's own settings (args.json) and the scales the run
used at that step (log.jsonl), so the numbers are the ones the trainer applied. Columns, per block of saved steps,
over the notes of restricted instruments on prompts with a range:
  notes       how many such note tokens
  out         share outside the requested range
  adv in/out  mean advantage (per-token part plus whole-sample part) of the notes inside / outside
  tok in/out  the per-token part alone
  key out/in  for comparison, on prompts with a key: the same two means for notes outside / inside the key
A run can only learn a range if "adv out" is clearly below "adv in"; the size next to key's says how strong the
push is compared with a constraint the run does learn.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--block", type=int, default=6)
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
    log = {r["step"]: r for r in map(json.loads, open(run / "log.jsonl"))}
    only = G.credit_fams(cfg["credit_fams"])
    stops = G.stop_times(cfg["stops"])
    args = Namespace(group=cfg["group"], credit=cfg["credit"], w_seq=cfg["w_seq"], w_tok=cfg["w_tok"],
                     adv_clip=cfg["adv_clip"], scale_ema=cfg["scale_ema"], credit_fams=cfg["credit_fams"],
                     stops=cfg["stops"])
    tok_only = Namespace(**{**vars(args), "w_seq": 0.0})
    files = sorted(run.glob("step_*.jsonl"))
    lines = [f"== {a.run}: advantages replayed on the saved samples, blocks of {a.block} saved steps",
             "    steps    notes    out     adv in / out      tok in / out   |  key notes    out     adv in / out"]
    acc = []

    def flush():
        if not acc:
            return
        s0, s1 = acc[0]["step"], acc[-1]["step"]
        def cat(k):
            return np.concatenate([x[k] for x in acc]) if acc else np.zeros(0)
        out, adv, tok = cat("out"), cat("adv"), cat("tok")
        kout, kadv = cat("kout"), cat("kadv")
        def m(v, sel):
            return float(v[sel].mean()) if sel.any() else float("nan")
        lines.append(f"{s0:4d}-{s1:<4d} {len(out):8d} {out.mean():6.1%}   {m(adv, ~out):+.3f} / {m(adv, out):+.3f}"
                     f"   {m(tok, ~out):+.3f} / {m(tok, out):+.3f}   | {len(kout):9d} {kout.mean():6.1%}"
                     f"   {m(kadv, ~kout):+.3f} / {m(kadv, kout):+.3f}")
        acc.clear()

    for f in files:
        rows = [json.loads(l) for l in open(f, encoding="utf-8")]
        step = int(f.stem.split("_")[1])
        g = cfg["group"]
        its = [{"params": rows[k]["params"], "prompt": rows[k]["prompt"], "id": rows[k]["id"]}
               for k in range(0, len(rows), g)]
        scored = [G._score((r["tokens"], its[k // g], None, cfg["credit"], cfg["pair_second"], cfg["chance_cap"],
                            only, stops)) for k, r in enumerate(rows)]
        lg = log[step]
        def sc():
            return {k: v for k, v in (("seq", lg.get("scale_seq")), ("tok_key", lg.get("tok_key_scale")),
                                      ("tok_range", lg.get("tok_range_scale"))) if v}
        col = lambda i: [s[i] for s in scored]
        adv, _, _ = G.step_advantages(col(0), col(2), its, col(1), args, sc())
        tok, _, _ = G.step_advantages(col(0), col(2), its, col(1), tok_only, sc())
        cur = {"step": step, "out": [], "adv": [], "tok": [], "kout": [], "kadv": []}
        for k, s in enumerate(scored):
            info, pens = s[1], s[2]
            if pens is None or "gate_why" in info["stops"][f"{stops[-1]:g}"]:
                continue
            p = pens[-1]                                    # the longest cut
            n = len(adv[k])
            if "range" in p:
                r = p["range"]                              # v0's whole-sample range: every pitched note is judged
                sel = ((r["part"][:n] >= 0) if "part" in r else (r["cls"][:n] >= 0)) & (r["cls"][:n] == C.NOTE)
                cur["out"].append(r["pen"][:n][sel] > 0)
                cur["adv"].append(np.asarray(adv[k])[sel])
                cur["tok"].append(np.asarray(tok[k])[sel])
            if "key" in p and "range" not in p:             # key alone, so the advantage is key's
                r = p["key"]
                sel = r["cls"][:n] == C.NOTE
                cur["kout"].append(r["pen"][:n][sel] > 0)
                cur["kadv"].append(np.asarray(adv[k])[sel])
        acc.append({"step": step, **{k: (np.concatenate(v) if v else np.zeros(0, dtype=bool if "out" in k else float))
                                     for k, v in cur.items() if k != "step"}})
        if len(acc) == a.block:
            flush()
    flush()
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
