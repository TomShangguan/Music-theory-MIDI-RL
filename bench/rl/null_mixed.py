"""Null test of the per-note credit: what does it do to a policy that ignores the prompt's values?

  python bench/rl/null_mixed.py --combos all --steps 400 --pool OUT.jsonl [OUT.jsonl ...] [--cap 0.5]
                                [--credit_fams key] [--stops 10/20/30]

Each simulated step draws 16 prompts from the trainer's own generator (grpo.draw_items, another seed) and pairs
them with 128 samples picked at random from --pool (benchmark outputs of the starting model), so the samples
ignore the prompt by construction. The trainer's per-token advantages (running scale, clip 20, no whole-sample
part) are then averaged by what the note is: how many notes sound when it starts, and how long it is.
0 everywhere = no push. "One step's spread" is how far a single step moves by chance.
The last block is about the whole-sample reward: is a sparser sample paid more? Each sample's reward minus the
mean of its group (the eight samples paired with the same prompt), against its notes per second in the scored
part. With --stops the scored part ends at the last stop.
Run it before any GPU run of a changed credit, for the combinations the run will draw (CPU, about 1 s per step).

--bench v3 (benchmark v3's prompts, one range per named instrument): a sample drawn from the whole pool would
rarely contain the instruments a prompt restricts, so each prompt gets eight samples whose own caption names
the same ones of the four instruments (--pool_items and --pool_captions say which those are). The samples then
contain the instruments as often as the starting model plays them and are still blind to the requested values.
Extra blocks: the advantage of a restricted instrument's notes by pitch band of that instrument, and the
whole-sample reward of samples in which a restricted instrument is missing (charged by design, reward_rl.MISS_COST).
"""

import argparse
import json
import random
import sys
from argparse import Namespace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import grpo as G        # noqa: E402
import credit as C      # noqa: E402
import prompts as P     # noqa: E402

SIZE_B = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 999)]
DUR_B = [(0, 0.15), (0.15, 0.3), (0.3, 0.6), (0.6, 1.2), (1.2, 1e9)]
PITCH_B = [(0, 32), (33, 47), (48, 53), (54, 65), (66, 83), (84, 127)]   # below every range's floor, possible floors,
#                                                                          inside every range, the two halves of the
#                                                                          possible ceilings, above every range


BANDS = 5                    # v3: pitch bands across an instrument's home range, plus one below and one above it


def band(inst, pitch):
    """0 = below the instrument's home range, 1..BANDS across it, BANDS + 1 = above."""
    lo, hi = C.P3.INSTRUMENTS[inst]["home"]
    if pitch < lo:
        return 0
    if pitch > hi:
        return BANDS + 1
    return 1 + min(BANDS - 1, (pitch - lo) * BANDS // (hi - lo + 1))


def work(job):
    tokens, item, cap, only, stops = job
    r, info, pens = G._score((tokens, item, None, "pair", 0.75, cap, only, stops))
    feats = None
    if "gate_why" not in info:
        notes, parts, _ = C.parse(tokens[:info["cuts"][-1]] if stops else tokens)
        last = (pens[-1] if stops else pens).get("range", {})
        which = last.get("part")                         # v3: token -> index of its restricted instrument
        trip, size, dur, pit, rp = [], [], [], [], []
        for ns in parts.values():
            for n in ns:
                trip.append(n.trips[0])
                size.append(len(C.sounding(notes, n.start)))
                dur.append(n.end - n.start)
                pit.append(n.pitch)
                rp.append(-1 if which is None else int(which[n.trips[0] + C.NOTE]))
        feats = (np.array(trip), np.array(size), np.array(dur), np.array(pit), np.array(rp))
    return r, info, pens, feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combos", default="all")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--cap", type=float, default=0.5, help="chance_cap, as in the run")
    ap.add_argument("--credit_fams", default="all", help="as in the run (grpo.py --credit_fams)")
    ap.add_argument("--stops", default="", help="as in the run (grpo.py --stops)")
    ap.add_argument("--guard_credit", action="store_true", help="as in the run (grpo.py --guard_credit)")
    ap.add_argument("--narrow_charge", type=float, default=0.0, help="as in the run (grpo.py --narrow_charge)")
    ap.add_argument("--narrow_from", type=float, default=1.0, help="as in the run (grpo.py --narrow_from)")
    ap.add_argument("--range_equal", type=float, default=None, help="as in the run (grpo.py --range_equal); set before the workers start")
    ap.add_argument("--pool", nargs="+", required=True)
    ap.add_argument("--captions", default=str(G.OSCAR_DIR / "captions" / "midicaps_train10k_stripped_qwen38_27b.jsonl"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--bench", choices=["v0", "v3"], default="v0", help="as in the run (grpo.py --bench)")
    ap.add_argument("--miss_cost", type=float, default=None, help="as in the run (grpo.py --miss_cost)")
    ap.add_argument("--pool_items", default=str(HERE.parent / "v3" / "main.jsonl"),
                    help="v3: the items the pool was generated for (their captions say which instruments a sample has)")
    ap.add_argument("--pool_captions", default=str(G.OSCAR_DIR / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl"))
    a = ap.parse_args()
    if a.miss_cost is not None:
        import os
        import reward_rl as RL
        os.environ["MIDI_RL_MISS_COST"] = str(a.miss_cost)
        RL.MISS_COST = a.miss_cost
    if a.narrow_charge:
        import os
        os.environ["MIDI_RL_NARROW_CHARGE"] = str(a.narrow_charge)
        os.environ["MIDI_RL_NARROW_FROM"] = str(a.narrow_from)
        G.NARROW_CHARGE, G.NARROW_FROM = a.narrow_charge, a.narrow_from
    if a.guard_credit:
        import os
        os.environ["MIDI_RL_GUARD_CREDIT"] = "1"
        G.GUARD_CREDIT = True
    if a.range_equal is not None:
        import os
        os.environ["MIDI_RL_RANGE_EQUAL"] = str(a.range_equal)
        C.RANGE_EQUAL = a.range_equal
    v3 = a.bench == "v3"
    draw = Namespace(seed=4242, prompts_per_step=16, combos=a.combos, bench=a.bench, captions=a.captions)
    caps = G.load_caps(draw)
    if v3:                       # the pool by which of the four instruments each sample's own caption names
        named = {c["caption_id"]: frozenset(c["range_groups"]) for c in C.P3.load_captions(Path(a.pool_captions))}
        cap_of = {r["id"]: r["caption_id"] for r in map(json.loads, open(a.pool_items, encoding="utf-8"))}
        buckets = {}
        for p in a.pool:
            for o in map(json.loads, open(p)):
                buckets.setdefault(named[cap_of[o["id"]]], []).append(o["tokens"])
        pool_rows = [t for b in buckets.values() for t in b]
        train_named = {c["caption_id"]: frozenset(c["range_groups"]) for c in caps}
    else:
        pool_rows = [json.loads(line)["tokens"] for p in a.pool for line in open(p)]
    args = Namespace(group=8, credit="pair", w_seq=0.0, w_tok=1.0, adv_clip=20.0, scale_ema=0.9,
                     credit_fams=a.credit_fams, stops=a.stops)
    only = G.credit_fams(a.credit_fams)
    stops = G.stop_times(a.stops)
    dens, cen_r, gated0 = [], [], []
    rng = random.Random(7)
    scales = {}
    insts = list(C.P3.INSTRUMENTS)
    band_sum, band_n = np.zeros((len(insts), BANDS + 2)), np.zeros((len(insts), BANDS + 2))
    d_inst = {g: [] for g in insts}
    labs = [f"{t:g}" for t in stops] or [None]
    miss_r, full_r, guard_r = ({lab: [] for lab in labs} for _ in range(3))
    size_sum, size_n = np.zeros((a.steps, len(SIZE_B))), np.zeros((a.steps, len(SIZE_B)))
    dur_sum, dur_n = np.zeros((a.steps, len(DUR_B))), np.zeros((a.steps, len(DUR_B)))
    pit_sum, pit_n = np.zeros((a.steps, len(PITCH_B))), np.zeros((a.steps, len(PITCH_B)))
    d_size, d_dur, d_pit, corr_tex = [], [], [], []
    with Pool(a.workers) as pl:
        for s in range(a.steps):
            items = G.draw_items(caps, s + 1, draw)
            if v3:
                toks = []
                for it in items:
                    b = buckets.get(train_named[it["caption_id"]], ())
                    toks += rng.sample(b if len(b) >= 8 else pool_rows, 8)
            else:
                toks = rng.sample(pool_rows, 128)
            out = pl.map(work, [(t, items[k // 8], a.cap, only, stops) for k, t in enumerate(toks)], chunksize=4)
            rew, infos, pens = [o[0] for o in out], [o[1] for o in out], [o[2] for o in out]
            rr = np.array(rew).reshape(-1, 8)
            for lab in labs if v3 else ():           # the whole-sample reward where a restricted instrument is missing
                per = [i["stops"][lab] if lab else i for i in infos]
                rs = np.array([p["reward"] if lab else rew[k] for k, p in enumerate(per)]).reshape(-1, 8)
                for k, p in enumerate(per):
                    rows = p.get("range_parts")
                    if not rows or "gate_why" in p or not (only is None or "range" in only):
                        continue
                    cen = rs[k // 8, k % 8] - rs[k // 8].mean()
                    if all(r["plays"] for r in rows):
                        full_r[lab].append(cen)
                        guard_r[lab].append(min(r["guard"] for r in rows))
                    else:
                        miss_r[lab].append(cen)
            for k, i in enumerate(infos):                        # the whole-sample reward against the sample's density
                if only is None or only & set(items[k // 8]["params"]):
                    dens.append(i["n_notes"] / max(i["last_onset_s"], 1.0))
                    cen_r.append(rew[k] - rr[k // 8].mean())
                    gated0.append("gate_why" in (i["stops"][f"{stops[0]:g}"] if stops else i))
            adv, _, _ = G.step_advantages(rew, pens, items, infos, args, scales)
            A, S, D, Pc, tot, tex = [], [], [], [], [], []
            by_inst = {g: ([], []) for g in insts}
            for k, o in enumerate(out):
                if o[3] is None or not len(o[3][0]):
                    continue
                trip, size, dur, pit, rp = o[3]
                x = np.asarray(adv[k], dtype=np.float64)
                A.append(x[trip] + x[trip + 1] + x[trip + 2]), S.append(size), D.append(dur), Pc.append(pit)
                tot.append(x.sum()), tex.append(infos[k]["texture"])
                for j in sorted(set(rp[rp >= 0].tolist())):      # v3: the notes of each restricted instrument
                    g = items[k // 8]["params"]["range"]["parts"][j]["instrument"]
                    m = rp == j
                    by_inst[g][0].append(pit[m]), by_inst[g][1].append(A[-1][m])
                    for pv, av in zip(pit[m], A[-1][m]):
                        band_sum[insts.index(g), band(g, pv)] += av
                        band_n[insts.index(g), band(g, pv)] += 1
            for g, (ps, av) in by_inst.items():
                if ps and np.concatenate(ps).std() > 0:
                    ps, av = np.concatenate(ps), np.concatenate(av)
                    d_inst[g].append(float(np.mean(av * (ps - ps.mean()) / ps.std())))
            A, S, D, Pc = np.concatenate(A), np.concatenate(S), np.concatenate(D), np.concatenate(Pc)
            for j, (lo, hi) in enumerate(PITCH_B):
                m = (Pc >= lo) & (Pc <= hi)
                pit_sum[s, j], pit_n[s, j] = A[m].sum(), m.sum()
            d_pit.append(float(np.mean(A * (Pc - Pc.mean()) / Pc.std())))
            for j, (lo, hi) in enumerate(SIZE_B):
                m = (S >= lo) & (S <= hi)
                size_sum[s, j], size_n[s, j] = A[m].sum(), m.sum()
            for j, (lo, hi) in enumerate(DUR_B):
                m = (D >= lo) & (D < hi)
                dur_sum[s, j], dur_n[s, j] = A[m].sum(), m.sum()
            d_size.append(float(np.mean(A * (S - S.mean()) / S.std())))
            ld = np.log(np.maximum(D, 0.01))
            d_dur.append(float(np.mean(A * (ld - ld.mean()) / ld.std())))
            corr_tex.append(float(np.corrcoef(tot, tex)[0, 1]))
    print(f"== bench {a.bench}, combos {a.combos}, credit for {a.credit_fams}, stops {a.stops or 'none'}, chance_cap {a.cap}, range_equal {C.RANGE_EQUAL:g}, guard_credit {G.GUARD_CREDIT}, narrow_charge {G.NARROW_CHARGE:g} from {G.NARROW_FROM:g}: "
          f"{a.steps} simulated steps of 128 prompt-blind samples")
    if v3:
        import reward_rl as RL
        print(f"pool by the instruments a sample's caption names: " + ", ".join(
            f"{'+'.join(sorted(k)) or 'none'} {len(b)}" for k, b in sorted(buckets.items(), key=lambda kv: sorted(kv[0]))))
        print("mean advantage per note of a restricted instrument, by pitch band of its home range "
              "(below it, five equal bands, above it; share of that instrument's judged notes):")
        for gi, g in enumerate(insts):
            if band_n[gi].sum():
                print(f"   {g:16s}" + "  ".join(f"{band_sum[gi, j] / max(band_n[gi, j], 1):+.4f} ({band_n[gi, j] / band_n[gi].sum():.0%})"
                                               for j in range(BANDS + 2)))
        for g in insts:
            v = np.array(d_inst[g])
            if len(v) > 1:
                print(f"push toward higher pitches within the {g}: mean {v.mean():+.4f}, standard error "
                      f"{v.std(ddof=1) / np.sqrt(len(v)):.4f}, one step's spread {v.std(ddof=1):.4f}")
        print(f"whole-sample reward on range prompts, minus its group mean (a missing restricted instrument costs {RL.MISS_COST:g}):")
        for lab in labs:
            m, f, gd = np.array(miss_r[lab]), np.array(full_r[lab]), np.array(guard_r[lab])
            if len(m) + len(f) == 0:
                continue
            line = f"   {'stop ' + lab + ' s' if lab else 'whole sample'}: an instrument missing in {len(m) / (len(m) + len(f)):.0%} of samples"
            if len(m):
                line += f", those {m.mean():+.4f}"
            if len(f) > 2:
                line += (f"; all play {f.mean():+.4f}, and among those the correlation with the narrowest part's guard "
                         f"{np.corrcoef(f, gd)[0, 1] if gd.std() > 0 else float('nan'):+.3f} (parts with a guard under 1: {np.mean(gd < 1):.0%})")
            print(line)
    print("mean advantage per note (its three tokens), by notes sounding when it starts:")
    print("   " + "  ".join(f"{lo}{'' if lo == hi else '+' if hi > 100 else '-' + str(hi)}: "
                            f"{size_sum[:, j].sum() / max(size_n[:, j].sum(), 1):+.4f}"
                            f" (share {size_n[:, j].sum() / size_n.sum():.0%})" for j, (lo, hi) in enumerate(SIZE_B)))
    print("mean advantage per note, by note length in seconds:")
    print("   " + "  ".join(f"{lo}-{hi if hi < 100 else ''}: {dur_sum[:, j].sum() / max(dur_n[:, j].sum(), 1):+.4f}"
                            f" (share {dur_n[:, j].sum() / dur_n.sum():.0%})" for j, (lo, hi) in enumerate(DUR_B)))
    print("mean advantage per note, by pitch (MIDI number; 48-53 is inside every range the generator asks for):")
    print("   " + "  ".join(f"{lo}-{hi}: {pit_sum[:, j].sum() / max(pit_n[:, j].sum(), 1):+.4f}"
                            f" (share {pit_n[:, j].sum() / pit_n.sum():.0%})" for j, (lo, hi) in enumerate(PITCH_B)))
    for name, v in (("toward more notes sounding", d_size), ("toward longer notes", d_dur), ("toward higher pitches", d_pit),
                    ("sample's summed advantage vs its texture (correlation)", corr_tex)):
        v = np.array(v)
        print(f"push {name}: mean {v.mean():+.4f}, standard error {v.std(ddof=1) / np.sqrt(len(v)):.4f}, "
              f"one step's spread {v.std(ddof=1):.4f}, steps above 0: {np.mean(v > 0):.0%}")
    print("running scales at the end:", {k: round(v, 4) for k, v in scales.items()})
    dens, cen_r, gated0 = np.array(dens), np.array(cen_r), np.array(gated0)
    edges = np.quantile(dens, [0, 1 / 3, 2 / 3, 1])
    print(f"whole-sample reward against density ({len(dens)} samples on rewarded prompts; pitched notes per second "
          f"of the scored part):")
    for j, name in enumerate(("sparsest third", "middle third", "densest third")):
        m = (dens >= edges[j]) & ((dens <= edges[j + 1]) if j == 2 else (dens < edges[j + 1]))
        print(f"   {name:15s} {edges[j]:5.1f}-{edges[j + 1]:5.1f} notes/s: reward minus group mean {cen_r[m].mean():+.4f}"
              f" (standard error {cen_r[m].std(ddof=1) / np.sqrt(m.sum()):.4f}), "
              f"gated{' at the first stop' if stops else ''} {100 * gated0[m].mean():.1f}%; "
              f"not gated: {cen_r[m & ~gated0].mean():+.4f}")
    print(f"   correlation of reward minus group mean with log density: {np.corrcoef(cen_r, np.log(np.maximum(dens, 0.1)))[0, 1]:+.3f}"
          f"; among samples not gated: {np.corrcoef(cen_r[~gated0], np.log(np.maximum(dens[~gated0], 0.1)))[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
