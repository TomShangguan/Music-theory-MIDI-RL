"""Paired comparison of two benchmark runs on the same items (e.g. the SFT model and an RL adapter merged into it).

  python bench/rl/bench_compare.py --a NAME=OUT.jsonl [OUT2.jsonl ...] --b NAME=OUT.jsonl [OUT2.jsonl ...]
      [--items bench/v0/main.jsonl] [--limit N] [--workers 8] [--out FILE.txt]

Only items present in both runs are compared. Every sample is scored whole (2,046 tokens) with the benchmark's
own gate and checks (bench/v0/reward.py); a sample that fails the gate fails. "other" is the chance level: the
same sample checked against the value of the same type of another item, the same draw for both runs.

Prints:
  1. pass rate by constraint type (requested value / another item's value) and the mean partial score
  2. all constraints met, by combination
  3. each type by combination (does training on one type change the others?)
  4. each type on the three wordings seen in fine-tuning and on the held-out fourth one
  5. item by item: passes in both runs, only in A, only in B
  6. what the music looks like (samples that pass the gate), for prompts with and without a key
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import reward_rl as RR  # noqa: E402

R = RR.R
FAMS = RR.FAMILIES
MUSIC = ("pitch_classes", "variety", "texture", "note_len_s", "last_onset_s", "n_notes", "n_parts")


def work(job):
    tokens, item, other = job
    _, info = RR.reward(tokens, item)
    out = {"gate": bool(info["gate"]), "all": bool(info["gate"] and info["all"]),
           "ok": {f: bool(info["gate"] and c[0]) for f, c in info["checks"].items()},
           "part": {f: (c[1] if info["gate"] else 0.0) for f, c in info["checks"].items()},
           **{k: info[k] for k in MUSIC}}
    sc = R.score(tokens, {**item, "params": other})
    out["other"] = {f: bool(sc["gate"] and c[0]) for f, c in sc["checks"].items()}
    return out


def load(spec, items, limit):
    name, first = spec[0].split("=", 1)
    rows = {}
    for path in [first] + spec[1:]:
        for o in R.load_jsonl(path):
            if o["id"] in items:
                rows[o["id"]] = o["tokens"]
    return name, dict(list(rows.items())[:limit] if limit else rows)


def pct(x):
    return f"{100 * np.mean(x):5.1f}%" if len(x) else "    - "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--items", default=str(HERE.parent / "v0" / "main.jsonl"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    items = {it["id"]: it for it in R.load_jsonl(a.items)}
    (na, A), (nb, B) = load(a.a, items, a.limit), load(a.b, items, a.limit)
    ids = [i for i in items if i in A and i in B]
    rng = random.Random(0)
    pool = defaultdict(list)
    for it in items.values():
        for f, v in it["params"].items():
            pool[f].append(v)
    other = {i: {f: rng.choice(pool[f]) for f in items[i]["params"]} for i in ids}
    with Pool(a.workers) as pl:
        ra = dict(zip(ids, pl.map(work, [(A[i], items[i], other[i]) for i in ids], chunksize=50)))
        rb = dict(zip(ids, pl.map(work, [(B[i], items[i], other[i]) for i in ids], chunksize=50)))

    lines = []
    say = lambda s="": lines.append(s)  # noqa: E731
    w = max(len(na), len(nb), 8)
    say(f"A = {na}, B = {nb}: {len(ids)} items in both runs, whole samples (2,046 tokens). A sample that fails the gate fails.")
    say(f"gate passed: {na} {pct([ra[i]['gate'] for i in ids])}, {nb} {pct([rb[i]['gate'] for i in ids])}")
    say(f"all constraints of the prompt met: {na} {pct([ra[i]['all'] for i in ids])}, {nb} {pct([rb[i]['all'] for i in ids])}")

    say("\n1. By constraint type: requested value / another item's value / mean partial score")
    say(f"{'type':10s} {'items':>6s}   {na:>{w + 16}s}   {nb:>{w + 16}s}")
    for f in FAMS:
        sel = [i for i in ids if f in items[i]["params"]]
        cell = lambda r: f"{pct([r[i]['ok'][f] for i in sel])} / {pct([r[i]['other'][f] for i in sel])} / {np.mean([r[i]['part'][f] for i in sel]):.3f}"  # noqa: E731
        say(f"{f:10s} {len(sel):6d}   {cell(ra):>{w + 16}s}   {cell(rb):>{w + 16}s}")

    combos = sorted({tuple(items[i]["families"]) for i in ids}, key=lambda c: (len(c), [FAMS.index(f) for f in c]))
    say("\n2. All constraints met, by combination")
    say(f"{'combination':38s} {'items':>6s} {na:>{w}s} {nb:>{w}s}")
    for c in combos:
        sel = [i for i in ids if tuple(items[i]["families"]) == c]
        say(f"{' + '.join(c):38s} {len(sel):6d} {pct([ra[i]['all'] for i in sel]):>{w}s} {pct([rb[i]['all'] for i in sel]):>{w}s}")

    say(f"\n3. Each type by combination: {na} -> {nb}")
    say(f"{'combination':38s}" + "".join(f"{f:>18s}" for f in FAMS))
    for c in combos:
        sel = [i for i in ids if tuple(items[i]["families"]) == c]
        say(f"{' + '.join(c):38s}" + "".join(
            f"{pct([ra[i]['ok'][f] for i in sel])} -> {pct([rb[i]['ok'][f] for i in sel])}".rjust(18) if f in c
            else " " * 18 for f in FAMS))

    say("\n4. By wording: the three seen in fine-tuning / the held-out fourth (pass on the requested value)")
    say(f"{'type':10s}   {na + ' seen':>{w + 6}s} {na + ' held':>{w + 6}s}   {nb + ' seen':>{w + 6}s} {nb + ' held':>{w + 6}s}   items seen / held")
    for f in FAMS:
        sel = [i for i in ids if f in items[i]["params"]]
        seen = [i for i in sel if items[i]["templates"][f] <= 2]
        held = [i for i in sel if items[i]["templates"][f] > 2]
        say(f"{f:10s}   {pct([ra[i]['ok'][f] for i in seen]):>{w + 6}s} {pct([ra[i]['ok'][f] for i in held]):>{w + 6}s}   "
            f"{pct([rb[i]['ok'][f] for i in seen]):>{w + 6}s} {pct([rb[i]['ok'][f] for i in held]):>{w + 6}s}   {len(seen)} / {len(held)}")

    say(f"\n5. Item by item (A = {na}, B = {nb}): passes in both / only in A / only in B / in neither")
    for f in FAMS + ("all",):
        sel = ids if f == "all" else [i for i in ids if f in items[i]["params"]]
        pa = np.array([ra[i]["all"] if f == "all" else ra[i]["ok"][f] for i in sel], dtype=bool)
        pb = np.array([rb[i]["all"] if f == "all" else rb[i]["ok"][f] for i in sel], dtype=bool)
        say(f"{f:10s} {pct(pa & pb)} / {pct(pa & ~pb)} / {pct(~pa & pb)} / {pct(~pa & ~pb)}")

    say("\n6. The music (mean over samples that pass the gate; note length: median of the samples' medians)")
    say(f"{'prompts':16s} {'run':>{w}s} {'gate':>7s} {'pitch cl.':>10s} {'effective':>10s} {'texture':>8s} {'note s':>7s} {'last s':>7s} {'notes':>6s} {'parts':>6s}")
    for label, test in (("with a key", lambda it: "key" in it["params"]), ("without a key", lambda it: "key" not in it["params"])):
        sel = [i for i in ids if test(items[i])]
        for name, r in ((na, ra), (nb, rb)):
            ok = [r[i] for i in sel if r[i]["gate"]]
            m = lambda k: np.mean([x[k] for x in ok])  # noqa: E731
            say(f"{label:16s} {name:>{w}s} {pct([r[i]['gate'] for i in sel]):>7s} {m('pitch_classes'):10.2f} {m('variety'):10.2f} "
                f"{m('texture'):8.2f} {np.median([x['note_len_s'] for x in ok]):7.2f} {m('last_onset_s'):7.1f} {m('n_notes'):6.0f} {m('n_parts'):6.2f}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
