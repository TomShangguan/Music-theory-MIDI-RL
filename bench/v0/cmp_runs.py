"""Paired comparison of two scored main-set runs with identical constraint values (captions or generation settings differ).

  python bench/v0/cmp_runs.py A_scored.jsonl B_scored.jsonl [--family F] [--items A_items.jsonl B_items.jsonl]

--family keeps only items that have constraint type F (e.g. polyphony).
With --items it also counts items whose caption text is identical, e.g. for the caption-model comparison:
  python bench/v0/cmp_runs.py bench/v0/results/v0_main_scored.jsonl bench/v0/results/v0_main_q38_scored.jsonl \
      --items bench/v0/main_q3_30b.jsonl bench/v0/main_poly_global.jsonl
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--family")
ap.add_argument("--items", nargs=2)
args = ap.parse_args()
a = {r["id"]: r for r in map(json.loads, open(args.a, encoding="utf-8"))}
b = {r["id"]: r for r in map(json.loads, open(args.b, encoding="utf-8"))}
ids = sorted(i for i in set(a) & set(b) if args.family is None or args.family in a[i]["params"])
assert all(a[i]["params"] == b[i]["params"] for i in ids), "constraint values differ"
print(f"paired items {len(ids)} (A {len(a)}, B {len(b)}{', only items with ' + args.family if args.family else ''})\n")


def boot_diff(x, y, n=2000, seed=0):
    """Paired bootstrap 95% CI of mean(y) - mean(x)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    d = y[idx].mean(1) - x[idx].mean(1)
    return y.mean() - x.mean(), np.quantile(d, .025), np.quantile(d, .975)


def line(name, x, y):
    d, lo, hi = boot_diff(x, y)
    print(f"{name:34s} A {np.mean(x):.3f}  B {np.mean(y):.3f}  B-A {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  n={len(x)}")


line("gate", [a[i]["gate"] for i in ids], [b[i]["gate"] for i in ids])
line("hit max_tokens", [a[i]["trunc"] for i in ids], [b[i]["trunc"] for i in ids])
line("pass@1 (all constraints)", [a[i]["all"] for i in ids], [b[i]["all"] for i in ids])
line("mean partial", [a[i]["partial"] for i in ids], [b[i]["partial"] for i in ids])
for k in (1, 2, 3, 4):
    sub = [i for i in ids if a[i]["k"] == k]
    if sub:
        line(f"pass@1, {k} constraint(s)", [a[i]["all"] for i in sub], [b[i]["all"] for i in sub])

print("\nper type, items where both samples pass the gate (strict pass / partial / shuffled pass):")
for f in ("key", "range", "polyphony", "intervals"):
    sub = [i for i in ids if f in a[i]["checks"] and a[i]["gate"] and b[i]["gate"]]
    if not sub:
        continue
    line(f"{f} pass", [a[i]["checks"][f][0] for i in sub], [b[i]["checks"][f][0] for i in sub])
    line(f"{f} partial", [a[i]["checks"][f][1] for i in sub], [b[i]["checks"][f][1] for i in sub])
    line(f"{f} shuffled pass", [a[i]["shuffled"][f][0] for i in sub], [b[i]["shuffled"][f][0] for i in sub])

# items whose caption text did not change (same caption id and same stripped text) vs changed
if args.items:
    items_a = {r["id"]: r for r in map(json.loads, open(args.items[0], encoding="utf-8"))}
    items_b = {r["id"]: r for r in map(json.loads, open(args.items[1], encoding="utf-8"))}
    same = [i for i in ids if items_a[i]["caption"] == items_b[i]["caption"]]
    print(f"\nitems with identical caption text: {len(same)}")
