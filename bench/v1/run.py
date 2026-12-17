"""Generate and score the v1 benchmark.

  python bench/v1/run.py gen cuda:0 [--n 8] [--batch 32] [--max-new 1023]
  python bench/v1/run.py score [--grid fixed|estimated] [--control DIR]

gen writes outputs/<item>_<variant>_s<k>.mid for variant in {with_bars, no_bars}
(resumable). score crops every output at the item's n_bars, checks it, and
prints pass rates by family, by k and by prompt variant. --control scores a
folder of unconstrained outputs against every item, as the chance rate.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import check  # noqa: E402

OUT = HERE / "outputs"
VARIANTS = ["with_bars", "no_bars"]


def gen(device, n, batch, max_new):
    import torch
    from anticipation.convert import events_to_midi
    from generate import load, generate
    from passk import watchdog

    watchdog(8.0)
    OUT.mkdir(exist_ok=True)
    tok, model = load(torch.bfloat16)
    model = model.to(device)
    items = list(check.load_items(HERE / "items.jsonl").values())
    t0 = time.time()
    for it in items:
        for var in VARIANTS:
            missing = [i for i in range(n) if not (OUT / f"{it['id']}_{var}_s{i}.tokens.json").exists()]
            for b in range(0, len(missing), batch):
                idx = missing[b: b + batch]
                for i, seq in zip(idx, generate(tok, model, [it["prompts"][var]], len(idx), max_new, 1.0, 0.98)):
                    stem = OUT / f"{it['id']}_{var}_s{i}"
                    try:
                        events_to_midi(seq).save(f"{stem}.mid")
                    except Exception as e:
                        Path(f"{stem}.mid.err").write_text(repr(e))
                    Path(f"{stem}.tokens.json").write_text(json.dumps(seq))
        print(f"{it['id']} done, {(time.time() - t0) / 60:.1f} min", flush=True)


def score_one(path, it, grid):
    try:
        return check.score_file(path, it, grid) if path.exists() else None
    except Exception:
        return None


def summarize(rows, title):
    print(f"\n== {title}: {len(rows)} samples ==")
    fam = defaultdict(list)
    for r in rows:
        for f in r["families"]:
            fam[f].append(bool(r["res"] and r["res"]["checks"].get(f, [False])[0]))
    print("per family (constraint pass rate):")
    for f, xs in fam.items():
        print(f"  {f:10s} {np.mean(xs):.3f}  (n={len(xs)})")
    byk = defaultdict(list)
    for r in rows:
        byk[r["k"]].append(bool(r["res"] and r["res"]["all"]))
    print("all constraints pass, by k: " + "  ".join(f"k={k}: {np.mean(v):.3f}" for k, v in sorted(byk.items())))
    gate = np.mean([bool(r["res"] and r["res"]["gate"]) for r in rows])
    reach = np.mean([bool(r["res"] and r["res"]["reached_last_bar"]) for r in rows])
    print(f"gate pass {gate:.3f}; output reaches the last bar {reach:.3f}")


def score(grid, control):
    items = list(check.load_items(HERE / "items.jsonl").values())
    rows = []
    for it in items:
        for var in VARIANTS:
            for p in sorted(OUT.glob(f"{it['id']}_{var}_s*.tokens.json")):
                mid = Path(str(p).replace(".tokens.json", ".mid"))
                rows.append({"id": it["id"], "k": it["k"], "families": it["families"], "variant": var,
                             "sample": mid.name, "res": score_one(mid, it, grid)})
    if rows:
        (HERE / f"results_{grid}.json").write_text(json.dumps(rows, indent=1))
        for var in VARIANTS:
            summarize([r for r in rows if r["variant"] == var], f"{var} ({grid} grid)")
    if control:
        ctrl = sorted(Path(control).glob("*.mid"))
        crow = [{"id": it["id"], "k": it["k"], "families": it["families"], "variant": "control",
                 "sample": m.name, "res": score_one(m, it, grid)} for it in items for m in ctrl]
        summarize(crow, f"control: {len(ctrl)} unconstrained outputs x {len(items)} items ({grid} grid)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "score"])
    ap.add_argument("device", nargs="?", default="cuda:0")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=1023)
    ap.add_argument("--grid", choices=["fixed", "estimated"], default="fixed")
    ap.add_argument("--control", default=None)
    a = ap.parse_args()
    if a.cmd == "gen":
        gen(a.device, a.n, a.batch, a.max_new)
    else:
        score(a.grid, a.control)
