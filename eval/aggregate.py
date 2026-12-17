"""CLaMP 3 alignment from extracted embeddings: per-sample scores, a summary with bootstrap intervals,
and the 2x2 line chart (modality x prompt type, alignment against duration).

  python aggregate.py RUN_DIR --model base

Reads  RUN_DIR/feat/text_caption/<id>.npy                     caption embeddings
       RUN_DIR/feat/<midi|wav>_<full|tN>_<kind>/<stem>.npy     music embeddings (stem = <id>[_cap|_key]_s0)
       RUN_DIR/items_constraint.jsonl, RUN_DIR/lengths.csv
Writes RUN_DIR/results/scores.csv    one row per sample x modality x duration
       RUN_DIR/results/summary.csv   means with paired bootstrap 95% intervals
       RUN_DIR/results/alignment.png

matched     = cosine(music, its own caption)
mismatched  = mean cosine(music, every other item's caption): the chance level for that sample
delta       = matched - mismatched
long_enough = the whole piece lasts at least the duration it was cut to (always true for 'full')
"""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

DUR_ORDER = ["t10", "t20", "t30", "t60", "full"]
KIND_TITLE = {"caption": "caption only", "constraint": "caption + constraint", "key": "caption + key only"}


def load_dir(d):
    keys, vecs = [], []
    for p in sorted(d.glob("*.npy")):
        v = np.load(p).astype(np.float64).ravel()
        keys.append(p.stem)
        vecs.append(v / np.linalg.norm(v))
    return keys, (np.stack(vecs) if vecs else np.zeros((0, 768)))


def item_id(stem):
    return re.sub(r"(_cap|_key)?_s\d+$", "", stem)


def boot(x, n=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--model", default="base")
    a = ap.parse_args()
    run = Path(a.run_dir).expanduser()
    res = run / "results"
    res.mkdir(exist_ok=True)

    items = {json.loads(l)["id"]: json.loads(l) for l in open(run / "items_constraint.jsonl")}
    lengths = {}
    if (run / "lengths.csv").exists():
        for r in csv.DictReader(open(run / "lengths.csv")):
            lengths[r["file"]] = float(r["length_s"])

    tkeys, T = load_dir(run / "feat" / "text_caption")
    tindex = {k: i for i, k in enumerate(tkeys)}
    print(f"captions: {len(tkeys)}")

    rows = []
    for d in sorted((run / "feat").iterdir()):
        m = re.fullmatch(r"(midi|wav)_(full|t\d+)_(caption|constraint|key)", d.name)
        if not m:
            continue
        modality, dur, kind = m.groups()
        keys, M = load_dir(d)
        ids = [item_id(k) for k in keys]
        keep = [i for i, x in enumerate(ids) if x in tindex]
        if len(keep) < len(keys):
            print(f"  {d.name}: {len(keys) - len(keep)} files without a caption, left out")
        S = M[keep] @ T.T  # samples x captions
        cols = np.array([tindex[ids[i]] for i in keep])
        matched = S[np.arange(len(keep)), cols]
        mismatched = (S.sum(1) - matched) / (S.shape[1] - 1)
        limit = float("inf") if dur == "full" else float(dur[1:])
        for j, i in enumerate(keep):
            length = lengths.get(keys[i], np.nan)
            rows.append({
                "model": a.model, "id": ids[i], "combo": items[ids[i]]["combo"], "prompt_type": kind,
                "modality": "midi" if modality == "midi" else "audio", "duration": dur,
                "matched": round(float(matched[j]), 6), "mismatched": round(float(mismatched[j]), 6),
                "delta": round(float(matched[j] - mismatched[j]), 6), "length_s": length,
                "long_enough": bool(dur == "full" or (length == length and length >= limit)),
            })
        print(f"  {d.name}: {len(keep)} samples, matched {matched.mean():+.4f}, mismatched {mismatched.mean():+.4f}")

    if not rows:
        print("no feature folders found")
        return
    with open(res / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = []
    groups = sorted({(r["modality"], r["prompt_type"], r["duration"]) for r in rows},
                    key=lambda g: (g[0], g[1], DUR_ORDER.index(g[2]) if g[2] in DUR_ORDER else 99))
    for subset in ("all", "long_enough"):
        for g in groups:
            rs = [r for r in rows if (r["modality"], r["prompt_type"], r["duration"]) == g
                  and (subset == "all" or r["long_enough"])]
            mm, ml, mh = boot([r["matched"] for r in rs])
            sm, _, _ = boot([r["mismatched"] for r in rs])
            dm, dl, dh = boot([r["delta"] for r in rs])
            summary.append({"model": a.model, "subset": subset, "modality": g[0], "prompt_type": g[1],
                            "duration": g[2], "n": len(rs),
                            "matched": round(mm, 5), "matched_lo": round(ml, 5), "matched_hi": round(mh, 5),
                            "mismatched": round(sm, 5),
                            "delta": round(dm, 5), "delta_lo": round(dl, 5), "delta_hi": round(dh, 5)})
    with open(res / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print(f"-> {res / 'scores.csv'} ({len(rows)} rows), {res / 'summary.csv'}")
    for s in summary:
        if s["subset"] == "all":
            print(f"  {s['modality']:5} {s['prompt_type']:10} {s['duration']:4} n={s['n']:4} "
                  f"matched {s['matched']:+.4f} [{s['matched_lo']:+.4f},{s['matched_hi']:+.4f}] "
                  f"chance {s['mismatched']:+.4f} delta {s['delta']:+.4f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing, no chart")
        return
    kinds = [k for k in KIND_TITLE if any(r["prompt_type"] == k for r in rows)]
    if set(kinds) <= {"caption", "constraint"}:
        kinds = ["caption", "constraint"]  # the default 2x2, with "not run yet" for a missing one
    fig, axes = plt.subplots(2, len(kinds), figsize=(5 * len(kinds), 7), sharey=True, squeeze=False)
    for r_i, modality in enumerate(["midi", "audio"]):
        for c_i, kind in enumerate(kinds):
            ax = axes[r_i][c_i]
            ss = [s for s in summary if s["subset"] == "all" and s["modality"] == modality and s["prompt_type"] == kind]
            ss.sort(key=lambda s: DUR_ORDER.index(s["duration"]))
            title = f"{'MIDI' if modality == 'midi' else 'Audio'} vs caption, generated from " + KIND_TITLE[kind]
            ax.set_title(title, fontsize=10)
            if not ss:
                ax.text(0.5, 0.5, "not run yet", ha="center", va="center", transform=ax.transAxes, color="0.5")
                continue
            x = [DUR_ORDER.index(s["duration"]) for s in ss]
            ax.errorbar(x, [s["matched"] for s in ss],
                        yerr=[[s["matched"] - s["matched_lo"] for s in ss], [s["matched_hi"] - s["matched"] for s in ss]],
                        marker="o", capsize=3, color="C0", label=f"{a.model}: matched caption")
            ax.plot(x, [s["mismatched"] for s in ss], "--", marker=".", color="C0", alpha=0.7,
                    label=f"{a.model}: other items' captions (chance)")
            ax.set_xticks(range(len(DUR_ORDER)))
            ax.set_xticklabels(["10 s", "20 s", "30 s", "60 s", "full"])
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("first N seconds scored")
    for ax in axes[:, 0]:
        ax.set_ylabel("mean CLaMP 3 similarity (C2)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(f"CLaMP 3 text-music alignment by duration ({a.model}, 95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(res / "alignment.png", dpi=150)
    print(f"-> {res / 'alignment.png'}")


if __name__ == "__main__":
    main()
