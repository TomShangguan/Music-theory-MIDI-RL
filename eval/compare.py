"""One chart for several checkpoints: the 2x2 alignment chart with one colour per model.

  python compare.py ~/scratch/eval/base_2000 ~/scratch/eval/sft_2000 ~/scratch/eval/rl_2000 --out compare.png
  python compare.py ... --subset long_enough --delta

Reads RUN/results/summary.csv from each run (written by aggregate.py; the model label comes from that file and is
shown under its name in model_names.py).
Default: solid line = matched caption with 95% bootstrap CI, dashed = chance (other items' captions).
--delta plots matched - chance instead, with its CI, and a zero line.
--subset long_enough keeps, for each cut, only pieces at least that long.
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_names import name  # noqa: E402

DUR_ORDER = ["t10", "t20", "t30", "t60", "full"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="compare.png")
    ap.add_argument("--subset", choices=["all", "long_enough"], default="all")
    ap.add_argument("--delta", action="store_true")
    a = ap.parse_args()

    rows = []
    for run in a.runs:
        rows += [r for r in csv.DictReader(open(Path(run).expanduser() / "results" / "summary.csv"))
                 if r["subset"] == a.subset]
    for r in rows:
        r["model"] = name(r["model"])
    models = list(dict.fromkeys(r["model"] for r in rows))

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
    for r_i, modality in enumerate(["midi", "audio"]):
        for c_i, kind in enumerate(["caption", "constraint"]):
            ax = axes[r_i][c_i]
            ax.set_title(f"{'MIDI' if modality == 'midi' else 'Audio'} vs caption, generated from "
                         + ("caption only" if kind == "caption" else "caption + constraint"), fontsize=10)
            for m_i, model in enumerate(models):
                ss = sorted([r for r in rows if r["model"] == model and r["modality"] == modality
                             and r["prompt_type"] == kind], key=lambda r: DUR_ORDER.index(r["duration"]))
                if not ss:
                    continue
                x = [DUR_ORDER.index(r["duration"]) + (m_i - (len(models) - 1) / 2) * 0.06 for r in ss]
                key = "delta" if a.delta else "matched"
                y = [float(r[key]) for r in ss]
                err = [[v - float(r[key + "_lo"]) for v, r in zip(y, ss)], [float(r[key + "_hi"]) - v for v, r in zip(y, ss)]]
                ax.errorbar(x, y, yerr=err, marker="o", capsize=3, color=f"C{m_i}",
                            label=f"{model}: " + ("matched - chance" if a.delta else "matched caption"))
                if not a.delta:
                    ax.plot(x, [float(r["mismatched"]) for r in ss], "--", marker=".", color=f"C{m_i}", alpha=0.6,
                            label=f"{model}: chance")
            if a.delta:
                ax.axhline(0, color="0.5", lw=0.8)
            ax.set_xticks(range(len(DUR_ORDER)))
            ax.set_xticklabels(["10 s", "20 s", "30 s", "60 s", "full"])
            ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("first N seconds scored")
    for ax in axes[:, 0]:
        ax.set_ylabel("CLaMP 3 similarity (C2)\n" + ("matched − chance" if a.delta else "mean"))
    handles, labels = axes[0][0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: (labels[i].endswith("chance") and not a.delta, i))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
               ncol=len(models), fontsize=8, frameon=False)
    fig.suptitle("CLaMP 3 text-music alignment by duration\n"
                 f"{', '.join(models)}; "
                 f"{'all pieces' if a.subset == 'all' else 'pieces at least as long as the cut'}; 95% bootstrap CI",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0.04 if a.delta else 0.07, 1, 1))
    fig.savefig(a.out, dpi=150, bbox_inches="tight")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
