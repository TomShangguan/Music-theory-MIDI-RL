"""Per-model figures of the full-length CLaMP 3 delta.

  python eval/plot_paired.py ~/scratch/eval OUT_DIR

Reads EVAL_DIR/<run>_2000/results/{summary,scores}.csv and EVAL_DIR/<run>_key/results/scores.csv for the runs in
model_names.RUNS; models are labelled with model_names.NAME.

key_only_paired.png      paired by item, on the items with a key constraint: the change in delta from adding the
                         key sentence to the caption, and from adding the other constraints on top of it
key_only_paired_vertical.png    the same, MIDI panel above Audio panel
five_models_full.png     full-length delta, caption only vs caption + constraint (all pieces)
five_models_full_vertical.png   the same, MIDI panel above Audio panel (for a portrait slide)

The titles state the finding of the December 2026 runs: change TITLE_KEY / TITLE_FULL when the runs change.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_names import NAME, RUNS as MODELS  # noqa: E402

ACCENT, GREY, DARK = "#2a6fdb", "#a8a8a8", "#555555"
HIGHLIGHT = ("base", "sft_v5")       # run labels drawn in the accent colour in five_models_full.png
TITLE_KEY = ("Adding the key sentence costs both RL models and bench_sft about 0.004;\n"
             "rl_text_sft_s390's further drop comes from the other constraints")
TITLE_FULL = "Only bench_sft matches base on MIDI (both 0.075); text_sft and the RL models score 0.053–0.066"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def full_scores(path):
    d = {}
    for r in csv.DictReader(open(path)):
        if r["duration"] == "full":
            d[(r["modality"], r["prompt_type"], r["id"])] = float(r["delta"])
    return d


def key_only(E, out, vertical=False):
    if vertical:
        fig, axes = plt.subplots(2, 1, figsize=(6.4, 8.0), sharex=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    effects = [("key", "caption", "+ key sentence:  caption + key  vs  caption only", ACCENT, -0.15),
               ("constraint", "key", "+ other constraints:  caption + all constraints  vs  caption + key", DARK, 0.15)]
    for ax, mod, title in zip(axes, ["midi", "audio"], ["MIDI", "Audio"]):
        for y, m in enumerate(MODELS):
            d = full_scores(E / f"{m}_2000/results/scores.csv") | full_scores(E / f"{m}_key/results/scores.csv")
            ids = sorted({k[2] for k in d if k[:2] == (mod, "key")})
            ids = [i for i in ids if all((mod, k, i) in d for k in ("caption", "key", "constraint"))]
            for a, b, label, c, off in effects:
                mean, lo, hi = boot([d[(mod, a, i)] - d[(mod, b, i)] for i in ids])
                sig = hi < 0 or lo > 0
                ax.errorbar(mean, y + off, xerr=[[mean - lo], [hi - mean]], fmt="o", color=c, ms=6, capsize=3,
                            mfc=c if sig else "white", label=label if (y == 0 and mod == "midi") else None)
        ax.axvline(0, color="0.3", lw=1)
        ax.set_title(title, fontweight="bold")
        ax.set_xlim(-0.012, 0.006)
        ax.set_xticks([-0.01, -0.005, 0, 0.005])
        ax.xaxis.set_major_formatter(lambda v, _: "0" if abs(v) < 1e-12 else f"{v:+.3f}")
        ax.grid(axis="x", alpha=0.3)
        if not vertical or mod == "audio":
            ax.set_xlabel("change in CLaMP 3 delta (matched − chance)\nnegative = less aligned with the caption")
        if vertical:
            ax.tick_params(axis="x", labelbottom=True)
    for ax in axes if vertical else axes[:1]:
        ax.set_yticks(range(len(MODELS)), [NAME[m] for m in MODELS])
        ax.invert_yaxis()
    fig.suptitle(TITLE_KEY, fontsize=12, x=0.02, ha="left")
    h = [plt.Line2D([], [], marker="o", ls="-", color=c, mfc=c, label=l) for _, _, l, c, _ in effects]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.02, 0.01), ncol=1, frameon=False, fontsize=9)
    fig.text(0.02, -0.01, "Same 1,068 items per model, paired by item; full length; 95% bootstrap CI."
             + ("\n" if vertical else " ") + "Filled = CI excludes 0.", ha="left", va="top", fontsize=8, color="0.4")
    if vertical:
        fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=2)
    else:
        fig.tight_layout(rect=(0, 0.11, 1, 1), w_pad=3)
    fig.savefig(out / ("key_only_paired_vertical.png" if vertical else "key_only_paired.png"), dpi=200,
                bbox_inches="tight")


def five_models(E, out, vertical=False):
    s = {}
    for m in MODELS:
        for r in csv.DictReader(open(E / f"{m}_2000/results/summary.csv")):
            if r["subset"] == "all" and r["duration"] == "full":
                s[(m, r["modality"], r["prompt_type"])] = tuple(float(r[k]) for k in ("delta", "delta_lo", "delta_hi"))
    if vertical:
        fig, axes = plt.subplots(2, 1, figsize=(6.4, 7.4), sharex=True)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, mod, title in zip(axes, ["midi", "audio"], ["MIDI", "Audio"]):
        for y, m in enumerate(MODELS):
            c = ACCENT if m in HIGHLIGHT else GREY
            for kind, off, filled, label in [("caption", -0.15, True, "caption only"),
                                              ("constraint", 0.15, False, "caption + constraint")]:
                mean, lo, hi = s[(m, mod, kind)]
                ax.errorbar(mean, y + off, xerr=[[mean - lo], [hi - mean]], fmt="o", color=c, ms=6, capsize=3,
                            mfc=c if filled else "white")
                if mod == "midi":
                    ax.annotate(f"{mean:.3f}", (hi, y + off), xytext=(5, 0), textcoords="offset points",
                                va="center", fontsize=8, color=c if c == ACCENT else "0.35")
        ax.axvline(0, color="0.3", lw=1)
        ax.set_xlim(0, 0.09)
        ax.set_xticks(np.arange(0, 0.09, 0.02))
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        if not vertical or mod == "audio":
            ax.set_xlabel("CLaMP 3 delta (matched − chance), full length")
        if vertical:
            ax.tick_params(axis="x", labelbottom=True)
    for ax in axes if vertical else axes[:1]:
        ax.set_yticks(range(len(MODELS)), [NAME[m] for m in MODELS])
        ax.invert_yaxis()
    h = [plt.Line2D([], [], marker="o", ls="", color="0.4", mfc="0.4", label="caption only"),
         plt.Line2D([], [], marker="o", ls="", color="0.4", mfc="white", label="caption + constraint")]
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.02, 0.01), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(TITLE_FULL.replace("; ", ";\n") if vertical else TITLE_FULL, fontsize=12, x=0.02, ha="left")
    fig.text(0.02, -0.01, "All pieces (~2,000 per point); 95% bootstrap CI.", ha="left", va="top",
             fontsize=8, color="0.4")
    if vertical:
        fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=2)
    else:
        fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=3)
    fig.savefig(out / ("five_models_full_vertical.png" if vertical else "five_models_full.png"), dpi=200,
                bbox_inches="tight")


if __name__ == "__main__":
    E, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    key_only(E, out)
    key_only(E, out, vertical=True)
    five_models(E, out)
    five_models(E, out, vertical=True)
    print("wrote", sorted(p.name for p in out.glob("*.png")))
