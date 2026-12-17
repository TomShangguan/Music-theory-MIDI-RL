"""Charts of by_time.py results: pass rate as a function of the stop time.

  python bench/v0/by_time_chart.py --runs "Base MIDI-LLM=v0_main_p148" "SFT model=TAG2" "SFT + key RL=TAG3" [--out by_time]

Reads bench/v0/results/<tag>_by_time.json and writes two charts to bench/v0/results/:
  <out>_all.png      all constraints of the prompt met, one panel per run: the requested values and another
                     item's values (chance), by stop time, with the whole-sample value at the right;
  <out>_limit1.png   limit of 1 kept when asked, for the last two runs (--limit1_runs 3: the last three), and how
                     often the first of them writes a single line on a solo caption when the prompt has no
                     polyphony sentence.
--title_all and --title_limit1 replace the charts' headlines.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import by_length as BL  # noqa: E402

BLUE, ORANGE, GRAY = BL.BLUE, BL.ORANGE, BL.GRAY          # blue + orange pass the palette check; gray = the reference
AQUA = "#1baf7a"                                          # third slot of the same palette (passes with blue and orange)
TICKS = (10, 20, 30, 45, 60, 90)


def load(tag):
    d = json.loads((HERE / "results" / f"{tag}_by_time.json").read_text())
    stops = [float(k) for k in d["stops"] if k != "full"]
    return d, stops


def axis(ax, stops, ymax, xw):
    ax.set_xlim(0, xw + 8)
    ax.set_ylim(0, ymax)
    ax.set_xticks(list(TICKS) + [xw])
    ax.set_xticklabels([f"{t}" for t in TICKS] + ["whole\nsample"], fontsize=7.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=BL.GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def whole(ax, xw, y, color):
    """The whole-sample value: another rule, so a ringed dot off the line."""
    ax.plot([xw], [100 * y], marker="o", markersize=5.5, markerfacecolor=BL.SURFACE, markeredgecolor=color,
            markeredgewidth=1.6, linestyle="none", clip_on=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=TAG")
    ap.add_argument("--out", default="by_time")
    ap.add_argument("--limit1_runs", type=int, default=2, choices=(2, 3), help="how many of the last runs the limit-of-1 chart shows")
    ap.add_argument("--title_all", default="The pass rate is a function of the stop time: from 10 s on, the later the stop, the fewer samples pass")
    ap.add_argument("--title_limit1", default="From 10 s on, a limit of 1 is kept less often the longer the piece runs")
    a = ap.parse_args()
    runs = [(s.split("=", 1)[0], *load(s.split("=", 1)[1])) for s in a.runs]
    plt = BL.setup()
    from matplotlib.lines import Line2D
    out = HERE / "results"
    stops = runs[0][2]
    xw = max(stops) + 16
    n = runs[0][1]["samples"]

    # 1. all constraints met: requested and another item's values, one panel per run
    fig, axes = plt.subplots(1, len(runs), figsize=(4.0 * len(runs) + 0.4, 4.5), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.70, bottom=0.17, wspace=0.12)
    top = max(d["stops"][k]["pass"] for _, d, _ in runs for k in d["stops"])
    ymax = 5 * np.ceil(100 * top / 5 + 0.6)
    for ax, (name, d, st) in zip(axes, runs):
        s = d["stops"]
        axis(ax, st, ymax, xw)
        req = [s[f"{t:g}"]["pass"] for t in st]
        oth = [s[f"{t:g}"]["pass_shuffled"] for t in st]
        BL.line(ax, st, oth, GRAY, lw=1.5, ms=3.5)
        BL.line(ax, st, req, BLUE)
        whole(ax, xw, s["full"]["pass_shuffled"], GRAY)
        whole(ax, xw, s["full"]["pass"], BLUE)
        ax.set_title(name, fontsize=10, fontweight="semibold", loc="left", pad=8)
        i20 = st.index(20.0) if 20.0 in st else len(st) // 2
        ax.text(st[i20], 100 * req[i20] + 0.035 * ymax, f"{100 * req[i20]:.1f}%", color=BL.INK2, fontsize=8, ha="left", va="bottom")
        ax.text(st[i20], 100 * oth[i20] - 0.07 * ymax, f"{100 * oth[i20]:.1f}%", color=BL.INK2, fontsize=8, ha="center", va="top")
        ax.text(xw, 100 * s["full"]["pass"] + 0.045 * ymax, f"{100 * s['full']['pass']:.1f}%", color=BL.INK2, fontsize=8, ha="center", va="bottom")
        ax.set_xlabel("Stop time (s)", fontsize=8.5)
    handles = [Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=4.5, label="Values requested in the prompt"),
               Line2D([], [], color=GRAY, linewidth=1.5, marker="o", markersize=3.5, label="Another item's values (chance)"),
               Line2D([], [], color=BL.INK2, linestyle="none", marker="o", markersize=5.5, markerfacecolor=BL.SURFACE,
                      markeredgewidth=1.4, label="Whole sample of 2,046 tokens (the rule so far)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.815), ncol=3, frameon=False, fontsize=8.5,
               handlelength=2.2, columnspacing=2.2)
    fig.text(0.05, 0.965, a.title_all, fontsize=12.5, fontweight="semibold", va="top")
    fig.text(0.05, 0.905, f"Share of {n:,} benchmark samples that meet every constraint of their prompt when generation ends at the stop time"
             " (or at 2,046 tokens, if that comes first). Values are shown at 20 s.\nAt 5 s many samples have fewer than 16 notes"
             " and fail for that.", fontsize=8.5, color=BL.INK2, va="top")
    fig.savefig(out / f"{a.out}_all.png")
    plt.close(fig)

    # 2. the limit of 1
    shown = runs[-a.limit1_runs:]
    n1, d1, st1 = shown[0]
    wide = a.limit1_runs == 3                             # longer legend entries need more room
    fig, ax = plt.subplots(figsize=(9.8 if wide else 8.4, 4.6), dpi=200)
    fig.subplots_adjust(left=0.06 if wide else 0.07, right=0.57 if wide else 0.66, top=0.76, bottom=0.15)
    ctrl_key = "solo caption / no polyphony sentence"
    series = [(f"{nm}, limit of 1 asked", [d["stops"][f"{t:g}"]["polyphony_max"]["1"] for t in st1], d["stops"]["full"]["polyphony_max"]["1"], c)
              for (nm, d, _), c in zip(shown, (BLUE, ORANGE, AQUA))]
    series.append((f"{n1}, same kind of caption,\nno polyphony sentence", [d1["stops"][f"{t:g}"]["line"][ctrl_key] for t in st1],
                   d1["stops"]["full"]["line"][ctrl_key], GRAY))
    ymax = 5 * np.ceil(100 * max(max(y) for _, y, _, _ in series) / 5 + 0.6)
    axis(ax, st1, ymax, xw)
    for name, y, full, color in series:
        BL.line(ax, st1, y, color, lw=1.5 if color == GRAY else 2.0, ms=3.5 if color == GRAY else 4.5)
        whole(ax, xw, full, color)
    last = None                                           # whole-sample values, top down, kept apart
    for full in sorted((f for _, _, f, _ in series), reverse=True):
        ypos = 100 * full if last is None else min(100 * full, last - 0.05 * ymax)
        last = ypos
        ax.text(xw + 5, ypos, f"{100 * full:.1f}%", color=BL.INK2, fontsize=8, ha="left", va="center")
    i20 = st1.index(20.0)
    at20 = sorted(y[i20] for _, y, _, _ in series[:-1])
    for name, y, full, color in series[:-1]:              # the top line's value above it, the others below theirs
        up = y[i20] == at20[-1]
        ax.text(st1[i20] + (1.5 if up else 0), 100 * y[i20] + (0.03 if up else -0.035) * ymax, f"{100 * y[i20]:.1f}%",
                color=BL.INK2, fontsize=8, ha="left" if up else "right", va="bottom" if up else "top")
    ax.set_xlabel("Stop time (s)", fontsize=8.5)
    fig.legend(handles=[Line2D([], [], color=c, linewidth=2, marker="o", markersize=4.5, label=nm) for nm, _, _, c in series],
               loc="center left", bbox_to_anchor=(0.59 if wide else 0.685, 0.5), frameon=False, fontsize=8.5, handlelength=2.0, labelspacing=1.1)
    fig.text(0.04, 0.965, a.title_limit1, fontsize=12.5, fontweight="semibold", va="top")
    fig.text(0.04, 0.905, "Share of samples with at most one note at a time per instrument, by stop time. Ringed dots: whole samples of 2,046 tokens.\n"
             "Values are shown at 20 s and for whole samples. At 5 s many samples have fewer than 16 notes and fail for that.",
             fontsize=8.5, color=BL.INK2, va="top")
    fig.savefig(out / f"{a.out}_limit1.png")
    plt.close(fig)
    print("wrote", out / f"{a.out}_all.png", out / f"{a.out}_limit1.png")


if __name__ == "__main__":
    main()
