"""One chart per constraint type from by_time.py results: pass rate by stop time, one panel per run.

  python bench/v0/by_time_chart_types.py --runs "Base MIDI-LLM=TAG1" "SFT model=TAG2" ... [--out by_time_type]

Reads bench/v0/results/<tag>_by_time.json and writes bench/v0/results/<out>_<type>.png for key, range, polyphony
and intervals. Each panel: the prompt's own value (blue) and another item's value (chance, gray) by stop time,
with the whole-sample values as ringed dots and the two values at 20 s under the panel's name. Shares are of the items that have that constraint.
"""

import argparse

import numpy as np

import by_time_chart as C

BL, BLUE, GRAY = C.BL, C.BLUE, C.GRAY
TITLES = {"key": "Key", "range": "Pitch range", "polyphony": "Polyphony limit", "intervals": "Banned intervals"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=TAG")
    ap.add_argument("--out", default="by_time_type")
    a = ap.parse_args()
    runs = [(s.split("=", 1)[0], *C.load(s.split("=", 1)[1])) for s in a.runs]
    plt = BL.setup()
    from matplotlib.lines import Line2D
    stops = runs[0][2]
    xw = max(stops) + 16
    for fam, title in TITLES.items():
        fig, axes = plt.subplots(1, len(runs), figsize=(4.0 * len(runs) + 0.4, 4.5), dpi=200, sharey=True)
        fig.subplots_adjust(left=0.055, right=0.975, top=0.66, bottom=0.17, wspace=0.12)
        top = max(d["stops"][k]["type"][fam][w] for _, d, _ in runs for k in d["stops"] for w in ("pass", "shuffled"))
        ymax = min(100, 10 * np.ceil(100 * top / 10 + 0.8))
        for ax, (name, d, st) in zip(axes, runs):
            s = d["stops"]
            C.axis(ax, st, ymax, xw)
            req = [s[f"{t:g}"]["type"][fam]["pass"] for t in st]
            oth = [s[f"{t:g}"]["type"][fam]["shuffled"] for t in st]
            BL.line(ax, st, oth, GRAY, lw=1.5, ms=3.5)
            BL.line(ax, st, req, BLUE)
            C.whole(ax, xw, s["full"]["type"][fam]["shuffled"], GRAY)
            C.whole(ax, xw, s["full"]["type"][fam]["pass"], BLUE)
            i20 = st.index(20.0)
            ax.set_title(name, fontsize=10, fontweight="semibold", loc="left", pad=20)
            ax.text(0, 1.035, f"At 20 s: {100 * req[i20]:.1f}% requested, {100 * oth[i20]:.1f}% chance", transform=ax.transAxes,
                    fontsize=8, color=BL.INK2, ha="left", va="bottom")
            ax.set_xlabel("Stop time (s)", fontsize=8.5)
        handles = [Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=4.5, label="Value requested in the prompt"),
                   Line2D([], [], color=GRAY, linewidth=1.5, marker="o", markersize=3.5, label="Another item's value (chance)"),
                   Line2D([], [], color=BL.INK2, linestyle="none", marker="o", markersize=5.5, markerfacecolor=BL.SURFACE,
                          markeredgewidth=1.4, label="Whole sample of 2,046 tokens")]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.84), ncol=3, frameon=False, fontsize=8.5,
                   handlelength=2.2, columnspacing=2.2)
        fig.text(0.05, 0.965, f"{title}: share of samples that meet it, by stop time", fontsize=12.5, fontweight="semibold", va="top")
        fig.text(0.05, 0.905, f"Benchmark items that have this constraint, generation ended at the stop time (or at 2,046 tokens). "
                 "\n"
                 "At 5 s many samples have fewer than 16 notes and fail for that.", fontsize=8.5, color=BL.INK2, va="top")
        path = C.HERE / "results" / f"{a.out}_{fam}.png"
        fig.savefig(path)
        plt.close(fig)
        print("wrote", path)


if __name__ == "__main__":
    main()
