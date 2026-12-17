"""How close real clips are to a key and to a range, by clip length: the distributions behind label_yield.py.

  python bench/sft/yield_dist.py bench/sft/results/yield_train10k.jsonl.gz --out bench/sft/results --name train10k

Reads label_yield.py's scan output (.jsonl or .jsonl.gz). Per clip length it gives, over the clips that long:
  key       share of the clip's notes inside its best-fitting diatonic scale, and how many notes fall outside
  range     span (highest minus lowest note), lowest note, highest note
            share of the notes inside the best benchmark range as is, and inside the best window of the
            benchmark's widest width (35 semitones) placed anywhere, i.e. after transposing the clip
  top line  notes left when each instrument keeps one note per onset (the polyphony 1 edit)
Shares are of all clips with at least that many events; a clip under the benchmark's gate (fewer than 16
pitched notes) is counted in its own column. Percentiles are over the clips that pass the gate.
Writes <name>_dist.txt, <name>_dist.json and three charts (<name>_key_fit.png, <name>_range_fit.png,
<name>_range_span.png); --no-charts skips the charts (matplotlib).
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from label_yield import LENGTHS, RANGE_LOW, RANGE_WIDTH, SCALES, pitch_name, range_fit  # noqa: E402

FIT_BINS = (("100%", 1.0), ("99-<100%", 0.99), ("95-<99%", 0.95), ("90-<95%", 0.90), ("under 90%", 0.0))
OUT_BINS = (("0", 0), ("1-2", 2), ("3-5", 5), ("6-10", 10), ("11-20", 20), ("21+", 10 ** 9))   # notes outside
QS = (10, 25, 50, 75, 90)


def load(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def dist(rows):
    clips = [r for r in rows if "error" not in r]
    out = {}
    for n in LENGTHS:
        ms = [r["len"][str(n)] for r in clips if str(n) in r["len"]]
        good = [m for m in ms if m["gate"] and "pcs" in m]
        if not good:
            continue
        total = len(ms)
        notes = np.array([sum(m["pcs"]) for m in good])
        in_key = np.array([max(sum(m["pcs"][i] for i in sc) for sc in SCALES) for m in good])
        fits = [range_fit(m) for m in good]
        as_is, moved = np.array([f[0] for f in fits]), np.array([f[2] for f in fits])
        span = np.array([m["pmax"] - m["pmin"] for m in good])
        part_notes = np.array([sum(i[1] for i in m["inst"]) for m in good])     # a unison on two instruments is two
        top = np.array([sum(i[2] for i in m["inst"]) for m in good])
        busiest = np.array([max(i[2] for i in m["inst"]) for m in good])

        share = lambda mask: float(np.sum(mask) / total)
        q = lambda x: [float(v) for v in np.percentile(x, QS)]

        def fit_bins(x):   # FIT_BINS, best first
            idx = np.array([next(i for i, (_, lo) in enumerate(FIT_BINS) if v >= lo) for v in x])
            return [share(idx == i) for i in range(len(FIT_BINS))]

        def out_bins(k):   # OUT_BINS
            idx = np.array([next(i for i, (_, hi) in enumerate(OUT_BINS) if v <= hi) for v in k])
            return [share(idx == i) for i in range(len(OUT_BINS))]

        out[str(n)] = {
            "clips": total, "under_gate": float(1 - len(good) / total), "notes_median": float(np.median(notes)),
            "key_bins": fit_bins(in_key / notes), "key_q": q(in_key / notes),
            "key_out_bins": out_bins(notes - in_key), "key_out_q": q(notes - in_key),
            "span_q": q(span), "span_le20": share(span <= RANGE_WIDTH[0]), "span_le35": share(span <= RANGE_WIDTH[1]),
            "span_le48": share(span <= 48), "span_le60": share(span <= 60),
            "low_q": q([m["pmin"] for m in good]), "high_q": q([m["pmax"] for m in good]),
            "range_bins": fit_bins(as_is), "range_q": q(as_is),
            "range_out_bins": out_bins(np.rint(notes * (1 - as_is)).astype(int)),
            "moved_bins": fit_bins(moved), "moved_q": q(moved),
            "top_kept_q": q(top / part_notes), "top_notes_q": q(top), "busiest_top_q": q(busiest),
            "busiest_top_ge16": share(busiest >= 16),
        }
    return out


# --- tables ---------------------------------------------------------------------

def table(title, d, cols, note=None, file=None):
    lines = [f"\n{title}", f"{'events':>7s} {'tokens':>7s} {'clips':>7s} " + " ".join(f"{h:>{max(9, len(h))}s}" for h, _ in cols)]
    for n, s in d.items():
        cells = [f"{k(s):>{max(9, len(h))}s}" for h, k in cols]
        lines.append(f"{n:>7s} {3 * int(n):7d} {s['clips']:7d} " + " ".join(cells))
    if note:
        lines.append(note)
    print("\n".join(lines), file=file)


def pct(key, i):
    return lambda s: f"{100 * s[key][i]:.1f}%"


def qcols(key, fmt, names=("p10", "p25", "median", "p75", "p90")):
    return [(h, lambda s, i=i: fmt(s[key][i])) for i, h in enumerate(names)]


def report(d, files, unreadable, file=None):
    print(f"{files} files, {unreadable} unreadable. Shares are of all clips with at least that many events. A clip under"
          " the gate (fewer than 16 pitched notes) is in its own column. Percentiles are over the clips that pass it.",
          file=file)
    gate = ("<16 notes", lambda s: f"{100 * s['under_gate']:.1f}%")
    share_q = lambda v: f"{100 * v:.1f}%"
    num = lambda v: f"{v:.0f}"
    one = lambda v: f"{v:.1f}"
    name = lambda v: f"{pitch_name(int(round(v)))} ({v:.0f})"
    fit = lambda key: [(h, pct(key, i)) for i, (h, _) in enumerate(FIT_BINS)]
    outs = lambda key: [(h, pct(key, i)) for i, (h, _) in enumerate(OUT_BINS)]

    table("Key: share of a clip's notes inside its best-fitting scale. Columns: share of clips", d, fit("key_bins") + [gate],
          "100% is a clip that can carry a key label.", file)
    table("Key: the same share, percentiles over clips", d, qcols("key_q", share_q), None, file)
    table("Key: notes outside the best-fitting scale. Columns: share of clips", d,
          outs("key_out_bins") + [("median", lambda s: one(s["key_out_q"][2])), ("notes med", lambda s: num(s["notes_median"]))],
          "notes med: median pitched notes in a clip of that length.", file)
    table("Range: span, highest minus lowest note (semitones), percentiles over clips", d,
          qcols("span_q", num) + [("<=20", lambda s: share_q(s["span_le20"])), ("<=35", lambda s: share_q(s["span_le35"])),
                                  ("<=48", lambda s: share_q(s["span_le48"])), ("<=60", lambda s: share_q(s["span_le60"]))],
          f"<=N: share of clips whose span is at most N. The benchmark's ranges are {RANGE_WIDTH[0]}-{RANGE_WIDTH[1]} wide.", file)
    table("Range: lowest note, percentiles over clips", d, qcols("low_q", name),
          f"The benchmark's lowest notes are {pitch_name(RANGE_LOW[0])}-{pitch_name(RANGE_LOW[1])} ({RANGE_LOW[0]}-{RANGE_LOW[1]}).", file)
    table("Range: highest note, percentiles over clips", d, qcols("high_q", name),
          f"The benchmark's highest notes are {pitch_name(RANGE_LOW[0] + RANGE_WIDTH[0])}-{pitch_name(RANGE_LOW[1] + RANGE_WIDTH[1])}"
          f" ({RANGE_LOW[0] + RANGE_WIDTH[0]}-{RANGE_LOW[1] + RANGE_WIDTH[1]}).", file)
    table("Range: share of a clip's notes inside the best benchmark range, clip as is. Columns: share of clips", d,
          fit("range_bins") + [gate], "100% is a clip that can carry a range label.", file)
    table("Range: the same share, percentiles over clips", d, qcols("range_q", share_q), None, file)
    table("Range: notes outside the best benchmark range, clip as is. Columns: share of clips", d, outs("range_out_bins"), None, file)
    table(f"Range: share of notes inside the best {RANGE_WIDTH[1]}-semitone window anywhere (clip transposed). Columns: share of clips",
          d, fit("moved_bins") + [gate], None, file)
    table("Top line: each instrument keeps one note per onset (the polyphony 1 edit)", d,
          [("kept p25", lambda s: share_q(s["top_kept_q"][1])), ("kept med", lambda s: share_q(s["top_kept_q"][2])),
           ("kept p75", lambda s: share_q(s["top_kept_q"][3])), ("notes med", lambda s: num(s["top_notes_q"][2])),
           ("one inst", lambda s: num(s["busiest_top_q"][2])), ("one >=16", lambda s: share_q(s["busiest_top_ge16"]))],
          "kept: share of the clip's notes that stay. notes med: median notes left. one inst: median notes left when only"
          " the busiest instrument is kept. one >=16: share of clips where that line still has 16 notes.", file)


# --- charts ---------------------------------------------------------------------

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
RAMP = ("#0d366b", "#184f95", "#256abf", "#5598e7", "#86b6ef")   # one hue, best fit darkest (validated as an ordinal ramp)
NEUTRAL, BLUE = "#d5d4cd", "#2a78d6"
BIN_LABELS = ("100%", "99–99.9%", "95–98.9%", "90–94.9%", "under 90%")   # FIT_BINS, as chart text


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Segoe UI", "Helvetica Neue", "Arial") if f in have), "DejaVu Sans")   # the system sans
    plt.rcParams.update({"font.family": family, "font.size": 9,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": INK2,
                         "axes.edgecolor": AXIS, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "savefig.facecolor": SURFACE})
    return plt


def heading(fig, title, subtitle):
    fig.text(0.035, 0.955, title, fontsize=12.5, fontweight="semibold", va="top")
    fig.text(0.035, 0.895, subtitle, fontsize=9, color=INK2, va="top")


def stacked(plt, d, key, title, subtitle, legend_title, path):
    """Rows = clip lengths, each split into FIT_BINS (share of clips), best fit at the baseline."""
    lens = list(d)
    fig, ax = plt.subplots(figsize=(9, 5.0), dpi=200)
    fig.subplots_adjust(left=0.115, right=0.9, top=0.74, bottom=0.11)
    y = np.arange(len(lens))[::-1]
    series = [(h, c, [100 * d[n][key][i] for n in lens]) for i, (h, c) in enumerate(zip(BIN_LABELS, RAMP))]
    series.append(("fewer than 16 notes", NEUTRAL, [100 * d[n]["under_gate"] for n in lens]))
    left = np.zeros(len(lens))
    for label, color, v in series:
        ax.barh(y, v, left=left, height=0.52, color=color, edgecolor=SURFACE, linewidth=1.5, label=label)
        left += np.array(v)
    for yi, v in zip(y, series[0][2]):          # label only the share that fits exactly, where it fits in its block
        if v >= 4.0:
            ax.text(1.0, yi, f"{v:.0f}%", color="#ffffff", va="center", ha="left", fontsize=8.5, fontweight="semibold")
    for yi, n in zip(y, lens):
        ax.text(101.2, yi, f"{d[n]['clips']:,}", color=MUTED, va="center", ha="left", fontsize=8.5)
    ax.text(101.2, len(lens) - 0.38, "clips", color=MUTED, va="center", ha="left", fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(lens) - 0.4)
    ax.set_xticks(range(0, 101, 20), [f"{t}%" for t in range(0, 101, 20)])
    ax.set_yticks(y, [f"{3 * int(n):,}" for n in lens])
    ax.set_ylabel("Clip length (tokens)")
    ax.set_xlabel("Share of clips")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(-0.005, 1.01), ncol=6, frameon=False, fontsize=8.5, handlelength=1.0,
                    handleheight=1.0, columnspacing=1.6, handletextpad=0.5, title=legend_title, alignment="left")
    leg.get_title().set_color(INK2)
    leg.get_title().set_fontsize(8.5)
    heading(fig, title, subtitle)
    fig.savefig(path)
    plt.close(fig)


def span_chart(plt, d, title, subtitle, path):
    lens = list(d)
    x = np.array([3 * int(n) for n in lens])
    p10, p25, p50, p75, p90 = (np.array([d[n]["span_q"][i] for n in lens]) for i in range(5))
    fig, ax = plt.subplots(figsize=(9, 5.0), dpi=200)
    fig.subplots_adjust(left=0.085, right=0.955, top=0.76, bottom=0.12)
    ax.axhspan(RANGE_WIDTH[0], RANGE_WIDTH[1], color="#efeee9", linewidth=0, zorder=0)
    ax.text(x[-1], (RANGE_WIDTH[0] + RANGE_WIDTH[1]) / 2, f"benchmark range widths, {RANGE_WIDTH[0]}-{RANGE_WIDTH[1]}",
            color=INK2, fontsize=8.5, va="center", ha="right")
    ax.fill_between(x, p10, p90, color=BLUE, alpha=0.12, linewidth=0, label="middle 80% of clips")
    ax.fill_between(x, p25, p75, color=BLUE, alpha=0.20, linewidth=0, label="middle 50% of clips")
    ax.plot(x, p50, color=BLUE, linewidth=2, solid_capstyle="round", solid_joinstyle="round", marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label="median clip", zorder=3)
    for i in (0, len(x) - 1):
        ax.annotate(f"{p50[i]:.0f}", (x[i], p50[i]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9,
                    fontweight="semibold")
    ax.set_xlim(0, x[-1] + 70)
    ax.set_ylim(0, 12 * np.ceil((p90.max() + 2) / 12))
    ax.set_xticks(x, [f"{v:,}" for v in x])
    ax.set_yticks(range(0, int(ax.get_ylim()[1]) + 1, 12))
    ax.set_xlabel("Clip length (tokens)")
    ax.set_ylabel("Span (semitones)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(k) for k in ("median clip", "middle 50% of clips", "middle 80% of clips")]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower left", bbox_to_anchor=(-0.005, 1.01),
              ncol=3, frameon=False, fontsize=8.5, columnspacing=1.6, handletextpad=0.5)
    heading(fig, title, subtitle)
    fig.savefig(path)
    plt.close(fig)


def charts(d, out, name, source):
    plt = setup()
    stacked(plt, d, "key_bins", "How much of each clip sits inside one scale, by clip length",
            f"{source}. Each row: clips with at least that many tokens.",
            "Share of the clip's notes inside its best-fitting scale", out / f"{name}_key_fit.png")
    stacked(plt, d, "range_bins", "How much of each clip sits inside one benchmark range, by clip length",
            f"{source}. Best of the benchmark's ranges (low {pitch_name(RANGE_LOW[0])}-{pitch_name(RANGE_LOW[1])},"
            f" up to {RANGE_WIDTH[1]} semitones wide), clip not transposed.",
            "Share of the clip's notes inside the best benchmark range", out / f"{name}_range_fit.png")
    span_chart(plt, d, "How wide clips are, by clip length",
               f"{source}. Span = highest minus lowest pitched note.", out / f"{name}_range_span.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stats")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="yield")
    ap.add_argument("--source", default="MidiCaps train files, opening of each file")
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args()
    rows = load(a.stats)
    d = dist(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    unreadable = sum("error" in r for r in rows)
    report(d, len(rows), unreadable)
    with open(out / f"{a.name}_dist.txt", "w", encoding="utf-8") as fh:
        report(d, len(rows), unreadable, file=fh)
    (out / f"{a.name}_dist.json").write_text(json.dumps({"files": len(rows), "unreadable": unreadable, "fit_bins": [h for h, _ in FIT_BINS],
                                                         "out_bins": [h for h, _ in OUT_BINS], "percentiles": QS, "lengths": d}, indent=1))
    if not a.no_charts:
        charts(d, out, a.name, f"{len(rows) - unreadable:,} {a.source}")


if __name__ == "__main__":
    main()
