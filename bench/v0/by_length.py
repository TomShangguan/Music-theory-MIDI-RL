"""Pass rate by amount generated: score the first N tokens of every sample, for several N.

  python bench/v0/by_length.py --outputs bench/oscar/outputs/v0_main_p148/merged.jsonl --tag v0_main_p148
      [--items bench/v0/main.jsonl] [--lengths 96 192 384 576 768 1152 1536 2046]
      [--real bench/sft/results/yield_train10k_summary.json] [--workers 8] [--limit N] [--no-charts]

The first N tokens of a sample are what the same model and sampling would have produced with max_tokens N,
so one 2,046-token run gives the whole curve and nothing is generated again.

At each length every sample is scored with reward.score on tokens[:N]: the same gate (at least 16 pitched
notes, no onset with more than 64 events) and the same checks as the benchmark. Shares are of all samples;
a sample that fails the gate fails. "Other item's value" is the chance level: the same output checked
against a value of the same type drawn once per sample from another item (the shuffled baseline of
analyze_main.py), the same value at every length.

--real adds the label yield of real clips (bench/sft/label_yield.py report --json), measured at the same
lengths: the share of real clips for which some benchmark value of that type holds.

Writes bench/v0/results/<tag>_by_length.json and .txt, and two charts: <tag>_by_length_pass.png (all
constraints met, by number of constraints) and <tag>_by_length_types.png (one panel per constraint type).
"""

import argparse
import glob
import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import reward as R  # noqa: E402
from prompts import FAMILIES  # noqa: E402

LENGTHS = (96, 192, 384, 576, 768, 1152, 1536, 2046)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#898781"                 # model, real clips, chance
RAMP = ("#86b6ef", "#5598e7", "#256abf", "#0d366b")                  # 1 to 4 constraints, one hue (validated as ordinal)


def work(job):
    """One sample at every length: [(gate, pitched notes, last onset, all pass, shuffled all pass, {type: (pass, partial, shuffled pass)})]."""
    tokens, item, shuf, lengths = job
    out = []
    for n in lengths:
        tk = tokens[:n]
        r = R.score(tk, item)
        fam, poly = {}, item["params"].get("polyphony")
        p4 = False if poly else None                      # this sample against limit 4, whatever limit it was asked for
        if r["gate"]:
            notes, parts, _, _ = R.parsed(tk, item)
            for f, v in shuf.items():
                fam[f] = (r["checks"][f][0], r["checks"][f][1], bool(R.run_check(f, v, notes, parts)[0]))
            if poly:
                p4 = bool(R.run_check("polyphony", {**poly, "max": 4}, notes, parts)[0])
        else:
            fam = {f: (False, 0.0, False) for f in shuf}
        out.append((r["gate"], r["n_notes"], r["last_onset_s"], r["all"], all(c[2] for c in fam.values()), fam, p4))
    return out


def mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def summarize(items, results, lengths):
    out = {}
    for j, n in enumerate(lengths):
        rows = [(it, res[j]) for it, res in zip(items, results)]
        s = {"samples": len(rows), "gate": mean([r[0] for _, r in rows]),
             "pitched_median": float(np.median([r[1] for _, r in rows])),
             "last_onset_s_median": float(np.median([r[2] for _, r in rows])),
             "pass": mean([r[3] for _, r in rows]), "pass_shuffled": mean([r[4] for _, r in rows]),
             "by_k": {str(k): mean([r[3] for it, r in rows if it["k"] == k]) for k in (1, 2, 3, 4)},
             "by_k_shuffled": {str(k): mean([r[4] for it, r in rows if it["k"] == k]) for k in (1, 2, 3, 4)},
             "by_combo": {c: mean([r[3] for it, r in rows if it["combo"] == c]) for c in sorted({it["combo"] for it in items})},
             "type": {}}
        for f in FAMILIES:
            xs = [r[5][f] for _, r in rows if f in r[5]]
            s["type"][f] = {"n": len(xs), "pass": mean([x[0] for x in xs]), "partial": mean([x[1] for x in xs]),
                            "shuffled": mean([x[2] for x in xs])}
        s["polyphony_max"] = {str(m): mean([r[5]["polyphony"][0] for it, r in rows
                                            if it["params"].get("polyphony", {}).get("max") == m]) for m in (1, 4, 8)}
        s["limit4_on_limit8_samples"] = mean([r[6] for it, r in rows if it["params"].get("polyphony", {}).get("max") == 8])
        out[str(n)] = s
    return out


def real_rates(path, lengths):
    """Real-clip label yield per length in tokens, {type: [share]}; None where that length was not measured."""
    if not path or not Path(path).exists():
        return None
    by = json.loads(Path(path).read_text())["lengths"]
    get = lambda n, k: by[str(n // 3)][k] if str(n // 3) in by else None
    return {"key": [get(n, "key") for n in lengths], "range": [get(n, "range") for n in lengths],
            "polyphony4": [get(n, "poly4") for n in lengths], "intervals": [get(n, "iv1") for n in lengths],
            "polyphony1": [get(n, "poly1") for n in lengths], "polyphony8": [get(n, "poly8") for n in lengths],
            "all4": [get(n, "all4") for n in lengths]}


def pct(x):
    return "     -" if x is None else f"{100 * x:5.1f}%"


def report(d, lengths, real, tag, n_samples, file=sys.stdout):
    p = lambda *a: print(*a, file=file)
    p(f"{tag}: {n_samples} samples, each scored on its first N tokens. Shares are of all samples; a sample that fails the gate fails.")
    p("\nSamples")
    p(f"{'tokens':>7s} {'gate':>7s} {'pitched':>8s} {'last_s':>7s}")
    for n in lengths:
        s = d[str(n)]
        p(f"{n:7d} {pct(s['gate'])} {s['pitched_median']:8.0f} {s['last_onset_s_median']:7.1f}")
    p("pitched: median pitched notes scored. last_s: median last onset.")
    p("\nAll constraints of the prompt met (pass@1), by number of constraints; 'other' = checked against another item's values")
    p(f"{'tokens':>7s} {'all':>7s} {'other':>7s}   " + "   ".join(f"{k} con. {'other':>6s}" for k in (1, 2, 3, 4)))
    for n in lengths:
        s = d[str(n)]
        p(f"{n:7d} {pct(s['pass'])} {pct(s['pass_shuffled'])}   "
          + "   ".join(f"{pct(s['by_k'][str(k)])} {pct(s['by_k_shuffled'][str(k)])}" for k in (1, 2, 3, 4)))
    p("\nBy constraint type: requested value / another item's value" + (" / real clips for which some benchmark value holds" if real else ""))
    p(f"{'tokens':>7s}   " + "   ".join(f"{f:^{22 if real else 15}s}" for f in FAMILIES))
    for i, n in enumerate(lengths):
        s = d[str(n)]["type"]
        cells = []
        for f in FAMILIES:
            c = f"{pct(s[f]['pass'])} / {pct(s[f]['shuffled'])}"
            if real:
                c += f" / {pct(real['polyphony4' if f == 'polyphony' else f][i])}"
            cells.append(c)
        p(f"{n:7d}   " + "   ".join(cells))
    if real:
        p("real clips: key = some key holds every note; range = some benchmark range does; polyphony = limit 4 holds;"
          " intervals = at least one candidate distance never sounds.")
    p("\nPolyphony by requested limit" + (" (model / real clips)" if real else ""))
    p(f"{'tokens':>7s}   " + "   ".join(f"{'limit ' + str(m):^15s}" for m in (1, 4, 8)) + "   4 on 8")
    for i, n in enumerate(lengths):
        s = d[str(n)]["polyphony_max"]
        p(f"{n:7d}   " + "   ".join(f"{pct(s[str(m)])} / {pct(real['polyphony' + str(m)][i]) if real else '':6s}" for m in (1, 4, 8))
          + f"   {pct(d[str(n)]['limit4_on_limit8_samples'])}")
    p("4 on 8: samples asked for limit 8, checked against limit 4. Equal to the limit 4 column if the requested limit changes nothing.")
    p("\nMean partial score by type (share of notes, onsets or pairs that comply; gate failures count 0)")
    p(f"{'tokens':>7s} " + " ".join(f"{f:>10s}" for f in FAMILIES))
    for n in lengths:
        vals = [d[str(n)]["type"][f]["partial"] for f in FAMILIES]
        p(f"{n:7d} " + " ".join(f"{'-':>10s}" if v is None else f"{v:10.3f}" for v in vals))


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Segoe UI", "Helvetica Neue", "Arial") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": family, "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    return plt


def style(ax, lengths, ymax, xlabel=True):
    ax.set_xlim(0, lengths[-1] * 1.02)
    ax.set_ylim(0, ymax)
    ax.set_xticks([n for n in lengths if n != 192])
    ax.set_xticklabels([f"{n:,}" for n in lengths if n != 192], fontsize=7.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    if xlabel:
        ax.set_xlabel("Tokens generated (3 tokens = 1 note event)", fontsize=8.5)


def line(ax, x, y, color, lw=2.0, dash=None, ms=4.5):
    pts = [(a, 100 * b) for a, b in zip(x, y) if b is not None]
    ax.plot([a for a, _ in pts], [b for _, b in pts], color=color, linewidth=lw, linestyle=dash or "-",
            marker="o", markersize=ms, markerfacecolor=color, markeredgecolor=SURFACE, markeredgewidth=1.0, clip_on=False)


def charts(d, lengths, real, tag, n_samples, out):
    plt = setup()
    # 1. every constraint of the prompt met, one line per number of constraints
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.86, top=0.78, bottom=0.13)
    ys = {k: [d[str(n)]["by_k"][str(k)] for n in lengths] for k in (1, 2, 3, 4)}
    ymax = max(5, 5 * np.ceil(100 * max(ys[1]) / 5 + 0.2))
    style(ax, lengths, ymax)
    last = None
    for k, c in zip((1, 2, 3, 4), RAMP):
        line(ax, lengths, ys[k], c)
        yv = 100 * ys[k][-1]
        ypos = yv if last is None or last - yv > 0.045 * ymax else last - 0.045 * ymax      # keep end labels apart
        last = ypos
        ax.text(lengths[-1] * 1.03, ypos, f"{k} constraint{'s' if k > 1 else ''}  {yv:.1f}%", color=INK2, fontsize=8, va="center")
    for k in (1, 2):
        ax.text(lengths[0], 100 * ys[k][0] + 0.03 * ymax, f"{100 * ys[k][0]:.0f}%", color=INK2, fontsize=8, ha="center")
    ax.plot([], [], color=RAMP[1], linewidth=2, marker="o", markersize=4.5, label="Number of constraints in the prompt (darker = more)")
    ax.legend(loc="upper right", frameon=False, fontsize=8, handlelength=1.6)
    fig.text(0.03, 0.955, "The longer the sample, the fewer pass every constraint", fontsize=12.5, fontweight="semibold", va="top")
    fig.text(0.03, 0.895, f"Base MIDI-LLM, {n_samples:,} benchmark samples ({tag}), each scored on its first N tokens."
             " Share that meets every constraint in its prompt.", fontsize=8.5, color=INK2, va="top")
    fig.savefig(out / f"{tag}_by_length_pass.png")
    plt.close(fig)

    # 2. one panel per constraint type: requested value, another item's value, real clips
    panels = [("key", "Key", "key"), ("range", "Range", "range"), ("polyphony", "Polyphony, limit 4", "polyphony4"), ("intervals", "Banned intervals", "intervals")]
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.4), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.045, right=0.965, top=0.70, bottom=0.14, wspace=0.20)
    i3 = lengths.index(384) if 384 in lengths else 0
    for ax, (f, title, rkey) in zip(axes, panels):
        style(ax, lengths, 100)
        ax.set_xticks([384, 1152, 2046])
        ax.set_xticklabels(["384", "1,152", "2,046"], fontsize=7.5)
        if f == "polyphony":
            model = [d[str(n)]["polyphony_max"]["4"] for n in lengths]
            chance = [d[str(n)]["limit4_on_limit8_samples"] for n in lengths]
        else:
            model = [d[str(n)]["type"][f]["pass"] for n in lengths]
            chance = [d[str(n)]["type"][f]["shuffled"] for n in lengths]
        top = real[rkey] if real and real[rkey][-1] is not None else None
        if top:
            line(ax, lengths, top, ORANGE, dash=(0, (4, 2)), ms=4.0)
        line(ax, lengths, chance, GRAY, lw=1.5, ms=3.5)
        line(ax, lengths, model, BLUE)
        ax.set_title(title, fontsize=10, fontweight="semibold", loc="left", pad=8)
        if f == "polyphony":
            ax.text(lengths[-1], 3, "gray: samples asked for limit 8", color=MUTED, fontsize=7.5, ha="right", va="bottom")
        # values at the right end, outside the plot, kept apart; the upper one is the real clips
        lo = 100 * model[-1]
        ax.text(lengths[-1] * 1.045, lo, f"{lo:.0f}%", color=INK2, fontsize=8, ha="left", va="center")
        if top:
            ax.text(lengths[-1] * 1.045, max(100 * top[-1], lo + 7), f"{100 * top[-1]:.0f}%", color=INK2, fontsize=8, ha="left", va="center")
        # values at 384 tokens: real clips above their line, the model above or below its own
        m3 = 100 * model[i3]
        gap = 100 * top[i3] - m3 if top else 99
        if top:
            ax.text(lengths[i3] + 70, 100 * top[i3] + 3, f"{100 * top[i3]:.0f}%", color=INK2, fontsize=8, ha="left", va="bottom")
        ax.text(lengths[i3], m3 + 4 if gap > 14 else m3 - 5, f"{m3:.0f}%", color=INK2, fontsize=8, ha="center", va="bottom" if gap > 14 else "top")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=BLUE, linewidth=2, marker="o", markersize=4.5, label="Base model, value requested in the prompt")]
    handles.append(Line2D([], [], color=GRAY, linewidth=1.5, marker="o", markersize=3.5, label="Base model, another item's value (chance)"))
    if real:
        handles.append(Line2D([], [], color=ORANGE, linewidth=2, linestyle=(0, (4, 2)), marker="o", markersize=4,
                              label="Real MidiCaps clips: some benchmark value of this type holds"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.035, 0.845), ncol=3, frameon=False, fontsize=8.5, handlelength=2.4, columnspacing=2.2)
    fig.text(0.04, 0.965, "Pass rate by tokens generated, per constraint type", fontsize=12.5, fontweight="semibold", va="top")
    fig.text(0.04, 0.905, f"Base MIDI-LLM, {n_samples:,} benchmark samples ({tag}), each scored on its first N tokens; share of samples with that"
             " constraint type that meet it. Values are shown at 384 and 2,046 tokens.", fontsize=8.5, color=INK2, va="top")
    fig.text(0.5, 0.025, "Tokens generated (3 tokens = 1 note event)", fontsize=8.5, color=INK2, ha="center")
    for ax in axes:
        ax.set_xlabel("")
    fig.savefig(out / f"{tag}_by_length_types.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--items", default=str(HERE / "main.jsonl"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    ap.add_argument("--real", default=str(HERE.parent / "sft" / "results" / "yield_train10k_summary.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-charts", action="store_true")
    a = ap.parse_args()
    assert all(n % 3 == 0 for n in a.lengths), "lengths are in tokens, whole note events (multiples of 3)"

    items = {it["id"]: it for it in R.load_jsonl(a.items)}
    paths = [p for pat in a.outputs for p in sorted(glob.glob(pat))]
    outputs = [o for p in paths for o in R.load_jsonl(p)][:a.limit]
    short = sum(len(o["tokens"]) < max(a.lengths) for o in outputs)
    rng = random.Random(a.seed)
    pool = defaultdict(list)
    for it in items.values():
        for f, v in it["params"].items():
            pool[f].append(v)
    jobs = [(o["tokens"], items[o["id"]], {f: rng.choice(pool[f]) for f in items[o["id"]]["params"]}, a.lengths) for o in outputs]
    its = [j[1] for j in jobs]
    with Pool(a.workers) as pl:
        results = pl.map(work, jobs, chunksize=50)

    d = summarize(its, results, a.lengths)
    real = real_rates(a.real, a.lengths)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    report(d, a.lengths, real, a.tag, len(outputs))
    if short:
        print(f"\nNOTE: {short} samples have fewer than {max(a.lengths)} tokens; at longer lengths they are scored on what they have.")
    with open(out / f"{a.tag}_by_length.txt", "w", encoding="utf-8") as fh:
        report(d, a.lengths, real, a.tag, len(outputs), file=fh)
    (out / f"{a.tag}_by_length.json").write_text(json.dumps({"tag": a.tag, "samples": len(outputs), "outputs": paths, "items": a.items,
                                                             "seed": a.seed, "lengths": d, "real": real}, indent=1))
    if not a.no_charts:
        charts(d, a.lengths, real, a.tag, len(outputs), out)


if __name__ == "__main__":
    main()
