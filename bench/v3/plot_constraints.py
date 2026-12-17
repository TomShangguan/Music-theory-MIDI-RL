"""Benchmark v3: pass rate of each constraint over the stop time, one panel per constraint, one line per model.

  python bench/v3/plot_constraints.py [--out bench/v3/results/v3_constraints_by_time.png]
Reads bench/v3/results/<tag>.json (written by score.py).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path(__file__).parent / "results"
MODELS = [("Base MIDI-LLM", "v3_base", "#2a78d6"),
          ("SFT (sft_v5, 1 pass)", "v3_sft_v5_e1_step2409", "#eb6834"),
          ("RL (rl_v3_keyrange, step 200)", "v3_rl_v3_keyrange_step200", "#1baf7a"),
          # real clips of the SFT set with their own prompts (bench/sft/sample_for_score.py): a reference, not a model
          ("Training clips (sft_v5, 2,046 tokens)", "v3_train_sft_v5_2046", "#898781")]
STOPS = ["5", "10", "15", "20", "30", "45", "60", "90"]
PANELS = [("All requested constraints", lambda s: s["pass"]),
          ("Key", lambda s: s["type"]["key"]["pass"]),
          ("Range (per instrument)", lambda s: s["type"]["range"]["pass"]),
          ("Intervals", lambda s: s["type"]["intervals"]["pass"]),
          ("Polyphony: limit 1", lambda s: s["polyphony_max"]["1"]),
          ("Polyphony: limit 4", lambda s: s["polyphony_max"]["4"]),
          ("Polyphony: limit 8", lambda s: s["polyphony_max"]["8"])]
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(R / "v3_constraints_by_time.png"))
    a = ap.parse_args()
    data = {tag: json.loads((R / f"{tag}.json").read_text(encoding="utf-8"))["stops"] for _, tag, _ in MODELS}
    xs = [int(s) for s in STOPS]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), facecolor=SURF)
    for ax, (title, get) in zip(axes.flat, PANELS):
        ax.set_facecolor(SURF)
        ends = []
        for name, tag, col in MODELS:
            ys = [100 * get(data[tag][s]) for s in STOPS]
            ax.plot(xs, ys, color=col, lw=2, marker="o", ms=4.5, mec=SURF, mew=1, label=name, clip_on=False)
            ends.append(ys[-1])
        # end labels, pushed apart where the lines meet (at least 6 points between labels)
        order = sorted(range(len(ends)), key=lambda i: ends[i])
        pos = [ends[i] for i in order]
        for j in range(1, len(pos)):
            pos[j] = max(pos[j], pos[j - 1] + 6)
        shift = max(0, pos[-1] - 98)
        mid = (sum(pos) - sum(ends[i] for i in order)) / len(pos)
        for i, p in zip(order, pos):
            ax.text(xs[-1] + 2.5, p - max(shift, mid), f"{ends[i]:.0f}", va="center", fontsize=8.5, color=MUTED)
        ax.set_title(title, loc="left", fontsize=11.5, color=INK, fontweight="bold")
        ax.set_ylim(0, 100)
        ax.set_xlim(0, 96)
        ax.set_xticks([5, 15, 30, 45, 60, 90])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("stop time (s)", fontsize=9, color=MUTED)
    axes[0, 0].set_ylabel("samples passing (%)", fontsize=9, color=MUTED)
    axes[1, 0].set_ylabel("samples passing (%)", fontsize=9, color=MUTED)
    # last panel: note density of the scored part (median pitched notes / median time of the last onset), all samples
    dax = axes.flat[-1]
    dax.set_facecolor(SURF)
    dens = {}
    for name, tag, col in MODELS:
        ys = [data[tag][s]["pitched_median"] / data[tag][s]["last_onset_s_median"] for s in STOPS]
        dens[name] = ys
        dax.plot(xs, ys, color=col, lw=2, marker="o", ms=4.5, mec=SURF, mew=1, clip_on=False)
        dax.text(xs[-1] + 2.5, ys[-1], f"{ys[-1]:.1f}", va="center", fontsize=8.5, color=MUTED)
    dax.set_title("Note density (not a constraint)", loc="left", fontsize=11.5, color=INK, fontweight="bold")
    dax.set_ylim(0, 20)
    dax.set_xlim(0, 96)
    dax.set_xticks([5, 15, 30, 45, 60, 90])
    dax.set_yticks([0, 5, 10, 15, 20])
    dax.grid(axis="y", color=GRID, lw=0.8)
    dax.tick_params(colors=MUTED, labelsize=9, length=0)
    for sp in dax.spines.values():
        sp.set_visible(False)
    dax.set_xlabel("stop time (s)", fontsize=9, color=MUTED)
    dax.set_ylabel("pitched notes per second (median)", fontsize=9, color=MUTED)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=2, frameon=False, fontsize=10,
               labelcolor=INK, handlelength=2.2)
    fig.text(0.012, 0.935, "Pass panels: only the samples whose prompt asks for that constraint; the output is cut "
             "at the stop time before checking. 15,000 samples per line.\nTraining clips: real clips scored on their own "
             "prompts, which they meet in full by construction; early failures are too few notes yet.",
             fontsize=9, color=MUTED, va="top", linespacing=1.4)
    fig.suptitle("Benchmark v3: pass rate per constraint over the stop time", x=0.012, ha="left",
                 fontsize=14, color=INK, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.2, h_pad=2.2)
    fig.savefig(a.out, dpi=160, facecolor=SURF)
    print("wrote", a.out)
    for name, ys in dens.items():
        print(f"density {name:30s}", " ".join(f"{y:5.1f}" for y in ys))
    for title, get in PANELS:
        print(f"{title:28s}", *(f"{name.split()[0]}: " + " ".join(f"{100 * get(data[tag][s]):5.1f}" for s in STOPS)
                                for name, tag, _ in MODELS), sep=" | ")


if __name__ == "__main__":
    main()
