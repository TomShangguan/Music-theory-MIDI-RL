"""Constraint pass rate vs. time cut, per model, on the caption + constraint generations of the eval runs.

  bash eval/constraint_by_time.sh ~/scratch/eval/_bytime           # by_time.py on every run (Slurm, ~2 min)
  python eval/plot_constraint_by_time.py ~/scratch/eval/_bytime OUT.png [TITLE]

Reads BYTIME_DIR/clamp3eval_<run>_constraint_by_time.json (bench/v0/by_time.py) for the runs in model_names.RUNS.
Per constraint type (key, range, polyphony): the share of the items asking for it whose sample, cut at T
seconds, meets it (a sample under 16 pitched notes fails); 95% Wilson interval. Grey band: chance (the same
samples checked against another item's value of that type), lowest to highest across models. Also prints the
numbers as tables. The default title states the finding of the December 2026 runs.
"""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_names import NAME, RUNS as MODELS  # noqa: E402

TYPES = [("key", "Key"), ("range", "Range (per instrument)"), ("polyphony", "Polyphony (per instrument)")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def wilson(p, n, z=1.96):
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    src, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
    title = sys.argv[3] if len(sys.argv) > 3 else (
        "Both RL models follow the key in ~96% of samples at every cut, bench_sft in 23–46%, base and text_sft at chance;\n"
        "range stays low for all models (rl_text_sft_s390 best, ~40%); polyphony barely clears chance")
    D = {m: json.loads((src / f"clamp3eval_{m}_constraint_by_time.json").read_text())["stops"] for m in MODELS}
    labels = list(D["base"])
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, (fam, name) in zip(axes, TYPES):
        sh = np.array([[D[m][l]["type"][fam]["shuffled"] for l in labels] for m in MODELS]) * 100
        ax.fill_between(x, sh.min(0), sh.max(0), color="0.85", lw=0, label="chance (another item's value)")
        print(f"\n{fam}: n = " + ", ".join(f"{NAME[m]} {D[m][labels[0]]['type'][fam]['n']}" for m in MODELS))
        print(f"{'stop':>6s}" + "".join(f"{NAME[m]:>18s}" for m in MODELS) + f"{'chance':>14s}")
        for i, m in enumerate(MODELS):
            n = D[m][labels[0]]["type"][fam]["n"]
            p = np.array([D[m][l]["type"][fam]["pass"] for l in labels])
            lo, hi = wilson(p, n)
            xo = x + (i - 2) * 0.07
            ax.errorbar(xo, p * 100, yerr=[(p - lo) * 100, (hi - p) * 100], marker="o", ms=4, capsize=2, lw=1.6,
                        color=f"C{i}", label=m)
        for j, l in enumerate(labels):
            print(f"{l:>6s}" + "".join(f"{100 * D[m][l]['type'][fam]['pass']:17.1f}%" for m in MODELS)
                  + f"   {sh[:, j].min():5.1f}–{sh[:, j].max():4.1f}%")
        ax.set_title(name, fontweight="bold")
        ax.set_xticks(x, [f"{l} s" if l != "full" else "full" for l in labels])
        ax.set_xlabel("generation cut at first T seconds")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("samples meeting the constraint (%)")
    from matplotlib.patches import Patch
    h = [plt.Line2D([], [], color=f"C{i}", marker="o", ms=4, lw=1.6, label=NAME[m]) for i, m in enumerate(MODELS)]
    h.append(Patch(color="0.85", label="chance: same samples vs. another item's value (range across models)"))
    fig.legend(handles=h, loc="lower left", bbox_to_anchor=(0.01, 0.045), ncol=6, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, -0.01, "Caption + constraint prompts, the same 2,000 items per model (~1,065 ask for each type). "
             "Scored on the generated tokens with bench/v0/reward.py; a sample with under 16 pitched notes fails. "
             "95% Wilson interval.\n'full' also scores events written after the time tokens wrap near 100 s "
             "(8–12% of SFT/RL samples, 1% of base), largely why the SFT/RL curves dip there.",
             ha="left", va="top", fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print("->", out)


if __name__ == "__main__":
    main()
