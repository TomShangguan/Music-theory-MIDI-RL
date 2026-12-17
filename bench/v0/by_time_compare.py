"""Side-by-side table of by_time.py results for several runs.

  python bench/v0/by_time_compare.py "base MIDI-LLM=v0_main_p148" "SFT=v0_main_sft_v4_e1_step6506" ...

Reads bench/v0/results/<tag>_by_time.json. One block per measure, one row per stop time, one column per run;
"requested / other" = the prompt's own value / another item's value (chance).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
FAMILIES = ("key", "range", "polyphony", "intervals")


def pct(x):
    return "    -" if x is None else f"{100 * x:5.1f}"


def main():
    runs = []
    for spec in sys.argv[1:]:
        name, tag = spec.split("=", 1)
        runs.append((name, json.loads((HERE / "results" / f"{tag}_by_time.json").read_text())["stops"]))
    labels = list(runs[0][1])
    w = max(18, max(len(n) for n, _ in runs) + 2)
    head = f"{'stop (s)':>9s}" + "".join(f"{n:>{w}s}" for n, _ in runs)

    def block(title, cell):
        print(f"\n{title}")
        print(head)
        for lab in labels:
            print(f"{lab:>9s}" + "".join(f"{cell(d[lab]):>{w}s}" for _, d in runs))

    block("Passes the gate (%) / ended by the stop (%) / median pitched notes scored",
          lambda s: f"{pct(s['gate'])} /{pct(s['cut'])} /{s['pitched_median']:4.0f}")
    block("All constraints of the prompt met (%): requested / other",
          lambda s: f"{pct(s['pass'])} /{pct(s['pass_shuffled'])}")
    for f in FAMILIES:
        block(f"{f} (%): requested / other", lambda s, f=f: f"{pct(s['type'][f]['pass'])} /{pct(s['type'][f]['shuffled'])}")
    block("polyphony by requested limit (%): 1 / 4 / 8 / limit 4 checked on limit-8 samples",
          lambda s: "/".join(pct(s["polyphony_max"][m]) for m in ("1", "4", "8")) + "/" + pct(s["limit4_on_limit8_samples"]))
    block("single line (%), solo captions: limit 1 asked / limit 4 or 8 asked / no polyphony sentence",
          lambda s: "/".join(pct(s["line"].get(f"solo caption / {g}")) for g in ("limit 1 asked", "limit 4 or 8 asked", "no polyphony sentence")))
    for k in ("1", "2", "3", "4"):
        block(f"all constraints met, prompts with {k} constraint{'s' if k != '1' else ''} (%): requested / other",
              lambda s, k=k: f"{pct(s['by_k'][k])} /{pct(s['by_k_shuffled'][k])}")
    print("\nAll constraints met by combination (%), per run: " + " | ".join(labels))
    for c in runs[0][1][labels[0]]["by_combo"]:
        print(f"{c:<34s}" + "".join(f"{' '.join(pct(d[lab]['by_combo'][c]) for lab in labels):>{max(w, 6 * len(labels) + 4)}s}" for _, d in runs))


if __name__ == "__main__":
    main()
