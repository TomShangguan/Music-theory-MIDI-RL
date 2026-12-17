"""Base-model statistics that set the RL reward's guards. Writes bench/rl/base_stats.json.

  python bench/rl/base_stats.py

Source: run v0_main_full (15,000 base-model samples on benchmark prompts, MIDI-LLM's rule). The model
ignores range, polyphony and interval instructions, so its texture there is its natural texture.
  texture_floor   per GM family: 25th percentile of a part's mean notes sounding at its onsets
                  (parts with >= 20 onsets, gate-passing samples)
  note_len_floor  25th percentile of a sample's median note length (pitched notes, gate-passing samples)
  variety_floor   10th percentile of a sample's effective number of pitch classes (reward_rl.variety).
                  The 10th, not the 25th: a requested key rightly narrows the pitch classes to 7
  quantiles of pitched share, instrument recall, last onset, pitch classes (to read the gates against)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import reward_rl as RL  # noqa: E402

R = RL.R


def q(xs, ps=(.01, .05, .1, .25, .5, .75, .9)):
    xs = np.asarray(xs, float)
    return {str(p): round(float(np.quantile(xs, p)), 3) for p in ps}


STOPS = (10, 20, 30)         # reward with stop times (grpo.py --stops): the floors of the same samples cut there


def floors_at(outs, items, stop):
    """The three guard floors measured on every sample cut at `stop` seconds (reward.stop_index), by the same
    rules as for whole samples. A part needs 20 onsets inside the cut to count for the texture floor."""
    tex, lens, var, gated = defaultdict(list), [], [], 0
    for o in outs:
        tk = o["tokens"][:R.stop_index(o["tokens"], stop)[0]]
        if not R.score(tk, items[o["id"]])["gate"]:
            gated += 1
            continue
        parts = R.parse_parts(tk)
        lens.append(float(np.median([n.end - n.start for ns in parts.values() for n in ns])))
        var.append(RL.variety(parts))
        for prog, ns in parts.items():
            if len({n.start for n in ns}) >= 20:
                tex[RL.family(prog)].append(RL.texture(ns))
    return {"texture_floor": {str(f): round(float(np.quantile(v, .25)), 3) for f, v in sorted(tex.items()) if len(v) >= 30},
            "note_len_floor": round(float(np.quantile(lens, .25)), 3),
            "variety_floor": round(float(np.quantile(var, .10)), 3),
            "pitch_variety": q(var), "benchmark_gated": gated}


def main():
    items = {r["id"]: r for r in R.load_jsonl(ROOT / "v0" / "main_poly_global.jsonl")}
    caps = {c["caption_id"]: c for c in R.load_jsonl(ROOT / "oscar" / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl")}
    outs = [o for p in sorted((ROOT / "oscar" / "outputs" / "v0_main_full").glob("out_*.jsonl")) for o in R.load_jsonl(p)]
    tex = defaultdict(list)
    share, recall, last, pcs, lens, var, gated = [], [], [], [], [], [], 0
    for o in outs:
        it = items[o["id"]]
        sc = R.score(o["tokens"], it)
        p, d = RL.note_counts(o["tokens"])
        share.append(p / max(p + d, 1))
        last.append(sc["last_onset_s"])
        if not sc["gate"]:
            gated += 1
            continue
        parts = R.parse_parts(o["tokens"])
        pcs.append(len({n.pitch % 12 for ns in parts.values() for n in ns}))
        lens.append(float(np.median([n.end - n.start for ns in parts.values() for n in ns])))
        var.append(RL.variety(parts))
        for prog, ns in parts.items():
            if len({n.start for n in ns}) >= 20:
                tex[RL.family(prog)].append(RL.texture(ns))
        rc = RL.instrument_recall(o["tokens"], caps[it["caption_id"]])
        if rc is not None:
            recall.append(rc)
    share, last = np.array(share), np.array(last)
    stats = {
        "source": "bench/oscar/outputs/v0_main_full (15,000 base samples), items main_poly_global.jsonl",
        "texture_floor": {str(f): round(float(np.quantile(v, .25)), 3) for f, v in sorted(tex.items()) if len(v) >= 30},
        "texture_by_family": {str(f): {"n": len(v), **q(v, (.1, .25, .5, .75))} for f, v in sorted(tex.items())},
        "pitched_share": q(share),
        "pitched_share_below_min": round(float(np.mean(share < RL.PITCHED_MIN)), 4),
        "last_onset_at_limit": round(float(np.mean(last >= RL.AMT_TIME_LIMIT_S)), 4),
        "instrument_recall": {**q(recall), "mean": round(float(np.mean(recall)), 3)},
        "pitch_classes": q(pcs),
        "note_len_floor": round(float(np.quantile(lens, .25)), 3),
        "note_len_s": q(lens),
        "variety_floor": round(float(np.quantile(var, .10)), 3),
        "pitch_variety": q(var),
        "benchmark_gated": gated,
        "by_stop": {f"{s:g}": floors_at(outs, items, s) for s in STOPS},
    }
    (HERE / "base_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
