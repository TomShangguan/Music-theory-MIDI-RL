"""Check samples continued past the 2046-token cap, and build a full run as if the cap had been higher.

  python bench/v0/cont_check.py --base bench/oscar/outputs/v0_main_q38/out_0of1.jsonl \
      --cont bench/oscar/outputs/v0_main_q38_cont3900/out_0of1.jsonl \
      --merged bench/oscar/outputs/v0_main_q38_cont3900/merged_cap3900.jsonl

1. Prefix: the first n_prefix tokens of each continued sample equal the capped sample.
2. Quality past the cap: compares the continuation (tokens after the prefix) with the
   second half of the prefix (tokens 1023-2046) of the same samples:
   malformed tokens, onsets going backward, notes/s, drum share, notes on instruments
   absent from the prefix, repeated 4-note patterns, pitch spread.
3. Writes the merged run: base outputs with each capped sample replaced by its continuation.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reward as R  # noqa: E402

T0, D0, N0, REST = R.TIME_OFFSET, R.DUR_OFFSET, R.NOTE_OFFSET, R.REST


def events(tokens):
    """(onset_s, instrument, pitch) per note, REST skipped; and the count of tokens skipped as malformed."""
    ev, bad, i = [], 0, 0
    while i + 3 <= len(tokens):
        t, d, n = tokens[i:i + 3]
        if T0 <= t < D0 and D0 <= d < N0 and N0 <= n <= REST:
            if n != REST:
                ev.append(((t - T0) / 100, (n - N0) // 128, (n - N0) % 128))
            i += 3
        else:
            bad += 1
            i += 1
    return ev, bad


def seg_stats(ev, bad, n_tok, prior_instr):
    if not ev:
        return None
    ts = np.array([e[0] for e in ev])
    span = max(ts.max() - ts.min(), 0.01)
    trip = [(round(b[0] - a[0], 2), b[1], b[2] - a[2]) for a, b in zip(ev, ev[1:])]
    grams = Counter(tuple(trip[j:j + 4]) for j in range(len(trip) - 3))
    rep = sum(c - 1 for c in grams.values() if c > 1) / max(1, len(trip) - 3)
    pitched = [e[2] for e in ev if e[1] != 128]
    return {"bad_per_1k": 1000 * bad / max(n_tok, 1),
            "backward": float(np.mean(np.diff(ts) < 0)) if len(ts) > 1 else 0.0,
            "notes_per_s": len(ev) / span, "drum_share": float(np.mean([e[1] == 128 for e in ev])),
            "new_instr_share": float(np.mean([e[1] not in prior_instr for e in ev])) if prior_instr is not None else 0.0,
            "repeat_4gram": rep, "pitch_sd": float(np.std(pitched)) if len(pitched) > 1 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cont", required=True)
    ap.add_argument("--merged", required=True)
    a = ap.parse_args()

    base = [json.loads(l) for l in open(a.base, encoding="utf-8")]
    cont = {o["id"]: o for o in map(json.loads, open(a.cont, encoding="utf-8"))}
    by_id = {o["id"]: o for o in base}

    mism = [i for i, o in cont.items() if o["tokens"][:o["n_prefix"]] != by_id[i]["tokens"]]
    print(f"continued {len(cont)}; prefix mismatches {len(mism)}")
    print("finish_reason after continuing:", Counter(o["finish_reason"] for o in cont.values()))
    print("total tokens: median %.0f, p90 %.0f, max %d" % (
        np.median([o["n_tokens"] for o in cont.values()]), np.quantile([o["n_tokens"] for o in cont.values()], .9),
        max(o["n_tokens"] for o in cont.values())))

    rows = {"prefix 1023-2046": [], "continuation": []}
    for i, o in cont.items():
        p = o["n_prefix"]
        ev_full, _ = events(o["tokens"][:p])
        instr = {e[1] for e in ev_full}
        ev_a, bad_a = events(o["tokens"][p // 2 // 3 * 3:p])
        ev_b, bad_b = events(o["tokens"][p:])
        sa = seg_stats(ev_a, bad_a, p - p // 2 // 3 * 3, None)
        sb = seg_stats(ev_b, bad_b, len(o["tokens"]) - p, instr)
        if sa and sb and len(ev_b) >= 8:
            rows["prefix 1023-2046"].append(sa)
            rows["continuation"].append(sb)
    print(f"\nsegment comparison on {len(rows['continuation'])} samples with >= 8 new notes (means; notes/s median):")
    keys = ["bad_per_1k", "backward", "notes_per_s", "drum_share", "new_instr_share", "repeat_4gram", "pitch_sd"]
    print(f"{'':18s} " + " ".join(f"{k:>15s}" for k in keys))
    for name, rs in rows.items():
        vals = [np.median([r[k] for r in rs]) if k == "notes_per_s" else np.mean([r[k] for r in rs]) for k in keys]
        print(f"{name:18s} " + " ".join(f"{v:15.3f}" for v in vals))

    Path(a.merged).parent.mkdir(parents=True, exist_ok=True)
    with open(a.merged, "w", encoding="utf-8") as fh:
        for o in base:
            fh.write(json.dumps(cont.get(o["id"], o)) + "\n")
    print(f"\nwrote {len(base)} samples to {a.merged} ({len(cont)} replaced)")


if __name__ == "__main__":
    main()
