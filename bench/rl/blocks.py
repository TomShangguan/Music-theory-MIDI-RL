"""Block means of a run's log, for reading a run at a glance.

  python bench/rl/blocks.py bench/rl/runs/RUN/log.jsonl [--block 23] [--out FILE]

One column per block of --block steps. Pass rates come with their chance (the same samples under the generator's
other values) on the next line; a type is followed when its pass is well above its chance. Columns a run does
not log are left out (the range_* part columns exist only with --bench v3).
"""

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ["credited_share", "reward_credited", "gate@10", "gate@30",
        "all_pass@10", "all_pass@20", "all_pass@30",
        "key_pass@10", "key_pass_chance@10", "key_pass@30", "key_pass_chance@30",
        "range_pass@10", "range_pass_chance@10", "range_pass@20", "range_pass_chance@20", "range_pass@30", "range_pass_chance@30",
        "range_play@10", "range_play@20", "range_play@30",
        "range_part_pass@10", "range_part_pass_chance@10", "range_part_pass@20", "range_part_pass_chance@20",
        "range_part_pass@30", "range_part_pass_chance@30",
        "range_in@20", "range_in_chance@20", "range_guard", "range_guard_low", "range_span",
        "polyphony_pass@30", "polyphony_pass_chance@30", "poly1_pass@10", "poly1_pass@30", "poly4_pass", "poly8_pass",
        "intervals_pass@30", "intervals_pass_chance@30",
        "pitch_classes_cred", "pitch_classes_uncred", "texture_cred", "texture_uncred", "note_len_s_cred", "note_len_s_uncred",
        "n_parts_cred", "n_parts_uncred", "tokens_scored", "last_onset_s", "var_guard", "instrument_recall",
        "kl", "entropy_mb0", "grad_norm", "tok_key_scale", "tok_range_scale", "tok_range_blamed", "scale_seq",
        "adv_tok_abs_credited", "t_step"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--block", type=int, default=23)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.log, encoding="utf-8") if x.strip()]
    blocks = [rows[i:i + a.block] for i in range(0, len(rows), a.block)]
    lines = [f"== {a.log}: {len(rows)} steps", f"{'':26s}" + "".join(f"{b[0]['step']:>4d}-{b[-1]['step']:<4d}" for b in blocks)]
    for k in KEYS:
        vals = [[r[k] for r in b if r.get(k) is not None] for b in blocks]
        if any(vals):
            lines.append(f"{k:26s}" + "".join(f"{np.mean(v):9.4f}" if v else f"{'':9s}" for v in vals))
    kl = [r.get("kl") or 0.0 for r in rows]
    lines.append("kl per step (x1000): " + " ".join(f"{1000 * x:.0f}" for x in kl))
    if rows:
        lines.append(f"kl median over the last block {np.median(kl[-a.block:]):.4f}, max {max(kl):.4f} at step {rows[int(np.argmax(kl))]['step']}")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
