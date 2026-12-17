"""RL training log averaged over every 10 steps: all constraints met, key, range, polyphony (cut at 20 s, %).

    python scripts/43_rl_train_by10.py            # -> docs/rl_v3/rl_train_by10.csv

Reads runs/rl_v3_sftv0/log.jsonl: one row per RL step, 16 training prompts x 8 samples, scored with the benchmark's
own checks on the music up to 20 s. These are training prompts (MidiCaps train captions), not the benchmark.
Each value is the mean of the 10 per-step rates, the way the teammate's blocks.py averages a block; the numbers are
checked against its output for --block 10 (runs/rl_v3_sftv0/to400/blocks_by10.txt) when that file is there.
Rows of steps 1-10 come from the model after 0-9 updates; the adapter saved as step_00010 is the one after 10.
The CSV is UTF-8 with a BOM so Excel shows the Chinese headers.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "runs" / "rl_v3_sftv0" / "log.jsonl"
BLOCKS = ROOT / "runs" / "rl_v3_sftv0" / "to400" / "blocks_by10.txt"
OUT = ROOT / "docs" / "rl_v3" / "rl_train_by10.csv"
COLS = (("all_pass@20", "全部约束满足 (%)"), ("key_pass@20", "调 (%)"), ("range_pass@20", "音域 (%)"),
        ("polyphony_pass@20", "polyphony (%)"))
STEP = 10


def main():
    rows = [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1)), "log steps are not 1, 2, ... without gaps"
    assert len(rows) % STEP == 0, len(rows)
    table = []
    for b in range(0, len(rows), STEP):
        block = rows[b:b + STEP]
        vals = []
        for key, _ in COLS:
            v = [r[key] for r in block]
            assert all(x is not None for x in v), (key, b)
            vals.append(sum(v) / len(v))
        table.append((b + 1, b + STEP, vals))

    if BLOCKS.exists():                                   # same numbers as the teammate's blocks.py --block 10
        theirs = {ln.split()[0]: ln.split()[1:] for ln in BLOCKS.read_text().splitlines()[2:] if ln.split()}
        checked = 0
        for i, (key, _) in enumerate(COLS):
            if key in theirs:
                got = [f"{t[2][i]:.4f}" for t in table]
                assert theirs[key][:len(got)] == got, f"{key} differs from blocks.py"
                checked += 1
        print(f"[43] {checked} of {len(COLS)} columns match blocks.py --block 10")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["起始步", "结束步"] + [name for _, name in COLS])
        for start, end, vals in table:
            w.writerow([start, end] + [f"{100 * v:.1f}" for v in vals])
    print(f"[43] {len(table)} rows -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
