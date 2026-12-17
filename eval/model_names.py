"""Model names for figures and reports, keyed by the label each eval run was made with.

Run folders (~/scratch/eval/<label>_2000, <label>_key) and the "model" column of results/summary.csv keep the
labels the runs were made with; figures show the names below (team naming as of 2026-12-07). The two RL
checkpoints start from different SFT models, so they are not two steps of one training run.
"""

RUNS = ["base", "sft_v0", "rl_v3_s200", "rl_v3_s390", "sft_v5"]          # run labels, in plotting order
NAME = {"base": "base", "sft_v0": "text_sft", "rl_v3_s200": "rl_bench_sft_s200",
        "rl_v3_s390": "rl_text_sft_s390", "sft_v5": "bench_sft"}


def name(label):
    """Display name of a run label (unknown labels are shown as they are)."""
    return NAME.get(label, label)
