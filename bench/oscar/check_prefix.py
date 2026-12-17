"""Check a continuation run (gen_vllm.py with "prefix_tokens" items) against its input.

python check_prefix.py --input cont.jsonl --output out_0of1.jsonl

Per sample:
- the first n_prefix output tokens equal the item's prefix_tokens, and n_prefix == len(prefix_tokens);
- n_tokens == n_prefix + the kept new tokens, and n_tokens <= n_prefix + n_generated;
- the new tokens start on a time token (0..9999), i.e. continue at a note boundary;
- onsets carry on from the prefix: the first new onset is >= the prefix's last onset minus 1 s, not a restart at 0.
  (The model's onsets are not always monotone, so this is a sanity check, not a rule; the count is reported.)
Rows whose prefix is not in (time, duration, note) order are counted and skipped for the onset checks.
"""
import argparse, json
from collections import Counter


def aligned(p):
    return all((i % 3 == 0 and t < 10000) or (i % 3 == 1 and 10000 <= t < 11000) or (i % 3 == 2 and t >= 11000)
               for i, t in enumerate(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    items = {}
    for line in open(a.input, encoding="utf-8"):
        r = json.loads(line)
        items[r["id"]] = r["prefix_tokens"]
    c = Counter()
    gaps = []
    for line in open(a.output, encoding="utf-8"):
        o = json.loads(line)
        p = items[o["id"]]
        c["rows"] += 1
        c["prefix_equal"] += o["tokens"][: len(p)] == p and o["n_prefix"] == len(p)
        new = o["tokens"][len(p):]
        c["n_tokens_ok"] += o["n_tokens"] == len(o["tokens"]) and len(new) <= o["n_generated"]
        c["finish_" + o["finish_reason"]] += 1
        if not aligned(p):
            c["prefix_misaligned"] += 1
            continue
        if not new:
            c["no_new_tokens"] += 1
            continue
        c["new_starts_on_time_token"] += new[0] < 10000
        c["new_aligned"] += aligned(new)
        last = p[-3]
        gaps.append(new[0] - last)
        c["onset_continues"] += new[0] >= last - 100
    print(json.dumps(dict(c), indent=1))
    if gaps:
        gaps.sort()
        print("first new onset - last prefix onset (10 ms ticks): min", gaps[0], "median", gaps[len(gaps) // 2],
              "max", gaps[-1])


if __name__ == "__main__":
    main()
