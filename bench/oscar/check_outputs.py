"""Check a sharded gen_vllm.py run against its input before scoring.

python bench/oscar/check_outputs.py --input bench/v0/main.jsonl --outdir bench/oscar/outputs/v0_main [--n 1]

Checks: every input id appears exactly n times across out_*of*.jsonl, required fields are present,
tokens is a list of ints in the AMT range with length divisible by 3. Prints totals and per-shard stats.
"""
import argparse, collections, glob, json, os, statistics

REQ = ("id", "sample", "tokens", "n_tokens", "n_generated", "finish_reason")
AMT_MAX = 55026  # AMT ids are 0..55025 after the Llama offset is subtracted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n", type=int, default=1)
    a = ap.parse_args()

    ids = [json.loads(l)["id"] for l in open(a.input, encoding="utf-8") if l.strip()]
    want = collections.Counter(ids)
    assert all(c == 1 for c in want.values()), "duplicate ids in input"

    got = collections.Counter()
    errors = []
    gen, fin = [], collections.Counter()
    files = sorted(glob.glob(os.path.join(a.outdir, "out_*of*.jsonl")))
    for f in files:
        n_lines = 0
        for ln, line in enumerate(open(f, encoding="utf-8"), 1):
            r = json.loads(line)
            n_lines += 1
            miss = [k for k in REQ if k not in r]
            if miss:
                errors.append(f"{os.path.basename(f)}:{ln} missing {miss}")
                continue
            t = r["tokens"]
            if len(t) != r["n_tokens"] or len(t) % 3 or any(not (0 <= x < AMT_MAX) for x in t):
                errors.append(f"{os.path.basename(f)}:{ln} bad tokens (len {len(t)})")
            got[(r["id"], r["sample"])] += 1
            gen.append(r["n_generated"])
            fin[r["finish_reason"]] += 1
        print(f"{os.path.basename(f)}: {n_lines} lines")

    per_id = collections.Counter(i for i, _ in got)
    missing = [i for i in want if per_id[i] != a.n]
    extra = [i for i in per_id if i not in want]
    dup = [k for k, c in got.items() if c != 1]
    total = sum(got.values())
    print(f"files {len(files)}  lines {total}  expected {len(want) * a.n}")
    print(f"ids with wrong count {len(missing)}  unknown ids {len(extra)}  duplicate (id,sample) {len(dup)}")
    print(f"format errors {len(errors)}", *errors[:10], sep="\n  ")
    if gen:
        print(f"mean n_generated {statistics.mean(gen):.1f}  median {statistics.median(gen):.0f}")
        print("finish_reason", dict(fin), f"length share {fin['length'] / len(gen):.4f}")
    ok = total == len(want) * a.n and not missing and not extra and not dup and not errors
    print("OK" if ok else "FAILED")


if __name__ == "__main__":
    main()
