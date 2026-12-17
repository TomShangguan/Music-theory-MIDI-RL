"""Merge the sequential parts of a caption-model comparison run and print a per-model summary.

python merge_cmp.py --dir <run dir with *_p0of2 / *_p1of2 files> --tag qwen38_27b [--tag q3_30b_rerun ...] [--out DIR] [--prefix midicaps_train10k]

For each tag: concatenates midicaps_test_stripped_<tag>_p*.jsonl -> midicaps_test_stripped_<tag>.jsonl (same for
rejected), sums the per-part stats into stats_<tag>.json, and prints a markdown summary. Merged files go to --out
(default: the part directory). --prefix (default midicaps_test) names the files as captions_cmp_job.sh does:
<prefix>_{stripped,rejected}_<tag>_p*.jsonl, and stats_<prefix>_<tag>_p*.json unless the prefix is the default.
"""
import argparse, glob, json, os
from collections import Counter

FAMS = ["key", "tempo", "meter", "chord", "added", "empty"]


def merge_counts(dicts):
    c = Counter()
    for d in dicts:
        c.update(d or {})
    return dict(c)


def merge(d, tag, out_dir=None, prefix="midicaps_test"):
    out_dir = out_dir or d
    sp = "" if prefix == "midicaps_test" else prefix + "_"
    parts = sorted(glob.glob(os.path.join(d, f"stats_{sp}{tag}_p*.json")))
    assert parts, f"no parts for {tag}"
    st = [json.load(open(p, encoding="utf-8")) for p in parts]
    for kind in ("stripped", "rejected"):
        files = sorted(glob.glob(os.path.join(d, f"{prefix}_{kind}_{tag}_p*.jsonl")))
        with open(os.path.join(out_dir, f"{prefix}_{kind}_{tag}.jsonl"), "w", encoding="utf-8", newline="\n") as fo:
            for f in files:
                fo.write(open(f, encoding="utf-8").read())
    rounds = {}
    for s in st:
        for r in s["rounds"]:
            m = rounds.setdefault(r["round"], {"round": r["round"], "n_sent": 0, "s": 0.0, "problems": 0, "by_reason": {}})
            m["n_sent"] += r["n_sent"]
            m["s"] = round(m["s"] + r["s"], 1)
            m["problems"] += r["problems"]
            m["by_reason"] = merge_counts([m["by_reason"], r["by_reason"]])
    rows = sum(s["rows"] for s in st)
    gen_s = sum(s["gen_s"] for s in st)
    r0_s = rounds[0]["s"]
    out = {k: st[0].get(k) for k in ("model", "revision", "quantization", "vllm", "no_thinking", "language_model_only",
                                     "gpu_mem", "max_num_seqs", "kv_cache_dtype", "max_model_len")}
    out.update(
        parts=[os.path.basename(p) for p in parts], rows=rows, startup_s=[s["startup_s"] for s in st],
        gen_s=round(gen_s, 1), gen_tokens=sum(s["gen_tokens"] for s in st),
        captions_per_s_round0=round(rows / r0_s, 2), captions_per_s_total=round(rows / gen_s, 2),
        rounds=[rounds[k] for k in sorted(rounds)],
        round0_finish=merge_counts(s.get("round0_finish") for s in st),
        kept=sum(s["kept"] for s in st), rejected=sum(s["rejected"] for s in st),
        rejected_by_reason=merge_counts(s["rejected_by_reason"] for s in st),
        kept_by_repair_round=merge_counts(s["kept_by_repair_round"] for s in st),
        rejected_by_rounds_used=merge_counts(s["rejected_by_rounds_used"] for s in st),
        soft_flags_kept=merge_counts(s["soft_flags_kept"] for s in st),
        soft_flags_all_rows=merge_counts(s["soft_flags_all_rows"] for s in st),
    )
    json.dump(out, open(os.path.join(out_dir, f"stats_{sp}{tag}.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    return out


def fmt(c):
    return ", ".join(f"{k} {c[k]}" for k in FAMS if c.get(k)) or "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", action="append", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--prefix", default="midicaps_test")
    a = ap.parse_args()
    for tag in a.tag:
        s = merge(os.path.join(a.dir, tag) if os.path.isdir(os.path.join(a.dir, tag)) else a.dir, tag, a.out, a.prefix)
        print(f"## {tag}\n")
        print(f"- model `{s['model']}` revision `{s['revision']}`, quantization {s['quantization']}, vLLM {s['vllm']}")
        print(f"- settings: no_thinking {s['no_thinking']}, language_model_only {s['language_model_only']}, "
              f"max_num_seqs {s['max_num_seqs']}, gpu_mem {s['gpu_mem']}, max_model_len {s['max_model_len']}")
        print(f"- {s['rows']} captions, startup {s['startup_s']} s per part, generation {s['gen_s']} s, "
              f"{s['gen_tokens']} generated tokens")
        print(f"- captions/s: {s['captions_per_s_round0']} (round 0), {s['captions_per_s_total']} (incl. repairs)")
        print(f"- round-0 finish reasons: {s['round0_finish']}")
        for r in s["rounds"]:
            print(f"- after round {r['round']}: {r['problems']} with problems ({fmt(r['by_reason'])})"
                  + (f"; {r['n_sent']} sent, {r['s']} s" if r["round"] else ""))
        print(f"- kept {s['kept']}, rejected {s['rejected']} ({fmt(s['rejected_by_reason'])})")
        print(f"- kept by repair round: {dict(sorted(s['kept_by_repair_round'].items()))}")
        print(f"- soft flags on kept: {s['soft_flags_kept']} (all rows: {s['soft_flags_all_rows']})\n")


if __name__ == "__main__":
    main()
