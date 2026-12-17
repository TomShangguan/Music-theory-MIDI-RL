"""Batch MIDI-LLM sampling with vLLM: every prompt goes to the engine in one call.

  python gen_vllm.py --input items.jsonl --output out.jsonl [--n 1] [--max_num_seqs 256]

Input: jsonl with at least {"id", "prompt"} per line. An optional "prefix_tokens" (AMT ids, whole
notes) continues an earlier sample: they go after the AMT start token, and --max_tokens counts only
the new tokens.
Output: jsonl with one line per sample:
  {"id", "sample", "tokens", "n_tokens", "n_generated", "n_prefix", "finish_reason", "stop_reason"}
  tokens        AMT ids (128256 already subtracted), prefix included, trailing incomplete note and stop token dropped
  n_tokens      len(tokens)
  n_generated   raw number of new tokens vLLM generated (what tokens/s counts)
  n_prefix      len(prefix_tokens), 0 for a fresh sample
  finish_reason "stop" (passed --stop_s) or "length" (hit --max_tokens first)

Prompt ids match bench/generate.py: tok(SYSTEM + prompt + " ") with the default
special tokens, then the AMT start token 55026 + 128256.

Sampling matches what bench/generate.py actually does: HF generate() with
do_sample adds its default top_k=50 on top of top_p=0.98 (the model's
generation_config.json does not set top_k). --top_k 0 turns it off, which is
what MIDI-LLM/generate_vllm.py does.

Stop rule: AMT onset times are absolute, in 10 ms ticks, and a time token is
id 128256 + t for t in 0..9999. Every time token with t > stop_s*100 is a stop
token, so generation ends at the first note that starts after stop_s.

--fast_stop swaps vLLM's per-step list membership test on stop_token_ids for a
set lookup (the list has ~8.5k entries). It patches the scheduler module before
the engine-core process forks; the child writes a marker file to prove the
patch is live there.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from midi_llm_utils import AMT_GPT2_BOS_ID, LLAMA_VOCAB_SIZE, ALLOWED_TOKEN_IDS  # noqa: E402

MODEL = "slseanwu/MIDI-LLM_Llama-3.2-1B"
SYSTEM = "You are a world-class composer. Please compose some music according to the following description: "
MAX_TIME = 10000  # AMT time tokens are 0..9999


def stop_ids(stop_s):
    first = int(round(stop_s * 100)) + 1
    return [LLAMA_VOCAB_SIZE + t for t in range(first, MAX_TIME)]


def patch_fast_stop(marker):
    """Make check_stop look stop ids up in a frozenset (O(1)) instead of a list."""
    import vllm.v1.core.sched.scheduler as sched_mod

    orig = sched_mod.check_stop
    state = {"marked": False}

    def check_stop(request, *args, **kwargs):
        sp = request.sampling_params
        if sp is not None:
            ids = sp.stop_token_ids
            if ids and not isinstance(ids, frozenset) and len(ids) > 64:
                sp.stop_token_ids = frozenset(ids)
                if not state["marked"] and marker:
                    state["marked"] = True
                    Path(marker).write_text(f"pid={os.getpid()} n_stop={len(ids)}\n")
        return orig(request, *args, **kwargs)

    sched_mod.check_stop = check_stop


def build_prompts(tok, items):
    """Text prompt + AMT start token, then the item's optional "prefix_tokens" (AMT ids) to continue a sample."""
    texts = [SYSTEM + it["prompt"] + " " for it in items]
    enc = tok(texts)["input_ids"]
    return [ids + [AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE] + [t + LLAMA_VOCAB_SIZE for t in it.get("prefix_tokens", [])]
            for ids, it in zip(enc, items)]


def clean(token_ids, stop_set):
    toks = [t - LLAMA_VOCAB_SIZE for t in token_ids]
    if toks and (toks[-1] + LLAMA_VOCAB_SIZE) in stop_set:
        toks = toks[:-1]
    return toks[: len(toks) - len(toks) % 3]


def barrier(path, world, shard, timeout=1800):
    """File barrier so several processes on one GPU start generating together."""
    d = Path(path)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"ready_{shard}").write_text(str(time.time()))
    t0 = time.time()
    while len(list(d.glob("ready_*"))) < world:
        if time.time() - t0 > timeout:
            raise TimeoutError("barrier")
        time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=2046)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.98)
    ap.add_argument("--top_k", type=int, default=50, help="50 = HF generate's default; <=0 disables")
    ap.add_argument("--stop_s", type=float, default=15.0, help="stop at the first onset after this time; <=0 disables")
    ap.add_argument("--fast_stop", action="store_true")
    ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--max_num_batched_tokens", type=int, default=None)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="i/k: this process takes items i, i+k, ...")
    ap.add_argument("--barrier", default=None, help="dir for a start barrier across --shard processes")
    ap.add_argument("--stats", default=None, help="append a json line of timing stats here")
    ap.add_argument("--enforce_eager", action="store_true")
    ap.add_argument("--async_sched", action="store_true", help="overlap CPU scheduling with the GPU step")
    ap.add_argument("--topk_impl", choices=["logitsproc", "sampler"], default="logitsproc",
                    help="logitsproc: top-k as a mask in topk_logitsproc.py, then vLLM's top-p-only sampling "
                         "(fast); sampler: pass top_k in SamplingParams")
    args = ap.parse_args()

    t_start = time.time()
    shard, world = (int(x) for x in args.shard.split("/"))
    items = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[: args.limit]
    items = items[shard::world]

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, pad_token="<|eot_id|>")
    prompts = build_prompts(tok, items)

    stops = stop_ids(args.stop_s) if args.stop_s > 0 else []
    stop_set = set(stops)
    marker = None
    if args.fast_stop and stops:
        marker = str(Path(args.output).with_suffix(".faststop"))
        if os.path.exists(marker):
            os.remove(marker)
        patch_fast_stop(marker)

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm_kwargs = dict(
        model=args.model,
        tokenizer=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        seed=args.seed + shard,
        enforce_eager=args.enforce_eager,
    )
    if args.max_num_batched_tokens:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.async_sched:
        llm_kwargs["async_scheduling"] = True
    sp_top_k = args.top_k if args.top_k > 0 else -1
    if args.top_k > 0 and args.topk_impl == "logitsproc":
        os.environ["MIDILLM_TOPK"] = str(args.top_k)
        # engine and worker processes must be able to import topk_logitsproc
        os.environ["PYTHONPATH"] = os.pathsep.join(p for p in (str(HERE), os.environ.get("PYTHONPATH")) if p)
        llm_kwargs["logits_processors"] = ["topk_logitsproc:TopKMask"]
        sp_top_k = -1
    llm = LLM(**llm_kwargs)
    sp = SamplingParams(
        n=args.n,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=sp_top_k,
        max_tokens=args.max_tokens,
        allowed_token_ids=ALLOWED_TOKEN_IDS,
        stop_token_ids=stops,
        detokenize=False,
    )
    t_ready = time.time()
    print(f"READY startup={t_ready - t_start:.1f}s items={len(items)} n={args.n} stop_ids={len(stops)}", flush=True)
    if args.barrier:
        barrier(args.barrier, world, shard)
    t_gen0 = time.time()

    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=True)
    t_gen1 = time.time()

    n_gen = 0
    n_samples = 0
    reasons = {}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for it, out in zip(items, outs):
            for k, c in enumerate(out.outputs):
                prefix = it.get("prefix_tokens", [])
                toks = prefix + clean(c.token_ids, stop_set)
                n_gen += len(c.token_ids)
                n_samples += 1
                reasons[c.finish_reason] = reasons.get(c.finish_reason, 0) + 1
                f.write(json.dumps({
                    "id": it["id"], "sample": k, "tokens": toks, "n_tokens": len(toks),
                    "n_generated": len(c.token_ids), "n_prefix": len(prefix), "finish_reason": c.finish_reason,
                    "stop_reason": c.stop_reason,
                }) + "\n")

    gen_s = t_gen1 - t_gen0
    stats = {
        "output": args.output, "shard": args.shard, "items": len(items), "n": args.n,
        "samples": n_samples, "gen_tokens": n_gen, "startup_s": round(t_ready - t_start, 1),
        "t_gen0": t_gen0, "t_gen1": t_gen1, "gen_s": round(gen_s, 1),
        "tok_per_s": round(n_gen / gen_s, 1), "samples_per_s": round(n_samples / gen_s, 3),
        "mean_tokens": round(n_gen / max(n_samples, 1), 1), "finish": reasons,
        "max_num_seqs": args.max_num_seqs, "gpu_mem": args.gpu_mem, "fast_stop": args.fast_stop,
        "async_sched": args.async_sched, "top_k": args.top_k, "topk_impl": args.topk_impl, "flashinfer_sampler": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER"),
        "fast_stop_marker": Path(marker).read_text().strip() if marker and os.path.exists(marker) else None,
        "stop_ids": len(stops),
    }
    print("STATS " + json.dumps(stats), flush=True)
    if args.stats:
        with open(args.stats, "a", encoding="utf-8") as f:
            f.write(json.dumps(stats) + "\n")


if __name__ == "__main__":
    main()
