#!/usr/bin/env python
"""S1 "两项确认" about the original MIDI-LLM (PLAN.md task card S1).

Subcommands
  probe-prompts  (Mac, midi-data env) N random MidiCaps test-set captions (MIDI-LLM's own kind of description)
                 -> runs/s1_checks/rest_probe_prompts.jsonl ({"id": lakh md5, "text": caption}).
  tokenizer      (OSCAR; CPU is enough) ① data/sft prompts were built on the Mac with Meta's Llama 3.2
                 tokenizer.json. Rebuild every prompt of the 4 datasets (all rows, not only 100) with MIDI-LLM's own
                 tokenizer, called the way the original scripts call it -- AutoTokenizer.from_pretrained(model),
                 tokenizer(system_prompt + text + " ", padding=False) with default special tokens (adds BOS), then
                 + [183282] -- and compare id by id with input_ids[:n_prompt]. Texts: data/out/<name>.jsonl.
                 -> runs/s1_checks/tokenizer_check.md (+ _mismatches.tsv); exit 1 on any mismatch.
                 --tokenizer-json PATH|auto: a tokenizers file instead (Mac self-test with Meta's file).
  rest           (OSCAR GPU) ② the original model on the probe captions with the original batch defaults
                 (generate_vllm.py: temperature 1.0, top-p 0.98, no top-k, 2,046 new tokens, 4 per prompt, only
                 ALLOWED_TOKEN_IDS -- no EOS) -> runs/s1_checks/rest_probe_gen.jsonl + rest_probe.md.
  rest-stats     (anywhere) the same REST statistics for generation files (e.g. runs/baseline/gen_*.jsonl).

What decides ② (PLAN: REST present -> pad the targets like AMT with anticipation.ops.pad and rebuild S0):
AMT's preprocessing inserts a REST triplet (time, duration 0, REST) for every second without an event, so a model
trained on padded sequences (a) emits REST and (b) fills every gap > 1 s between note onsets with REST.
The report counts REST triplets, onset gaps > 1 s, and how many of those gaps contain a REST. Verdict from at least
MIN_GAPS (20) gaps: >= 90% filled -> pad, <= 10% -> don't; fewer -> inconclusive (greedy runs loop and leave 1-2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anticipation.config import TIME_RESOLUTION  # noqa: E402
from anticipation.vocab import DUR_OFFSET, NOTE_OFFSET, REST, SEPARATOR, TIME_OFFSET  # noqa: E402

from relabel import sftdata  # noqa: E402
from relabel.sftfmt import EOS, LLAMA_VOCAB_SIZE, MIDI_BOS, SYSTEM  # noqa: E402

MODEL_ID = "slseanwu/MIDI-LLM_Llama-3.2-1B"
CHECK_DIR = ROOT / "runs" / "s1_checks"
DATASETS = ("l1_v0", "mt_v0", "l1_mido_v0", "mt_mido_v0")
KINDS = ("time", "dur", "note", "rest", "control", "separator", "special", "text", "eos")


# --------------------------------------------------------------------------- REST statistics (pure Python)


def token_kind(x: int) -> str:
    """Kind of a MIDI-LLM id: anticipation event parts (time / dur / note / rest), anticipated controls, AMT special
    ids (separator, then AUTOREGRESS and up), Llama text ids, EOS."""
    if x == EOS:
        return "eos"
    a = x - LLAMA_VOCAB_SIZE
    if a < 0:
        return "text"
    if a < DUR_OFFSET:
        return "time"
    if a < NOTE_OFFSET:
        return "dur"
    if a < REST:
        return "note"
    if a == REST:
        return "rest"
    if a < SEPARATOR:
        return "control"
    return "separator" if a == SEPARATOR else "special"


def rest_stats(seqs: Iterable[Sequence[int]]) -> dict:
    """Token kinds, REST use and gaps of generated sequences (ids after the first EOS ignored).

    Triplets are read like sfteval (well-formed (time, dur, note|rest) runs; other ids skipped one by one).
    ``note_gaps``: consecutive note onsets more than 1 s apart; ``note_gaps_with_rest``: those with a REST triplet
    in between (AMT padding fills all of them); ``triplet_gaps``: consecutive triplets (REST included) more than
    1 s apart (AMT padding leaves none).
    """
    st = Counter()
    kinds: Counter = Counter()
    max_gap = 0
    for ids in seqs:
        ids = [int(x) for x in ids]
        if EOS in ids:
            ids = ids[:ids.index(EOS) + 1]
        st["sequences"] += 1
        st["tokens"] += len(ids)
        k = [token_kind(x) for x in ids]
        kinds.update(k)
        trips, i = [], 0
        while i + 2 < len(ids):
            if k[i] == "time" and k[i + 1] == "dur" and k[i + 2] in ("note", "rest"):
                trips.append((ids[i] - LLAMA_VOCAB_SIZE - TIME_OFFSET, k[i + 2] == "rest"))
                i += 3
            else:
                i += 1
        n_rest = sum(1 for _, r in trips if r)
        st["triplets"] += len(trips)
        st["rest_triplets"] += n_rest
        st["seqs_with_rest"] += n_rest > 0
        prev = last_note = None
        rest_since = False
        for t, is_rest in trips:
            if prev is not None and t - prev > TIME_RESOLUTION:
                st["triplet_gaps"] += 1
                max_gap = max(max_gap, t - prev)
            prev = t
            if is_rest:
                rest_since = True
                continue
            if last_note is not None and t - last_note > TIME_RESOLUTION:
                st["note_gaps"] += 1
                st["note_gaps_with_rest"] += rest_since
            last_note, rest_since = t, False
    out = {key: int(st[key]) for key in ("sequences", "tokens", "triplets", "rest_triplets", "seqs_with_rest",
                                          "note_gaps", "note_gaps_with_rest", "triplet_gaps")}
    out["max_triplet_gap_s"] = max_gap / TIME_RESOLUTION
    out["kinds"] = {kk: int(kinds[kk]) for kk in KINDS}
    return out


MIN_GAPS = 20  # onset gaps > 1 s a verdict needs (the greedy baselines, which loop, have 1-2)


def rest_verdict(s: dict) -> str:
    gaps, filled = s["note_gaps"], s["note_gaps_with_rest"]
    if gaps < MIN_GAPS:
        return f"inconclusive: {gaps} onset gap(s) > 1 s, too few for a verdict (needs {MIN_GAPS})"
    if s["rest_triplets"] and filled >= 0.9 * gaps:
        return ("REST padding learned (AMT style): targets should get REST too "
                "(S0: scripts/20_build_sft.py --pad-rest)")
    if filled <= 0.1 * gaps:
        return "no REST padding: keep the targets without REST"
    return "mixed: some gaps padded, some not -- decide by hand"


def stats_table(name: str, s: dict) -> list[str]:
    k = s["kinds"]
    pct = f"{100 * s['note_gaps_with_rest'] / s['note_gaps']:.1f}%" if s["note_gaps"] else "n/a"
    return [f"| `{name}` | {s['sequences']:,} | {s['tokens']:,} | {s['triplets']:,} | {s['rest_triplets']:,} "
            f"| {s['seqs_with_rest']:,} | {s['note_gaps']:,} | {s['note_gaps_with_rest']:,} ({pct}) "
            f"| {s['triplet_gaps']:,} | {s['max_triplet_gap_s']:.2f} | {k['control']:,} / {k['separator']:,} "
            f"/ {k['special']:,} / {k['text']:,} / {k['eos']:,} |"]


TABLE_HEAD = ["| file | seqs | tokens | triplets | REST triplets | seqs with REST | onset gaps > 1 s "
              "| … with a REST | triplet gaps > 1 s | max triplet gap (s) | control / sep / special / text / EOS ids |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]


def read_gen(path: Path) -> list[list[int]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line)["gen_ids"] for line in fh if line.strip()]


# --------------------------------------------------------------------------- subcommands


def cmd_probe_prompts(a: argparse.Namespace) -> int:
    pool = []
    with Path(a.midicaps).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("test_set") or not a.test_only:
                pool.append((Path(r["location"]).stem, r["caption"]))
    pick = sorted(random.Random(a.seed).sample(range(len(pool)), a.n))
    n = sftdata.write_jsonl(a.out, ({"id": pool[i][0], "text": pool[i][1]} for i in pick))
    print(f"[check] {n} captions from {len(pool):,} {'test-set ' if a.test_only else ''}MidiCaps rows "
          f"(seed {a.seed}) -> {a.out}")
    return 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _snapshot(model: str) -> Path:
    if Path(model).is_dir():
        return Path(model).resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, local_files_only=True))


def cmd_tokenizer(a: argparse.Namespace) -> int:
    t0 = time.time()
    facts: dict = {}
    if a.tokenizer_json:
        from tokenizers import Tokenizer

        from relabel.tokens import find_tokenizer

        path = Path(find_tokenizer() if a.tokenizer_json == "auto" else a.tokenizer_json)
        tok = Tokenizer.from_file(str(path))
        facts.update(source=str(path), how="tokenizers.Tokenizer.from_file, encode_batch(add_special_tokens=True)",
                     sha256=_sha256(path), vocab_with_added=tok.get_vocab_size(with_added_tokens=True))

        def encode(texts):
            return [e.ids for e in tok.encode_batch(texts, add_special_tokens=True)]
    else:
        from transformers import AutoTokenizer

        snap = _snapshot(a.model)
        tok = AutoTokenizer.from_pretrained(str(snap))
        tok.pad_token = "<|eot_id|>"  # as the original scripts (no effect without padding)
        tj = snap / "tokenizer.json"
        facts.update(source=str(snap), how='AutoTokenizer.from_pretrained, tokenizer(texts, padding=False)',
                     tokenizer_class=type(tok).__name__, len_tokenizer=len(tok), vocab_size=tok.vocab_size,
                     added_tokens=len(tok.get_added_vocab()), bos=tok.bos_token_id, eos=tok.eos_token_id,
                     pad=tok.pad_token_id, eot_id=tok.convert_tokens_to_ids("<|eot_id|>"),
                     end_of_text=tok.convert_tokens_to_ids("<|end_of_text|>"),
                     tokenizer_json_sha256=_sha256(tj) if tj.exists() else None)
        for fname in ("config.json", "generation_config.json"):
            f = snap / fname
            if f.exists():
                c = json.loads(f.read_text())
                keys = ("architectures", "vocab_size", "bos_token_id", "eos_token_id", "pad_token_id", "torch_dtype",
                        "tie_word_embeddings", "max_position_embeddings", "num_hidden_layers", "hidden_size",
                        "do_sample", "temperature", "top_p", "top_k", "max_new_tokens", "transformers_version")
                facts[fname] = {k: c[k] for k in keys if k in c}

        def encode(texts):
            return tok(texts, padding=False)["input_ids"]

    lines, bad_rows = [], []
    total = total_bad = 0
    for name in a.datasets:
        texts = {}
        with (ROOT / "data" / "out" / f"{name}.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                texts[r["id"]] = r["text"]
        rows = sftdata.load_rows(ROOT / "data" / "sft" / f"{name}.jsonl", limit=a.limit)
        bad = 0
        for c in range(0, len(rows), 512):
            chunk = rows[c:c + 512]
            got = encode([SYSTEM + texts[r["id"]] + " " for r in chunk])  # the original: system + prompt + " "
            for r, g in zip(chunk, got):
                want = r["input_ids"][:r["n_prompt"]]
                g = list(g) + [MIDI_BOS]
                if g != want:
                    bad += 1
                    pos = next((j for j, (x, y) in enumerate(zip(g, want)) if x != y), min(len(g), len(want)))
                    bad_rows.append((name, r["id"], pos, len(want), len(g)))
        total += len(rows)
        total_bad += bad
        lines.append(f"| `{name}` | {len(rows):,} | {bad:,} |")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    verdict = ("identical: the data/sft prompts are the original MIDI-LLM prompts" if not total_bad else
               "MISMATCH: rebuild S0 with MIDI-LLM's tokenizer")
    rep = ["# ① MIDI-LLM tokenizer vs data/sft prompts", "",
           f"Every prompt rebuilt as `tokenizer(SYSTEM + text + \" \")` + `[{MIDI_BOS}]` and compared id by id with "
           f"`input_ids[:n_prompt]` (built on the Mac with Meta's Llama 3.2 `tokenizer.json`, tokenizers 0.23.3). "
           f"{time.strftime('%Y-%m-%d %H:%M')}.", "",
           f"**{total:,} prompts, {total_bad:,} mismatches → {verdict}.**", "",
           "| dataset | prompts | mismatches |", "|---|---:|---:|", *lines, "", "## Tokenizer", ""]
    rep += [f"- {k}: `{v}`" for k, v in facts.items()]
    if bad_rows:
        tsv = out.with_name(out.stem + "_mismatches.tsv")
        tsv.write_text("dataset\tid\tfirst_diff\tlen_data\tlen_tokenizer\n"
                       + "".join("\t".join(map(str, b)) + "\n" for b in bad_rows))
        rep += ["", f"First mismatches (all in `{tsv.name}`):", ""] + [f"- {b}" for b in bad_rows[:20]]
    out.write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"[check] tokenizer: {total:,} prompts, {total_bad:,} mismatches ({verdict}); {time.time() - t0:.0f} s -> {out}")
    return 1 if total_bad else 0


def cmd_rest(a: argparse.Namespace) -> int:
    import hf_common as H  # needs torch; train/ is sys.path[0] when this file runs as a script
    from transformers import AutoTokenizer

    H.require_gpu()
    info = H.env_info()
    print(f"[check] {H.env_line(info)}")
    with Path(a.prompts).open(encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rows = rows[:a.limit] if a.limit else rows
    snap = H.resolve_model(a.model)
    tok = AutoTokenizer.from_pretrained(snap)
    prompts = [list(tok(SYSTEM + r["text"] + " ", padding=False)["input_ids"]) + [MIDI_BOS] for r in rows]
    model = H.load_model(a.model)
    results, gstats = H.generate(model, prompts, max_new_tokens=H.ORIG_MAX_TOKENS, sample=True,
                                 k=H.ORIG_N_OUTPUTS, temperature=H.ORIG_TEMPERATURE, top_p=H.ORIG_TOP_P, top_k=0,
                                 allow_eos=False, batch_seqs=a.batch_seqs, seed=a.seed,
                                 log=lambda s: print("[check]" + s))
    out_dir = Path(a.out_dir)
    gen_path = out_dir / "rest_probe_gen.jsonl"
    sftdata.write_jsonl(gen_path, sorted(({"id": rows[i]["id"], "sample": s, "gen_ids": g, "eos": e}
                                          for i, s, g, e in results), key=lambda r: (r["id"], r["sample"])))
    s = rest_stats(g for _, _, g, _ in results)
    verdict = rest_verdict(s)
    rep = ["# ② REST in the original MIDI-LLM's generations", "",
           f"{len(rows)} MidiCaps test-set captions (`{a.prompts}`) × {H.ORIG_N_OUTPUTS}; original batch defaults "
           f"(`generate_vllm.py`): temperature {H.ORIG_TEMPERATURE}, top-p {H.ORIG_TOP_P}, no top-k, "
           f"{H.ORIG_MAX_TOKENS} new tokens, only `ALLOWED_TOKEN_IDS` (no EOS); prompts from MIDI-LLM's tokenizer "
           f"(system prompt + caption + \" \" + 183282). Generation: {gstats}. Env: {H.env_line(info)}.", "",
           f"**Verdict: {verdict}.**", "", *TABLE_HEAD, *stats_table(gen_path.name, s), "",
           "AMT padding (`anticipation.ops.pad`) puts a REST triplet at every second without an event, so a "
           "padded model fills every onset gap > 1 s with REST and leaves no triplet gap > 1 s.", ""]
    (out_dir / "rest_probe.md").write_text("\n".join(rep), encoding="utf-8")
    print(f"[check] rest probe: {s['sequences']} seqs, {s['rest_triplets']:,} REST triplets in "
          f"{s['seqs_with_rest']} seqs; onset gaps > 1 s {s['note_gaps']:,}, with REST {s['note_gaps_with_rest']:,}; "
          f"triplet gaps > 1 s {s['triplet_gaps']:,} -> {verdict}")
    print(f"[check] wrote {gen_path}, {out_dir / 'rest_probe.md'}")
    return 0


def cmd_rest_stats(a: argparse.Namespace) -> int:
    rep = ["# REST statistics of generation files", "", f"`train/check_midillm.py rest-stats`, "
           f"{time.strftime('%Y-%m-%d %H:%M')}. Columns as in `rest_probe.md`.", "", *TABLE_HEAD]
    for f in a.gen:
        s = rest_stats(read_gen(Path(f)))
        rep += stats_table(Path(f).name, s)
        print(f"[check] {Path(f).name}: {s['rest_triplets']:,} REST triplets in {s['seqs_with_rest']}/{s['sequences']} "
              f"seqs; onset gaps > 1 s {s['note_gaps']:,} (with REST {s['note_gaps_with_rest']:,}) -> {rest_verdict(s)}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(rep) + "\n", encoding="utf-8")
    print(f"[check] wrote {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S1 confirmations about the original MIDI-LLM")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe-prompts", help="(Mac) MidiCaps captions for the REST probe")
    p.add_argument("--midicaps", default=str(ROOT / "data" / "raw" / "midicaps" / "train.json"))
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--all-splits", dest="test_only", action="store_false", help="also MidiCaps train rows")
    p.add_argument("--out", default=str(CHECK_DIR / "rest_probe_prompts.jsonl"))
    p = sub.add_parser("tokenizer", help="① MIDI-LLM tokenizer vs data/sft prompts")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--tokenizer-json", default=None, help="PATH or 'auto' (Meta's file in the HF cache): Mac self-test")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS))
    p.add_argument("--limit", type=int, default=0, help="first N rows per dataset")
    p.add_argument("--out", default=str(CHECK_DIR / "tokenizer_check.md"))
    p = sub.add_parser("rest", help="② REST in the original model's generations (GPU)")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--prompts", default=str(CHECK_DIR / "rest_probe_prompts.jsonl"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--batch-seqs", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default=str(CHECK_DIR))
    p = sub.add_parser("rest-stats", help="REST statistics of generation files")
    p.add_argument("--gen", nargs="+", required=True)
    p.add_argument("--out", default=str(CHECK_DIR / "rest_stats.md"))
    a = ap.parse_args(argv)
    return {"probe-prompts": cmd_probe_prompts, "tokenizer": cmd_tokenizer, "rest": cmd_rest,
            "rest-stats": cmd_rest_stats}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
