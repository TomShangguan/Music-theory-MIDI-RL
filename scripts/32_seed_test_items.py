"""Seed test (2026-12-04): does a real opening help a model keep its prompt's constraints, and can sft_v0 use
an opening written as text?  Builds the items; generation and scoring run on OSCAR
(train/jobs/seed_test_gen.sbatch, scripts/33_seed_test_score.py).

Three prompts per item, from the teammate's sft_v5 prompts (caption + constraint sentences):
  A  the prompt alone, as in the benchmark
  B  the prompt + " " + bar 1 of the real clip in sft_v0's training text (MT: 2-15 parts; L1: one part)
  C  the prompt, with bar 1's MIDI tokens after the AMT start token (gen_vllm.py's "prefix_tokens")
B and C carry the same notes: the opening bar of the file, i.e. its first bar with a pitched note among bars 1-4
of a 4/4 stretch that starts at tick 0 (many files open with an empty or drums-only bar), at an integer tempo
constant over the bar, the non-drum parts, quantized to 1/16 by the MT window rules
(scripts/12_make_windows_mt.py try_window: same checks and budgets), moved to time 0 and written to a .mid like
those windows (build_window_midi + verify_window), tokenized like the SFT targets (relabel.sftfmt.midi_ids, no
REST padding, no EOS). A bar with one part goes to the L1 text instead. "Bar 1" below means this bar.

Rows: lines of the prompts file with length 2046 (their constraints hold on the clip's first 2,046 tokens), not
the plain-caption combination, from files sft_v0 never trained on (L1/MT window files, test files included, and
the replay rows), one row per file. The rows are shuffled (--seed) and, per combination, taken in that order
until --n-per-combo pass the bar-1 rules; the reasons for the others are counted.

  nice -n 10 python scripts/32_seed_test_items.py --n-per-combo 134 --workers 4
  nice -n 10 python scripts/32_seed_test_items.py --n-per-combo 2 --out /tmp/x        # quick check

Outputs (--out, default data/seedtest):
  items.jsonl       one row per item: id, caption_id, location, combo, k, params, instruments, prompt, bar_text,
                    bar_format, template_id, bpm, bar_end_s, seed_tokens (AMT ids), n_seed_notes, programs,
                    n_prompt_{A,B,C}, sft_id, split
  gen_items.jsonl   gen_vllm.py input: <id>#A, <id>#B, <id>#C (C with "prefix_tokens")
  captions.jsonl    caption_id, stripped, instruments (by_time.py's --captions)
  bar1/<id>.mid     bar 1 as given to B and C
  build_report.md   counts, reject reasons, distributions
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_script(stem: str):
    spec = importlib.util.spec_from_file_location(f"_script_{stem}", ROOT / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _load_script("12_make_windows_mt")  # MT window rules; it loads 04_make_windows for meter / tempo

from relabel.mtfmt import N_TEMPLATES as MT_TEMPLATES, parts_to_text, text_to_parts  # noqa: E402
from relabel.sftfmt import LLAMA_VOCAB_SIZE, midi_ids, prompt_ids  # noqa: E402
from relabel.textfmt import N_TEMPLATES as L1_TEMPLATES, notes_to_text, text_to_notes  # noqa: E402
from relabel.tokens import find_tokenizer  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

RAW = ROOT / "data" / "raw" / "midicaps"
PROMPTS = ROOT / "sft_v5_prompts.jsonl"
OUT_TPQ = W.OUT_TPQ
MAX_START_BAR = 4         # the opening bar is the first bar with a pitched note among bars 1-4
MAX_NEW = 2046            # the benchmark's generation length
MAX_MODEL_LEN = 4096      # gen_vllm.py's default
TRAINED_ON = [ROOT / "data" / "index" / f for f in ("windows_l1_files.parquet", "windows_l1_files_test.parquet",
                                                     "windows_mt_files.parquet", "windows_mt_files_test.parquet")]
REPLAY = [ROOT / "data" / "sft" / f for f in ("replay_r10.jsonl", "replay_r20.jsonl")]
LAKH_RE = re.compile(r'"lakh_id"\s*:\s*"([0-9a-f]{32})"')

CFG: dict = {}


def stable_hash(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)


def pick_template(item_id: str, fmt: str) -> int:
    n = MT_TEMPLATES if fmt == "MT" else L1_TEMPLATES
    return stable_hash(f"seedtest/{fmt}/template:{item_id}") % n


def trained_files() -> set[str]:
    """lakh ids of every file sft_v0 saw: L1/MT window files (train/val and test) and the replay rows."""
    import pandas as pd

    ids: set[str] = set()
    for p in TRAINED_ON:
        ids |= set(pd.read_parquet(p, columns=["lakh_id"])["lakh_id"].astype(str))
    for p in REPLAY:
        with open(p, encoding="utf-8") as f:
            for line in f:
                m = LAKH_RE.search(line[:400])
                if m:
                    ids.add(m.group(1))
    return ids


def _init(cfg: dict) -> None:
    CFG.update(cfg)
    W.CFG["tok"] = CFG["tok"] = Tokenizer.from_file(cfg["tokenizer"])
    W.CFG["max_text_tokens"] = cfg["max_text_tokens"]


def first_music_bar(parts: dict, tpq: int, bars: list) -> tuple[int, int, int] | None:
    """(bar index from 0, start tick, stretch end) of the first bar that keeps a pitched note after 1/16
    quantization (an onset just before the next bar line rounds into that bar), among the first MAX_START_BAR bars
    of the 4/4 stretch that starts at tick 0; None if there is none."""
    bar_len = 4 * tpq
    for j, (b, _, stretch_end) in enumerate(bars[:MAX_START_BAR]):
        if b != j * bar_len:  # left the first 4/4 stretch
            return None
        raw, _ = W.raw_window_parts(parts, b, b + bar_len, tpq // 4)
        if not raw:
            continue
        try:
            if W.quantize_parts(raw, tpq, 1, OUT_TPQ):
                return j, b, stretch_end
        except ValueError:
            return j, b, stretch_end  # try_window reports it as quantize_error
    return None


def bar_one(path: Path, item_id: str):
    """((fmt, template_id, text, q, bpm, start_bar), None) or (None, reject reason): the opening bar of the file at
    ``path`` = its first bar with a pitched note (bars 1-MAX_START_BAR of a 4/4 stretch from tick 0), moved to
    time 0 like every training window."""
    try:
        score, tpq, parts, end_tick, _ = W.load_source(path)
    except Exception as ex:  # noqa: BLE001
        return None, f"load: {type(ex).__name__}"
    bars = W.meter_bar_starts(score, end_tick)
    if not bars or bars[0][0] != 0:
        return None, "not 4/4 from the start (no time signature, or 4/4 starts later)"
    pick = first_music_bar(parts, tpq, bars)
    if pick is None:
        return None, f"no pitched note in the first {MAX_START_BAR} bars"
    j, b, stretch_end = pick
    tsegs = W.tempo_map(score)
    why, info = W.try_window(parts, tpq, b, 1, stretch_end, [], tsegs)
    if why == "ok":
        q, bpm = info["q"], info["bpm"]
        tid = pick_template(item_id, "MT")
        text = parts_to_text(q, {"bpm": bpm, "n_bars": 1, "tpq": OUT_TPQ}, tid)
        return ("MT", tid, text, q, bpm, j + 1), None
    if why != "fewer_than_2_parts":
        return None, why
    # one part (or none): the L1 text, same budgets as the MT window
    e = b + 4 * tpq
    bpm = W.tempo_for(tsegs, b, e)[0]  # try_window got past its tempo check
    raw, _ = W.raw_window_parts(parts, b, e, tpq // 4)
    q = {p: [tuple(int(x) for x in n) for n in ns] for p, ns in W.quantize_parts(raw, tpq, 1, OUT_TPQ).items()}
    if not q:  # first_music_bar checked this; kept as a guard
        return None, "no pitched note left after quantization"
    (program, notes), = q.items()
    if len(notes) < W.MIN_NOTES:
        return None, "fewer_than_4_notes"
    if len(notes) > W.MAX_NOTES:
        return None, "midi_tokens"
    if max(d for _, _, d in notes) / OUT_TPQ * 60.0 / bpm >= W.MAX_NOTE_S:
        return None, "longnote"
    tid = pick_template(item_id, "L1")
    text = notes_to_text(notes, {"program": program, "bpm": bpm, "n_bars": 1, "tpq": OUT_TPQ}, tid)
    if sorted(tuple(x) for x in text_to_notes(text, OUT_TPQ)) != sorted(notes):
        return None, "text"
    if len(CFG["tok"].encode(text, add_special_tokens=False).ids) > CFG["max_text_tokens"]:
        return None, "text_tokens"
    return ("L1", tid, text, q, bpm, j + 1), None


def build_one(task):
    """(item, None) or (None, reject reason) for one prompts-file row."""
    row, out_dir = task
    item_id = f"st_{row['caption_id']}"
    got, why = bar_one(RAW / row["location"], item_id)
    if got is None:
        return None, why
    fmt, tid, text, q, bpm, start_bar = got
    if fmt == "MT" and {p: [tuple(n) for n in ns] for p, ns in text_to_parts(text, OUT_TPQ).items()} != q:
        return None, "text"
    path = Path(out_dir) / "bar1" / f"{item_id}.mid"
    try:
        W.build_window_midi(q, bpm).save(str(path))
        failed, n_midi = W.verify_window(path, q, bpm)
    except Exception as ex:  # noqa: BLE001  (e.g. an assert inside anticipation)
        failed, n_midi = f"error:{type(ex).__name__}", 0
    if failed:
        path.unlink(missing_ok=True)
        return None, f"verify: {failed}"
    seed = [x - LLAMA_VOCAB_SIZE for x in midi_ids(path)]
    n_notes = sum(len(v) for v in q.values())
    if len(seed) != 3 * n_notes:
        path.unlink(missing_ok=True)
        return None, "seed_tokens"
    tok = CFG["tok"]
    prompt_b = row["prompt"] + " " + text
    n_a, n_b = len(prompt_ids(row["prompt"], tok)), len(prompt_ids(prompt_b, tok))
    if max(n_b, n_a + len(seed)) + MAX_NEW > MAX_MODEL_LEN:
        path.unlink(missing_ok=True)
        return None, "prompt too long for max_model_len"
    item = {
        "id": item_id, "caption_id": row["caption_id"], "location": row["location"], "combo": row["combo"],
        "k": len(row["params"]), "params": row["params"], "instruments": row["instruments"],
        "prompt": row["prompt"], "bar_text": text, "bar_format": fmt, "template_id": tid, "bpm": int(bpm),
        "bar_end_s": round(4 * 60.0 / bpm, 4), "start_bar": start_bar, "seed_tokens": seed, "n_seed_notes": n_notes,
        "programs": sorted(int(p) for p in q), "n_prompt_A": n_a, "n_prompt_B": n_b, "n_prompt_C": n_a + len(seed),
        "sft_id": row["id"], "split": row["split"], "caption": row["caption"],
    }
    return item, None


def _q(xs, qs=(0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)) -> str:
    if not len(xs):
        return "-"
    v = np.quantile(np.asarray(xs, dtype=float), qs)
    return " / ".join(f"{x:g}" for x in np.round(v, 2))


def write_report(path: Path, items: list[dict], tried: Counter, passed: Counter, rejects: Counter, meta: dict):
    L = [f"# Seed test items ({time.strftime('%Y-%m-%d')})", "",
         f"Built by `scripts/32_seed_test_items.py` from `{meta['prompts']}` ({meta['rows']:,} rows with length "
         f"2046 and constraints; {meta['excluded']:,} of them dropped as files sft_v0 trained on). Seed {meta['seed']}, "
         f"{meta['n_per_combo']} per combination.", "",
         f"Items: {len(items):,}. Files tried: {sum(tried.values()):,}; passed the bar-1 rules: {sum(passed.values()):,} "
         f"({sum(passed.values()) / max(sum(tried.values()), 1):.1%}).", "",
         "## Per combination", "", "| combination | tried | passed | items |", "|---|---|---|---|"]
    n_by = Counter(it["combo"] for it in items)
    for c in sorted(tried):
        L.append(f"| {c} | {tried[c]} | {passed[c]} | {n_by[c]} |")
    L += ["", "## Reject reasons", "", "| reason | files |", "|---|---|"]
    L += [f"| {r} | {n} |" for r, n in rejects.most_common()]
    fmt = Counter(it["bar_format"] for it in items)
    L += ["", "## Bar 1", "",
          f"- format: MT (2-15 parts) {fmt['MT']}, L1 (one part) {fmt['L1']}",
          f"- which bar of the file: {dict(sorted(Counter(it['start_bar'] for it in items).items()))}",
          f"- parts (quantiles 0/5/25/50/75/95/100%): {_q([len(it['programs']) for it in items])}",
          f"- notes: {_q([it['n_seed_notes'] for it in items])}",
          f"- bpm: {_q([it['bpm'] for it in items])}",
          f"- bar length s: {_q([it['bar_end_s'] for it in items])}",
          f"- seed tokens (C): {_q([len(it['seed_tokens']) for it in items])}",
          f"- prompt ids A / B / C: {_q([it['n_prompt_A'] for it in items])} | {_q([it['n_prompt_B'] for it in items])}"
          f" | {_q([it['n_prompt_C'] for it in items])}",
          f"- split of the source rows: {dict(Counter(it['split'] for it in items))}"]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prompts", default=str(PROMPTS))
    ap.add_argument("--out", default=str(ROOT / "data" / "seedtest"))
    ap.add_argument("--n-per-combo", type=int, default=134)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tokenizer", default=find_tokenizer())
    ap.add_argument("--max-text-tokens", type=int, default=1500)  # 12_make_windows_mt.py's budget
    a = ap.parse_args()
    out = Path(a.out)
    (out / "bar1").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    exclude = trained_files()
    rows, n_rows = [], 0
    with open(a.prompts, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["length"] != 2046 or r["combo"] == "caption":
                continue
            n_rows += 1
            if r["caption_id"] not in exclude:
                rows.append(r)
    # one row per file (a few files have rows in two combinations), in a seeded random order
    rng = random.Random(a.seed)
    rows.sort(key=lambda r: r["id"])
    rng.shuffle(rows)
    seen: set[str] = set()
    by_combo: dict[str, list] = defaultdict(list)
    for r in rows:
        if r["caption_id"] not in seen:
            seen.add(r["caption_id"])
            by_combo[r["combo"]].append(r)
    print(f"{n_rows:,} rows with length 2046 and constraints; {n_rows - len(rows):,} from files sft_v0 trained on; "
          f"{len(seen):,} files; {len(by_combo)} combinations", flush=True)

    items, tried, passed, rejects = [], Counter(), Counter(), Counter()
    cfg = {"tokenizer": a.tokenizer, "max_text_tokens": a.max_text_tokens}
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for c in sorted(by_combo):
            cand, pos, got = by_combo[c], 0, []
            while len(got) < a.n_per_combo and pos < len(cand):
                chunk = cand[pos: pos + max(2 * (a.n_per_combo - len(got)), 8)]
                pos += len(chunk)
                for r, (it, why) in zip(chunk, pool.map(build_one, [(r, str(out)) for r in chunk], chunksize=2)):
                    tried[c] += 1
                    if it is None:
                        rejects[why] += 1
                    elif len(got) < a.n_per_combo:
                        passed[c] += 1
                        got.append(it)
                    else:  # passed, but the combination is full: keep the order rule, drop its file
                        passed[c] += 1
                        (out / "bar1" / f"{it['id']}.mid").unlink(missing_ok=True)
            if len(got) < a.n_per_combo:
                print(f"  {c}: only {len(got)} items", flush=True)
            items += got

    with open(out / "items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(out / "gen_items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"id": f"{it['id']}#A", "prompt": it["prompt"]}, ensure_ascii=False) + "\n")
            f.write(json.dumps({"id": f"{it['id']}#B", "prompt": it["prompt"] + " " + it["bar_text"]},
                               ensure_ascii=False) + "\n")
            f.write(json.dumps({"id": f"{it['id']}#C", "prompt": it["prompt"], "prefix_tokens": it["seed_tokens"]},
                               ensure_ascii=False) + "\n")
    with open(out / "captions.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"caption_id": it["caption_id"], "stripped": it["caption"],
                                "instruments": it["instruments"]}, ensure_ascii=False) + "\n")
    meta = {"prompts": Path(a.prompts).name, "rows": n_rows, "excluded": n_rows - len(rows), "seed": a.seed,
            "n_per_combo": a.n_per_combo}
    write_report(out / "build_report.md", items, tried, passed, rejects, meta)
    fmt = Counter(it["bar_format"] for it in items)
    print(f"{len(items):,} items ({fmt['MT']} MT, {fmt['L1']} L1) from {sum(tried.values()):,} files tried; "
          f"{(time.time() - t0) / 60:.1f} min -> {out}", flush=True)
    for r, n in rejects.most_common(8):
        print(f"  reject {n:5d}  {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
