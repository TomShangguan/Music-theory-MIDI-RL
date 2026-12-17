"""Data plumbing for MIDI-LLM SFT training and generation (PLAN.md "SFT 规范"; task S1). Pure Python, no torch:
the OSCAR scripts in ``train/`` turn these lists into tensors, and the Mac tests check them as they are.

Rows are lines of ``data/sft/<name>.jsonl`` (S0): ``id, lakh_id, split, level, format, n_bars, bpm, win_quant,
n_notes, programs, input_ids, n_prompt`` -- ``input_ids`` = prompt (``n_prompt`` ids, ending with MIDI_BOS) +
MIDI tokens + EOS.

* ``load_rows``: read + filter (split, ids, ``win_quant``, limit), file order kept.
* ``pad_right``: training batches -- right padding with PAD (128009, as the original), attention 0 and labels
  ``IGNORE_INDEX`` on the padding; labels = ``sftfmt.labels_for`` (prompt ignored, MIDI tokens + EOS count).
* ``pad_left`` / ``split_generation``: batched generation -- prompts padded on the left; the generated part of
  an output row is cut after its first EOS (the trainer-style PAD fill after EOS is checked and dropped).
* ``shuffled_length_batches``: the training batch order -- rows of similar length per batch, batches in random
  order (since the S2 review; ``length_batches`` sorts generation batches longest first).
* ``passes``: S5d -- one optimizer step's rows cut into forward passes by their own lengths (a token budget and a
  label-token budget per pass) instead of a fixed micro-batch sized for the longest row of the whole data.
* ``ALLOWED_TOKEN_IDS`` / ``allowed_ids``: the original's allowed set (``midi_llm/utils.py``: AMT ids
  0..55025 shifted by 128,256 -- events, REST, anticipated controls, SEPARATOR), plus EOS for our runs.
* Names of generation files (``gen_<name>_<tag>_<mode>.jsonl``, read by ``scripts/21_eval_sft.py``).
* Prompt-only rows (``PROMPT_ONLY_LEVELS``, S5b): level ``CAP`` = a MidiCaps caption in the original prompt
  (``input_ids`` = the prompt, ``n_prompt == len(input_ids)``), for generation only; ``filler_ids`` is what
  ``train/generate.py --dry-run`` writes for them (there is no target).
* No-EOS rows (``NO_EOS_LEVELS``, S5c): level ``REPLAY`` = a MidiCaps caption in the original prompt + the opening
  of its own MIDI file (``relabel/capeval.replay_row``), trained like the others (prompt ignored, MIDI tokens count)
  but without the EOS, as the original model's own training sequences.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from relabel.sftfmt import BOS, EOS, IGNORE_INDEX, LLAMA_VOCAB_SIZE, MAX_LEN, MIDI_BOS, PAD, labels_for

__all__ = [
    "AMT_GPT2_BOS_ID",
    "ALLOWED_TOKEN_IDS",
    "L1_MAX_NEW_TOKENS",
    "PROMPT_ONLY_LEVELS",
    "NO_EOS_LEVELS",
    "allowed_ids",
    "read_ids",
    "load_rows",
    "triplet_problem",
    "check_row",
    "pad_right",
    "pad_left",
    "split_generation",
    "max_new_tokens_for",
    "filler_ids",
    "length_batches",
    "batch_plan",
    "shuffled_length_batches",
    "padded_width",
    "passes",
    "micro_batch_for",
    "steps_per_epoch",
    "data_tag",
    "gen_filename",
    "ckpt_label",
    "write_jsonl",
]

AMT_GPT2_BOS_ID = 55_026  # anticipation's AUTOREGRESS; the original's name
# midi_llm/utils.py: list(range(LLAMA_VOCAB_SIZE, LLAMA_VOCAB_SIZE + AMT_GPT2_BOS_ID)); generate_vllm.py passes it
# as SamplingParams(allowed_token_ids=...). A range here (same members, cheap membership tests).
ALLOWED_TOKEN_IDS = range(LLAMA_VOCAB_SIZE, LLAMA_VOCAB_SIZE + AMT_GPT2_BOS_ID)
L1_MAX_NEW_TOKENS = 300  # PLAN 评测: L1 targets are <= 145 label tokens
PROMPT_ONLY_LEVELS = frozenset({"CAP"})  # S5b: caption prompts without a target (generation only)
NO_EOS_LEVELS = frozenset({"REPLAY"})  # S5c: caption -> the file's opening MIDI tokens, no EOS (the original never stops)
# anticipation.vocab block ends, spelled out as in filler_ids (no anticipation import here; tests check them):
# time 0..9,999 (10 ms steps, < 100 s), duration 10,000..10,999, note 11,000..27,511, REST 27,512
_TIME_END, _DUR_END, _REST = 10_000, 11_000, 27_512

assert MIDI_BOS == LLAMA_VOCAB_SIZE + AMT_GPT2_BOS_ID and MIDI_BOS not in ALLOWED_TOKEN_IDS


def allowed_ids(eos: bool = True) -> list[int]:
    """Ids the model may generate: the original's ``ALLOWED_TOKEN_IDS`` (+ EOS unless ``eos=False``)."""
    return list(ALLOWED_TOKEN_IDS) + ([EOS] if eos else [])


# --------------------------------------------------------------------------- reading


def read_ids(path: str | os.PathLike) -> set[str]:
    """Ids from a ``.jsonl`` file (the ``id`` of every line, e.g. another data/sft file) or a text file
    (one id per line; blank lines and ``#`` comments ignored)."""
    p = Path(path)
    ids: set[str] = set()
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            if p.suffix == ".jsonl":
                if line.strip():
                    ids.add(json.loads(line)["id"])
            else:
                s = line.split("#", 1)[0].strip()
                if s:
                    ids.add(s)
    if not ids:
        raise ValueError(f"no ids in {p}")
    return ids


def triplet_problem(target: Sequence[int]) -> str | None:
    """Why ``target`` (MIDI-LLM ids after the prompt) is not whole (time, duration, note|REST) event triplets in
    time order, or None: every triplet's ids in anticipation's time / duration / note-or-REST blocks (+ 128,256),
    times never going back. Anticipated controls, SEPARATOR, EOS and text ids are all outside these blocks."""
    if not target or len(target) % 3:
        return f"{len(target)} label ids are not whole triplets"
    v = LLAMA_VOCAB_SIZE
    prev = 0
    for k in range(0, len(target), 3):
        t, d, x = target[k] - v, target[k + 1] - v, target[k + 2] - v
        if not (0 <= t < _TIME_END and _TIME_END <= d < _DUR_END and _DUR_END <= x <= _REST):
            return f"triplet {k // 3} is not (time, duration, note|REST): {target[k:k + 3]}"
        if t < prev:
            return f"triplet {k // 3} goes back in time ({prev} -> {t}, 10 ms)"
        prev = t
    return None


def check_row(r: Mapping) -> None:
    """ValueError unless ``r`` is a well-formed SFT row: 0 < n_prompt < len <= MAX_LEN, the prompt ends with
    MIDI_BOS and the sequence with EOS. A prompt-only row (level in ``PROMPT_ONLY_LEVELS``) is the prompt alone:
    BOS ... MIDI_BOS, n_prompt == len, with room for at least one triplet under MAX_LEN. A no-EOS row (level in
    ``NO_EOS_LEVELS``, S5c replay) is BOS ... MIDI_BOS, then whole event triplets in time order (``triplet_problem``)
    up to MAX_LEN, and no EOS anywhere."""
    ids, n = r["input_ids"], r["n_prompt"]
    if r.get("level") in PROMPT_ONLY_LEVELS:
        if not (0 < n == len(ids) <= MAX_LEN - 3) or ids[0] != BOS or ids[-1] != MIDI_BOS:
            raise ValueError(f"{r.get('id')}: a {r['level']} row is a prompt only ({BOS} ... {MIDI_BOS}, "
                             f"n_prompt == len <= {MAX_LEN - 3}): n_prompt={n}, len={len(ids)}")
        return
    if r.get("level") in NO_EOS_LEVELS:
        if not (0 < n < len(ids) <= MAX_LEN) or ids[0] != BOS or ids[n - 1] != MIDI_BOS:
            raise ValueError(f"{r.get('id')}: a {r['level']} row is {BOS} ... {MIDI_BOS} + MIDI triplets, at most "
                             f"{MAX_LEN} ids: n_prompt={n}, len={len(ids)}")
        bad = triplet_problem(ids[n:])
        if bad or EOS in ids:
            raise ValueError(f"{r.get('id')}: a {r['level']} row has no EOS and whole event triplets after the "
                             f"prompt: {bad or 'EOS found'}")
        return
    if not (0 < n < len(ids) <= MAX_LEN):
        raise ValueError(f"{r.get('id')}: n_prompt={n}, len={len(ids)} (max {MAX_LEN})")
    if ids[n - 1] != MIDI_BOS or ids[-1] != EOS:
        raise ValueError(f"{r.get('id')}: prompt must end with {MIDI_BOS} and the sequence with {EOS}")


def load_rows(path: str | os.PathLike, *, split: str | None = None, ids: Iterable[str] | None = None,
              min_win_quant: float | None = None, limit: int = 0) -> list[dict]:
    """Rows of a data/sft token file in file order, filtered.

    ``split``: keep this split only; ``ids``: keep these ids only; ``min_win_quant``: keep ``win_quant >= x``
    (rows whose ``win_quant`` is null are dropped); ``limit``: first N rows after filtering (0 = all).
    Every kept row passes ``check_row``; duplicate ids -> ValueError.
    """
    keep = set(ids) if ids is not None else None
    out: list[dict] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if split is not None and r["split"] != split:
                continue
            if keep is not None and r["id"] not in keep:
                continue
            if min_win_quant is not None and (r["win_quant"] is None or r["win_quant"] < min_win_quant):
                continue
            if r["id"] in seen:
                raise ValueError(f"duplicate id {r['id']} in {path}")
            seen.add(r["id"])
            check_row(r)
            out.append(r)
            if limit and len(out) >= limit:
                break
    return out


# --------------------------------------------------------------------------- batches


def pad_right(examples: Sequence[Mapping], pad_id: int = PAD, multiple_of: int = 8) -> dict[str, list[list[int]]]:
    """Training batch from ``{"input_ids", "n_prompt"}`` examples: ``input_ids``, ``attention_mask``, ``labels``
    padded on the right to the longest example (rounded up to ``multiple_of``); padding has attention 0 and
    label ``IGNORE_INDEX``; labels = ``sftfmt.labels_for`` (prompt ignored, MIDI tokens and EOS count)."""
    if not examples:
        raise ValueError("empty batch")
    n = max(len(e["input_ids"]) for e in examples)
    if multiple_of > 1:
        n = -(-n // multiple_of) * multiple_of
    ids, mask, labels = [], [], []
    for e in examples:
        x = [int(t) for t in e["input_ids"]]
        k = n - len(x)
        ids.append(x + [pad_id] * k)
        mask.append([1] * len(x) + [0] * k)
        labels.append(labels_for(x, int(e["n_prompt"])) + [IGNORE_INDEX] * k)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def pad_left(seqs: Sequence[Sequence[int]], pad_id: int = PAD) -> tuple[list[list[int]], list[list[int]]]:
    """Prompts padded on the left to the longest (decoder-only batched generation): ``(input_ids, attention_mask)``."""
    if not seqs:
        raise ValueError("empty batch")
    n = max(len(s) for s in seqs)
    ids = [[pad_id] * (n - len(s)) + [int(t) for t in s] for s in seqs]
    mask = [[0] * (n - len(s)) + [1] * len(s) for s in seqs]
    return ids, mask


def split_generation(new_ids: Iterable[int], eos: int = EOS, pad: int = PAD) -> tuple[list[int], bool]:
    """``(gen_ids, ended)`` from the generated part of one output row.

    ``gen_ids`` runs up to and including the first EOS (``ended`` = an EOS was produced); everything after it must
    be PAD (transformers fills finished rows with ``pad_token_id``) and is dropped. A PAD anywhere else cannot come
    from the model (it is not an allowed id) -> ValueError.
    """
    ids = [int(x) for x in new_ids]
    ended = eos in ids
    if ended:
        k = ids.index(eos)
        if any(x != pad for x in ids[k + 1:]):
            raise ValueError("ids other than PAD after EOS")
        ids = ids[:k + 1]
    if pad in ids:
        raise ValueError("PAD inside the generated ids")
    return ids, ended


def max_new_tokens_for(level: str, prompt_len: int, max_len: int = MAX_LEN) -> int:
    """PLAN 评测: L1 -> 300 new tokens; MT and CAP (S5b captions) -> up to a total of ``max_len`` (2048). Never past
    ``max_len``, and always whole (time, duration, note) triplets, so a generation cut by the cap (the original model
    never stops) ends with a complete triplet instead of a ``bad_triplet`` (the original's own cap is 2046 = 682 x 3)."""
    room = max_len - prompt_len
    n = min(L1_MAX_NEW_TOKENS, room) if level == "L1" else room
    n -= n % 3
    if n < 3:
        raise ValueError(f"prompt of {prompt_len} ids leaves no room for a triplet under {max_len}")
    return n


FILLER_STEP = 10  # 10 ms units: one filler note every 0.1 s


def filler_ids(n_tokens: int) -> list[int]:
    """``n_tokens // 3`` well-formed notes for a dry run on prompt-only rows (no target to copy): piano C4 (program
    0, pitch 60) every 0.1 s, each 0.1 s long -- known answers for the metrics (10 notes/s, one instrument, pitch
    range 0, no REST, no drums). Raw anticipation offsets (time 0.., duration 10_000.., note 11_000..) + 128,256."""
    time_offset, dur_offset, note_offset = 0, 10_000, 11_000  # anticipation.vocab TIME/DUR/NOTE_OFFSET
    if n_tokens // 3 * FILLER_STEP >= 10_000:  # anticipation MAX_TIME (100 s)
        raise ValueError(f"{n_tokens} filler tokens run past anticipation's 100 s")
    out: list[int] = []
    for j in range(n_tokens // 3):
        out += [time_offset + FILLER_STEP * j, dur_offset + FILLER_STEP, note_offset + 60]
    return [LLAMA_VOCAB_SIZE + x for x in out]


def length_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Indices sorted by length, longest first (ties by index), cut into batches of ``batch_size``."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1: {batch_size}")
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]


def batch_plan(prompt_lens: Sequence[int], per_batch: int,
               max_new: Callable[[int], int]) -> list[tuple[list[int], int]]:
    """Generation batches as ``train/hf_common.generate`` forms them: ``(prompt indices, new-token cap)`` --
    ``length_batches`` (longest prompts first) and ``max_new`` of the batch's padded length (its longest prompt)."""
    return [(idx, max_new(max(prompt_lens[i] for i in idx))) for idx in length_batches(prompt_lens, per_batch)]


def shuffled_length_batches(lengths: Sequence[int], batch_size: int, seed: int, mega: int = 50) -> list[list[int]]:
    """One epoch of training batches: rows of similar length together, the batches in random order.

    The rows are shuffled (``random.Random(seed)``) and cut into megabatches of ``mega * batch_size`` rows; each
    megabatch is sorted by length (longest first, ties by index) and cut into batches of ``batch_size`` rows --
    little padding, as with transformers' ``group_by_length`` -- and then the order of all full batches is shuffled.
    transformers keeps each megabatch in sorted order, so every ``mega`` steps ran from the longest rows to the
    shortest: the S2 review found the model pulled towards the current length (``l1_full``: loss 2.24 on the longest
    batches of steps 51-60 against 1.38 on those of steps 1-10) and every epoch ending right after the shortest rows
    (epoch-1 generations too short). The full batch holding the longest row goes first (an out-of-memory error shows
    at step 1); the one batch with fewer than ``batch_size`` rows (the end of the last megabatch, if any) goes last,
    so that every full batch stays one optimizer step under gradient accumulation.
    """
    if batch_size < 1 or mega < 1:
        raise ValueError(f"batch_size and mega must be >= 1: {batch_size}, {mega}")
    rng = random.Random(seed)
    order = list(range(len(lengths)))
    rng.shuffle(order)
    size = mega * batch_size
    full: list[list[int]] = []
    short: list[list[int]] = []
    for i in range(0, len(order), size):
        part = sorted(order[i:i + size], key=lambda j: (-lengths[j], j))
        for k in range(0, len(part), batch_size):
            (full if len(part) - k >= batch_size else short).append(part[k:k + batch_size])
    rng.shuffle(full)
    if full:
        top = max(range(len(full)), key=lambda b: (lengths[full[b][0]], -b))  # [0] = a batch's longest row
        full.insert(0, full.pop(top))
    return full + short


def padded_width(n: int, multiple_of: int = 8) -> int:
    """Width of a batch whose longest row has ``n`` ids, as ``pad_right`` pads it (up to a multiple of 8)."""
    return -(-n // multiple_of) * multiple_of if multiple_of > 1 else n


def passes(lengths: Sequence[int], labels: Sequence[int], max_tokens: int, max_labels: int,
           multiple_of: int = 8) -> list[tuple[int, int, int]]:
    """Forward passes over the rows of one optimizer step (S5d): ``[(start, end, width)]``, consecutive rows
    ``start:end`` padded to ``width``.

    Rows are taken in order while the pass stays within ``max_tokens`` (rows x padded width) and ``max_labels``
    (summed label tokens, i.e. positions that go through the 183K-wide lm_head); a row over a budget on its own
    gets a pass of its own. The step's loss stays the mean over all its label tokens (each pass adds its summed
    loss / the step's label count), so how a step is cut changes memory and speed, not the result. Training steps
    come length-sorted (``shuffled_length_batches``: longest first), so the first row sets a pass's width.
    ``pad_right(rows[start:end])`` equals the first ``width`` columns of rows ``start:end`` of ``pad_right(rows)``.
    """
    if max_tokens < 1 or max_labels < 1:
        raise ValueError(f"budgets must be >= 1: {max_tokens}, {max_labels}")
    if len(lengths) != len(labels):
        raise ValueError("one label count per row")
    out: list[tuple[int, int, int]] = []
    start, width, n_lab = 0, 0, 0
    for i, (n, k) in enumerate(zip(lengths, labels)):
        w = max(width, padded_width(n, multiple_of))
        if i > start and ((i + 1 - start) * w > max_tokens or n_lab + k > max_labels):
            out.append((start, i, width))
            start, w, n_lab = i, padded_width(n, multiple_of), 0
        width, n_lab = w, n_lab + k
    if len(lengths) > start:
        out.append((start, len(lengths), width))
    return out


def micro_batch_for(max_len: int, budget: int = 10_000, cap: int = 16) -> int:
    """Default per-step batch: the largest power of two <= ``cap`` with ``micro x max_len <= budget`` tokens
    (L1 bars 561 -> 16; l1_mido 1,699 / MT 1,987 / mt_mido 1,990 -> 4); at least 1."""
    m = 1
    while m * 2 <= cap and m * 2 * max_len <= budget:
        m *= 2
    return m


def steps_per_epoch(n_rows: int, micro_batch: int, grad_accum: int) -> int:
    """Optimizer steps per epoch as transformers 4.57 counts them: ceil(ceil(n / micro) / accum)."""
    n_micro = -(-n_rows // micro_batch)
    return max(-(-n_micro // grad_accum), 1)


# --------------------------------------------------------------------------- names and files


def data_tag(path: str | os.PathLike) -> str:
    """Short dataset tag for file names: l1_v0 -> l1, mt_v0 -> mt, l1_mido_v0 -> l1mido, mt_mido_v0 -> mtmido."""
    stem = Path(path).stem
    if stem.endswith("_v0"):
        stem = stem[:-3]
    return stem.replace("_", "")


def gen_filename(name: str, tag: str, mode: str) -> str:
    """``gen_<name>_<tag>_<mode>.jsonl``: name = base / ep<k> / step<n>; tag = ``data_tag``; mode = greedy / sample.
    ``--gen 'gen_*_l1_*'`` then picks the l1_v0 files of a run and nothing of l1_mido_v0."""
    for part in (name, tag, mode):
        if not part or "_" in part or "/" in part:
            raise ValueError(f"file name parts must be non-empty, without '_' or '/': {(name, tag, mode)}")
    return f"gen_{name}_{tag}_{mode}.jsonl"


def ckpt_label(state: Mapping) -> str:
    """Name of a Trainer checkpoint (its ``trainer_state.json``): ``ep<k>`` at the end of epoch k, else ``step<n>``."""
    ep = float(state.get("epoch") or 0.0)
    k = round(ep)
    if k >= 1 and abs(ep - k) < 1e-6:
        return f"ep{k}"
    return f"step{int(state['global_step'])}"


def write_jsonl(path: str | os.PathLike, records: Iterable[Mapping]) -> int:
    """Write compact JSON lines (via a temporary file, then rename); returns the number of lines."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
            n += 1
    os.replace(tmp, p)
    return n
