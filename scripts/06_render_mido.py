"""T6: the L1 windows again, with the body written as a mido message list instead of bars/note names.

Input : data/out/l1_v0.jsonl (T5) and its window .mid files (data/windows/l1/, tpq 480, one track, 4/4,
        velocity 80); relabel/midofmt.py; the Llama 3.2 tokenizer.json (HF cache or --tokenizer).
Output: data/out/l1_mido_v0.jsonl         one line per L1 line, same order
        data/out/l1_mido_v0_review.md     5 samples (one per n_bars 1-4 + the longest text), L1 and mido side by side
        data/out/README.md                the "mido version" section (between markers; the rest is left alone)
(with --limit N: a seeded random sample of N lines, files named *_limitN.*, README untouched)

Per line:
  * text = the L1 line's template prefix (everything before "Bar 1:") + midi_to_mido_text(window .mid).
  * id, lakh_id, split, level, template_id, start_bar, n_bars, midi_path, n_midi_tokens, attrs: copied
    unchanged from the L1 line; new: format = "mido", text, n_text_tokens.
  * checks, as ASSERTIONS (a failure stops the run; nothing is written):
      - the L1 text has exactly one "Bar 1:" and its prefix has no "ticks_per_beat=";
      - message level: mido_text_to_midi(text) has the .mid's ticks_per_beat and exactly the kept messages
        (same str(), same order, same delta times);
      - note level, read by symusic from the original .mid and from the rebuilt file's bytes: notes (pitch,
        start, duration in ticks), tempos (tick, microseconds/beat), time signatures, program / is_drum per
        track and tpq all equal; header = tpq 480, one tempo == attrs.bpm, 4/4 only, program == attrs.program;
      - the L1 text decodes to the same notes: textfmt.text_to_notes(l1_text, 480) == the rebuilt notes,
        n_notes == attrs.n_notes, n_midi_tokens == 3 * n_notes;
      - Llama 3.2 tokens of the new text (no special tokens) <= --max-text-tokens (1800) and text + MIDI <= 2048;
      - after writing: line count, ids, order, split, template_id, midi_path and attrs equal the L1 file.
    Every failure goes to logs/06_failures*.tsv, exit code 1.

Usage:
  nice -n 10 python scripts/06_render_mido.py --limit 200      # dev
  nice -n 10 python scripts/06_render_mido.py                  # all lines
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import mido
import pandas as pd
import symusic
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel.midofmt import (  # noqa: E402
    KEPT_META,
    TPB_PREFIX,
    kept_messages,
    midi_to_bytes,
    midi_to_mido_text,
    mido_text_to_midi,
)
from relabel.textfmt import text_to_notes  # noqa: E402
from relabel.tokens import find_tokenizer  # noqa: E402

L1_JSONL = ROOT / "data" / "out" / "l1_v0.jsonl"
OUT_DIR = ROOT / "data" / "out"
LOG_DIR = ROOT / "logs"
README = OUT_DIR / "README.md"

NAME = "l1_mido_v0"
FORMAT = "mido"
BODY_MARK = "Bar 1:"
TPQ = 480
MAX_TOTAL_TOKENS = 2048
COPIED = ("id", "lakh_id", "split", "level", "template_id", "start_bar", "n_bars", "midi_path",
          "n_midi_tokens", "attrs")
SAME_AS_L1 = ("id", "lakh_id", "split", "template_id", "midi_path", "attrs")  # acceptance: identical
README_BEGIN = "<!-- BEGIN l1_mido_v0 (written by scripts/06_render_mido.py) -->"
README_END = "<!-- END l1_mido_v0 -->"


# --------------------------------------------------------------------------- one line

def score_view(sc: symusic.Score) -> dict:
    """What 'the same MIDI' means here: tpq, tempos, time signatures, and per track program/drum/notes."""
    return {
        "tpq": int(sc.ticks_per_quarter),
        "tempos": [(int(t.time), int(t.mspq)) for t in sc.tempos],
        "time_sigs": [(int(t.time), int(t.numerator), int(t.denominator)) for t in sc.time_signatures],
        "tracks": [(int(t.program), bool(t.is_drum),
                    sorted((int(n.pitch), int(n.time), int(n.duration)) for n in t.notes))
                   for t in sc.tracks],
    }


def render_line(l1: dict) -> tuple[dict | None, list[tuple[str, str]], dict]:
    """(record without n_text_tokens, [(check, detail)], info for the statistics) for one L1 line."""
    fails: list[tuple[str, str]] = []
    info: dict = {}
    l1_text = l1["text"]
    if l1_text.count(BODY_MARK) != 1:
        return None, [("l1_prefix", f"{l1_text.count(BODY_MARK)} x {BODY_MARK!r} in the L1 text")], info
    prefix = l1_text[: l1_text.index(BODY_MARK)]
    if TPB_PREFIX in prefix:
        return None, [("l1_prefix", f"prefix contains {TPB_PREFIX!r}")], info

    path = ROOT / l1["midi_path"]
    orig = mido.MidiFile(path)
    body = midi_to_mido_text(orig)
    text = prefix + body
    back = mido_text_to_midi(text)

    # message level
    kept = kept_messages(orig.tracks[0])
    if back.ticks_per_beat != orig.ticks_per_beat:
        fails.append(("tpb", f"{back.ticks_per_beat} != {orig.ticks_per_beat}"))
    a, b = [str(m) for m in back.tracks[0]], [str(m) for m in kept]
    if a != b:
        k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        fails.append(("messages", f"{len(a)} vs {len(b)} messages; first difference at {k}"))
    dropped = [m for m in orig.tracks[0] if m.is_meta and m.type not in KEPT_META]
    info["dropped"] = Counter(m.type for m in dropped)
    info["dropped_nonfinal"] = sum(1 for i, m in enumerate(orig.tracks[0])
                                   if m.is_meta and m.type not in KEPT_META and i != len(orig.tracks[0]) - 1)
    info["note_off_style"] = Counter("note_on_v0" if m.type == "note_on" and m.velocity == 0 else m.type
                                     for m in kept if m.type in ("note_on", "note_off"))
    info["n_lines"] = len(body.split("\n"))
    # byte-identical once the original final end_of_track is put back (informational, not asserted)
    tail = orig.tracks[0][-1]
    if tail.type == "end_of_track":
        trk = mido.MidiTrack(list(back.tracks[0]) + [tail])
        info["bytes_identical"] = midi_to_bytes(mido.MidiFile(type=orig.type, ticks_per_beat=back.ticks_per_beat,
                                                              tracks=[trk])) == path.read_bytes()

    # note level (symusic on both files)
    v0 = score_view(symusic.Score(str(path)))
    v1 = score_view(symusic.Score.from_midi(midi_to_bytes(back)))
    for k in v0:
        if v0[k] != v1[k]:
            fails.append((f"symusic_{k}", "rebuilt file differs from the window .mid"))
    at = l1["attrs"]
    trks = [t for t in v1["tracks"] if t[2]]
    tempo_ok = len(v1["tempos"]) == 1 and abs(mido.tempo2bpm(v1["tempos"][0][1]) - at["bpm"]) < 1e-3
    if (v1["tpq"] != TPQ or not tempo_ok or [t[1:] for t in v1["time_sigs"]] != [(4, 4)]
            or len(trks) != 1 or trks[0][:2] != (at["program"], False)):
        fails.append(("header", json.dumps({k: v1[k] for k in ("tpq", "tempos", "time_sigs")}
                                           | {"tracks": [t[:2] for t in v1["tracks"]]})))
    notes = sorted(((p, s, d) for p, s, d in (trks[0][2] if trks else [])), key=lambda x: (x[1], x[0], x[2]))
    l1_notes = [tuple(x) for x in text_to_notes(l1_text, TPQ)]
    if l1_notes != notes:
        fails.append(("vs_l1_text", f"L1 text gives {len(l1_notes)} notes, mido text {len(notes)}; "
                                    f"{len(set(l1_notes) ^ set(notes))} differ"))
    if len(notes) != at["n_notes"] or l1["n_midi_tokens"] != 3 * len(notes):
        fails.append(("n_notes", f"{len(notes)} notes; attrs {at['n_notes']}; n_midi_tokens {l1['n_midi_tokens']}"))

    rec = {k: l1[k] for k in COPIED}
    rec = {"id": rec["id"], "lakh_id": rec["lakh_id"], "split": rec["split"], "level": rec["level"],
           "format": FORMAT, "template_id": rec["template_id"], "start_bar": rec["start_bar"],
           "n_bars": rec["n_bars"], "text": text, "midi_path": rec["midi_path"], "n_text_tokens": None,
           "n_midi_tokens": rec["n_midi_tokens"], "attrs": rec["attrs"]}
    return rec, fails, info


# --------------------------------------------------------------------------- reports

QS = (0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1)


def qtable(cols: dict[str, pd.Series]) -> str:
    L = ["| | " + " | ".join("min" if q == 0 else "max" if q == 1 else f"q{round(q * 100)}" for q in QS) + " |",
         "|---|" + "---|" * len(QS)]
    for name, s in cols.items():
        L.append(f"| {name} | " + " | ".join(f"{v:,.4g}" if abs(v) < 10 else f"{v:,.0f}"
                                              for v in s.quantile(list(QS))) + " |")
    return "\n".join(L)


def stats_frame(records: list[dict], l1_by_id: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame({
        "id": [r["id"] for r in records],
        "split": [r["split"] for r in records],
        "n_bars": [r["n_bars"] for r in records],
        "n_notes": [r["attrs"]["n_notes"] for r in records],
        "mido": [r["n_text_tokens"] for r in records],
        "l1": [l1_by_id[r["id"]]["n_text_tokens"] for r in records],
        "midi": [r["n_midi_tokens"] for r in records],
    }).assign(total=lambda d: d.mido + d.midi, ratio=lambda d: d.mido / d.l1)


def write_review(path: Path, records: list[dict], l1_by_id: dict[str, dict], df: pd.DataFrame, seed: int) -> list[str]:
    rng = random.Random(seed)
    ids: list[str] = []
    for nb in (1, 2, 3, 4):
        pool = sorted(df[df.n_bars == nb].id)
        if pool:
            ids.append(rng.choice(pool))
    longest = df.sort_values(["mido", "id"], ascending=[False, True]).id.iloc[0]
    if longest not in ids:
        ids.append(longest)
    by_id = {r["id"]: r for r in records}
    L = [f"# {NAME} review ({len(ids)} samples)", "",
         f"Seeded random (seed {seed}): one window per `n_bars` = 1, 2, 3, 4, plus the line with the longest mido text. "
         "Each sample shows the L1 text and the mido text for **the same** window `.mid`; paths are relative to `CSCI2470/`.", "",
         "How to read the mido body: line 1 is `ticks_per_beat=480` (480 ticks = 1 beat = a quarter note; a 4/4 bar = 1,920 ticks); "
         "then one mido message per line in file order; `time` is the delta in ticks from the previous message. "
         "Onset of a note = sum of all `time` values up to its `note_on`; duration = sum from its `note_on` to the matching `note_off`. "
         "`set_tempo` is in microseconds per beat (`tempo=500000` = 120 BPM).", "",
         "All samples passed the script's assertions (mido text -> MIDI == window `.mid`, and both texts decode to the same notes). "
         "Tick the box after checking by eye that, e.g., the first few notes of the L1 text match the first `note_on`s.", ""]
    for k, wid in enumerate(ids, 1):
        r, l1 = by_id[wid], l1_by_id[wid]
        at = r["attrs"]
        L += [f"## M{k:02d} `{wid}`", "",
              f"- [ ] checked — split `{r['split']}`, template {r['template_id']}, {r['n_bars']} bar(s), "
              f"{at['instrument']} (program {at['program']}), {at['bpm']} BPM, {at['n_notes']} notes, "
              f"win_quant {at['win_quant']}",
              f"- `.mid`: `{r['midi_path']}`",
              f"- tokens: mido **{r['n_text_tokens']}** vs L1 {l1['n_text_tokens']} "
              f"(x{r['n_text_tokens'] / l1['n_text_tokens']:.2f}); MIDI {r['n_midi_tokens']}", "",
              "L1 text:", "", "```text", l1["text"], "```", "",
              "mido text:", "", "```text", r["text"], "```", ""]
    path.write_text("\n".join(L), encoding="utf-8")
    return ids


def readme_section(df: pd.DataFrame, records: list[dict], info: dict) -> str:
    ex = min((r for r in records if r["n_bars"] == 1), key=lambda r: (r["attrs"]["n_notes"], r["id"]))
    ex_lines = ex["text"].split("\n")
    n = len(df)
    tr, va = (df.split == "train").sum(), (df.split == "val").sum()
    med = df.groupby("n_bars")[["mido", "l1"]].median()
    L = [README_BEGIN, "", "## mido version (`l1_mido_v0.jsonl`)", "",
         f"`data/out/l1_mido_v0.jsonl`: the **same {n:,} windows** ({tr:,} train / {va:,} val) and the same target `.mid` "
         "files as `l1_v0.jsonl`, with the note body written as a [mido](https://mido.readthedocs.io/) message list instead of "
         "bars and note names. Made to compare the two text formats on identical MIDI in fine-tuning. "
         f"Generated {info['date']} by `scripts/06_render_mido.py` (library `relabel/midofmt.py`, tests `tests/test_midofmt.py`).", "",
         "### Text", "",
         "`text` = the L1 line's template prefix (everything before `Bar 1:`, unchanged, including its trailing space) + the mido body:", "",
         "- line 1: `ticks_per_beat=480`;",
         "- then one message per line, in track order, as mido's own `str(msg)`: plain messages like "
         "`note_on channel=0 note=48 velocity=80 time=720` (parsed back with `mido.Message.from_str`); of the meta messages only "
         "`time_signature` and `set_tempo`, also as mido prints them (`MetaMessage('set_tempo', tempo=500000, time=0)`); "
         "`end_of_track` and any other meta are dropped;",
         "- `time` = delta ticks from the previous message, exactly as in the file; note-offs are written as the file has them "
         f"(all {info['note_off'].get('note_off', 0):,} here are `note_off velocity=80`; `note_on velocity=0` would be kept as is);",
         "- lines are joined with `\\n` (a JSON `\\n` in the file). No other text after the body.", "",
         f"Example (`{ex['id']}`, template {ex['template_id']}, 1 bar, {ex['attrs']['n_notes']} notes):", "", "```text", *ex_lines, "```", "",
         "Every window has the same 4-line head (`ticks_per_beat`, `time_signature` 4/4, `set_tempo`, `program_change`), "
         "then one `note_on` and one `note_off` line per note (body = 4 + 2 x n_notes lines; "
         f"{df.n_notes.min()}-{df.n_notes.max()} notes -> {4 + 2 * df.n_notes.min()}-{4 + 2 * df.n_notes.max()} lines).", "",
         "Parse: `relabel.midofmt.mido_text_to_midi(text)` (full prompt or bare body) -> `mido.MidiFile` (type 1, one track). "
         "Strict by default: every line must be exactly what `str(msg)` prints, `time` a non-negative integer; "
         "`strict=False` accepts what `mido.Message.from_str` accepts (for model output). Malformed text raises `ValueError`. "
         "v0 is single-track (no track separator yet).", "",
         "### Fields", "",
         "Same as `l1_v0.jsonl` and in the same order, plus `format` after `level`:", "",
         "- identical to the L1 line with the same `id`: `id`, `lakh_id`, `split`, `level` (`\"L1\"`), `template_id`, `start_bar`, "
         "`n_bars`, `midi_path`, `n_midi_tokens`, `attrs` (lines are in the same order, so line *i* of both files is the same window);",
         "- new: `format` = `\"mido\"` (the L1 file has no `format` field = bar/note text), `text`, "
         "`n_text_tokens` (Llama 3.2 tokens of `text`, no special tokens, <= 1,800).", "",
         "### Checks (all assertions, 0 failures)", "",
         "Per line: `mido_text_to_midi(text)` has exactly the window `.mid`'s messages (except the dropped `end_of_track`) and "
         "ticks_per_beat; read by symusic, the rebuilt file and the `.mid` have the same notes (pitch, start, duration in ticks), "
         "tempo, 4/4 time signature, program and tpq; the L1 text of the same window decodes (`textfmt.text_to_notes`) to the same "
         f"notes. After writing: {n:,} lines, ids, order, split, template_id, midi_path and attrs equal `l1_v0.jsonl`. "
         f"Putting the original `end_of_track` back gives a byte-identical `.mid` for {info['bytes_identical']:,} / {n:,} windows.", "",
         "### Token statistics (Llama 3.2, no special tokens)", "",
         qtable({"mido text": df.mido, "L1 text (same windows)": df.l1, "mido / L1": df.ratio,
                 "mido text + MIDI": df.total}), "",
         "Median mido / L1 tokens by `n_bars`: " + ", ".join(
             f"{b} bar{'s' if b > 1 else ''} {med.loc[b, 'mido']:.0f} / {med.loc[b, 'l1']:.0f}" for b in med.index) + ". "
         f"About {info['tok_per_note']:.1f} tokens per note "
         f"(slope of a least-squares fit of mido tokens on n_notes; the fixed head costs ~{info['tok_head']:.0f}). "
         f"Max text + MIDI = {df.total.max():,} (budget 2,048); no line exceeds the 1,800 text budget, none dropped.", "",
         "### Notes", "",
         "- The target MIDI is identical to L1's, so everything in *Known limitations* above (1/16 quantization, `win_quant`, "
         "no dynamics, single track) applies unchanged.",
         "- The mido body carries information the L1 text leaves implicit (channel, velocity 80, note-off velocity, tempo in "
         "microseconds, MIDI clocks per click): a model has to reproduce it exactly but gains nothing musically from it.",
         "- Absolute positions are not written: a note's onset is a running sum of deltas, so one wrong `time` shifts every later "
         "message (the L1 format restarts at every bar).", "",
         "Reproduce (after `05_render_l1.py`; rewrites this section only):", "", "```bash",
         "nice -n 10 python scripts/06_render_mido.py", "```", "", README_END]
    return "\n".join(L)


def update_readme(section: str) -> str:
    old = README.read_text(encoding="utf-8")
    if README_BEGIN in old:
        i, j = old.index(README_BEGIN), old.index(README_END) + len(README_END)
        new = old[:i] + section + old[j:]
        how = "replaced"
    else:
        new = old.rstrip("\n") + "\n\n" + section + "\n"
        how = "appended"
    README.write_text(new, encoding="utf-8")
    return how


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description="T6: render the L1 windows as mido text")
    ap.add_argument("--limit", type=int, default=0, help="dev run on a seeded random sample of N lines")
    ap.add_argument("--seed", type=int, default=0, help="for --limit and the review sample")
    ap.add_argument("--tokenizer", default=None, help="Llama 3.2 tokenizer.json (default: HF cache)")
    ap.add_argument("--max-text-tokens", type=int, default=1800)
    a = ap.parse_args()
    a.tokenizer = a.tokenizer or find_tokenizer()
    if not a.tokenizer or not Path(a.tokenizer).exists():
        sys.exit("[06] Llama 3.2 tokenizer.json not found; pass --tokenizer PATH")
    t0 = time.time()
    sfx = f"_limit{a.limit}" if a.limit else ""

    with L1_JSONL.open(encoding="utf-8") as fh:
        l1_all = [json.loads(line) for line in fh]
    n_l1 = len(l1_all)
    if a.limit:
        keep = sorted(random.Random(a.seed).sample(range(n_l1), min(a.limit, n_l1)))
        l1 = [l1_all[i] for i in keep]
    else:
        l1 = l1_all
    l1_by_id = {r["id"]: r for r in l1}
    print(f"[06] {len(l1):,} lines from {L1_JSONL.relative_to(ROOT)} ({n_l1:,}); tokenizer {a.tokenizer}", flush=True)

    records: list[dict] = []
    fails: list[tuple[str, str, str]] = []
    agg = {"dropped": Counter(), "note_off": Counter(), "dropped_nonfinal": 0, "bytes_identical": 0, "lines": []}
    every = max(len(l1) // 5, 1)
    for i, r in enumerate(l1, 1):
        try:
            rec, f, info = render_line(r)
        except Exception as ex:  # noqa: BLE001  -- reported, never swallowed
            rec, f, info = None, [("error", f"{type(ex).__name__}: {ex}")], {}
        fails += [(r["id"], c, d) for c, d in f]
        if rec is not None:
            records.append(rec)
            agg["dropped"] += info["dropped"]
            agg["note_off"] += info["note_off_style"]
            agg["dropped_nonfinal"] += info["dropped_nonfinal"]
            agg["bytes_identical"] += int(info.get("bytes_identical", False))
            agg["lines"].append(info["n_lines"])
        if i % every == 0 or i == len(l1):
            print(f"[06] {i:,}/{len(l1):,} rendered  failures={len(fails)}  {time.time() - t0:.0f}s", flush=True)

    tok = Tokenizer.from_file(a.tokenizer)
    enc = tok.encode_batch([rec["text"] for rec in records], add_special_tokens=False)
    for rec, e in zip(records, enc):
        rec["n_text_tokens"] = n_tok = len(e.ids)
        if n_tok > a.max_text_tokens:
            fails.append((rec["id"], "text_tokens", f"{n_tok} > {a.max_text_tokens}"))
        if n_tok + rec["n_midi_tokens"] > MAX_TOTAL_TOKENS:
            fails.append((rec["id"], "total_tokens", f"{n_tok} + {rec['n_midi_tokens']} > {MAX_TOTAL_TOKENS}"))

    if fails:
        fpath = LOG_DIR / f"06_failures{sfx}.tsv"
        with fpath.open("w", encoding="utf-8") as fh:
            fh.write("id\tcheck\tdetail\n")
            fh.writelines(f"{w}\t{c}\t{d}\n" for w, c, d in fails)
        print(f"[06] ASSERTION FAILURES: {len(fails)} in {len({w for w, _, _ in fails})} lines -> "
              f"{fpath.relative_to(ROOT)}; by check {dict(Counter(c for _, c, _ in fails))}")
        print("[06] nothing written to data/out/")
        return 1
    assert len(records) == len(l1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl = OUT_DIR / f"{NAME}{sfx}.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")

    # read the file back and check the acceptance criteria against the L1 file itself
    with jsonl.open(encoding="utf-8") as fh:
        back = [json.loads(line) for line in fh]
    assert len(back) == len(l1), (len(back), len(l1))
    for b, r in zip(back, l1):
        assert all(b[k] == r[k] for k in SAME_AS_L1 + ("level", "start_bar", "n_bars", "n_midi_tokens")), b["id"]
        assert b["format"] == FORMAT and b["text"] != r["text"]
        assert list(b) == list(r)[:4] + ["format"] + list(r)[4:], b["id"]
    tr = {b["lakh_id"] for b in back if b["split"] == "train"}
    va = {b["lakh_id"] for b in back if b["split"] == "val"}
    assert not (tr & va) and len({b["id"] for b in back}) == len(back)

    df = stats_frame(records, l1_by_id)
    fit = df.mido.cov(df.n_notes) / df.n_notes.var()
    agg.update(tok_per_note=fit, tok_head=(df.mido - fit * df.n_notes).mean(), date=time.strftime("%Y-%m-%d"))
    review = OUT_DIR / f"{NAME}{sfx}_review.md"
    ids = write_review(review, records, l1_by_id, df, a.seed)
    how = update_readme(readme_section(df, records, agg)) if not a.limit else "untouched (--limit)"

    q = df.mido.quantile([0, .05, .25, .5, .75, .95, .99, 1]).round().astype(int).tolist()
    print(f"[06] wrote {jsonl.relative_to(ROOT)} ({len(back):,} lines), {review.name} ({len(ids)} samples); README {how}")
    print(f"[06] assertion failures: 0; ids/order/split/template_id/midi_path/attrs == L1: yes; "
          f"lakh_ids in both splits: {len(tr & va)}")
    print(f"[06] train {(df.split == 'train').sum():,} / val {(df.split == 'val').sum():,}")
    print(f"[06] mido text tokens min/q5/q25/q50/q75/q95/q99/max = {'/'.join(map(str, q))}; mean {df.mido.mean():.0f}")
    print(f"[06] L1 text tokens (same lines) q50={df.l1.median():.0f} max={df.l1.max()}; mido/L1 ratio "
          f"q50={df.ratio.median():.2f} (min {df.ratio.min():.2f}, max {df.ratio.max():.2f})")
    print(f"[06] ~{fit:.2f} tokens per note + ~{agg['tok_head']:.0f} fixed; text+MIDI max {df.total.max()} "
          f"(budget {MAX_TOTAL_TOKENS}); over {a.max_text_tokens}: {(df.mido > a.max_text_tokens).sum()}")
    print(f"[06] body lines q50={pd.Series(agg['lines']).median():.0f} max={max(agg['lines'])}; dropped meta "
          f"{dict(agg['dropped'])} (non-final: {agg['dropped_nonfinal']}); note-offs {dict(agg['note_off'])}")
    print(f"[06] byte-identical .mid after putting end_of_track back: {agg['bytes_identical']:,}/{len(records):,}")
    print(f"[06] done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
