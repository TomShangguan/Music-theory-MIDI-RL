#!/usr/bin/env python
"""Full-data SFT (2026-12-06): do the val / test windows have exact duplicates among the training rows?

Lakh holds several files (md5s) of one song, and the split is by file, so another file of a val / test song can be in
train; with 22x the training files this gets likelier than in v0. For every val and test window (L1 / MT, the windows
both sft_v0 and the full-data runs are scored on) this checks two kinds of exact duplicate in the train rows of v0
(l1_v0_rest / mt_v0_rest) and of the full data (l1_all_rest / mt_all_rest):
  target - the same answer token ids (input_ids after the prompt: the same notes at the same tempo);
  body   - the same note text after "Bar 1:" (data/out texts; the same notes and rhythm at any tempo; L1 bodies have
           no instrument, MT bodies name the GM program of every part).
Writes data/sft/full_data_dups.md (counts) and data/sft/full_data_dups.json ({split: {level: {window id: [flags]}}},
flags from: v0_target, v0_body, all_target, all_body) so the scores can be split by it.

  python scripts/40_full_data_dups.py           # OSCAR, midi-data env (reads ~2 GB of jsonl)
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SFT, OUT = ROOT / "data" / "sft", ROOT / "data" / "out"
SETS = {"v0": ("v0", "v0"), "all": ("all", "all")}  # train set -> (token file tag, text file tag)
EVAL = {"val": {"l1": ("l1_v0_rest", "l1_v0"), "mt": ("mt_v0_rest", "mt_v0")},
        "test": {"l1": ("l1_test_rest", "l1_test"), "mt": ("mt_test_rest", "mt_test")}}


def digest(x) -> bytes:
    return hashlib.sha1(json.dumps(x, separators=(",", ":")).encode()).digest()


def body(text: str) -> str:
    i = text.find("Bar 1:")
    if i < 0:
        raise ValueError(f"no 'Bar 1:' in {text[:80]!r}")
    return text[i:]


def target_hashes(path: Path, split: str) -> dict[str, bytes]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["split"] == split:
                out[r["id"]] = digest(r["input_ids"][r["n_prompt"]:])
    return out


def body_hashes(path: Path, split: str) -> dict[str, bytes]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["split"] == split:
                out[r["id"]] = digest(body(r["text"]))
    return out


def main() -> int:
    t0 = time.time()
    train: dict[tuple[str, str, str], set[bytes]] = {}  # (set, level, kind) -> hashes
    for name, (tok_tag, txt_tag) in SETS.items():
        for lv in ("l1", "mt"):
            train[(name, lv, "target")] = set(target_hashes(SFT / f"{lv}_{tok_tag}_rest.jsonl", "train").values())
            train[(name, lv, "body")] = set(body_hashes(OUT / f"{lv}_{txt_tag}.jsonl", "train").values())
            print(f"[40] {name} {lv}: {len(train[(name, lv, 'target')]):,} distinct train targets, "
                  f"{len(train[(name, lv, 'body')]):,} distinct bodies [{time.time() - t0:.0f} s]", flush=True)
    flags: dict = {}
    L = ["# Val / test windows with an exact duplicate in the training rows", "",
         f"`scripts/40_full_data_dups.py` ({time.strftime('%Y-%m-%d')}). Lakh holds several files of one song and the "
         "split is by file, so another file of a val / test song can be in train. **target** = the same answer token ids "
         "(same notes, same tempo); **body** = the same note text after `Bar 1:` (same notes and rhythm, any tempo; "
         "L1 bodies carry no instrument). v0 train = `l1_v0_rest` / `mt_v0_rest` train rows (5,000 files); full train = "
         "`l1_all_rest` / `mt_all_rest` train rows (111,079 files). Ids per window: `data/sft/full_data_dups.json`.", "",
         "| windows | n | v0 train: target | v0 train: body | full train: target | full train: body |",
         "|---|---:|---:|---:|---:|---:|"]
    for split, levels in EVAL.items():
        flags[split] = {}
        for lv, (tok_name, txt_name) in levels.items():
            tg = target_hashes(SFT / f"{tok_name}.jsonl", split)
            bd = body_hashes(OUT / f"{txt_name}.jsonl", split)
            if set(tg) != set(bd):
                sys.exit(f"[40] {split} {lv}: token and text files have different ids")
            f = {}
            for i in sorted(tg):
                f[i] = [k for k, hit in (("v0_target", tg[i] in train[("v0", lv, "target")]),
                                         ("v0_body", bd[i] in train[("v0", lv, "body")]),
                                         ("all_target", tg[i] in train[("all", lv, "target")]),
                                         ("all_body", bd[i] in train[("all", lv, "body")])) if hit]
            flags[split][lv] = f
            c = Counter(k for v in f.values() for k in v)
            n = len(f)
            L.append(f"| {lv.upper()} {split} | {n} | " + " | ".join(
                f"{c[k]} ({c[k] / n:.1%})" for k in ("v0_target", "v0_body", "all_target", "all_body")) + " |")
    L += ["", f"({time.time() - t0:.0f} s)", ""]
    (SFT / "full_data_dups.md").write_text("\n".join(L), encoding="utf-8")
    (SFT / "full_data_dups.json").write_text(json.dumps(flags, indent=1), encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
