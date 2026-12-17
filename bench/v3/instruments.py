"""Benchmark v3, instrument following: which instruments a caption names and which a sample plays.

  python bench/v3/instruments.py table --captions CAPTIONS.jsonl [MORE.jsonl ...] [--out instrument_table.json]

MidiCaps gives every caption `instrument_numbers_sorted` (the file's programs, most prominent first, 128 =
drums) and `instrument_summary` (the names of the first five distinct ones). Its names are categories: several
programs share one name ("Piano", "Electric Bass"). `table` recovers the program -> name table from the
captions themselves and checks that it rebuilds every caption's summary from its numbers.

Used by instrument_report.py (the instrument score) and meant for building SFT data:
  load_table()      {name: (programs)}
  named(caption)    the names a caption lists, in order
  counts(tokens)    {program: notes played}, drums under 128
  playing(counts, table, min_notes)   the names with at least min_notes notes
"""

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "v0"))
import reward as R  # noqa: E402

TABLE = HERE / "instrument_table.json"
MIN_NOTES = R.MIN_INSTRUMENT_NOTES      # 8: an instrument "plays" from this many notes on
DRUMS = R.DRUMS


def as_list(x):
    return ast.literal_eval(x) if isinstance(x, str) else list(x or [])


def named(cap):
    """The instrument names a caption lists (MidiCaps' instrument_summary), in order, without repeats."""
    return list(dict.fromkeys(as_list(cap.get("instrument_summary") or cap.get("instruments"))))


def rebuild(numbers, name_of):
    """The summary MidiCaps would give for these program numbers under a program -> name table."""
    out = []
    for p in numbers:
        n = name_of.get(p)
        if n is None:
            return None
        if n not in out:
            out.append(n)
    return out[:5]


def build_table(paths):
    """Program -> name by votes. The first number always carries the first name; a later number carries the
    next unused name when every number before it is already known. Repeated until no new program is settled."""
    recs = []
    for path in paths:
        for line in open(path, encoding="utf-8"):
            c = json.loads(line)
            nums, names = as_list(c.get("instrument_numbers_sorted")), named(c)
            if nums and names:
                recs.append((nums, names))
    name_of = {}
    while True:
        votes = defaultdict(Counter)
        for nums, names in recs:
            used = []
            for p in nums:
                if p in name_of:
                    if name_of[p] not in used:
                        used.append(name_of[p])
                    continue
                if len(used) < len(names) and len(used) < 5:
                    votes[p][names[len(used)]] += 1
                break                                           # everything after an unknown program is unsure
        new = {p: v.most_common(1)[0][0] for p, v in votes.items()}
        if not new:
            break
        name_of.update(new)
    ok = n = 0
    for nums, names in recs:
        n += 1
        ok += rebuild(nums, name_of) == names
    table = defaultdict(list)
    for p, name in sorted(name_of.items()):
        table[name].append(p)
    return dict(table), {"captions": n, "rebuilt": ok, "programs": len(name_of), "names": len(table)}


def load_table(path=TABLE):
    return {name: tuple(progs) for name, progs in json.loads(Path(path).read_text(encoding="utf-8"))["table"].items()}


def counts(tokens):
    """{program: notes}, drums under 128. Same token walk as reward.parse_parts, with the drums kept."""
    n, seen, i = Counter(), set(), 0
    while i + 3 <= len(tokens):
        t, d, nt = tokens[i:i + 3]
        if not (R.TIME_OFFSET <= t < R.DUR_OFFSET and R.DUR_OFFSET <= d < R.NOTE_OFFSET and R.NOTE_OFFSET <= nt <= R.REST):
            i += 1
            continue
        i += 3
        if nt == R.REST or (t, nt) in seen:
            continue
        seen.add((t, nt))
        n[(nt - R.NOTE_OFFSET) // 128] += 1
    return n


def playing(cnt, table, min_notes=MIN_NOTES):
    """The names whose programs together play at least min_notes notes."""
    return {name for name, progs in table.items() if sum(cnt.get(p, 0) for p in progs) >= min_notes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["table"])
    ap.add_argument("--captions", nargs="+", required=True)
    ap.add_argument("--out", default=str(TABLE))
    a = ap.parse_args()
    table, info = build_table(a.captions)
    Path(a.out).write_text(json.dumps({"source": [Path(p).name for p in a.captions], **info, "table": table}, indent=1), encoding="utf-8")
    print(f"{info['programs']} programs under {info['names']} names from {info['captions']} captions; "
          f"the table rebuilds the instrument list of {info['rebuilt']} of them ({100 * info['rebuilt'] / info['captions']:.2f}%)")
    shared = {name: progs for name, progs in table.items() if len(progs) > 1}
    print("names that stand for several programs: " + "; ".join(f"{k} {v}" for k, v in shared.items()))
    print(f"programs without a name: {sorted(set(range(129)) - {p for ps in table.values() for p in ps})}")


if __name__ == "__main__":
    main()
