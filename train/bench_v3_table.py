"""Benchmark v3 side by side: the main numbers of several models' reports in one table.

  python3 train/bench_v3_table.py original=v3_original sft_v0=v3_sft_v0_r10_step1383 ... \\
      [--scores runs/bench_v3/scores] [--out runs/bench_v3/scores/compare.md] [--bench bench]

NAME=TAG: a column name and the tag of the reports train/bench_v3_score.sh wrote into --scores (<tag>.json from
bench/v0/by_time.py, <tag>_range.txt, <tag>_range_respond.txt, <tag>_instruments.txt), in column order. The
"(x)" next to a rate is its chance level as the reports give it ("other": the same sample checked against
another item's value). Two things the reports do not give are counted here from each model's outputs (the file
named in <tag>.json), with the teammate's parser (bench/v0/reward.py, imported read only, no .pyc written):
  span    the pitch span (highest - lowest) of each restricted instrument that plays (at least 8 notes) in the
          sample cut at 20 s, on the range prompts; with the requested width of the window ranges, to tell
          following a range from playing narrowly
  drums   samples with drum notes, and the drums' share of all notes, over the whole samples
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

STOP = 20.0
INSTS = ("piano", "acoustic guitar", "electric guitar", "bass")
FAMS = ("key", "range", "polyphony", "intervals")


def pct(x):
    return f"{100 * x:.1f}"


def numbers(text):
    return [float(x) for x in re.findall(r"-?\d+\.\d+|nan", text)]


def range_report(path):
    """{key: (samples, [play, met, other] at 20 s)} for the 'any' row and per instrument (all kinds)."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(1|2|3 or more|any)\s+(\d+)\s+(.*%)$", line)
        if m:
            out[m[1]] = (int(m[2]), numbers(m[3])[3:6])
        for inst in INSTS + ("all",):
            m = re.match(rf"^{inst}\s+(window|floor|ceiling|all)\s+(\d+)\s+(.*%)$", line)
            if m:
                out[(inst, m[1])] = (int(m[2]), numbers(m[3])[3:6])
    return out


def respond(path):
    """{(wording, kind): [parts, play, met, other, share, other share, r low, r high]}."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(seen|held out|all)\s+(window|floor|ceiling|any)\s+(\d+)\s+(.*)$", line)
        if m:
            out[(m[1], m[2])] = [int(m[3])] + numbers(m[4])
    return out


def instruments(path):
    """[all play, other, share playing, extra] at 20 s for captions naming any number of instruments."""
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\s*any\s+(\d+)\s+(.*)$", line)
        if m:
            return int(m[1]), numbers(m[2])[4:8]
    raise SystemExit(f"no 'any' row in {path}")


def from_outputs(R, out_path, range_items):
    """Spans of the restricted parts that play at STOP s (range prompts), the requested window widths, and drums."""
    spans, widths, narrow, drum_samples, drum_notes, notes, n = [], [], [], 0, 0, 0, 0
    drum_lo = R.NOTE_OFFSET + 128 * 128
    for line in open(out_path, encoding="utf-8"):
        o = json.loads(line)
        t = o["tokens"]
        n += 1
        k = sum(drum_lo <= x < R.REST for x in t)
        drum_samples += k > 0
        drum_notes += k
        notes += sum(R.NOTE_OFFSET <= x < R.REST for x in t)
        it = range_items.get(o["id"])
        if it is None:
            continue
        v = it["params"]["range"]
        tk = t[:R.stop_index(t, STOP)[0]]
        if not R.score(tk, {"params": {"range": v}, "window_s": None})["gate"]:
            continue
        parts = R.parse_parts(tk)
        for p in v["parts"]:
            pitches = [x.pitch for prog in p["programs"] for x in parts.get(prog, ())]
            if len(pitches) < R.MIN_INSTRUMENT_NOTES:
                continue
            span = max(pitches) - min(pitches)
            spans.append(span)
            if p["kind"] == "window":
                w = R.v1.parse_pitch(p["high"]) - R.v1.parse_pitch(p["low"])
                widths.append(w)
                narrow.append(span < w / 2)
    return {"span": statistics.median(spans), "width": statistics.median(widths), "narrow": sum(narrow) / len(narrow),
            "parts": len(spans), "drum_samples": drum_samples / n, "drum_share": drum_notes / notes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="NAME=TAG")
    ap.add_argument("--scores", default="runs/bench_v3/scores")
    ap.add_argument("--out")
    ap.add_argument("--bench", default="bench")
    a = ap.parse_args()
    scores = Path(a.scores)
    sys.dont_write_bytecode = True                       # the bench code is read only
    sys.path.insert(0, str(Path(a.bench) / "v0"))
    import reward as R                                   # noqa: E402
    range_items = {it["id"]: it for it in R.load_jsonl(Path(a.bench) / "v3" / "main_range.jsonl")
                   if "parts" in it["params"].get("range", {})}

    cols = []
    for spec in a.models:
        name, tag = spec.split("=", 1)
        bt = json.loads((scores / f"{tag}.json").read_text(encoding="utf-8"))
        cols.append({"name": name, "tag": tag, "bt": bt, "range": range_report(scores / f"{tag}_range.txt"),
                     "respond": respond(scores / f"{tag}_range_respond.txt"),
                     "inst": instruments(scores / f"{tag}_instruments.txt"),
                     "out": from_outputs(R, bt["outputs"][0], range_items)})
        print(f"{name}: {bt['samples']} samples ({tag})")

    rows = []

    def row(label, f):
        rows.append(f"| {label} | " + " | ".join(f(c) for c in cols) + " |")

    def section(title):
        rows.append(f"| **{title}** |" + " |" * len(cols))

    st = lambda c, s: c["bt"]["stops"][s]
    section(f"All 15,000 prompts: rate (chance)")
    row("gate passed at 20 s", lambda c: pct(st(c, "20")["gate"]))
    row("pitched notes by 20 s (median)", lambda c: f"{st(c, '20')['pitched_median']:.0f}")
    for s in ("10", "20", "30", "full"):
        row(f"all constraints met, {s if s == 'full' else s + ' s'}",
            lambda c, s=s: f"{pct(st(c, s)['pass'])} ({pct(st(c, s)['pass_shuffled'])})")
    for k in ("1", "2", "3", "4"):
        row(f"all met at 20 s, {k} constraint{'s' if k != '1' else ''}",
            lambda c, k=k: f"{pct(st(c, '20')['by_k'][k])} ({pct(st(c, '20')['by_k_shuffled'][k])})")
    for f in FAMS:
        row(f"{f} met at 20 s", lambda c, f=f: f"{pct(st(c, '20')['type'][f]['pass'])} ({pct(st(c, '20')['type'][f]['shuffled'])})")
    row("polyphony met at 20 s, limit 1 / 4 / 8 asked",
        lambda c: " / ".join(pct(st(c, "20")["polyphony_max"][m]) for m in ("1", "4", "8")))
    section("8,000 range prompts, at 20 s")
    row("all restricted instruments play", lambda c: f"{c['range']['any'][1][0]:.1f}")
    row("range met, whole prompt", lambda c: f"{c['range']['any'][1][1]:.1f} ({c['range']['any'][1][2]:.1f})")
    for key, lab in (("1", "1 instrument"), ("2", "2 instruments"), ("3 or more", "3+ instruments")):
        row(f"range met, {lab}", lambda c, key=key: f"{c['range'][key][1][1]:.1f} ({c['range'][key][1][2]:.1f})")
    for inst in INSTS:
        row(f"{inst}: plays / its range met", lambda c, inst=inst: f"{c['range'][(inst, 'all')][1][0]:.1f} / "
                                                                  f"{c['range'][(inst, 'all')][1][1]:.1f} ({c['range'][(inst, 'all')][1][2]:.1f})")
    section("Does a playing restricted part follow its range? (20 s; chance: same instrument and kind)")
    for g in ("all", "held out"):
        r = lambda c, g=g: c["respond"][(g, "any")]
        lab = "all wordings" if g == "all" else "held-out wording"
        row(f"{lab}: met, of parts that play", lambda c, r=r: f"{r(c)[2]:.1f} ({r(c)[3]:.1f})")
        row(f"{lab}: notes inside the range", lambda c, r=r: f"{r(c)[4]:.1f} ({r(c)[5]:.1f})")
        row(f"{lab}: r(low bound, lowest note)", lambda c, r=r: f"{r(c)[6]:+.2f}")
        row(f"{lab}: r(high bound, highest note)", lambda c, r=r: f"{r(c)[7]:+.2f}")
    for kind, lab, cols_r in (("window", "r(low, lowest) / r(high, highest)", (6, 7)),
                              ("floor", "r(low bound, lowest note)", (6,)), ("ceiling", "r(high bound, highest note)", (7,))):
        r = lambda c, kind=kind: c["respond"][("all", kind)]
        row(f"{kind} ranges: met, of parts that play", lambda c, r=r: f"{r(c)[2]:.1f} ({r(c)[3]:.1f})")
        row(f"{kind} ranges: {lab}", lambda c, r=r, cols_r=cols_r: " / ".join(f"{r(c)[j]:+.2f}" for j in cols_r))
    row("span of a playing restricted part, semitones (median)", lambda c: f"{c['out']['span']:.0f}")
    row("window parts spanning under half the window", lambda c: pct(c["out"]["narrow"]))
    section("Instrument following, captions that name instruments (20 s)")
    row("all named instruments play", lambda c: f"{c['inst'][1][0]:.1f} ({c['inst'][1][1]:.1f})")
    row("share of named instruments that play", lambda c: f"{c['inst'][1][2]:.1f}")
    row("instruments playing without being named (mean)", lambda c: f"{c['inst'][1][3]:.2f}")
    section("Drums (whole samples)")
    row("samples with drum notes", lambda c: pct(c["out"]["drum_samples"]))
    row("drums' share of all notes", lambda c: pct(c["out"]["drum_share"]))

    width = statistics.median(c["out"]["width"] for c in cols)
    text = "\n".join([
        f"# Benchmark v3: {', '.join(c['name'] for c in cols)}",
        "",
        "Scored with the teammate's benchmark-v3 scorer (bench/v0/by_time.py, bench/v3/range_report.py, "
        "range_respond.py, instrument_report.py; train/bench_v3_score.sh). Each model: one sample per prompt, "
        "2,046 tokens, seed 0, no time stop; every sample scored as if generation had stopped at 10, 20 or 30 s. "
        "Rates in %; in brackets the chance level: the same sample checked against another prompt's value of the "
        "same type (for a range: another prompt's range for the same instrument, of any kind; in the section on "
        "playing parts, of the same instrument and kind). r: correlation of a requested bound with the part's "
        "lowest or highest note, each relative to its instrument's mean (range_respond.py). The requested window "
        f"ranges are {width:.0f} semitones wide (median).",
        "",
        "| | " + " | ".join(c["name"] for c in cols) + " |",
        "|---|" + "---:|" * len(cols),
        *rows,
        "",
        "Tags: " + ", ".join(f"{c['name']} = {c['tag']}" for c in cols) + f" (reports in {a.scores}/).",
    ])
    out = Path(a.out or scores / "compare.md")
    out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
