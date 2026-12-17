"""Study for a per-instrument range constraint (plan stage, 2026-12-02; nothing here is part of the benchmark yet).

  python bench/v0/inst_range_probe.py real SFT.jsonl --max_rows 40000 --out REAL.json      (on Oscar, real clips)
  python bench/v0/inst_range_probe.py table --real REAL.json --pool OUT.jsonl [OUT.jsonl ...]
                                            --items bench/v0/main.jsonl --captions CAPTIONS.jsonl

Everything is measured on the first 30 s (reward.stop_index) and on parts with at least 8 notes.
"real" reads the full-length, unedited rows of an SFT set (real clips) and stores, per instrument group, the
histogram of pitches and each part's lowest and highest pitch.
"table" proposes the windows and measures them:
  home     the playable range, clipped to the 2nd..98th percentile of the group's notes in real clips
  width    W .. W + 7 semitones, W = max(12, the --width_q quantile (default the median) of a real part's full
           span); never wider than home
  window   every [a, a + width] inside home, all equally likely
  real fit share of real parts that fit at least one window / that fit a window drawn at random
  chance   share of the model's parts that fit a window drawn at random (the prompt ignored)
  floor / ceiling   one-sided limits ("stays at or above X" / "at or below X"). A floor is drawn between the
           70th and 95th percentile of the lowest pitch of real parts, a ceiling between the 5th and 30th
           percentile of their highest pitch, so that 5-30% of real parts meet each one; at least an octave of home
           must remain. Shown: the values, then real fit / chance as above
  named    share of benchmark items whose caption names the group (MidiCaps' instrument_summary); played = of
           those, the share of the model's samples in which the group plays at least 8 notes in the first 30 s
"""
import argparse
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reward as R  # noqa: E402

MIN_NOTES = 8
STOP_S = 30
# group: (GM programs, playable low, playable high), sounding MIDI numbers (60 = C4)
# The programs of a group are the ones MidiCaps' caption names stand for (CAPTION_NAMES): "Piano" is 0, 1, 4 and 5,
# "Electric Guitar" 26 and 28, "Electric Bass" 33 and 34, and so on (counted on the test captions, 2026-12-02).
GROUPS = {
    "piano": ((0, 1, 2, 3, 4, 5), 21, 108),         # A0-C8
    "acoustic guitar": ((24, 25), 40, 84),          # E2-C6
    "electric guitar": ((26, 27, 28, 29, 30), 40, 88),   # E2-E6
    "bass": ((32, 33, 34, 35, 36, 37), 28, 67),     # E1-G4 (four strings)
    "violin": ((40,), 55, 100),                     # G3-E7
    "cello": ((42,), 36, 81),                       # C2-A5
    "trumpet": ((56,), 52, 84),                     # E3-C6
    "trombone": ((57,), 40, 77),                    # E2-F5
    "alto sax": ((65,), 49, 81),                    # Db3-A5
    "tenor sax": ((66,), 44, 76),                   # Ab2-E5
    "clarinet": ((71,), 50, 94),                    # D3-Bb6
    "flute": ((73,), 60, 96),                       # C4-C7
}
CAPTION_NAMES = {
    "piano": ("Piano", "Electric Piano", "Honky-tonk Piano"),
    "acoustic guitar": ("Acoustic Guitar",),
    "electric guitar": ("Electric Guitar", "Clean Electric Guitar", "Overdriven Guitar", "Distortion Guitar"),
    "bass": ("Electric Bass", "Acoustic Bass", "Fretless Bass", "Slap Bass"),
    "violin": ("Violin",), "cello": ("Cello",), "trumpet": ("Trumpet",), "trombone": ("Trombone",),
    "alto sax": ("Alto Saxophone",), "tenor sax": ("Tenor Saxophone",), "clarinet": ("Clarinet",), "flute": ("Flute",),
}
NAME_GROUP = {n: g for g, ns in CAPTION_NAMES.items() for n in ns}
PROG = {p: g for g, (ps, _, _) in GROUPS.items() for p in ps}
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def name(m):
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def group_parts(tokens):
    """{group: array of pitches} for the groups that play at least MIN_NOTES notes in the first STOP_S seconds.
    Several programs of one group in a sample count as one part."""
    tk = tokens[:R.stop_index(tokens, STOP_S)[0]]
    out = defaultdict(list)
    for prog, ns in R.parse_parts(tk).items():
        g = PROG.get(prog)
        if g:
            out[g].extend(n.pitch for n in ns)
    return {g: np.array(p) for g, p in out.items() if len(p) >= MIN_NOTES}


def cmd_real(a):
    hist = {g: [0] * 128 for g in GROUPS}
    ext = {g: [] for g in GROUPS}
    n = 0
    with open(a.sft, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("length") != 2046 or r.get("edit"):
                continue
            tk = r.get("tokens") or r.get("target")
            assert tk, sorted(r)
            for g, p in group_parts(tk).items():
                for x in p:
                    hist[g][int(x)] += 1
                ext[g].append([int(p.min()), int(p.max())])
            n += 1
            if n >= a.max_rows:
                break
    Path(a.out).write_text(json.dumps({"source": a.sft, "rows": n, "hist": hist, "ext": ext}), encoding="utf-8")
    print(f"{n} full-length real clips; parts per group: " + ", ".join(f"{g} {len(v)}" for g, v in ext.items()))


def pct(hist, q):
    c = np.cumsum(hist)
    return int(np.searchsorted(c, q / 100 * c[-1]))


def fit_share(ext, wins):
    """Share of (part, window) pairs where the part lies inside the window, all pairs equally likely."""
    lo, hi = ext[:, 0][:, None], ext[:, 1][:, None]
    w = np.array(wins)
    return float(((lo >= w[:, 0]) & (hi <= w[:, 1])).mean())


def design(real, g, width_q=0.5):
    _, plo, phi = GROUPS[g]
    ext = np.array(real["ext"][g])
    L, H = max(plo, pct(real["hist"][g], 2)), min(phi, pct(real["hist"][g], 98))
    W = max(12, int(round(float(np.quantile(ext[:, 1] - ext[:, 0], width_q)))))
    widths = [w for w in range(W, W + 8) if w <= H - L]
    wins = [(x, x + w) for w in widths for x in range(L, H - w + 1)]
    f0, f1 = int(np.ceil(np.quantile(ext[:, 0], 0.70))), int(np.floor(np.quantile(ext[:, 0], 0.95)))
    c0, c1 = int(np.ceil(np.quantile(ext[:, 1], 0.05))), int(np.floor(np.quantile(ext[:, 1], 0.30)))
    return {"L": L, "H": H, "W": W, "widths": widths, "wins": wins,
            "floors": [(x, 127) for x in range(max(f0, L), min(f1, H - 12) + 1)],
            "ceils": [(0, x) for x in range(max(c0, L + 12), min(c1, H) + 1)]}


def cmd_table(a):
    real = json.loads(Path(a.real).read_text(encoding="utf-8"))
    caps = {}
    for line in open(a.captions, encoding="utf-8"):
        c = json.loads(line)
        names = c.get("instrument_summary") or []
        names = ast.literal_eval(names) if isinstance(names, str) else names
        caps[c["caption_id"]] = {NAME_GROUP[x] for x in names if x in NAME_GROUP}
    items = {}
    for line in open(a.items, encoding="utf-8"):
        r = json.loads(line)
        items[r["id"]] = caps.get(r["caption_id"], set())
    model = {g: [] for g in GROUPS}
    named, played = defaultdict(int), defaultdict(int)
    n_rows = 0
    for p in a.pool:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            parts = group_parts(r["tokens"])
            n_rows += 1
            for g, x in parts.items():
                model[g].append([int(x.min()), int(x.max())])
            for g in items.get(r["id"], ()):
                named[g] += 1
                played[g] += g in parts
    print(f"real clips: {real['rows']} full-length rows of {real['source']}; model: {n_rows} samples of {a.pool[0]} ...")
    print(f"benchmark items whose caption names at least one of the groups: "
          f"{100 * np.mean([bool(v) for v in items.values()]):.1f}% of {len(items)}")
    main4 = {"piano", "acoustic guitar", "electric guitar", "bass"}
    print(f"   ... names piano, acoustic guitar, electric guitar or bass: {100 * np.mean([bool(v & main4) for v in items.values()]):.1f}%")
    print(f"window width from the {a.width_q:g} quantile of a real part's full span")
    print(f"{'group':16s} {'playable':>9s} {'real 2-98%':>11s} {'home':>9s} {'real span q25/med/q90':>22s} {'width':>7s} {'windows':>8s} "
          f"{'real fits any':>14s} {'real fit':>9s} {'chance':>7s} {'floor values':>13s} {'real/chance':>12s} {'ceiling values':>15s} {'real/chance':>12s} "
          f"{'named':>6s} {'played':>7s} {'real parts':>11s} {'model parts':>12s}")
    for g, (_, plo, phi) in GROUPS.items():
        d = design(real, g, a.width_q)
        rext, mext = np.array(real["ext"][g]), np.array(model[g])
        span = rext[:, 1] - rext[:, 0]
        any_fit = float(((rext[:, 0] >= d["L"]) & (rext[:, 1] <= d["H"]) & (span <= d["widths"][-1])).mean())
        fl, ce = d["floors"], d["ceils"]
        print(f"{g:16s} {name(plo) + '-' + name(phi):>9s} {name(pct(real['hist'][g], 2)) + '-' + name(pct(real['hist'][g], 98)):>11s} "
              f"{name(d['L']) + '-' + name(d['H']):>9s} {np.quantile(span, 0.25):8.0f} / {np.median(span):.0f} / {np.quantile(span, 0.9):<6.0f} "
              f"{d['widths'][0]:3d}-{d['widths'][-1]:<3d} {len(d['wins']):8d} {100 * any_fit:13.1f}% {100 * fit_share(rext, d['wins']):8.1f}% "
              f"{100 * fit_share(mext, d['wins']):6.1f}% {name(fl[0][0]) + '-' + name(fl[-1][0]):>13s} "
              f"{100 * fit_share(rext, fl):5.1f}/{100 * fit_share(mext, fl):4.1f}% {name(ce[0][1]) + '-' + name(ce[-1][1]):>15s} "
              f"{100 * fit_share(rext, ce):5.1f}/{100 * fit_share(mext, ce):4.1f}% "
              f"{100 * named[g] / len(items):5.1f}% {100 * played[g] / max(named[g], 1):6.1f}% {len(rext):11d} {len(mext):12d}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("real")
    r.add_argument("sft")
    r.add_argument("--max_rows", type=int, default=40000)
    r.add_argument("--out", required=True)
    t = sub.add_parser("table")
    t.add_argument("--real", required=True)
    t.add_argument("--pool", nargs="+", required=True)
    t.add_argument("--items", default=str(Path(__file__).parent / "main.jsonl"))
    t.add_argument("--captions", required=True)
    t.add_argument("--width_q", type=float, default=0.5)
    a = ap.parse_args()
    {"real": cmd_real, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
