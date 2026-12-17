"""Rescore existing outputs inside a fixed musical time window (CPU only).

From-scratch generation is autoregressive, so stopping at time T and
cutting a longer output at T give the same distribution; existing samples
can be rescored instead of regenerated. Windows:
  4 bars - constraint benchmark, pass@k and boundary sets
  1 bar  - single note / chord probe
Two ways to place the window (bars of 4/4, starting at the first onset):
  prompt - at the prompted 120 BPM (4 bars = 8 s, 1 bar = 2 s)
  est    - at the tempo estimated from each output (verify.estimate_beat)
Families: key, range, rhythm, leap. Final note, length and structure are
dropped: in from-scratch generation the model cannot see where the window
ends, so the note at the cut says nothing about its intent.
A sample whose music ends before the window is flagged "short" and still
scored on what it has.
"""

import json
import sys
from collections import namedtuple
from math import comb
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import verify  # noqa: E402

ROOT = Path(__file__).parent
FAMS = ("key", "range", "rhythm", "leap")
KS = [1, 2, 4, 8, 16, 256]
Note = namedtuple("Note", "start end pitch")
PROMPT_BEAT = 0.5  # seconds per beat at 120 BPM


def windows(path, bars):
    """Cropped note lists for both window modes, or None if undecodable."""
    try:
        a = verify.analyse(path)
    except Exception:
        a = None
    if a is None:
        return None
    notes = [Note(n.start, n.end, n.pitch) for n in a["notes"]]
    out = {}
    for mode, beat in (("prompt", PROMPT_BEAT), ("est", a["beat"])):
        limit = a["phase"] + bars * 4 * beat
        kept = [Note(n.start, min(n.end, limit), n.pitch) for n in notes if n.start < limit - 1e-6]
        out[mode] = {"notes": kept, "beat": beat, "phase": a["phase"],
                     "short": max(n.end for n in notes) < limit - beat}
    return out


def build(w):
    """Turn a cropped window into the dict the verify checks expect."""
    if w is None or len(w["notes"]) < 4:
        return None
    groups = verify.onset_groups(sorted(w["notes"], key=lambda n: (n.start, -n.pitch)))
    if len(groups) < 2:
        return None
    return {"notes": w["notes"], "groups": groups, "mel": verify.skyline(groups),
            "beat": w["beat"], "phase": w["phase"]}


def passes(a, params):
    if a is None:
        return False
    return all(bool(verify.CHECKS[f](a, v)[0]) for f, v in params.items())


def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def load_windows(paths, bars):
    with Pool(8) as pool:
        return dict(zip(paths, pool.starmap(windows, [(p, bars) for p in paths])))


def keep(params):
    return {f: v for f, v in params.items() if f in FAMS}


# --- 1. constraint benchmark (bench/outputs, 4 samples per item) ---------

def benchmark():
    out_dir = ROOT / "outputs"
    items = [json.loads(l) for l in open(ROOT / "items.jsonl", encoding="utf-8")]
    paths = sorted(out_dir.glob("*_s*.mid"))
    W = load_windows(paths, 4)
    control = [p for p in paths if p.name.startswith("control_")]
    res = {}
    for mode in ("prompt", "est"):
        A = {p: build(w[mode]) if w else None for p, w in W.items()}
        short = np.mean([w[mode]["short"] for p, w in W.items() if w and not p.name.startswith("control_")])
        fam_rows, split_rows = {}, {}
        for style in ("caption", "paper"):
            for f in FAMS:
                its = [it for it in items if it["style"] == style and it["split"] == "single" and it["families"] == [f]]
                s = [passes(A[p], it["params"]) for it in its for p in out_dir.glob(f"{it['id']}_s*.mid")]
                c = [passes(A[p], it["params"]) for it in its for p in control]
                fam_rows[f"{style}/{f}"] = (float(np.mean(s)) if s else None, float(np.mean(c)) if c else None, len(s))
        for split in ("single", "k2", "k3", "k4"):
            its = [it for it in items if it["style"] == "caption" and it["split"] == split and keep(it["params"])]
            s = [passes(A[p], keep(it["params"])) for it in its for p in out_dir.glob(f"{it['id']}_s*.mid")]
            c = [passes(A[p], keep(it["params"])) for it in its for p in control]
            split_rows[split] = (float(np.mean(s)), float(np.mean(c)), len(s))
        res[mode] = {"short_frac": float(short), "families": fam_rows, "splits": split_rows}
    return res


# --- 2. pass@k and boundary sets (256 samples per prompt) ---------------

def sweeps():
    import boundary
    sets = {**{k: (ROOT / "passk_outputs", k.split("-")[0], v) for k, v in boundary.REUSED.items()},
            **{k: (ROOT / "boundary_outputs", k, v) for k, v in boundary.PROMPTS.items()}}
    paths = sorted({p for d, stem, _ in sets.values() for p in d.glob(f"{stem}_s*.mid")})
    W = load_windows(paths, 4)
    ctrl_paths = sorted((ROOT / "boundary_outputs").glob("control_s*.mid"))
    res = {}
    for mode in ("prompt", "est"):
        A = {p: build(w[mode]) if w else None for p, w in W.items()}
        rows = {}
        for name, (d, stem, params) in sets.items():
            params = keep(params)
            if name == "control" or not params:
                continue
            ps = sorted(d.glob(f"{stem}_s*.mid"), key=lambda p: int(p.stem.split("_s")[-1]))
            s = [passes(A[p], params) for p in ps]
            c = [passes(A[p], params) for p in ctrl_paths]
            n, k_, cn, cc = len(s), int(sum(s)), len(c), int(sum(c))
            # Samples whose music fills the whole window: a check against
            # short outputs passing "every note" constraints on less music.
            full = [x for x, p in zip(s, ps) if W[p] and not W[p][mode]["short"]]
            cfull = [x for x, p in zip(c, ctrl_paths) if W[p] and not W[p][mode]["short"]]
            rows[name] = {"params": params, "n": n, "c": k_, "control_c": cc,
                          "full_rate": float(np.mean(full)) if full else None, "full_n": len(full),
                          "control_full_rate": float(np.mean(cfull)) if cfull else None,
                          "short": float(np.mean([W[p][mode]["short"] for p in ps if W[p]])),
                          "pass@k": {k: pass_at_k(n, k_, k) for k in KS if k <= n},
                          "control_pass@k": {k: pass_at_k(cn, cc, k) for k in KS if k <= cn}}
        res[mode] = rows
    return res


# --- 3. single note / chord probe at 1 bar -------------------------------

def probe():
    import probe as pr
    import tempfile
    from anticipation.convert import events_to_midi

    tmp = Path(tempfile.mkdtemp())
    files = {}
    for f in sorted((ROOT / "probe_outputs").glob("*.json")):
        r = json.loads(f.read_text())
        for i, seq in enumerate(r["seqs"]):
            p = tmp / f"{f.stem}_s{i}.mid"
            try:
                events_to_midi(seq).save(str(p))
            except Exception:
                continue
            files.setdefault(r["name"], []).append(p)
    W = load_windows([p for ps in files.values() for p in ps], 1)
    res = {}
    for mode in ("prompt", "est"):
        def pcs_of(p):
            w = W.get(p)
            return None if not w or not w[mode]["notes"] else w[mode]
        ctrl = [pcs_of(p) for p in files["control"]]
        rows = {}
        for name, ps in files.items():
            if name == "control":
                continue
            kind, t, _ = name.split("|")
            ws = [pcs_of(p) for p in ps]

            def rate(group, test):
                g = [x for x in group if x]
                return float(np.mean([test(x) for x in g])) if g else float("nan")
            if kind == "note":
                m = pr.NOTES[t]
                tests = {"only target pitch": lambda x: {n.pitch for n in x["notes"]} == {m},
                         "only target pc": lambda x: {n.pitch % 12 for n in x["notes"]} == {m % 12},
                         "share of notes = target": lambda x: np.mean([n.pitch == m for n in x["notes"]])}
            else:
                pcs = pr.CHORDS[t]
                tests = {"all notes in chord": lambda x: {n.pitch % 12 for n in x["notes"]} <= pcs,
                         "exactly the chord": lambda x: {n.pitch % 12 for n in x["notes"]} == pcs,
                         "share of notes in chord": lambda x: np.mean([n.pitch % 12 in pcs for n in x["notes"]])}
            rows[name] = {k: (rate(ws, fn), rate(ctrl, fn)) for k, fn in tests.items()}
            rows[name]["short"] = float(np.mean([x["short"] for x in ws if x]))
            rows[name]["mean_notes"] = float(np.mean([len(x["notes"]) for x in ws if x]))
        res[mode] = rows
    return res


def main():
    which = sys.argv[1:] or ["benchmark", "sweeps", "probe"]
    out = ROOT / "rescore_results.json"
    report = json.loads(out.read_text()) if out.exists() else {}
    for w in which:
        report[w] = {"benchmark": benchmark, "sweeps": sweeps, "probe": probe}[w]()
        out.write_text(json.dumps(report, indent=1, default=float))
        print(f"done {w}", flush=True)


if __name__ == "__main__":
    main()
