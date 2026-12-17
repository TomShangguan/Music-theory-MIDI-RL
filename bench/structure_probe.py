"""Does MIDI-LLM output have a steady pulse, repetition and tonal harmony?

  python bench/structure_probe.py ref     # build the real-music reference set
  python bench/structure_probe.py score   # metrics for every set
  python bench/structure_probe.py roll    # piano-roll PNGs for a few files

Every metric is tempo-free: nothing assumes a BPM, bar length or meter.
The reference is notated music from the music21 corpus, exported to MIDI
and round-tripped through AMT (10 ms, no tempo) so it is in exactly the
format MIDI-LLM produces, then cut to the same number of notes.

Metrics per file
  grid_fit   best chance-corrected fit of ALL onsets to one fixed pulse
             (period 80-400 ms, +-15 ms); 1 = every onset on one grid, 0 = chance
  local_fit  same fit inside 4 s windows (allows the tempo to wander)
  period_cv  spread of the best local period across windows (tempo wander)
  ioi_simple share of consecutive inter-onset ratios near 1, 2, 3, 4, 3/2 (or inverses)
  repeat     best share of notes that recur with the same pitch exactly L later
             (L from 1 to 12 s, +-10 ms): exact repetition = loops / motifs / sections
  diatonic   share of notes in the best-fitting major-scale set within 2 s windows
  m2_simult  share of simultaneous pitch pairs a semitone apart mod 12 (m2/M7/m9)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
REF = ROOT / "structure_ref"
N_NOTES = 340          # same as one MIDI-LLM sample of 1023 tokens
MERGE = 0.015          # onsets closer than this are one onset group
SETS = {
    "reference (music21 corpus, via AMT)": (REF, "*.mid"),
    "MIDI-LLM, MidiCaps-style captions": (ROOT / "structure_outputs", "*.mid"),
    "MIDI-LLM, solo piano melody prompt": (ROOT / "boundary_outputs", "control_s*.mid"),
    "MIDI-LLM, constraint caption prompts": (ROOT / "outputs", "caption_*.mid"),
}


# --- loading --------------------------------------------------------------

def load(path, limit=N_NOTES):
    """[(start_s, end_s, pitch, is_drum)] sorted, first `limit` notes."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = [(n.start, n.end, n.pitch, inst.is_drum) for inst in pm.instruments for n in inst.notes]
    notes.sort()
    notes = notes[:limit]
    t0 = notes[0][0] if notes else 0
    return [(s - t0, e - t0, p, d) for s, e, p, d in notes]


def onset_groups(times):
    times = np.sort(np.asarray(times))
    out = []
    for t in times:
        if not out or t - out[-1] > MERGE:
            out.append(t)
    return np.array(out)


# --- metrics --------------------------------------------------------------

def grid_fit(onsets, periods=np.arange(0.080, 0.400, 0.001), tol=MERGE):
    """Best chance-corrected share of onsets on one grid; returns (fit, period)."""
    if len(onsets) < 6:
        return np.nan, np.nan
    best = (-1.0, np.nan)
    for p in periods:
        phases = np.arange(0, p, 0.005)
        dev = (onsets[None, :] - phases[:, None]) % p
        dev = np.minimum(dev, p - dev)
        hit = (dev <= tol).mean(1).max()
        chance = min(1.0, 2 * tol / p)
        score = (hit - chance) / (1 - chance)
        if score > best[0]:
            best = (score, p)
    return best


def local_fit(onsets, win=4.0, hop=2.0):
    if len(onsets) < 8:
        return np.nan, np.nan
    fits, periods = [], []
    t = 0.0
    while t + win <= onsets[-1] + 1e-9:
        seg = onsets[(onsets >= t) & (onsets < t + win)]
        if len(seg) >= 8:
            f, p = grid_fit(seg - t)
            fits.append(f)
            periods.append(p)
        t += hop
    if not fits:
        return np.nan, np.nan
    periods = np.array(periods)
    return float(np.mean(fits)), float(np.std(periods) / np.mean(periods))


SIMPLE = np.array([1, 2, 3, 4, 1.5])
SIMPLE = np.concatenate([SIMPLE, 1 / SIMPLE])


def ioi_simple(onsets, tol=0.06):
    ioi = np.diff(onsets)
    ioi = ioi[ioi > MERGE]
    if len(ioi) < 3:
        return np.nan
    r = ioi[1:] / ioi[:-1]
    return float(np.mean(np.min(np.abs(np.log(r[:, None] / SIMPLE[None, :])), 1) <= np.log(1 + tol)))


def repeat(notes, lags=np.arange(1.0, 12.0, 0.01), tol=0.010):
    """Best share of (pitched) notes with the same pitch exactly L seconds later; returns (share, L)."""
    pitched = [(round(s * 100), p) for s, e, p, d in notes if not d]
    if len(pitched) < 20:
        return np.nan, np.nan
    by_pitch = defaultdict(set)
    for t, p in pitched:
        by_pitch[p].add(t)
    end = max(t for t, _ in pitched)
    best = (0.0, np.nan)
    k = round(tol * 100)
    for L in np.round(lags * 100).astype(int):
        cand = [(t, p) for t, p in pitched if t + L <= end]
        if len(cand) < 20:
            continue
        hit = sum(any((t + L + d) in by_pitch[p] for d in range(-k, k + 1)) for t, p in cand)
        share = hit / len(cand)
        if share > best[0]:
            best = (share, L / 100)
    return best


MAJOR = [0, 2, 4, 5, 7, 9, 11]


def diatonic(notes, win=2.0):
    pitched = [(s, p) for s, e, p, d in notes if not d]
    if not pitched:
        return np.nan
    scales = [set((t + x) % 12 for x in MAJOR) for t in range(12)]
    tot = ok = 0
    t = 0.0
    end = pitched[-1][0]
    while t <= end:
        pcs = [p % 12 for s, p in pitched if t <= s < t + win]
        if pcs:
            ok += max(sum(pc in sc for pc in pcs) for sc in scales)
            tot += len(pcs)
        t += win
    return ok / tot


def m2_simult(notes, min_overlap=0.03):
    pitched = sorted((s, e, p) for s, e, p, d in notes if not d)
    pairs = bad = 0
    for i, (s1, e1, p1) in enumerate(pitched):
        for s2, e2, p2 in pitched[i + 1:]:
            if s2 >= e1 - min_overlap:
                break
            if min(e1, e2) - max(s1, s2) > min_overlap and p1 != p2:
                pairs += 1
                bad += abs(p1 - p2) % 12 in (1, 11)
    return bad / pairs if pairs else np.nan


def metrics(path):
    notes = load(path)
    if len(notes) < 40:
        return None
    on = onset_groups([s for s, e, p, d in notes if not d])
    drum_on = onset_groups([s for s, e, p, d in notes if d])
    gf, gp = grid_fit(on)
    lf, cv = local_fit(on)
    rep, rep_l = repeat(notes)
    out = {"file": Path(path).name, "notes": len(notes), "seconds": round(notes[-1][1], 1),
           "grid_fit": gf, "grid_period": gp, "local_fit": lf, "period_cv": cv, "ioi_simple": ioi_simple(on),
           "repeat": rep, "repeat_lag": rep_l, "diatonic": diatonic(notes), "m2_simult": m2_simult(notes),
           "has_drums": len(drum_on) >= 8}
    if out["has_drums"]:
        out["drum_grid_fit"], _ = grid_fit(drum_on)
    return out


# --- reference set --------------------------------------------------------

def build_ref():
    from music21 import corpus
    from anticipation.convert import midi_to_events, events_to_midi
    REF.mkdir(exist_ok=True)
    picks = []
    for comp, k in [("bach", 15), ("beethoven", 8), ("mozart", 8), ("haydn", 5), ("schumann_robert", 3),
                    ("joplin", 1), ("chopin", 1), ("schubert", 1), ("handel", 1), ("corelli", 1)]:
        paths = corpus.getComposer(comp)
        step = max(1, len(paths) // k)
        picks += [(comp, p) for p in paths[::step][:k]]
    tmp = REF / "_tmp.mid"
    for comp, p in picks:
        name = f"{comp}_{Path(str(p)).stem}"
        out = REF / f"{name}.mid"
        if out.exists():
            continue
        try:
            s = corpus.parse(p)
            if hasattr(s, "scores"):  # an Opus: take the first score
                s = s.scores[0]
            s.write("midi", fp=str(tmp))
            ev = midi_to_events(str(tmp))
            events_to_midi(ev[: 3 * N_NOTES]).save(str(out))
            print("ok", name, flush=True)
        except Exception as e:
            print("skip", name, repr(e)[:80], flush=True)
    tmp.unlink(missing_ok=True)


# --- report ---------------------------------------------------------------

COLS = ["grid_fit", "local_fit", "period_cv", "ioi_simple", "repeat", "diatonic", "m2_simult"]


def score():
    rows = {}
    for label, (d, pat) in SETS.items():
        rs = [r for r in (metrics(p) for p in sorted(d.glob(pat))) if r]
        rows[label] = rs
    (ROOT / "structure_results.json").write_text(json.dumps(rows, indent=1, default=float))
    print(f"{'set':40s} {'n':>4s} " + " ".join(f"{c:>10s}" for c in COLS) + f" {'drum_grid':>10s}")
    for label, rs in rows.items():
        med = [np.nanmedian([r[c] for r in rs]) for c in COLS]
        dg = [r["drum_grid_fit"] for r in rs if r.get("has_drums")]
        print(f"{label:40s} {len(rs):4d} " + " ".join(f"{m:10.3f}" for m in med)
              + f" {np.median(dg) if dg else float('nan'):10.3f} (drums in {len(dg)})")
    print("\nmedians shown; per-file values in structure_results.json")


def roll(files):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(files), 1, figsize=(16, 2.6 * len(files)))
    for ax, f in zip(np.atleast_1d(axes), files):
        notes = load(f)
        for s, e, p, d in notes:
            ax.plot([s, e], [p, p], lw=2.2, color="0.6" if d else "C0", solid_capstyle="butt")
        r = metrics(f)
        ax.set_title(f"{Path(f).parent.name}/{Path(f).name}  grid_fit {r['grid_fit']:.2f}  "
                     f"repeat {r['repeat']:.2f} @ {r['repeat_lag']}s  diatonic {r['diatonic']:.2f}", fontsize=9)
        ax.set_xlim(0, min(30, notes[-1][1]))
        ax.set_ylabel("pitch (drums grey)")
    axes[-1].set_xlabel("seconds")
    fig.tight_layout()
    out = ROOT / "structure_rolls.png"
    fig.savefig(out, dpi=80)
    print(out)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    cmd = sys.argv[1]
    if cmd == "ref":
        build_ref()
    elif cmd == "score":
        score()
    else:
        roll(sys.argv[2:])
