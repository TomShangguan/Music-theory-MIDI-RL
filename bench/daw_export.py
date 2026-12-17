"""Copy a hand-picked set of MIDI-LLM outputs into bench/daw_check/ for listening in a DAW.

  python bench/daw_export.py

Files are rebuilt from the saved AMT tokens (the originals stay where they are), with:
  - a real tempo and 4/4 time signature, so the DAW grid means something; real-time
    note positions are unchanged
  - named tracks, and the given drums (count-in prefix or click controls) on their own
    track, separate from the drums the model generated

Picks:
  drum_sync_100bpm/   per condition: the median sample of each prompt + the worst sample
                      overall, ranked by the share of generated pitched onsets on the
                      100 BPM 16th grid (drum_sync.py's score)
  captions/           per caption: best, median, worst by grid_fit (structure_probe.py)
  solo_piano_prompt/  best, median, worst by grid_fit
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pretty_midi

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import drum_sync as ds          # noqa: E402
import structure_probe as sp    # noqa: E402

OUT = ROOT / "daw_check"
NOTE_OFFSET, DUR_OFFSET, CONTROL_OFFSET, REST = 11000, 10000, 27513, 27512
COND_DIRS = {"none": "1_none_text_only", "prefix_4q": "2_prefix_1bar_quarters",
             "prefix_beat": "3_prefix_2bar_rock_beat", "ctrl_click": "4_controls_click",
             "ctrl_beat": "5_controls_rock_beat"}
# tempo stated in the caption, if any; otherwise the file's own default (120)
CAPTION_BPM = {"electronic": 128, "piano_ballad": 72}


def to_midi(seq, bpm, n_prefix=0, given_label="Drums (given)"):
    """AMT tokens -> PrettyMIDI with a tempo tag; positions stay in real seconds."""
    pm = pretty_midi.PrettyMIDI(resolution=960, initial_tempo=bpm)
    pm.time_signature_changes.append(pretty_midi.TimeSignature(4, 4, 0))
    tracks = {}

    def track(key, program, is_drum, name):
        if key not in tracks:
            tracks[key] = pretty_midi.Instrument(program=program, is_drum=is_drum, name=name)
        return tracks[key]

    for i, (t, d, nt) in enumerate(zip(seq[0::3], seq[1::3], seq[2::3])):
        given = t >= CONTROL_OFFSET or i < n_prefix
        if t >= CONTROL_OFFSET:
            t, d, nt = t - CONTROL_OFFSET, d - CONTROL_OFFSET, nt - CONTROL_OFFSET
        if not (NOTE_OFFSET <= nt < REST):
            continue
        inst, pitch = divmod(nt - NOTE_OFFSET, 128)
        start = t / 100
        end = start + max(d - DUR_OFFSET, 1) / 100
        if given:
            tr = track("given", 0, True, given_label)
        elif inst == 128:
            tr = track(128, 0, True, "Drums (generated)")
        else:
            tr = track(inst, inst, False, pretty_midi.program_to_instrument_name(inst))
        tr.notes.append(pretty_midi.Note(72, pitch, start, end))
    pm.instruments = sorted(tracks.values(), key=lambda x: (x.name.startswith("Drums") is False, x.name))
    return pm


def sync_scores():
    """{(prompt, cond): [(score, sample_idx)]} using drum_sync's pitched 16th-grid share."""
    out = {}
    for name in ds.PROMPTS:
        for cond in ds.CONDITIONS:
            n_prefix = len(ds.setup(cond)[1]) // 3
            for p in ds.OUT.glob(f"{name}_{cond}_s*.tokens.json"):
                seq = json.loads(p.read_text())
                notes = ds.notes_from_tokens(seq)[n_prefix:]
                on = sp.onset_groups([x[0] for x in notes if not x[3] and not x[2] and x[0] >= ds.PREFIX_END_S])
                k = int(p.name.split("_s")[-1].split(".")[0])
                out.setdefault((name, cond), []).append((ds.grid_share(on, ds.BEAT / 100 / 4), k))
    return out


def median_pick(rows):
    rows = sorted(rows, key=lambda r: (np.nan_to_num(r[0], nan=-9), r[1]))
    return rows[len(rows) // 2]


def export_sync(index):
    scores = sync_scores()
    for cond in ds.CONDITIONS:
        d = OUT / "drum_sync_100bpm" / COND_DIRS[cond]
        d.mkdir(parents=True, exist_ok=True)
        start, prefix, controls = ds.setup(cond)
        label = "Drums (given count-in)" if prefix else "Click (given as controls)"
        picks = [(name, "median", *median_pick(scores[(name, cond)])) for name in ds.PROMPTS]
        pooled = [(s, k, name) for name in ds.PROMPTS for s, k in scores[(name, cond)]]
        s, k, name = min(pooled, key=lambda r: np.nan_to_num(r[0], nan=-9))
        picks.append((name, "worst", s, k))
        for name, tag, s, k in picks:
            seq = json.loads((ds.OUT / f"{name}_{cond}_s{k}.tokens.json").read_text())
            fn = f"{name}_{tag}_s{k}.mid"
            to_midi(seq, ds.BPM, len(prefix) // 3, label).write(str(d / fn))
            index.append((f"drum_sync_100bpm/{COND_DIRS[cond]}/{fn}", ds.BPM, f"{s:.2f}", ds.PROMPTS[name]))


def export_probe(set_label, src, prefix_of, folder, bpm_of, index):
    rows = json.loads((ROOT / "structure_results.json").read_text())[set_label]
    groups = {}
    for r in rows:
        groups.setdefault(prefix_of(r["file"]), []).append(r)
    d = OUT / folder
    d.mkdir(parents=True, exist_ok=True)
    for group, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["grid_fit"])
        prompt = (src / f"{group}.prompt.txt").read_text().strip()
        for tag, r in (("best", rs[-1]), ("median", rs[len(rs) // 2]), ("worst", rs[0])):
            stem = r["file"][:-4]
            seq = json.loads((src / f"{stem}.tokens.json").read_text())
            k = stem.rsplit("_s", 1)[1]
            fn = f"{group}_{tag}_s{k}.mid"
            to_midi(seq, bpm_of(group)).write(str(d / fn))
            index.append((f"{folder}/{fn}", bpm_of(group), f"{r['grid_fit']:.2f}", prompt))


def write_index(index):
    lines = ["# Files for listening in a DAW", "",
             "Rebuilt from the saved tokens by `bench/daw_export.py`; the originals are untouched.",
             "Every file carries a tempo and a 4/4 signature, and note positions are in real time.",
             "Import the tempo from the file (or set the BPM below) so the grid lines up.", "",
             "- **drum_sync_100bpm/**: the model was given drums at 100 BPM. In the prefix folders, "
             "the first 1 or 2 bars are given, on the track *Drums (given count-in)*; everything else "
             "was generated, generated drums included. In the controls folders, the click track was "
             "given for the whole piece. The score is the chance-corrected share of generated pitched "
             "onsets on the 100 BPM 16th grid after 4.8 s (1 = all on the grid, 0 = chance).",
             "- **captions/** and **solo_piano_prompt/**: text-only generation, so no tempo is known. "
             "They are tagged with the tempo stated in the caption, if any, and otherwise 120 BPM, which "
             "is the default the model's files play at. The grid will not necessarily match the music. "
             "The score is grid_fit: the share of onsets on the best single steady pulse (any tempo).",
             "- A score of `nan` means fewer than 5 generated pitched notes after 4.8 s.",
             "- These files keep notes that AMT's own MIDI writer loses: when one note ends on the same "
             "tick that a same-pitch note starts, AMT writes the new start before the old end, so readers "
             "drop the repeated note. The original `.mid` files lose a median 0.3% of notes this way, and "
             "up to 70% for samples full of repeated notes. Zero-length notes are written as 10 ms. When "
             "same-pitch notes overlap, MIDI cannot say which end belongs to which note, so those "
             "durations may differ from the tokens. Onsets and pitches match the tokens exactly.", "",
             "| file | BPM tag | score | prompt |", "|---|---|---|---|"]
    lines += [f"| {f} | {bpm} | {s} | {p} |" for f, bpm, s, p in index]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    index = []
    export_sync(index)
    export_probe("MIDI-LLM, MidiCaps-style captions", ROOT / "structure_outputs",
                 lambda f: f.rsplit("_s", 1)[0], "captions", lambda g: CAPTION_BPM.get(g, 120), index)
    export_probe("MIDI-LLM, solo piano melody prompt", ROOT / "boundary_outputs",
                 lambda f: f.rsplit("_s", 1)[0], "solo_piano_prompt", lambda g: 120, index)
    write_index(index)
    print(f"{len(index)} files -> {OUT}")


if __name__ == "__main__":
    main()
