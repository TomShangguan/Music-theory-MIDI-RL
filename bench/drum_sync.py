"""Zero-shot test: does giving MIDI-LLM a steady drum part make it play in time?

  python bench/drum_sync.py gen cuda:1 [n=16]
  python bench/drum_sync.py score

Conditions (all at 100 BPM, deliberately not the model's habitual 120):
  none        text only (MIDI-LLM's normal AUTOREGRESS start)
  prefix_4q   text + 1 bar of 4 quarter-note drum hits, then the model continues
  prefix_beat text + 2 bars of a rock beat (kick 1&3, snare 2&4, hi-hat 8ths), then continue
  ctrl_click  AMT anticipation mode: a quarter-note click for the whole piece is given as
              anticipated controls (interleaved 5 s ahead, as in AMT's sampler); the model
              generates everything else
  ctrl_beat   same, with the rock beat as controls

MIDI-LLM's start-of-music token (55026) is AMT's AUTOREGRESS; AMT's ANTICIPATE (55027) is in
the model's vocabulary too. One sampling loop is used for every condition: temperature 1.0,
top_p 0.98, and each token restricted to the event field due at its position (time, duration,
note), like AMT's own sampler. Sync is measured against the known 100 BPM grid.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / "sync_outputs"
sys.path.insert(0, str(ROOT))

MODEL = "slseanwu/MIDI-LLM_Llama-3.2-1B"
SYSTEM = "You are a world-class composer. Please compose some music according to the following description: "
LLAMA = 128256
TIME_OFFSET, DUR_OFFSET, NOTE_OFFSET, CONTROL_OFFSET = 0, 10000, 11000, 27513
AUTOREGRESS, ANTICIPATE = 55026, 55027
DELTA = 500            # AMT anticipation interval, 5 s in 10 ms ticks
STEPS = 1023           # tokens after the start token, prefix/controls included
BPM = 100
BEAT = round(6000 / BPM)  # 60 ticks
PREFIX_END_S = 4.8     # scoring starts after the longest prefix (2 bars)

PROMPTS = {
    "rock": "A melodic and energetic rock song featuring piano, distortion guitar, electric bass, and drums, "
            "with a blend of happy and dark moods. Set in the key of A minor with a 4/4 time signature.",
    "edm": "An electronic dance track with a driving beat, featuring synth bass, synth lead, and drums. "
           "The song is in C minor with a 4/4 time signature.",
    "pop": "An upbeat and cheerful pop song with acoustic guitar, piano, electric bass, and drums, "
           "in G major with a 4/4 time signature.",
}
CONDITIONS = ["none", "prefix_4q", "prefix_beat", "ctrl_click", "ctrl_beat"]


def drum(t, pitch, dur=10):
    """One drum event (AMT instrument 128) as (time, dur, note) tokens."""
    return [TIME_OFFSET + t, DUR_OFFSET + dur, NOTE_OFFSET + 128 * 128 + pitch]


def pattern(kind, bars):
    ev = []
    for b in range(bars):
        for beat in range(4):
            t = (4 * b + beat) * BEAT
            if kind == "quarters":
                ev.append((t, 36))          # kick on every beat
                ev.append((t, 42))          # + closed hi-hat
            else:
                ev.append((t, 36 if beat in (0, 2) else 38))
                ev.append((t, 42))
                ev.append((t + BEAT // 2, 42))
    return [tok for t, p in sorted(ev) for tok in drum(t, p)]


def as_controls(events):
    return [tok + CONTROL_OFFSET for tok in events]


def setup(cond):
    """(start token, forced prefix tokens, control tokens to interleave)."""
    if cond == "none":
        return AUTOREGRESS, [], []
    if cond == "prefix_4q":
        return AUTOREGRESS, pattern("quarters", 1), []
    if cond == "prefix_beat":
        return AUTOREGRESS, pattern("beat", 2), []
    bars = 15  # 36 s, beyond what 1023 tokens can reach
    if cond == "ctrl_click":
        return ANTICIPATE, [], as_controls(pattern("quarters", bars))
    return ANTICIPATE, [], as_controls(pattern("beat", bars))


def sample_batch(tok, model, text, cond, n, device):
    import torch
    start, prefix, controls = setup(cond)
    enc = tok(SYSTEM + text + " ", return_tensors="pt")["input_ids"][0].tolist()
    ids = enc + [start + LLAMA]
    music = [[] for _ in range(n)]          # AMT tokens per sample
    ctrl_i = [0] * n
    cur_time = [0] * n
    forced = [list(prefix) for _ in range(n)]

    def queue_controls(i):
        # AMT rule: before the next event, emit every control with time <= current time + delta
        while ctrl_i[i] < len(controls) and controls[ctrl_i[i]] - CONTROL_OFFSET - TIME_OFFSET <= cur_time[i] + DELTA:
            forced[i] += controls[ctrl_i[i]: ctrl_i[i] + 3]
            ctrl_i[i] += 3

    for i in range(n):
        queue_controls(i)
    lo_hi = [(TIME_OFFSET, DUR_OFFSET), (DUR_OFFSET, NOTE_OFFSET), (NOTE_OFFSET, NOTE_OFFSET + 129 * 128)]
    x = torch.tensor([ids] * n, device=device)
    past = None
    with torch.no_grad():
        for step in range(STEPS):
            out = model(input_ids=x, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, LLAMA:LLAMA + 55026].float()
            lo, hi = lo_hi[step % 3]
            mask = torch.full_like(logits, float("-inf"))
            mask[:, lo:hi] = 0
            probs = torch.softmax(logits + mask, -1)
            sp, si = probs.sort(-1, descending=True)
            keep = sp.cumsum(-1) - sp < 0.98
            sp = sp * keep
            choice = si.gather(1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1)).squeeze(1).tolist()
            nxt = []
            for i in range(n):
                if step % 3 == 0 and not forced[i]:
                    queue_controls(i)
                t = forced[i].pop(0) if forced[i] else choice[i]
                music[i].append(t)
                if step % 3 == 2:
                    tt = music[i][-3]
                    if tt < CONTROL_OFFSET:   # a real event (prefix or sampled) advances time
                        cur_time[i] = max(cur_time[i], tt - TIME_OFFSET)
                nxt.append(t + LLAMA)
            x = torch.tensor(nxt, device=device).unsqueeze(1)
    return [m[: len(m) - len(m) % 3] for m in music]


def gen(device, n):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from anticipation.convert import events_to_midi
    from passk import watchdog
    watchdog(5.0)
    OUT.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device).eval()
    for name, text in PROMPTS.items():
        for cond in CONDITIONS:
            stem = f"{name}_{cond}"
            if (OUT / f"{stem}_s{n - 1}.tokens.json").exists():
                continue
            for i, seq in enumerate(sample_batch(tok, model, text, cond, n, device)):
                p = OUT / f"{stem}_s{i}"
                Path(f"{p}.tokens.json").write_text(json.dumps(seq))
                try:
                    events_to_midi(seq).save(f"{p}.mid")   # controls are rendered as ordinary notes
                except Exception as e:
                    Path(f"{p}.mid.err").write_text(repr(e))
            print(stem, "done", flush=True)


# --- scoring --------------------------------------------------------------

def notes_from_tokens(seq):
    """[(onset_s, pitch, is_drum, is_given)] from AMT tokens; given = control or forced prefix."""
    out = []
    for t, d, nt in zip(seq[0::3], seq[1::3], seq[2::3]):
        given = t >= CONTROL_OFFSET
        if given:
            t, nt = t - CONTROL_OFFSET, nt - CONTROL_OFFSET
        inst = (nt - NOTE_OFFSET) // 128
        out.append(((t - TIME_OFFSET) / 100, (nt - NOTE_OFFSET) % 128, inst == 128, given))
    return out


def grid_share(onsets, step_s, tol=0.02):
    """Chance-corrected share of onsets within tol of the known grid (phase 0)."""
    if len(onsets) < 5:
        return np.nan
    dev = np.asarray(onsets) % step_s
    dev = np.minimum(dev, step_s - dev)
    chance = min(1.0, 2 * tol / step_s)
    return (np.mean(dev <= tol) - chance) / (1 - chance)


def score():
    import structure_probe as sp
    beat_s = BEAT / 100
    rows = {}
    for name in PROMPTS:
        for cond in CONDITIONS:
            for p in sorted(OUT.glob(f"{name}_{cond}_s*.tokens.json")):
                seq = json.loads(p.read_text())
                notes = notes_from_tokens(seq)
                # the prefix is forced but encoded as ordinary events: drop the first prefix_len notes
                n_prefix = len(setup(cond)[1]) // 3
                gen_notes = [x for x in notes[n_prefix:] if not x[3]]
                win = [x for x in gen_notes if x[0] >= PREFIX_END_S]
                pitched = sp.onset_groups([x[0] for x in win if not x[2]])
                drums = sp.onset_groups([x[0] for x in win if x[2]])
                r = {"pitched_16th": grid_share(pitched, beat_s / 4), "pitched_beat": grid_share(pitched, beat_s),
                     "free_grid": sp.grid_fit(pitched - pitched[0])[0] if len(pitched) > 5 else np.nan,
                     "ioi_simple": sp.ioi_simple(pitched) if len(pitched) > 5 else np.nan,
                     "gen_drums": len(drums) >= 4,
                     "drum_16th": grid_share(drums, beat_s / 4) if len(drums) >= 4 else np.nan,
                     "end_s": max((x[0] for x in notes), default=0),
                     "instruments": len({(x[1] // 128) for x in []}) }
                # instruments actually generated (pitched programs + drums)
                insts = set()
                for t, d, nt in zip(seq[0::3], seq[1::3], seq[2::3]):
                    if t < CONTROL_OFFSET:
                        insts.add((nt - NOTE_OFFSET) // 128)
                r["instruments"] = len(insts)
                rows.setdefault(cond, []).append(r)
    cols = ["pitched_16th", "pitched_beat", "free_grid", "ioi_simple", "drum_16th"]
    print(f"{'condition':12s} {'n':>3s} " + " ".join(f"{c:>12s}" for c in cols) + f" {'gen drums':>9s} {'end s':>6s} {'instr':>5s}")
    for cond, rs in rows.items():
        vals = [np.nanmedian([r[c] for r in rs]) for c in cols]
        print(f"{cond:12s} {len(rs):3d} " + " ".join(f"{v:12.3f}" for v in vals)
              + f" {np.mean([r['gen_drums'] for r in rs]):9.2f} {np.median([r['end_s'] for r in rs]):6.1f}"
              + f" {np.median([r['instruments'] for r in rs]):5.0f}")
    print("\nmedians. pitched_16th / pitched_beat: chance-corrected share of generated pitched onsets on the given "
          f"{BPM} BPM grid after {PREFIX_END_S}s (1 = all on grid, 0 = chance). free_grid: best fit to ANY steady grid.")
    (ROOT / "sync_results.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        gen(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
    else:
        score()
