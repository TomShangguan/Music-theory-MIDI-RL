# Constraint benchmark v1

Literal, script-checkable constraints on MIDI-LLM output. Every check works on pitch numbers and note times only, with no music-theory spelling. A judge model is never used.

## Protocol

- **Prompt head:** `A solo piano piece in 4/4 time at 120 BPM`. The constraint sentences follow, in shuffled order, with 2–3 phrasings per constraint.
- **Bar count:** each item has `n_bars` ∈ {4, 8}. Generation is always cut at `n_bars`, because the model has no stop token. Each item has two prompts that differ only in the bar statement:
  - `with_bars` adds "…, N bars long".
  - `no_bars` leaves it out.
  
  Comparing the two shows whether stating the length changes how well the model follows the other constraints.
- **Grid:** 120 BPM fixed, so a bar is 2 s, with the first barline at t = 0. This matches the external cutter. `--grid estimated` fits the beat to each output instead, for diagnostics only.
- **Cut:** notes that start at or after the end of bar `n_bars` are dropped. Notes that cross it are clipped and marked as truncated.
- **Gate:** an output with fewer notes than `n_bars` fails every check.
- **Items:** `k` = 1–6 constraints per item, 40 items per k (240 items, 480 prompts), seed 0.

## Constraints

| family | sampled from | passes when |
|---|---|---|
| key | 15 major keys (C, G, D, A, E, B, F#, C#, F, Bb, Eb, Ab, Db, Gb, Cb) + their 15 relative minors | every note's pitch class is in the scale (minor = natural minor). Enharmonic and relative keys share a note set on purpose: the 30 names add prompt variety. |
| range | low note uniform in A1–C3 (MIDI 33–48), span 20–35 semitones | every note lies within [low, high] inclusive |
| target | pitch class (a scale note when a key is given, otherwise any of 12), period ∈ {2, 4} bars | at the end of bars p, 2p, …, the *final sonority* contains that pitch class. Final sonority = every note still sounding at the bar's last onset, including held notes and the whole chord. If the bar ends in a rest, that is the last thing played; if the bar has no onset at all, it is whatever is sounding at the barline. |
| rhythm | 24 types = {1/32 … 4 whole notes} × {plain, dotted, triplet}. *Allowed* mode: 3–5 types, at least one no longer than a bar. *Banned* mode: 1–3 types. Types longer than the window are never sampled. | every untruncated note's length matches an allowed type (*allowed* mode) or matches no banned type (*banned* mode). Lengths match within 6% or 10 ms. A length that matches two types gets the benefit of the doubt. Rests are free. |
| polyphony | max 1–8 | at every onset, the number of distinct pitches sounding is ≤ max |
| intervals | 1–2 banned semitone distances from {1, 2, 6, 8, 10, 11, 13} | no two notes that overlap by more than 30 ms are exactly a banned distance apart (exact distance, not mod 12). Names in the prompt vary ("augmented fifth" / "minor sixth" for 8), but the check only looks at the distance. |

Sampling rules:
- `intervals` is never paired with `polyphony = 1`, where it would pass automatically.
- Range spelling follows the key: flats in flat keys, sharps otherwise.

Each check also returns a 0–1 graded score (the share of notes, onsets, pairs or checkpoints that comply), for use as RL reward.

## Feasibility

For every sampled item, `items.py` builds a witness: a monophonic line of scale tones in range, using the allowed duration closest to a quarter note, with the target note at each checkpoint. The witness is run through the real checker, and any item that fails is resampled. `test_v1.py` also checks that:
- every witness still passes after a MIDI write and read with 10 ms rounding;
- a mutation that breaks exactly one constraint is caught by that constraint's check, for every item and family (840 cases);
- the hand-made edge cases (target lookback, legato overlap, truncation, the gate) behave as described.

## Chance rate

The 32 unconstrained outputs from `bench/outputs/control_*` were scored against all 240 items on the fixed grid:

| | rhythm | polyphony | intervals | target | key | range |
|---|---|---|---|---|---|---|
| chance pass rate | 0.28 | 0.39 | 0.19 | 0.08 | 0.01 | 0.01 |

All constraints pass by chance at 0.15 for k = 1, 0.02 for k = 2, and about 0 for k ≥ 3. Rhythm's chance rate comes mostly from *banned* mode, which is easy to satisfy by accident.

## Files

- `vocab.py`: keys, note names, the 24 duration types, interval names, grid constants.
- `items.py`: sampler, prompt renderer, witness and feasibility check. Writes `items.jsonl`.
- `check.py`: loading, cutting and the six checks. `python bench/v1/check.py ITEM_ID file.mid` scores one file.
- `run.py`: `gen DEVICE` (resumable, both prompt variants) and `score [--grid] [--control DIR]`.
- `test_v1.py`: self-tests.

## Known limits

- Rhythm uses **sounding** length. Detached or legato playing counts as a different value, so pass rates may be low for reasons other than rhythm choice.
- Below about 1/16-note triplets, 10 ms rounding makes neighbouring types hard to tell apart. The benefit-of-the-doubt rule makes the check lenient there.
- The fixed grid assumes the model follows 120 BPM and starts at t = 0. If it doesn't, rhythm and target fail. Run `--grid estimated` to see how much of a failure is tempo drift.
