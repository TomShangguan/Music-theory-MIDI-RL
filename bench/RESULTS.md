# MIDI-LLM on a MusicConstraintBench-style test

Model: `slseanwu/MIDI-LLM_Llama-3.2-1B`, run on CPU in bf16. Sampling: temperature 1.0, top_p 0.98, 1023 new tokens, 4 samples per prompt.
Items: 160 prompts (`items.jsonl`, built by `build_items.py`, seed 0).
- 56 single-constraint prompts in caption style, the same 56 in the paper's list style, and 48 multi-constraint prompts (k = 2, 3, 4) in caption style.
- A chance baseline: 32 samples from the unconstrained prompt "A solo piano melody, a single melodic line ... in 4/4 at 120 BPM.", scored against every item's constraints.

Families and values follow MusicRLVR (arXiv 2609.23665), with these exceptions:
- Meter is dropped, because MIDI-LLM has no time-signature tokens.
- The keys, ranges and rhythm sets the paper doesn't list are our own choices.

Verifiers (`verify.py`) estimate a beat grid for each output. Melodic families are checked on the top line (the highest note at each onset). Details are in the module docstring.

## Single-constraint pass rate (per sample, n = 32 each)

| family | caption | paper-style | chance (no constraint) |
|---|---|---|---|
| key | **0.469** | 0.438 | 0.129 |
| final | 0.344 | 0.188 | 0.172 |
| length | 0.031 | 0.031 | 0.031 |
| leap | 0.062 | 0.062 | 0.035 |
| rhythm | 0.000 | 0.094 | 0.023 |
| range | 0.000 | 0.031 | 0.000 |
| structure | 0.000 | 0.000 | 0.000 |

## All constraints satisfied (caption style)

| split | per sample | pass@4 | cropped to requested bars | chance |
|---|---|---|---|---|
| k=1 | 0.129 | 0.286 | 0.268 | 0.056 |
| k=2 | 0.025 | 0.050 | 0.087 | 0.000 |
| k=3 | 0.000 | 0.000 | 0.000 | 0.000 |
| k=4 | 0.000 | 0.000 | 0.000 | 0.000 |

## Diagnostics (640 samples)

- 99.4% of samples decode with at least 8 notes.
- Only 2.2% are monophonic, despite every prompt asking for a single line. On average, 67% of onsets have more than one note.
- Range failures aren't just a polyphony problem. Checking only the melody line, range still passes only 1.7% of the time, and 36% of melody notes fall outside the requested span.
- Leap: 76% of melodic intervals are within the limit, but nearly every output has at least one violation.
- Length is set by the token budget. Outputs run 4–17 bars, because the model has no end-of-piece token.
- Tempo: 40% of samples are within 5% of the prompted 120 BPM.

## pass@k (`passk.py`, 256 samples per prompt)

- **Setup:** one caption-style single-constraint prompt per family, each using the loosest standard value: C major, final note C, range G3–A5, rhythm {16th, 8th, quarter}, leap ≤ octave.
- **Generation:** 512 new tokens, temperature 1.0, top_p 0.98, run on the RX 9070 XT (ROCm 7.14, bf16, ~450 tok/s).
- **Estimator:** the unbiased one from Chen et al. 2021.
- **Zero-variance groups:** the share of GRPO groups of 8 whose rewards are all identical, so the group gives no gradient.
  - *bin* = pass/fail reward.
  - *grd* = partial credit (share of notes in range, share of intervals within the leap limit, share of admissible durations).

| family | c / 256 | @1 | @2 | @4 | @8 | @16 | @256 | 0-var bin | mean grade | 0-var grd |
|---|---|---|---|---|---|---|---|---|---|---|
| key | 133 | 0.520 | 0.770 | 0.948 | 0.997 | 1.000 | 1.000 | 0.03 | 0.52 | 0.03 |
| final | 81 | 0.316 | 0.534 | 0.784 | 0.955 | 0.998 | 1.000 | 0.06 | 0.32 | 0.06 |
| range | 8 | 0.031 | 0.062 | 0.120 | 0.227 | 0.408 | 1.000 | 0.78 | 0.67 | 0.00 |
| rhythm | 24 | 0.094 | 0.179 | 0.327 | 0.550 | 0.803 | 1.000 | 0.50 | 0.53 | 0.00 |
| leap | 18 | 0.070 | 0.136 | 0.254 | 0.447 | 0.700 | 1.000 | 0.47 | 0.78 | 0.00 |

Passing samples are mostly real music: 2 to 29 distinct pitches, median 12 to 29. Only 4 of 264 use 3 pitches or fewer. But the rhythm and leap passers are heavily polyphonic: 92% of their onsets have more than one note. They pass because the top line of block chords moves smoothly and evenly, not because the model wrote a single melody line. A real RL run would need a monophony check in the gate, or the policy could learn this loophole.

## Capability boundary (`boundary.py`, 256 samples per prompt)

- **Prompts:** tight single values and combinations of loose values, plus an unconstrained control prompt (256 samples).
- **Control scoring:** the control is scored against every prompt's constraints, which gives a chance-level pass@k at matching k.
- **Generation:** same settings as above, on the GPU at batch 32 (62 min).
- **Raw numbers:** `boundary_results.json`.

| prompt | c/256 | @1 | @4 | @16 | @256 | control c/256 | control @1 | 0-var bin | 0-var grd | grade | control grade |
|---|---|---|---|---|---|---|---|---|---|---|---|
| key (C major) | 133 | 0.520 | 0.948 | 1.000 | 1.000 | 54 | 0.211 | 0.03 | 0.03 | 0.52 | 0.21 |
| key-rare (F# major) | 89 | 0.348 | 0.821 | 0.999 | 1.000 | 10 | 0.039 | 0.03 | 0.03 | 0.35 | 0.04 |
| final (C) | 81 | 0.316 | 0.784 | 0.998 | 1.000 | 55 | 0.215 | 0.06 | 0.06 | 0.32 | 0.21 |
| rhythm (16th/8th/qtr) | 24 | 0.094 | 0.327 | 0.803 | 1.000 | 10 | 0.039 | 0.50 | 0.00 | 0.53 | 0.49 |
| leap (≤ octave) | 18 | 0.070 | 0.254 | 0.700 | 1.000 | 24 | 0.094 | 0.47 | 0.00 | 0.78 | 0.81 |
| range (G3–A5) | 8 | 0.031 | 0.120 | 0.408 | 1.000 | 6 | 0.023 | 0.78 | 0.00 | 0.67 | 0.67 |
| key+final (C major, end on E) | 43 | 0.168 | 0.523 | 0.952 | 1.000 | 9 | 0.035 | 0.19 | 0.00 | 0.36 | 0.19 |
| key+rhythm | 17 | 0.066 | 0.242 | 0.678 | 1.000 | 1 | 0.004 | 0.56 | 0.00 | 0.55 | 0.35 |
| range+leap | 6 | 0.023 | 0.091 | 0.324 | 1.000 | 5 | 0.020 | 0.81 | 0.00 | 0.74 | 0.74 |
| key+range+leap | 2 | 0.008 | 0.031 | 0.121 | 1.000 | 2 | 0.008 | 0.94 | 0.00 | 0.63 | 0.56 |
| key+final+range+leap | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 1.00 | 0.00 | 0.53 | 0.48 |
| all 5 | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 1.00 | 0.00 | 0.56 | 0.48 |
| range-tight (C4–C5) | 0 | 0 | 0 | 0 | **0** | 1 | 0.004 | 1.00 | 0.00 | 0.36 | 0.39 |
| leap-tight (≤ 2 semitones) | 3 | 0.012 | 0.046 | 0.177 | 1.000 | 2 | 0.008 | 0.91 | 0.00 | 0.41 | 0.42 |
| rhythm-tight (quarters only) | 0 | 0 | 0 | 0 | **0** | 0 | 0 | 1.00 | 0.12 | 0.02 | 0.02 |

Monophonic outputs (under 5% of onsets with more than one note) are 0.8–2.7% for every prompt.

### Reading

1. **Three regimes, not two.**
   - **(a) Followed and reachable: key, final, and their combinations.**
     - pass@1 is well above control. F# major: 0.35 vs 0.04. key+final: 0.17 vs 0.035. key+rhythm: 0.066 vs 0.004.
     - Groups are rarely zero-variance.
     - This is the regime Yue et al. describe, where RLVR sharpens a capability that already exists.
   - **(b) Reachable but ignored: range, leap, and their combinations.**
     - pass@k is above 0, but it matches the control at every k: range 0.031 vs 0.023, range+leap 0.023 vs 0.020, key+range+leap identical.
     - Leap is even slightly below control. Mean partial credit equals control.
     - The text has no measurable effect on the output, so these passes are chance draws from the model's default distribution.
     - RL could still raise their frequency. But learning to *condition* on the requested value (G3–A5 vs C4–C5) is a new text-to-notes mapping, not sharpening of something already present.
   - **(c) Out of reach: four or more combined constraints, a tight range, quarter notes only.**
     - Zero of 256, and zero in the control too.
     - Pass/fail rewards give no signal at all here.
     - Partial credit still varies between samples (the zero-variance share is 0.00–0.12), but in (b) and (c) it tracks the control, so it rewards the model's habits rather than the instruction.
2. **Rhythm is borderline.** It's 2.4× control at pass@1 (0.094 vs 0.039), but the tight variant (quarters only) has a partial-credit score of 0.02, essentially never.
3. **Monophony is never followed** (about 2% of outputs). Every "melodic" check is really run on the top line of chords.

### Implication for the RL plan

- **Key, final and key-combinations are good RLVR targets as they are.**
- **Range, leap, tight rhythm and four or more constraints need something first.** That could be SFT on captions that state these properties (they can be computed from Lakh MIDI with the same verifiers), or a curriculum or partial-credit reward that starts from the chance-level successes. Plain pass/fail GRPO from this checkpoint would mostly see zero-variance groups.
- **Any RL run needs a monophony gate.** Otherwise the policy can satisfy melodic checks through chord top lines.

### Limits of this test

- One prompt, and one parameter value, per condition.
- Counts of 2–8 passes out of 256 carry wide uncertainty.
- An observed pass@256 of 1.0 only means at least one sample passed.
- The verifiers use an estimated beat grid and the top line of chords.
- Outputs are 512-token windows.

## Time-window rescoring (`rescore.py`, CPU, about 2 min)

MIDI-LLM never stops on its own; generation runs to the token budget. Generation is autoregressive, so stopping at time T gives the same outputs as generating longer and cutting at T. Rather than regenerate, the existing samples are re-scored inside a fixed window starting at the first onset:
- 4 bars for constraint prompts;
- 1 bar for the note/chord probe.

**Window placement:**
- *prompt*: at the prompted 120 BPM, so 8 s or 2 s.
- *est*: at each output's estimated tempo.

The two placements agree to within about 0.03 everywhere, so only *prompt* is shown.

**Families scored:** key, range, rhythm, leap. Final note, length and form are dropped: in from-scratch generation the model can't see where the window ends.

**Short outputs:** "short" means the music ends before the window does. That's about 20% of the 512-token samples and about 55% of the 60-token probe samples. Restricting to full-window samples changes no rate by more than 0.03.

**4-bar pass@1 vs control (256 samples per prompt):**

| prompt | pass@1 | control | pass@16 | pass@256 |
|---|---|---|---|---|
| key (C major) | 0.523 | 0.195 | 1.000 | 1.000 |
| key-rare (F# major) | 0.328 | 0.043 | 0.999 | 1.000 |
| key+final (scored as key only) | 0.457 | 0.195 | 1.000 | 1.000 |
| key+rhythm | 0.035 | 0.000 | 0.446 | 1.000 |
| range (G3–A5) | 0.043 | 0.039 | 0.516 | 1.000 |
| rhythm (16th/8th/qtr) | 0.039 | 0.023 | 0.482 | 1.000 |
| leap (≤ octave) | 0.129 | 0.195 | 0.898 | 1.000 |
| range+leap | 0.035 | 0.035 | 0.446 | 1.000 |
| key+range+leap | 0.008 | 0.008 | 0.121 | 1.000 |
| key+range+leap (+final dropped) | 0.020 | 0.008 | 0.278 | 1.000 |
| all 5 (final dropped) | 0 | 0 | 0 | 0 |
| range-tight (C4–C5) | 0.004 | 0.004 | 0.062 | 1.000 |
| leap-tight (≤ 2 st) | 0.016 | 0.012 | 0.229 | 1.000 |
| rhythm-tight (quarters) | 0 | 0 | 0 | 0 |

**Constraint benchmark at 4 bars** (caption style, 32 samples per family): key 0.41 vs control 0.11, range 0.03 vs 0.00, rhythm 0.00 vs 0.04, leap 0.13 vs 0.09. All constraints satisfied: k=1 0.14, k=2 0.17, k=3 0.06, k=4 0.

**Note/chord probe at 1 bar** (about 18 notes in the window):
- *Only the target pitch:* 0/~1,000 samples. *Only the target pitch class:* at most 0.01.
- *Every note in the requested chord:* 0.06–0.18 for C major, A minor and F# major (control 0.00–0.02), but 0.02–0.06 for G7 (control 0.03).
- *Exactly the chord's pitch classes:* 0.01–0.11.

**Reading:** a shorter window doesn't change the picture. Key is followed, while range, leap and rhythm sit at the control rate. Even within 1 bar the model never plays a single requested note on its own.

## Caveats

- The numbers aren't directly comparable to the paper's table. The output format differs (polyphonic MIDI vs monophonic ABC), meter isn't scored, the checks use an estimated beat grid, and decoding is sampling where the paper uses greedy.
- Samples are small: 32 per cell, so a 95% CI is about ±0.15 near 0.5.
- Rhythm checks on unquantized MIDI are strict, and the beat estimate's errors push them down further.
