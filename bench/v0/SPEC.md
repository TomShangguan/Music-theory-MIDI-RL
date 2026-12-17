# Benchmark v0

Constraints that need no tempo, meter or bar lines. Rhythm, bar-end target notes and bar counts are
left out; they belong to the drum count-in experiment (`bench/drum_sync.py`).

## Files

| file | what |
|---|---|
| `prompts.py` | prompt generator; also the RL environment's sampler (`sample_item`) |
| `reward.py` | checker / reward on AMT tokens, and the benchmark report (`score`) |
| `test_v0.py` | self-tests (witnesses, single-constraint mutations, gate, whole-sample and 15 s window scoring, nesting, pairing, per-instrument polyphony) |
| `analyze_main.py` | scores a main-set run: report, gate causes, shuffled-constraint baseline, pass rate by value |
| `cmp_runs.py` | paired bootstrap comparison of two scored runs on the same constraint values (`--family` to keep one type) |
| `by_length.py` | pass rates on the first N tokens of every sample, for several N |
| `by_time.py`, `by_time_compare.py`, `by_time_chart.py` | pass rates with a time stop at T seconds (existing runs cut and re-scored), a side-by-side table of several runs, and the charts of pass rate by stop time |
| `captions_dev.jsonl` | 8 hand-stripped captions for tests; the real pool is MidiCaps test captions |

## Constraints

| type | sampled | passes when | partial score |
|---|---|---|---|
| key | 1 of 30 names (15 major + their relative minors) | every pitched note is in the scale (natural minor; relative/enharmonic keys are the same set) | share of notes in the scale |
| range | low A1–C3, width 20–35 semitones | every pitched note is inside [low, high] (MIDI 60 = C4) | share of notes in range |
| polyphony | max 1, 4 or 8, per instrument | within each instrument, at no onset of that instrument do more than max of its notes sound (overlaps < 30 ms ignored) | share of (instrument, onset) points within the limit |
| intervals | 1–2 banned distances from {1, 2, 6, 8, 10, 11, 13} semitones | no two notes overlapping > 30 ms are a banned *exact* distance | share of clean simultaneous pairs |

The 15 combos are all non-empty subsets of the four types.

**Polyphony is per instrument** (since 2026-11-17), like a synth per DAW track with `max` voices.
- Items carry `{"max": m, "scope": "instrument"}`. Wordings: "Each instrument plays at most m notes at once"; for m = 1, "Each instrument plays one note at a time".
- Notes are split by GM program; drums don't count.
- A unison on two instruments is two notes. Within one instrument, a duplicate of the same pitch at the same onset counts once.
- Items without `scope` (the older item files, e.g. `main_poly_global.jsonl`) keep the old rule: distinct pitches sounding across all instruments together. So older runs still rescore unchanged.
- **Limits are 1, 4 or 8** (since 2026-11-17, drawn uniformly): 1 is a single line per instrument, 4 leaves room for triads, 8 for larger chords. Before that the limit was any of 1–8 (`main_poly1to8.jsonl`).

## Prompts

- **Text:** the caption, then one sentence per constraint, in shuffled order.
- **Wordings:** each type has 4 wordings. The fourth is held out: the benchmark uses it, the RL training split never does.
- **Key names:** sharps and flats are written either as symbols (`Bb`) or spelled out (`B-flat`).

**Pairing rules:**
- A polyphony limit of 1 ("just a melody") only goes with solo captions: at most 1 pitched instrument. The count comes from the dataset's instrument list, or from keywords when the list is missing; drums don't count. 3,410 of the 16,835 test captions are solo.
- Limits 4 and 8 go with any caption, since they apply to each instrument separately. In the main set those captions name a median of 4 pitched instruments (p90 5).
- Intervals are never paired with polyphony 1: on a solo caption, one line has no simultaneous intervals, so the ban would be met automatically.
- Item sets before 2026-11-17 (`main_poly1to8.jsonl`, `main_poly_global.jsonl`) used the rule from the global count instead: a limit of m only with captions naming at most m pitched instruments.

**Seeding:** item `i` of a combo depends only on `(seed, combo, i)` and the sorted caption pool. That means:
- the first 1,000 items of a 5,000-per-combo draw are exactly the 1,000-per-combo set;
- RL draws fresh items with `sample_item` on train-split captions.

## Scoring (`reward.py`)

**Rule since 2026-12-01 (Alvin: "Yes, time stop"): the benchmark's result is the pass rate as a function of the stop time.**
- Generation is unchanged: 2,046 tokens per sample, no stop during generation.
- Scoring: each sample is cut at the first event starting at or after T seconds (or at 2,046 tokens if that comes
  first) and scored with the gate and checks below. `by_time.py` does this for T = 5, 10, 15, 20, 30, 45, 60, 90 s.
- Report the curve next to chance (another item's values), with 10, 20 and 30 s as the main stops (the RL reward
  averages the same three). There is no single headline number.
- The whole-sample score (the rule from 2026-11-16 to 2026-11-30, described below) stays in every table as the
  "full" row, for comparison with earlier results.

- **Input:** notes are read from the AMT tokens directly, not from `.mid` files. AMT's MIDI writer drops repeated same-pitch notes that touch.
  - Drums are ignored.
  - The parser walks by token class, so a stray token is skipped (and counted as `malformed`) without shifting every later note. vLLM produced one such misaligned sample in 1,002.
  - REST events `(t, dur 0, REST)` are AMT's padding for gaps. They are skipped, are not malformed, and do not count as music reaching time `t`.
- **Generation (MIDI-LLM's rule):** every sample is exactly `max_tokens` 2046 = 682 notes, with no time stop (`gen_vllm.py --stop_s 0`). This matches MIDI-LLM's own scripts: their vLLM run allows only MIDI tokens, so no end token can be sampled, and they never stop on time.
  - Where 2046 comes from: the model was trained on 2,048-token MIDI sequences (about 30 s) after a text prefix of up to 256 tokens (arXiv 2511.03942, Table 1). One slot holds the MIDI start token, and the rest is rounded down to whole 3-token notes.
  - Why not longer: we keep generation inside the trained length.
  - The sample's length in seconds varies with density: a dense sample is short, a sparse one long. In `v0_main_full` the last onset has a median of 28.5 s (p10 13.8 s, p90 69.5 s).
  - AMT time tokens end at 99.99 s. 3.1% of samples reach 99 s before 2,046 tokens. From there the model stacks every remaining note on one tick (9950 in the cases checked, up to 279 notes). Most such samples (204 of 471) fail the 64-event gate below. The 261 that stay under it pass 0.034 vs 0.046 for the rest. They are kept, as in MIDI-LLM's pipeline.
  - Onsets that go backward are timing jitter: 96% of steps are at most 10 ticks (100 ms), and the 15 s runs had them too. Malformed tokens: 403 in 28 of 15,000 samples, mostly after 99 s.
- **Scored notes:** every note of the sample (`window_s` null in the items). None of the v0 constraints involves time.
  - Every sample has the same number of note events (682, drums and rests included). So the strict "every note" checks see the same number of chances to fail whatever the density.
  - With a time window, dense samples would be judged on more notes.
- **Gate:** an output needs at least 16 pitched notes, and no onset with more than 64 events. Otherwise every constraint fails with a score of 0.
  - The 16-note rule blocks drum-only or near-empty output, which would pass the polyphony and interval checks.
  - The 64-event rule is MIDI-LLM's own validity check (`has_excessive_notes_at_any_time`). Their scripts drop such samples; here they count as failures, so nothing is hidden.
- **Old 15 s window (still supported):** an item with `window_s` 15 scores only notes starting before 15 s and clips notes crossing it. It also requires some note at 12 s or later.
  - Runs before 2026-11-16 used this mode with generation stopped at the first note after 15 s.
  - In that setup, the 2046 cap cut 13% of samples short of 15 s, and about 6% failed the gate for it.
  - Continuing those samples to 3,900 tokens (`results/v0_main_q38_cap3900_*`) left pass@1 unchanged (0.071 vs 0.072).
- **RL reward:** `reward(tokens, item)` gives 1/0 for all-pass, or the mean partial score with `graded=True`.

## Time stop, re-scored (2026-11-30; adopted 2026-12-01)

Why it came up: with the SFT model 14.6% of samples reach AMT's 99 s limit before 2,046 tokens (65% of the
limit-1 prompts, 39% of solo captions; base model 3.0%). A single line cannot fit 682 notes into 99 s, so the
whole-sample rule mostly measures speed there, and RL learns to leave the line (`bench/rl/README.md`,
`rl_pn_all_keycred`).

`by_time.py` scores every sample as if generation had ended at the first event starting at or after T seconds,
or at 2,046 tokens, whichever comes first. Events are written in time order (a stop loses under 1 event per
sample to steps back in time), so existing runs are cut and re-scored; nothing is generated again. The gate is
unchanged (16 pitched notes, 64 events per onset). Unlike the old 15 s window there is no 12 s reach rule: a
sample that ends before T has used all its tokens. Its row "full" reproduces the whole-sample numbers.

`by_time_compare.py` puts runs side by side: `results/by_time_compare_base_sft_keyrl.txt` (base MIDI-LLM
`v0_main_p148`, SFT `sft_v4_e1` step 6506, SFT + key RL `rl_pn_key2` step 40; 15,000 samples each).
Requested value / another item's value:

| stop | 15 s | 20 s | 30 s | full |
|---|---|---|---|---|
| ended by the stop: base, SFT, key RL | 86%, 97%, 96% | 72%, 91%, 87% | 46%, 72%, 65% | none |
| passes the gate: base, SFT, key RL | 98.3%, 96.9%, 98.7% | 98.6%, 98.1%, 99.3% | 98.8%, 98.8%, 99.6% | 97.5%, 92.2%, 99.7% |
| median pitched notes scored: base, SFT, key RL | 215, 115, 136 | 282, 166, 196 | 365, 263, 306 | 450, 460, 492 |
| all constraints met, base | 8.7% / 7.9% | 7.8% / 7.2% | 6.8% / 6.5% | 5.8% / 5.5% |
| all constraints met, SFT | 21.2% / 12.8% | 18.5% / 11.5% | 15.7% / 10.0% | 9.7% / 6.6% |
| all constraints met, key RL | 29.0% / 13.9% | 26.5% / 12.4% | 23.6% / 10.9% | 18.7% / 8.5% |
| key, SFT → key RL | 46.4% → 96.7% | 42.7% → 97.0% | 37.2% → 96.9% | 25.4% → 96.5% |
| limit of 1 kept when asked, SFT → key RL | 62.0% → 51.4% | 58.8% → 45.7% | 55.8% → 36.1% | 9.4% → 1.3% |
| single line on solo captions without that sentence, SFT | 12–14% | 11–13% | 10–11% | 2–3% |
| range, SFT | 9.3% / 8.5% | 7.8% / 7.1% | 6.2% / 5.6% | 3.0% / 3.0% |
| intervals, SFT | 38.4% / 38.1% | 33.4% / 33.4% | 27.6% / 27.6% | 18.9% / 18.9% |

**The pass rate is a function of the stop time** (Alvin, 2026-11-30), so the result is a curve, not one number.
The runs are scored at 5, 10, 15, 20, 30, 45, 60 and 90 s; `by_time_chart.py` draws `results/by_time_all.png`
(all constraints met, requested and chance, one panel per run) and `results/by_time_limit1.png` (limit of 1).
All constraints met, requested / another item's values:

| stop | 5 s | 10 s | 15 s | 20 s | 30 s | 45 s | 60 s | 90 s | full |
|---|---|---|---|---|---|---|---|---|---|
| SFT | 21.5 / 13.0 | 23.7 / 14.1 | 21.2 / 12.8 | 18.5 / 11.5 | 15.7 / 10.0 | 13.9 / 9.2 | 13.1 / 8.8 | 12.2 / 8.5 | 9.7 / 6.6 |
| SFT + key RL | 29.4 / 15.1 | 32.2 / 15.7 | 29.0 / 13.9 | 26.5 / 12.4 | 23.6 / 10.9 | 21.6 / 9.9 | 20.2 / 9.5 | 18.9 / 8.5 | 18.7 / 8.5 |
| limit of 1 kept, SFT | 42.7 | 62.3 | 62.0 | 58.8 | 55.8 | 51.3 | 47.7 | 39.4 | 9.4 |
| limit of 1 kept, key RL | 40.7 | 54.2 | 51.4 | 45.7 | 36.1 | 25.7 | 13.7 | 1.9 | 1.3 |

- The curve rises to 10 s and falls from there. Under 10 s the 16-note gate decides: at 5 s only 67% of the SFT
  model's samples pass it (92% at 10 s), so stops under about 10 s need another gate or are left out.
- From 45 s on, fewer than half of the SFT model's samples are ended by the stop; the rest ran out of tokens.
- Key RL does not remove the limit of 1, it shortens how long the line lasts: close to the SFT model at 10 s
  (54% against 62%), near zero at 90 s (2% against 39%).
- The SFT model's whole-sample 9.4% against 39.4% at 90 s is the 99 s limit alone.

- The gain of key RL over the SFT model is about 8 points at every stop (7.8, 8.0, 7.9; 9.0 on whole samples).
- With a stop the limit of 1 can be measured: the SFT model keeps it in 56–62% of samples (9.4% on whole
  samples). Key RL weakens it at every stop, more at longer ones.
- The cost is the one named above under "Scored notes": samples no longer have the same number of notes, so
  sparse output passes more easily (the "other" values rise too). Read every rate against "other".
- This is the rule the benchmark had before 2026-11-16 (15 s), minus the reach rule that failed the base
  model's dense samples.

## Report

```
python bench/v0/reward.py score --items bench/v0/main.jsonl --outputs OUT.jsonl [--baseline BASE_OUT.jsonl]
```

The report has pass@1 (and pass@k when there are several samples per id), the gate rate and pass rate by constraint type. Rows are given overall, by number of constraints and by combo.

`--baseline` takes caption-only generations, one or more per caption, with ids `cap_<caption_id>` from `prompts.py baseline`. Each is scored against every item that uses that caption. This shows how often the constraints pass without the constraint text.

## Main set

1,000 items per combo, so 15,000 prompts, 1 sample each:

```
python bench/v0/prompts.py main --captions bench/oscar/captions/midicaps_test_stripped_qwen38_27b.jsonl
```

The captions were stripped by Qwen3.8-27B-FP8 (`bench/oscar/README.md` has the comparison). The result is `main.jsonl` (whole-sample scoring, `window_s` null, per-instrument polyphony with limits 1, 4, 8), sha256 `d6e02b…798c`.
- Its 7,000 items without polyphony are identical to every earlier whole-sample set. Its 8,000 polyphony items have new limits, and 5,174 of them new captions too. `main_poly148_items.jsonl` (sha256 `47a5c2…20de8`) is that subset, used for the rerun.
- Limits in the polyphony items: 1 on 1,309 items, 4 on 3,310, 8 on 3,381. Only 4 and 8 go with intervals.
- Older sets, kept for rescoring:
  - `main_poly1to8.jsonl` (sha256 `2cdcba…dd94`): per-instrument limits 1–8, the item file for `v0_main_pi`. Its polyphony subset is `main_poly_items.jsonl` (`f41e8f…d365`).
  - `main_poly_global.jsonl` (sha256 `d2e224…9a4a`): polyphony counted across all instruments, the item file for `v0_main_full`.

`main_q38_w15.jsonl` (sha256 `a17d9b…4a6b`) has the same prompts with `window_s` 15. It scores the 15 s runs `v0_main_q38` and `v0_main_q38_cap3900` (pass `--items bench/v0/main_q38_w15.jsonl`). The first run used Qwen3-30B-A3B captions (`midicaps_test_stripped.jsonl`). Its set is kept as `main_q3_30b.jsonl` (sha256 `0e0457…bf50`). Both sets have the same constraint values item for item; only the captions differ. On the same model and settings, the two scored the same within noise (`results/v0_main_vs_q38_paired.txt`, made by `cmp_runs.py`).

**Headline run `v0_main_p148`** (2026-11-17; `results/v0_main_p148_*`): per-instrument limits 1, 4, 8, scored with `main.jsonl`.
- Outputs: `bench/oscar/outputs/v0_main_p148/merged.jsonl`. That is the 7,000 non-polyphony samples of `v0_main_full` plus 8,000 new polyphony samples from job 9234232 (input `main_poly148_items.jsonl`, 1 shard, `--stop_s 0`; all 2,046 tokens with finish_reason "length").
- pass@1 0.058. By number of constraints: 0.159 (1), 0.033 (2), 0.009 (3), 0.005 (4). Gate 0.975, mean partial 0.762.
- Polyphony passes 0.524 vs 0.509 with a shuffled limit, so the model still ignores it. Per limit it passes as often as the same limit did in `v0_main_pi`:

  | limit | 1 | 4 | 8 |
  |---|---|---|---|
  | pass | 0.01 | 0.34 | 0.89 |
  | peak notes sounding on one instrument, median (p90) | 6 (10) | 5 (9) | 5 (9) |

- **Limit 1** (solo captions): 98% of piano parts break it, and 62% of violating onsets are chords.
- **Limit 4:** piano parts break it 65% of the time, guitars 27–57%, strings 32%, basses never. Two thirds of violating onsets are held notes overlapping new ones, not chords of 5 or more starting together. Solo captions pass 0.27, 3 instruments 0.48.
- **Limit 8:** passed 0.89. Solo piano is the main failure (0.79 on solo captions), mostly from held notes (80% of violating onsets).

**Run `v0_main_pi`** (2026-11-17; `results/v0_main_pi_*`): per-instrument polyphony with limits 1–8; rescore with `--items bench/v0/main_poly1to8.jsonl`.
- Outputs: `bench/oscar/outputs/v0_main_pi/merged.jsonl`. That is the 7,000 non-polyphony samples of `v0_main_full` (same prompts and rules) plus 8,000 new polyphony samples. Those came from job 9230578: input `main_poly_items.jsonl`, 1 shard, `--stop_s 0`, 35 min of generation; all are 2,046 tokens with finish_reason "length".
- pass@1 0.061. By number of constraints: 0.168 (1), 0.035 (2), 0.007 (3), 0.000 (4). Gate 0.975, mean partial 0.763.
- Polyphony passes 0.475 vs 0.456 with a shuffled limit. By limit:

  | limit | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
  |---|---|---|---|---|---|---|---|---|
  | pass | 0.02 | 0.06 | 0.18 | 0.34 | 0.51 | 0.69 | 0.81 | 0.89 |

- The wording has no effect. `results/v0_main_full_pi_rescore_*` is the old outputs (prompt said "across all instruments") scored per instrument. Paired against it on the 8,000 polyphony items (`results/v0_main_pi_wording_paired.txt`), every difference is within noise: polyphony pass 0.484 vs 0.479. The rise from 0.045 to 0.061 overall comes from the per-instrument check being easier, not from the model following it.
- Low limits fail on real chords. At limits 1–2 (old outputs), 72% of violating onsets have more notes than the limit starting together. The rest are a held note overlapping the next by a median 160 ms. 94% of piano parts and 89% of guitar parts break those limits; bass parts mostly don't (9%).

**Run `v0_main_full`** (polyphony across all instruments; rescore with `--items bench/v0/main_poly_global.jsonl`). 2026-11-16, jobs 9203806–9203808, 3 shards, `--stop_s 0`; `results/v0_main_full_*`:
- Generation: every sample is 2,046 tokens with finish_reason "length". It took 64 min of generation on one L40S.
- Gate 0.974: 142 samples have fewer than 16 pitched notes, and 250 have more than 64 events at one onset.
- pass@1 0.045. By number of constraints: 0.115 (1), 0.029 (2), 0.010 (3), 0.002 (4). Mean partial 0.737.
- Real vs shuffled pass, gate-passing samples:
  - key 0.059 vs 0.017;
  - range 0.020 vs 0.020;
  - polyphony 0.271 vs 0.298;
  - intervals 0.144 vs 0.145.
  - Only key is followed, as in the 15 s runs.
- Against the 15 s run `v0_main_q38` (`results/v0_main_q38_vs_full_paired.txt`; same prompts, new samples):
  - pass@1 is 0.026 lower [−0.031, −0.022];
  - strict passes drop for every type, and shuffled passes drop by the same amount;
  - partial scores barely move.
  - This comes from judging about twice as many notes (median 459 pitched notes vs 207), not from worse music.
- Pass rate still rises with sample length. Gate-passing samples pass 0.033 when the last onset is under 20 s and 0.073 at 70–99 s, with the same 682 events. Sparser output passes more often even when it is judged on the same number of notes.
