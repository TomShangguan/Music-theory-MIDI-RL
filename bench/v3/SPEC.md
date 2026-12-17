# Benchmark v3: range per instrument, and instrument following

v3 is benchmark v2 with two changes:

1. **The range sentence is about named instruments, not about every note.** A prompt restricts one or more of
   the instruments its caption names, each with its own range.
2. **Instrument following is scored**: do the instruments the caption names play at all.

Key, polyphony limit, banned intervals, the gate and the scoring by stop time are v2's (`bench/v2/SPEC.md`,
`bench/v0/SPEC.md`). Approved 2026-12-02 (Alvin: "Yes, approve. So it's at V3 of the benchmark."; several
instruments per prompt with no cap, and the instrument score, the same day: "Yes, go ahead"). Built and tested
on CPU; no model has been run on the new prompts yet.

| | v2 | v3 |
|---|---|---|
| range sentence | "Every note lies between A1 and G4." One window of 20–35 semitones for all instruments | "The piano never goes below C4. The bass stays between E1 and B2." One sentence per restricted instrument; the others are free |
| kinds of limit | window | window (half), floor ("never goes below C4"), ceiling ("stays at or below E4") |
| who gets a range | every pitched note | piano, acoustic guitar, electric guitar, bass; never drums |
| how many instruments | – | 1 to as many of the four as the caption names, each number equally likely |
| items | `bench/v0/main.jsonl`, 15 combinations × 1,000 | the same rows for the 7 combinations without a range; 8,000 new rows for the 8 with one |
| scoring | pass rate by stop time, next to chance | the same; chance for a range is other items' ranges for the same instruments |
| instrument following | not scored | separate score on every prompt whose caption lists instruments |

## Why

A normal sample spans 41 semitones (median, first 30 s), so one window of 20–35 semitones for everything can
only be met by squeezing all instruments together. Three range-only RL pilots learned the range and ended on
2 to 4 pitch classes within a few semitones (`bench/rl/README.md`). One instrument's part spans 17 semitones at
the median, so a window per instrument asks for a register, which is what a range is used for: keep the piano in
the treble, keep the guitar out of the bass's way, stay on what the instrument can play.

Several instruments in one prompt make the request specific without narrowing anyone: one range is met by
chance in about 17% of samples, two together in about 3%, three in under 1%.

## The range rule

- Each range sentence names one instrument that the item's caption names. Every note of that instrument, in the
  scored part, must lie in its range. A floor has no upper limit, a ceiling no lower one.
- Each restricted instrument must play at least 8 notes in the scored part. Leaving it out is a fail.
- The range constraint is met when every restricted instrument meets its own. Partial score: the mean over the
  restricted instruments of the share of their notes in range (0 for one that does not play).
- An instrument is every GM program its caption names can stand for (MidiCaps' names are categories):

| instrument | caption names | GM programs | playable | home | window width | floor | ceiling |
|---|---|---|---|---|---|---|---|
| piano | Piano, Electric Piano, Honky-tonk Piano | 0–5 | A0–C8 | C2–C#6 | 32–39 | D#3–E4 | D#4–B4 |
| acoustic guitar | Acoustic Guitar | 24, 25 | E2–C6 | F#2–E5 | 22–29 | E3–D4 | C4–G4 |
| electric guitar | Electric, Clean Electric, Overdriven, Distortion Guitar | 26–30 | E2–E6 | E2–E5 | 19–26 | F#3–E4 | F3–F4 |
| bass | Electric, Acoustic, Fretless, Slap Bass | 32–37 | E1–G4 | E1–C#4 | 12–19 | A1–E2 | none |

- **Home** is the playable range clipped to the 2nd–98th percentile of that instrument's notes in real clips.
  Every window lies inside home, so no request leaves what the instrument can play.
- **Window width** runs from the median full span of a real part of that instrument to 7 semitones more: a
  normal part fits without being squeezed (57–72% of real parts fit at least one window).
- **Floors** lie between the 70th and 95th percentile of the lowest note of real parts, **ceilings** between the
  5th and 30th percentile of the highest note, so 5–30% of real parts already meet each one. The bass has no
  ceiling: only two values qualified.
- Numbers from 40,000 full-length real clips (`sft_v2`), first 30 s, parts with at least 8 notes:
  `bench/v0/inst_range_probe.py`, `bench/v0/results/inst_range_table_sft_v4_e1_q0.5.txt`.

**Why only four instruments.** They are named in 51 / 26 / 26 / 40% of the benchmark's captions (79% name at
least one) and, when named, played by the base model in 81–92% of samples by 30 s. Violin, cello, trumpet,
trombone, saxophones, clarinet and flute are named in 2–6% each and played in 53–73%: a range on them would
mostly measure whether the instrument shows up. They can be added with the same rule.

**Why no cap on the number.** More restricted instruments do not squeeze anything, since each keeps its own
window. What grows is the weight of presence: all three restricted instruments play by 30 s in 43% of the SFT
model's samples and 58% of the base model's. The report shows "all play" next to "all met" for each number.

## Instrument following

A caption lists up to five instruments (MidiCaps' `instrument_summary`, drums included). The score, at each stop
time: **every listed instrument has played at least 8 notes**, next to chance (another caption's list of the same
length), the mean share of listed instruments playing, and the number of unlisted instruments playing. It is
reported by how many instruments the caption lists, and for single instruments as played when named / when not.

- It is a separate score. It is not part of "all constraints met", so v2's pass rates stay comparable.
- It needs no sentence, so it is measured on every prompt whose caption lists instruments (92% of them).
- A name stands for every program MidiCaps files under it: `instrument_table.json`, recovered from the captions
  by `instruments.py table` (129 programs under 101 names; it rebuilds the list of every test caption). The
  match is by MidiCaps name, so an overdriven guitar for a caption's "electric guitar" counts as a miss.
- 92% of the listed names appear word for word in the caption text the model reads.

## Items

- `main.jsonl`: 15,000 items. `main_range.jsonl`: the 8,000 new ones (ids `v3_<combination>_<number>`), the
  only prompts a model has to be run on again.
- Of the 8,000: 5,501 restrict one instrument, 1,913 two, 531 three, 55 four (11,140 ranges in all: piano
  4,346, bass 2,885, acoustic guitar 1,960, electric guitar 1,949; 6,070 windows, 3,012 floors, 2,058 ceilings).
- A range item draws its caption from the 13,781 of 16,835 test captions that name one of the four instruments
  (1,925 of them solo captions, used with a polyphony limit of 1 as in v0, always with one instrument), then
  the number of instruments, then which ones. Key, polyphony and interval values are drawn as in v0.
- A range value: `{"parts": [...]}`, one part per restricted instrument, each
  `{"instrument", "programs", "kind", "low", "high"}`; the open side of a floor or ceiling is `null`. Each kind
  has four wordings, the last one held out for the benchmark; all range sentences of an item use the same one.

## Scoring

```
python bench/v3/prompts_v3.py main --captions bench/oscar/captions/midicaps_test_stripped_qwen38_27b.jsonl
python bench/v3/test_v3.py
python bench/v3/score.py --tag NAME --outputs "V0_RUN/out_*.jsonl" "V3_RANGE_RUN/out_*.jsonl"
python bench/v3/range_report.py --blind --outputs "V0_RUN/out_*.jsonl" --tag NAME
python bench/v3/range_respond.py --outputs "V3_RANGE_RUN/out_*.jsonl" --tag NAME
python bench/v3/instrument_report.py --items bench/v0/main.jsonl --outputs "V0_RUN/out_*.jsonl" --tag NAME
```

- The check is `reward.check_range_instruments` in `bench/v0/reward.py`, chosen when a range value has `parts`;
  v0's whole-sample range is unchanged and its items score as before (v2's numbers reproduce exactly).
- `score.py` needs the model's v0 / v2 outputs (for the 7 unchanged combinations) and its outputs on
  `main_range.jsonl`. It writes the pass rates by stop time, `<tag>_range.txt` (the range by number of
  restricted instruments, and by instrument and kind) and `<tag>_instruments.txt` (instrument following).

## Where it starts (no new generation)

**Range.** `range_report.py --blind` pairs a model's existing v0 samples with a v3 range drawn for their caption.
The model never saw it, so the result is the chance level v3 starts from (`results/blind_*_range.txt`). Range
met at 10 / 20 / 30 s, with how often all restricted instruments play:

| restricted | base MIDI-LLM: met | all play | SFT (`sft_v4_e1` step 6506): met | all play |
|---|---|---|---|---|
| 1 | 16.1 / 12.9 / 11.7% | 88 / 90 / 91% | 20.5 / 17.7 / 15.9% | 74 / 82 / 85% |
| 2 | 3.2 / 2.4 / 2.5% | 68 / 72 / 74% | 3.0 / 3.3 / 2.9% | 39 / 54 / 59% |
| 3 or 4 | 0.2 / 0.0 / 0.0% | 53 / 56 / 57% | 0.9 / 0.7 / 0.4% | 26 / 39 / 42% |
| any | 12.0 / 9.6 / 8.8% | 81 / 84 / 84% | 14.8 / 12.9 / 11.6% | 62 / 72 / 75% |

"Met" equals "other" throughout (SFT, any: 14.8 against 14.4%). v2's whole-sample range stood at 7.8% against
7.1% chance.

**Instrument following**, on the stored v0 samples (`results/v0_*_instruments.txt`): all listed instruments
play, at 10 / 20 / 30 s, against chance:

| listed | base MIDI-LLM | SFT (`sft_v4_e1` step 6506) |
|---|---|---|
| 1 | 98 / 99 / 99% | 95 / 98 / 99% |
| 2 | 59 / 63 / 64% | 40 / 48 / 53% |
| 3 | 47 / 50 / 53% | 37 / 44 / 46% |
| 4 | 31 / 34 / 35% | 12 / 19 / 21% |
| 5 | 14 / 17 / 18% | 4 / 7 / 9% |
| any | 40.5 / 42.8 / 43.5% (chance 11%) | 26.5 / 30.5 / 31.9% (chance 9%) |

Mean share of listed instruments playing: base 75 / 78 / 79%, SFT 58 / 67 / 70%. Real clips are no cleaner at
short stops: in 2,046-token real clips a named piano, acoustic guitar, electric guitar or bass has played by
10 s in 73 / 76 / 63 / 55% (`bench/v0/results/inst_follow_real_sft_v4.txt`), which is what the SFT model
reproduces (78 / 74 / 59 / 55%; base 85 / 87 / 78 / 87%).

## First results (2026-12-03)

Base MIDI-LLM against `sft_v5_e1` (one pass over `sft_v5` from the base model: the set built for v3, with
per-instrument range labels and only clips in which the listed instruments play). Generation: job 9991041,
`bench/v3/bench_v3_job.sh` (the base model's 7,000 shared items come from its stored run `v0_main_p148`).
Files: `results/v3_base*` and `results/v3_sft_v5_e1_step2409*`. All numbers at 10 / 20 / 30 s; in brackets the
same samples checked against another item's values.

| all 15,000 items | base MIDI-LLM | `sft_v5_e1` step 2409 |
|---|---|---|
| all constraints met | 11.4 / 8.6 / 7.6% (9.7 / 7.7 / 6.9) | 22.6 / 18.0 / 15.5% (13.8 / 11.0 / 9.8) |
| key | 11.8 / 8.2 / 6.9% (3.9 / 2.6 / 2.1) | 46.4 / 37.2 / 31.9% (8.7 / 6.2 / 5.3) |
| range, per instrument | 12.1 / 9.6 / 8.7% (11.8 / 9.2 / 8.4) | 15.3 / 13.4 / 12.1% (15.5 / 13.4 / 12.2) |
| polyphony | 59.5 / 55.1 / 53.3% (58.9 / 54.8 / 53.1) | 72.0 / 69.7 / 66.8% (67.2 / 65.8 / 63.7) |
| polyphony, limit 1 | 4.2 / 2.9 / 2.3% | 56.9 / 54.6 / 51.6% |
| polyphony, limit 4 (limit-8 prompts against 4) | 47.3 / 38.9 / 35.8% (46.4 / 39.4 / 36.8) | 58.3 / 51.6 / 46.6% (57.6 / 50.1 / 45.6) |
| intervals | 25.6 / 17.6 / 14.8% (25.0 / 17.6 / 14.8) | 37.6 / 27.0 / 21.8% (37.8 / 26.8 / 22.0) |
| median pitched notes scored | 144 / 289 / 370 | 76 / 184 / 285 |

- **Learned by fine-tuning: key and limit 1.** Everything else equals its bracket: the higher pass rates for
  range and intervals come from sparser output (half the notes by 10 s), not from following the request.
- **Range is not followed by either model.** By number of restricted instruments, all met (other) and all play:

| restricted | base: met | all play | `sft_v5_e1`: met | all play |
|---|---|---|---|---|
| 1 | 16.3 / 13.1 / 11.9% (15.6 / 12.2 / 11.3) | 89 / 91 / 92% | 21.0 / 18.3 / 16.5% (21.0 / 18.6 / 16.7) | 78 / 87 / 88% |
| 2 | 3.5 / 2.3 / 2.0% (3.3 / 2.1 / 1.9) | 75 / 79 / 80% | 3.5 / 3.2 / 2.9% (5.4 / 3.7 / 3.0) | 53 / 68 / 73% |
| 3 or 4 | 1.2 / 0.3 / 0.3% (0.7 / 0.2 / 0.2) | 58 / 62 / 62% | 0.7 / 0.5 / 0.3% (0.7 / 0.5 / 0.5) | 35 / 51 / 54% |
| any | 12.1 / 9.6 / 8.7% (11.5 / 8.9 / 8.2) | 84 / 86 / 87% | 15.3 / 13.4 / 12.1% (15.8 / 13.7 / 12.2) | 69 / 80 / 82% |

  `range_respond.py` (`results/*_range_respond.txt`, at 20 s, parts that play): share of a part's notes inside
  the requested range 69.2%, inside another item's range 68.6% (`sft_v5_e1`; base 68.9 / 68.3%); correlation of
  the requested bound with the part's lowest or highest pitch between -0.03 and 0.02 for both models; the same
  for the three wordings in the fine-tuning set and the held-out one.
- **Instrument following is kept.** All listed instruments play: base 35.7 / 38.3 / 39.1% (chance 12%),
  `sft_v5_e1` 32.9 / 40.1 / 43.0% (chance 11%); unlisted instruments playing 0.75 / 0.81 / 0.83 against
  0.53 / 0.67 / 0.72. Entries are later than the base model's, which is also why fewer restricted instruments
  have their 8 notes by 10 s.
- **Against `sft_v4_e1`** (2.7 times the rows and steps), on the 7,000 items all three models share
  (`bench/v0/results/shared7k_*_by_time.txt`): all constraints met base 20.1 / 15.3 / 13.5%, `sft_v4_e1`
  42.1 / 34.0 / 29.5%, `sft_v5_e1` 38.9 / 31.8 / 27.3%; key 14.6 / 10.0 / 8.6%, 49.5 / 41.6 / 36.5%,
  47.4 / 39.0 / 33.5%; limit 1 5.7 / 4.3 / 3.5%, 59.5 / 56.3 / 53.2%, 55.7 / 54.1 / 51.7%; all listed instruments
  play 35.8 / 38.5 / 39.2%, 26.5 / 30.4 / 31.6%, 32.9 / 40.0 / 43.0%.

## RL for v3 (built 2026-12-03)

The trainer draws v3's prompts with `grpo.py --bench v3` and credits the range per instrument: design, null
test and runs are in `bench/rl/README.md` ("Benchmark v3: a range per named instrument").

## First RL model on v3: `rl_v3_keyrange` step 200 (2026-12-03)

RL from `sft_v5_e1` with credit for key and the per-instrument range on all 15 combinations, 213 steps on one
L40S (`bench/rl/README.md`, "First v3 run"); the adapter of step 200 folded into the model (merge check OK) and
run on all 15,000 prompts with the settings of the two models above. Generation: job 10031471
(`bench/rl/bench_adapter_job.sh`, regular `gpu` partition, 1 h 8 min). Files:
`results/v3_rl_v3_keyrange_step200*`. Numbers at 10 / 20 / 30 s; in brackets the same samples checked against
another item's values.

| all 15,000 items | base MIDI-LLM | `sft_v5_e1` step 2409 | `rl_v3_keyrange` step 200 |
|---|---|---|---|
| all constraints met | 11.4 / 8.6 / 7.6% (9.7 / 7.7 / 6.9) | 22.6 / 18.0 / 15.5% (13.8 / 11.0 / 9.8) | 30.3 / 25.1 / 22.6% (13.8 / 10.9 / 9.7) |
| all constraints met, whole sample | 6.6% (5.9) | 9.6% (6.4) | 17.6% (6.8) |
| key | 11.8 / 8.2 / 6.9% (3.9 / 2.6 / 2.1) | 46.4 / 37.2 / 31.9% (8.7 / 6.2 / 5.3) | 96.4 / 96.2 / 95.5% (13.7 / 11.6 / 10.9) |
| range, per instrument | 12.1 / 9.6 / 8.7% (11.8 / 9.2 / 8.4) | 15.3 / 13.4 / 12.1% (15.5 / 13.4 / 12.2) | 17.3 / 14.1 / 12.5% (16.6 / 13.9 / 12.5) |
| polyphony | 59.5 / 55.1 / 53.3% (58.9 / 54.8 / 53.1) | 72.0 / 69.7 / 66.8% (67.2 / 65.8 / 63.7) | 73.0 / 67.9 / 64.8% (67.6 / 64.1 / 62.2) |
| polyphony, limit 1 | 4.2 / 2.9 / 2.3% | 56.9 / 54.6 / 51.6% | 57.2 / 52.6 / 47.1% |
| polyphony, limit 4 (limit-8 prompts against 4) | 47.3 / 38.9 / 35.8% (46.4 / 39.4 / 36.8) | 58.3 / 51.6 / 46.6% (57.6 / 50.1 / 45.6) | 55.9 / 46.5 / 42.5% (54.4 / 44.9 / 40.5) |
| polyphony, limit 8 | 93.3 / 91.7 / 90.8% | 91.7 / 93.7 / 93.0% | 96.3 / 95.3 / 94.2% |
| intervals | 25.6 / 17.6 / 14.8% (25.0 / 17.6 / 14.8) | 37.6 / 27.0 / 21.8% (37.8 / 26.8 / 22.0) | 35.8 / 23.8 / 19.4% (35.9 / 23.7 / 19.5) |
| all listed instruments play (chance 11–12%) | 35.7 / 38.3 / 39.1% | 32.9 / 40.1 / 43.0% | 38.7 / 46.1 / 48.7% |
| median pitched notes scored | 144 / 289 / 370 | 76 / 184 / 285 | 100 / 231 / 330 |

- **RL adds key.** 46% → 96% at 10 s and it no longer decays with length (32% → 96% at 30 s, 22% → 91% on the
  whole sample). All constraints met rise by 7.7 / 7.1 / 7.1 points over the SFT model (whole sample 9.6 →
  17.6%); the brackets do not move, so the gain is following, not sparser output. By combination at 10 s: key
  48.0 → 96.1%, key + polyphony 44.2 → 69.7%, key + intervals 23.9 → 37.0%.
- **The per-instrument range is still not followed.** Met 17.3 / 14.1 / 12.5% against 16.6 / 13.9 / 12.5% for
  another item's range. The two points over the SFT model at 10 s come from the restricted instruments being
  there (all play 69 → 81% of range prompts at 10 s, 82 → 89% at 30 s), not from their notes. `range_respond.py`
  at 20 s: notes inside the requested range 70.7% against 69.4% for another item's (SFT 69.2 / 68.6%);
  correlation of the requested bound with the part's lowest or highest pitch +0.005 and −0.009.

| restricted | `sft_v5_e1`: met | all play | `rl_v3_keyrange` step 200: met | all play |
|---|---|---|---|---|
| 1 | 21.0 / 18.3 / 16.5% (21.0 / 18.6 / 16.7) | 78 / 87 / 88% | 23.1 / 19.0 / 16.9% (21.3 / 17.9 / 16.1) | 88 / 93 / 94% |
| 2 | 3.5 / 3.2 / 2.9% (5.4 / 3.7 / 3.0) | 53 / 68 / 73% | 5.6 / 4.3 / 3.5% (5.4 / 3.7 / 3.1) | 69 / 79 / 82% |
| 3 or 4 | 0.7 / 0.5 / 0.3% (0.7 / 0.5 / 0.5) | 35 / 51 / 54% | 0.9 / 0.3 / 0.2% (1.9 / 0.7 / 0.3) | 53 / 67 / 70% |
| any | 15.3 / 13.4 / 12.1% (15.8 / 13.7 / 12.2) | 69 / 80 / 82% | 17.3 / 14.1 / 12.5% (16.1 / 13.2 / 11.8) | 81 / 88 / 89% |

- **Instrument following improves**: all listed instruments play 32.9 → 38.7% at 10 s and 43.0 → 48.7% at
  30 s (chance 11%), above the base model at every stop; a named piano plays by 10 s in 88% of its captions
  (SFT 78%), an electric bass in 80% (64%). Probably the missing-instrument charge and the earlier, denser
  entries it pays for (instruments it does not name, such as drums and strings, also play more often); not
  isolated by a control run.
- **Side effects.** The output is denser than the SFT model's (median 100 against 76 pitched notes by 10 s;
  the base model has 144). The limit of 4 loses 2.4 / 5.1 / 4.1 points and the limit of 1 holds at 10 s
  (57.2%) but loses 2.0 / 4.5 points at 20 / 30 s; the limit of 8 gains. Intervals stay at their bracket.
  A single line throughout under a limit of 4 or 8 is rarer than before (multi-instrument captions: 5.8 →
  3.4% at 10 s).
