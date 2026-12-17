# Benchmark v2: pass rate by stop time

v2 is benchmark v0 with one change: **the result is a curve over time, not one number.** The prompts,
constraints, gate and checks are v0's and are not copied here (`bench/v0/prompts.py`, `reward.py`, `main.jsonl`,
`SPEC.md`). Adopted 2026-12-01 (Alvin: "Yes, time stop"); named v2 the same day. Work in progress.

| | v0 (2026-11-16 to 2026-11-30) | v2 |
|---|---|---|
| prompts | 15 combinations of key, range, polyphony limit, banned intervals; 1,000 items each | the same file, `bench/v0/main.jsonl` |
| generation | 2,046 tokens per sample, no stop | the same; outputs of v0 runs are reused as they are |
| what is scored | the whole sample | the sample cut at T seconds, for T = 5, 10, 15, 20, 30, 45, 60, 90 |
| result | one pass rate | pass rate against T, next to chance; 10, 20 and 30 s are quoted first |
| whole-sample score | the result | kept as the "full" row, for comparison with v0 results |

## Why

2,046 tokens are 682 notes. How many seconds that covers depends on how dense the music is: a single melody
line rarely fits 682 notes into AMT's 99 s, so under v0 a model that kept a requested limit of one note at a
time was mostly judged on whether it ran into that limit (SFT model: limit of 1 kept in 59% of samples at 20 s,
9% on whole samples). RL trained on the whole-sample score learned to leave the line. Scoring up to a stop time
judges the same stretch of music whatever its density.

## Rule

- A sample ends at the first event that starts at or after T seconds, or at 2,046 tokens if that comes first
  (`reward.stop_index`). MIDI-LLM writes events in time order, so the tokens before that event are what a time
  stop during generation would have produced. Nothing is generated again.
- The cut sample is scored like a whole one: at least 16 pitched notes, no onset with more than 64 events, then
  the checks of the prompt's constraints. A sample that fails the gate fails.
- Chance ("other") is reported next to every rate: the same output checked against a value of the same type
  taken from another item. A model that ignores the prompt scores the same on both.
- No single headline number. Quote 10, 20 and 30 s first (the RL reward averages the same three stops,
  `bench/rl/grpo.py --stops 10/20/30`), and show the curve.
- At 5 s many samples have fewer than 16 notes and fail the gate for that, so the curve rises to 10 s and falls
  from there. Under a time stop samples have different note counts; that is why chance is always shown.

## Scoring a model

```
python bench/v2/score.py --outputs "bench/oscar/outputs/RUN/out_*.jsonl" --tag RUN
python bench/v0/by_time_compare.py "SFT=TAG1" "RL=TAG2"                 # runs side by side
python bench/v0/by_time_chart.py --runs "SFT model=TAG1" "RL=TAG2"      # all constraints met, limit of 1
python bench/v0/by_time_chart_types.py --runs "SFT model=TAG1" "RL=TAG2"  # one chart per constraint
```

`score.py` runs `bench/v0/by_time.py` and writes `bench/v2/results/<tag>.txt` and `.json`. Generating the
outputs is unchanged: `bench/oscar/gen_vllm.py` (base or merged model), `bench/rl/bench_adapter_job.sh` (an RL
adapter), 15,000 prompts in two 1-hour jobs on one L40S.

## Results so far (15,000 items each; requested / chance)

Files in `results/`: one `.txt` and `.json` per model, `compare_base_sft_rl.txt`, `all_constraints.png`,
`limit1.png`, `type_<constraint>.png`.

All constraints of the prompt met:

| stop | base MIDI-LLM | SFT (`sft_v4_e1` step 6506) | + key RL, whole-sample reward (`rl_pn_key2`) | + key RL, reward at 10/20/30 s (`rl_pn_all_keycred_stops`) |
|---|---|---|---|---|
| **10 s** | 10.4% / 8.9% | 23.7% / 14.1% | 32.2% / 15.7% | 33.3% / 16.5% |
| **20 s** | 7.8% / 7.2% | 18.5% / 11.5% | 26.5% / 12.4% | 28.2% / 13.2% |
| **30 s** | 6.8% / 6.5% | 15.7% / 10.0% | 23.6% / 10.9% | 25.8% / 11.8% |
| 60 s | 6.2% / 5.9% | 13.1% / 8.8% | 20.2% / 9.5% | 23.1% / 10.5% |
| 90 s | 6.1% / 5.7% | 12.2% / 8.5% | 18.9% / 8.5% | 22.2% / 10.1% |
| full (v0) | 5.8% / 5.5% | 9.7% / 6.6% | 18.7% / 8.5% | 18.7% / 8.0% |

By constraint at 20 s:

| constraint | base MIDI-LLM | SFT | + key RL, whole-sample reward | + key RL, reward at 10/20/30 s |
|---|---|---|---|---|
| key | 8.6% / 3.0% | 42.7% / 8.3% | 97.0% / 14.8% | 97.0% / 15.7% |
| range | 3.0% / 2.5% | 7.8% / 7.1% | 6.8% / 6.1% | 8.2% / 6.7% |
| polyphony | 56.2% / 56.1% | 72.5% / 67.3% | 70.4% / 67.3% | 73.5% / 68.3% |
| intervals | 19.1% / 19.1% | 33.4% / 33.4% | 38.1% / 37.5% | 38.5% / 38.7% |

Limit of 1 kept when asked, at 20 / 30 / 90 s: SFT 58.8 / 55.8 / 39.4%; key RL with the whole-sample reward
45.7 / 36.1 / 1.9%; key RL with the stop-time reward 63.9 / 60.1 / 44.3%.

Key is the only constraint clearly above chance so far. Range and intervals sit on chance in every model.
All RL results are one seed and one adapter each.
