# RL for MIDI-LLM on the v0 constraints (basic version)

GRPO on `slseanwu/MIDI-LLM_Llama-3.2-1B` with LoRA, one GPU. The environment is the benchmark's
generator on **train-split** captions, so RL never sees a benchmark prompt.

| file | what |
|---|---|
| `reward_rl.py` | RL reward: v0 checks, shaping and guards against playing less music |
| `base_stats.py` / `base_stats.json` | base-model statistics behind the guards (from `v0_main_full`): texture floors, note-length floor, pitch-variety floor |
| `credit.py` | per-note credit (since 2026-11-28): each violation of a check is blamed on the tokens of the notes that caused it, minus its chance of being a violation under the generator's other values |
| `grpo.py` | trainer: vLLM rollouts + LoRA training on the same GPU; `--check_sync` tests the adapter hand-off |
| `midi_logitsproc.py` | MIDI-tokens-only mask for vLLM. `allowed_token_ids` crashes with LoRA in vLLM 0.11, because LoRA pads the vocabulary by 256 |
| `merge_adapter.py` | folds an adapter into the model, for `gen_vllm.py --model DIR` (benchmark eval) |
| `rl_job.sh` | Slurm job (Oscar, 1 L40S); resumes from `ckpt.pt` |
| `test_rl.py` | CPU tests: reward guards, LoRA, padded log-probs, PEFT export, update direction, merge |
| `rollout_check.py` | saved rollouts of interval prompts: pass against the prompt's own ban vs other prompts' bans, overlap, pitch variety, note length |
| `rollout_check_key.py` | the same for key prompts: pass against the prompt's own key vs other prompts' keys, pitch classes used, share of notes on the tonic, fifth and third |
| `rollout_check_mixed.py` | the same for mixed prompts (`--combos all`): each constraint type against the prompt's own value vs other prompts' values, single-line share by requested limit, music with and without a key |
| `null_mixed.py` | null test of the per-note credit (CPU): random samples of the starting model under the generator's prompts; the average advantage by notes sounding and note length should be flat; also the whole-sample reward against the sample's density (`--stops`, `--credit_fams` as in the run) |
| `rollout_check_line.py` | saved rollouts of a mixed run, with each prompt's caption redrawn: single line over the first 192, 384 and 768 tokens by caption and prompt, key pass with and without gating, and what the reward pays a single line |
| `rollout_check_stops.py` | saved rollouts of any run, cut at the stop times and scored as `grpo.py --stops` does: gates, key against own and other keys, the limit of 1 kept, per saved step and stop. Compares runs with and without stop times on one measure |
| `rollout_check_curve.py` | saved rollouts scored with the benchmark's own checks at stops past the trained ones (10 to 90 s and the whole sample): gate, share still playing, key, the limit of 1, pitch classes without a key |
| `rollout_check_range.py` | saved rollouts of range prompts: notes inside the own range vs other prompts' ranges, and whether a sample's lowest and highest pitches follow the requested low and high note |
| `bench_adapter_job.sh` | benchmark one adapter of a run: merge it (with a check), then generate one shard of the benchmark's prompts |
| `bench_compare.py` | two benchmark runs on the same items: by type, combination and wording, item by item, and what the music looks like |

## Environment

- **Prompts:** `prompts.sample_item` with `split="train"`: combos drawn uniformly, train wordings only
  (the held-out 4th wording stays benchmark-only), captions from 10,000 MidiCaps train-split captions
  stripped by Qwen3.8-27B-FP8, like the benchmark's (`bench/oscar/captions/midicaps_train10k_stripped_qwen38_27b.jsonl`).
- **Generation:** the benchmark rule. 2,046 MIDI tokens, no stop, temperature 1, top-p 0.98, top-k 50, MIDI tokens only.

## Reward (`reward_rl.reward`)

**Gate, r = 0:**
- the benchmark gate: fewer than 16 pitched notes, or more than 64 events at one onset;
- last onset at 99 s or later: past AMT's time limit the model stacks notes on one tick, and sparse output would otherwise reach it for free;
- under 25% of note events pitched: drums around 16 pitched notes would pass every check.

In base samples these gates hit 2.6%, 3.1% and 2.6%, with some overlap.

**Per constraint**, s in [0, 1]:
- **key and range:** 0.5·partial + 0.5·pass.
- **polyphony and intervals:** 0.5·partial + 0.5·pass·fill.

The reward is the mean of s over the item's constraints.

**fill** guards against the worry that the policy plays fewer notes at once because fewer notes always pass:
- For each pitched part, take its mean notes sounding at its onsets, counted the same way as the polyphony check.
- Divide by min(the polyphony limit, the base-model floor for that GM family) and cap at 1.
- Average over parts, weighted by note count.
- The floor is the 25th percentile of base-model texture: piano 2.0, guitar 1.6, strings 1.3, everything else about 1. So bass lines and flutes are never pushed toward chords (kept on Alvin's decision, 2026-11-28).
- It is an average over the part, so single-line passages are fine. Under a limit of 4 or 8 a piano playing one line throughout loses half of its pass half; chords on half the onsets lose almost nothing.
- With a limit of 1, every target is 1.

What this gives:
- A thin pass earns 0.5 + 0.5·fill. That is less than a pass at the base model's texture (1), but more than a violation (0.5·partial < 0.5).
- A single piano line under a limit of 4 gets fill 0.49 and s 0.74.

**Not rewarded, but logged to catch hacks:**
- instrument recall (the share of the caption's named instruments that play);
- pitch classes used;
- number of parts;
- pitched share;
- texture.

### Requested minus chance (`--chance_cap` above 0, the default since 2026-11-28)

The reward above pays for passing, and the first per-note pilots passed without reading the prompt (see
"Per-note pilots"). The benchmark's control is the same sample checked against another item's values. Here
that control is exact: `credit.penalties` returns the sample's expected partial score and pass rate over
the values the generator could have put in the prompt (the 12 scales, 256 ranges, the limits the caption
allows, 28 sets of banned distances).

- Per constraint: s = weight·[0.5·(partial − chance partial) + 0.5·guards·(pass − chance pass)].
- Reward = 0.5 + 0.5 · mean of s. Gated samples still get 0.
- weight is 1 except for key, where the 12 scales count equally (since 2026-11-29, see "Key credit
  corrected"): 1.25 for a scale the generator names once per mode, 0.625 for B, F# and C# major and their
  relative minors, which it also names Cb, Gb and Db.
- A sample that passes whatever the prompt asks scores 0.5, like a sample that ignores the prompt. Only a
  sample that fits this prompt better than the others scores more.
- Averaged over the generator's values, s is 0 for any sample whatever its guards (tested by enumeration for
  key, range and intervals; for polyphony the guards depend on the limit asked for).
- The first version (pilot `rl_pn_iv_chance`) multiplied the pass alone by the guards. That docks every
  sample likely to pass, so it paid for playing more bannable intervals.

**guards** scales the gap between pass and chance pass, so a cheap way of fitting the prompt is worth less.
It multiplies the factors below, each min(1, value / floor), with floors from base-model samples:

| factor | applies to | value | floor |
|---|---|---|---|
| fill | polyphony, intervals | texture, as above | per GM family, 25th percentile |
| length | intervals; polyphony with a limit above 1 | median note length | 0.11 s (25th percentile) |
| variety | key, intervals | effective number of pitch classes: exp of the entropy of the pitch-class histogram | 4.61 (10th percentile) |

- The variety floor is the 10th percentile because a requested key rightly narrows the music to 7 pitch classes.
- Under a limit of 1 the length factor is off: short notes are how a single line avoids overlaps.
- Logged per step: `<type>_pass_chance`, `<type>_partial_chance`, `len_guard`, `var_guard`, `variety`.

## Per-note credit (`credit.py`, since 2026-11-28)

The first runs gave one reward per 2,046-token sample and learned nothing (see "Runs so far"). Every v0 check
counts something, so each violation can be handed to the notes that caused it. The note penalties of a sample
add up to the benchmark's own violation count, so a sample has zero penalty exactly when it passes the check
(asserted for every rollout in `grpo._score`).

**Who is blamed.** Alvin's rule (2026-11-28): the notes sounding together share a penalty, not only the note
that arrived last.

| check | one unit of penalty per | shared by |
|---|---|---|
| key, range | note outside the scale or range | that note |
| polyphony | onset of an instrument with more than the limit sounding | all of that instrument's notes sounding then, equally |
| intervals, `--credit pair` (default) | pair of notes at a banned distance | the two notes: `--pair_second` (0.75) to the one written later in the tokens, the rest to the one written first |
| intervals, `--credit group` | the same | every note sounding when the later of the two starts, equally |

- "Sounding together" is the benchmark's rule: an overlap of 30 ms or less does not count, so a note that
  ends as another starts is not blamed. AMT tokens have no note-off; a note's end is fixed by its own
  duration token.
- Why `pair` is the default: in 3,000 interval prompts sampled from the SFT model (`sft_v4_e1`), a banned
  pair had a median of 5 other notes sounding with it, 71% of banned pairs were a held note meeting a new
  one, and 40% were across two instruments. `group` puts most of each penalty on notes that are not part of
  the violation. `group` stays as the arm it is tested against.

**Which tokens carry a note's penalty.**
- Key and range: the note token (instrument and pitch).
- A note that starts at the clash: its start-time token and its note token.
- A note already sounding: its duration token, and for intervals also its note token.
- A note the benchmark drops as a duplicate gets the penalty of the note kept.

**Other-prompt baseline** (`--chance_cap`, default 0.5; built after the first pilots).
Each judged note, onset or pair also gets its chance of being a violation under the generator's other
values, handed to the same tokens by the same rule. The trainer uses penalty − chance.

| check | chance of a violation |
|---|---|
| key | the note's pitch class is outside the key: 5/12 for every pitch class (the 12 scales count equally; until 2026-11-29 it was taken over the 30 key names and ran from 0.33 to 0.53 by pitch class) |
| range | the pitch is outside the range: 0 for C3–F3, 0.5 at E2 and near G#4, 1 below A1 and above B5 |
| polyphony | the limit is below the notes sounding; limits weighted by the caption (a limit of 1 comes only with solo captions, never with banned intervals) |
| intervals | the distance is banned: 3/14 for each of the 7 bannable distances, 0 for the others |

- A violation of the requested value costs 1 − chance. Something this prompt allows and other prompts
  forbid earns its chance.
- Summed over the generator's values, penalty − chance is zero for every token (tested by enumeration on
  real rollouts), so a policy that ignores the values gains nothing by avoiding all of them.
- `--chance_cap` is the most the baseline takes from one judged thing. A note above every range the
  generator asks for has chance 1, and with the cap it still costs 0.5. `0` switches the baseline off.
- **Side effect, measured on key (pilot `rl_pn_key`):** among the things the prompt allows, the ones other
  prompts forbid most often earn the most. For key that was an in-key D, G or A, and the model ended on
  those alone. Fixed for key (all pitch classes now have the same chance). Still open for the other three:
  bannable distances that this prompt allows, the largest chords a limit allows, notes near the edges of a
  range. `<type>_partial_chance` falling below its starting value shows it.
- A group of samples with nothing to tell its tokens apart (every note in key) gets exactly zero: centred
  values under 1e-6 are rounding and are dropped, so they cannot be divided by a near-zero scale.

**From penalties to advantages** (`credit.advantages`, `grpo.step_advantages`). For each constraint type:
minus (penalty − chance), centred on its mean over the same token class (start time, duration, note) over
the samples of the same prompt, then divided by a scale. A sample's per-token advantage is the mean over its
prompt's constraint types, clipped to ±20 (`--adv_clip`). Gated samples get none. The trainer adds it to the
whole-sample advantage: `w_seq` × whole-sample + `w_tok` × per-token.

- **The scale** (`--scale_ema`, default 0.9) is a running average of the standard deviations of earlier
  batches, for the per-token part of each constraint type and for the whole-sample part. A first batch uses
  its own.
- **Why not this batch's own standard deviation, and why a wide clip.** With the chance baseline the values
  are skewed: a few large penalties against many small credits. A batch whose prompts ban common distances
  has many penalties and a large standard deviation, so dividing by it shrinks exactly those penalties. A
  clip at ±5 removes 9.7% of the penalty side and 0.5% of the credit side (0.4% and 0% at ±20). Both tilt
  the average toward the credits.
- **Measured** on the starting model's 128 step-1 samples under 100 random draws of the bans: tokens in a
  bannable pair averaged +0.056 with the first scaling and −0.007 with the running scale and clip 20 (other
  tokens ±0.003). `test_rl.py` checks that the average over all 28 ban sets is exactly zero for every token.

**New monitor:** `note_len_s`, the median note length. Held notes are blamed through their duration, so
making every note short is the cheap way out.

## Training (`grpo.py`)

- **Starting model:** `--model DIR` (default: the base MIDI-LLM). The KL is measured against that model.
- **Prompts:** `--combos all` (default), or a list such as `intervals` or `range/key+range`.
- **Which types are rewarded:** `--credit_fams all` (default), or e.g. `key` or `key+range`. Prompts are still drawn from `--combos`. A prompt's other types add nothing to its reward or per-note credit, the scales are taken over the credited prompts alone, and a prompt without a credited type gets zero advantage (gated samples too), so only the KL term acts on it.
- **Stop times:** `--stops 10/20/30` scores every sample cut at 10, 20 and 30 s and averages; training uses the tokens up to the last cut. Empty (default) = whole samples of 2,046 tokens. See "Reward with stop times" below.
- **Batch:** 16 prompts × 8 samples per step. The whole-sample advantage is the reward minus its group mean, divided by a running average of the standard deviation of those differences (`--scale_ema`; `0` = this batch's own). `--credit none` uses only this; with `--chance_cap 0 --scale_ema 0` as well it is the plain GRPO of the first runs.
- **To repeat the first per-note pilots:** `--chance_cap 0 --scale_ema 0 --adv_clip 5`.
- **Update:** one AdamW step per batch, fully on-policy (the PPO ratio is 1).
  - loss = mean over completion tokens of −A·ratio + β·KL_k3(policy ‖ base), with β = 0.04.
  - Log-probs come from the softmax over MIDI tokens, the set vLLM samples from.
  - top-k/top-p truncation isn't corrected for.
- **LoRA:** rank 32, alpha 64, on q/k/v/o/gate/up/down.
  - lr 2e-5, 5 warmup steps, grad clip 1.
  - The base model for the KL is the same network with the adapter off.
- **Adapter hand-off:** each step the adapter is saved in PEFT format and vLLM loads it under a new LoRA id. vLLM gets 35% of GPU memory.
  - Checked by `--check_sync` (job 9239553). vLLM's log-probs of its own samples differ from HF's by 0.021 on average with the adapter on both sides, the same as base vs base, and by 0.28 against the model without the adapter.
- **Measured on one L40S** (smoke run `rl_smoke2`):
  - about 64 s per step: 35 s generating 128 × 2,046 tokens, 27 s training, 0.4 s scoring;
  - 12.6 GB peak for training;
  - 200 steps take about 3.6 h;
  - a 1 h gpu-debug job does about 45 steps.

## Outputs (`~/scratch/midi_rl_oscar/rl/<RUN>/`)

- `log.jsonl`: one row per step:
  - reward, all-pass, gate and gate causes;
  - per-type pass and partial;
  - fill;
  - the hack monitors;
  - KL, entropy, grad norm;
  - timings.
- `rollouts/step_*.jsonl`: every rollout of steps 1, 11, 21, ...
- `adapters/step_*`: every 10 steps.
- `ckpt.pt`: for resuming.
- `provenance.txt`: hashes of the code.

## Runs so far (2026-11-17)

Logs are in `runs/<RUN>/log.jsonl`. Both runs drew the same prompts at each step, and `compare_runs.py` pairs them by step.

**`rl_basic`** (lr 2e-5, job 9239743, 49 steps): **nothing moved.**
- Reward was 0.451 at steps 1–8 and 0.464 at steps 41–48.
- Every pass rate and partial score stayed flat.
- The KL to base stayed at 0.001 per token.
- The hack monitors (texture, pitched share, pitch classes, parts, instrument recall about 0.80) stayed at base values.

**`rl_lr1e4`** (lr 1e-4, job 9241438, 49 steps): **no gain, then unstable.**
- Up to about step 25 it matched `rl_basic`.
- Then the KL climbed from 0.008 to 0.30 (step 38), entropy went from 0.9 to 4.4, pitch classes per sample from 9 to 12 (chromatic), and the last onset from 33 s to 61 s. The KL penalty pulled it partway back (0.04 at step 48).
- Over the last 16 steps, paired with `rl_basic`:
  - reward −0.022;
  - all-pass −0.033;
  - polyphony pass −0.145;
  - intervals pass −0.131.
- The partial scores rose a little and gated samples vanished (gate 0.94 → 1.00). Those are the easiest signals, but the strict passes collapsed.

**`rl_b512`** (32 prompts × 16 samples = 512 rollouts per step, lr 5e-5, 100 steps; in progress):
- Its first 16 prompts at each step are the same ones the 16-prompt runs drew (same seeded draw), plus 16 more.
- Segment 1 (job 9347675, gpu-debug) ran 12 steps:
  - 244 s per step: 131 s generating, 111 s training, 1.5 s scoring;
  - 12.6 GB peak for training, with vLLM at 45% of the card;
  - no movement yet (reward 0.448 → 0.436 by 4-step blocks), KL 0.001.

**Reading:** within-group reward varies enough (std about 0.1), but one reward per 2,046-token sample says little about any single token. A small step learns nothing, and a step large enough to move goes off in a noisy direction. The next fix is in credit assignment or batch size, not the learning rate alone:
- per-note credit for the checks that decompose over notes;
- or more samples per step.

## Per-note pilots on interval prompts (2026-11-28)

All three started from the SFT model (`sft_v4_e1` step 6506, merged) on interval-only prompts
(`--combos intervals`), lr 1e-4, `--w_seq 0.25`, seed 0. Logs and the saved rollouts of steps 1, 11, 21, 31
and 41 are in `runs/<RUN>/`.

- **`rl_pn_smoke`** (job 9745760): adapter check passed (vLLM vs HF with the adapter 0.027, base vs base
  0.025, with vs without the adapter 0.305), then 3 steps at 64 s each.
- **`rl_pn_iv_pair`** (`--credit pair`, job 9745873) and **`rl_pn_iv_group`** (`--credit group`, job 9745874):
  46 steps each in 49 minutes, same prompts at each step.

**Result: the pass rate rose from 23% to 79% in both, by a shortcut that ignores the prompt.**
`rollout_check.py` on the saved rollouts (128 samples per row; table in `runs/rl_pn_iv_rollout_check.txt`):

| | step 1 (both) | pair, step 41 | group, step 41 |
|---|---|---|---|
| pass, the prompt's own ban | 23.4% | 78.9% | 78.9% |
| pass, other prompts' bans | 21.9% | 79.3% | 77.1% |
| overlapping pairs per 100 notes at the 7 distances that can be banned | 28.8 | 1.6 | 1.9 |
| overlapping pairs per note | 2.23 | 1.09 | 0.43 |
| samples with no overlapping pair | 0% | 2% | 9% |
| share of overlapping pairs at an octave or more octaves | 20% | 47% | 49% |
| pitch classes per sample | 8.6 | 4.6 | 5.9 |
| distinct pitches per sample | 25.6 | 11.7 | 17.3 |
| median note length | 0.17 s | 0.11 s | 0.08 s |
| notes sounding at an onset, per part | 2.10 | 1.87 | 1.29 |

- **Not prompt-following.** Samples pass another prompt's ban as often as their own. Both arms stopped
  playing all seven distances the generator can ban (1, 2, 6, 8, 10, 11, 13), whatever the prompt asked.
  Each distance is banned in about a fifth of the prompts, so a policy that never reads the prompt is still
  pushed away from every one of them.
- **Collateral damage.** In the pair arm thirds went too (3 semitones: 16.7 → 2.2 pairs per 100 notes;
  4 semitones: 14.7 → 3.1), leaving octaves and fifths on a few pitch classes: in one step-41 sample 523 of
  682 notes are E.
- **Pair vs whole group.** Whole-group blame thinned the music, as expected: fewer overlapping notes, the
  shortest notes, and lower instrument recall (0.68 against 0.74 over steps 41–46; start 0.76). Pair blame
  kept more of the texture but lost more pitch variety.
- **Stability.** Mid-run the time-limit gate caught 24% of the pair arm's samples (steps 17–24; whole group
  11%) and KL reached 0.08; both came back by step 33 (gate 97–99%, KL 0.02).
- **Not shown:** that per-note credit is what made these runs learn. No run with `--credit none` has the
  same starting model, prompts and learning rate.

**Reading:** the signal is strong enough to move the model in 46 steps, but the reward pays for passing the
ban, not for following it. The benchmark's control (the same sample against another item's values) has to be
part of the reward, and note length and pitch variety need guards.

**Fix built the same day:** the other-prompt baseline and the two guards above. The saved pilot samples
replayed under both rewards (128 samples per row; the new reward as corrected after `rl_pn_iv_chance`):

| samples | reward of the pilots | new reward | pass | chance pass | length factor | variety factor |
|---|---|---|---|---|---|---|
| step 1 (start) | 0.580 | 0.490 | 23.4% | 18.9% | 0.96 | 0.95 |
| pair, step 41 | 0.836 | 0.484 | 78.9% | 79.6% | 0.86 | 0.55 |
| whole group, step 41 | 0.783 | 0.496 | 78.9% | 76.4% | 0.73 | 0.67 |

The shortcut that the old reward paid for now scores the same as the starting samples.

## First pilot of the new reward: `rl_pn_iv_chance` (2026-11-28, job 9750865)

Same settings and prompts as `rl_pn_iv_pair`, with `--chance_cap 0.5`; 44 steps in 50 minutes. Code as of
22:19: the batch's own standard deviation as the scale, clip ±5, guards on the pass alone.

**Result: no gap, and a drift the other way.** `runs/rl_pn_iv_chance/rollout_check.txt`:

| | step 1 | step 41 |
|---|---|---|
| pass, the prompt's own ban | 23.4% | 7.0% |
| pass, other prompts' bans | 21.9% | 5.7% |
| overlapping pairs per 100 notes at the 7 bannable distances | 28.8 | 57.6 |
| notes sounding at an onset, per part | 2.10 | 3.11 |
| pitch classes per sample | 8.6 | 10.2 |

- In the log, `intervals_pass` and `intervals_pass_chance` fall together (15.9% and 17.1% over steps 1–8,
  7.4% and 7.6% over steps 41–44). KL to the start stayed small (0.009).
- **Cause: the estimator was lopsided for a policy that ignores the prompt.** Measured on the step-1 samples
  under random draws of the bans (see "From penalties to advantages"): the batch's own standard deviation
  and the ±5 clip both shrink the penalties more than the credits, and guards on the pass alone dock every
  sample that is likely to pass. Each tilts toward more bannable pairs.
- **Corrected the same evening:** a running scale, clip ±20, guards on the gap. Run `rl_pn_iv_chance2`
  (job 9752358) repeats this pilot with the corrected code.

## Corrected pilot: `rl_pn_iv_chance2` (2026-11-28, job 9752358)

Same settings and prompts, corrected code; 44 steps. **The correction removed the early drift, but the run
ended in the same place, and still shows no gap.**

| steps | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–44 |
|---|---|---|---|---|---|---|
| pass | 17.7% | 14.8% | 13.9% | 9.6% | 7.4% | 6.1% |
| chance pass | 17.7% | 14.9% | 13.3% | 9.2% | 6.2% | 6.4% |
| chance per note token (bannable pairs) | 0.068 | 0.070 | 0.073 | 0.073 | 0.108 | 0.109 |
| the same in `rl_pn_iv_chance` | 0.068 | 0.081 | 0.100 | 0.104 | 0.124 | 0.130 |
| texture | 2.39 | 2.40 | 2.42 | 2.33 | 2.59 | 2.71 |
| KL to the start | 0.001 | 0.002 | 0.004 | 0.010 | 0.025 | 0.046 |
| entropy | 0.81 | 0.66 | 0.89 | 1.24 | 1.59 | 1.54 |

- Up to step 24 bannable pairs and texture stayed flat, where the first version had already drifted.
- From about step 25 the KL and the entropy rose and the music became denser and more chromatic (pitch
  classes 8.9 → 9.9, bannable pairs per 100 notes 28.8 → 55.9 at step 41). The plain run `rl_lr1e4` did the
  same at the same step count with the same learning rate.
- Partial and chance partial stayed within 0.003 of each other in every block: no sign that the model began
  to read the ban.
- Saved samples at step 41: pass 7.8% on the prompt's own ban, 5.1% on other prompts' bans (128 samples).

**Reading (not tested):** with the blanket push removed, nothing coherent is left for interval prompts to
learn in 44 steps, because the SFT model has no link yet from the ban's wording to the notes (intervals at
chance on the benchmark). What remains is noise, and at lr 1e-4 with β 0.04 noise moves the model after
about 25 steps, toward higher entropy. Ruled out as the cause: the gates. Gated samples score 0 and so get a
strong negative whole-sample advantage (−2.35 on average), but they have more overlapping pairs per note
than the others (4.05 against 2.31), so that push points the other way.

## Interval pilot with a stronger anchor: `rl_pn_iv_beta` (2026-11-29, job 9753698)

Interval prompts, `--beta 0.5` (was 0.04), same learning rate; 45 steps. **The model stayed where it started
and learned nothing.**

| steps | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–45 |
|---|---|---|---|---|---|---|
| pass | 18.2% | 15.7% | 15.5% | 16.2% | 16.7% | 15.2% |
| chance pass | 19.1% | 15.9% | 15.4% | 15.4% | 14.7% | 16.3% |
| texture | 2.32 | 2.34 | 2.42 | 2.42 | 2.48 | 2.54 |
| KL to the start | 0.0006 | 0.0012 | 0.0012 | 0.0013 | 0.0015 | 0.0018 |
| entropy | 0.69 | 0.81 | 0.57 | 0.67 | 0.66 | 0.71 |

- Bannable pairs per 100 notes in the saved samples: 30.8, 30.8, 25.7, 32.7, 30.9 (steps 1 to 41).
- Pass minus chance pass averaged −0.005 over the first half and +0.009 over the second: no gap.
- So the late drift of `rl_pn_iv_chance2` was the model moving under noise, and a stronger anchor stops it.
  It does not make interval prompts learnable: at both anchors there is no sign the model reads the ban.

## Key pilot: `rl_pn_key` (2026-11-29, job 9753697)

Key-only prompts from `sft_v4_e1` step 6506, same settings as `rl_pn_iv_chance2` (lr 1e-4, β 0.04,
`--w_seq 0.25`); 45 steps. **First run in which RL made the model follow the prompt more, and it then
collapsed onto two or three pitch classes because of a fault in the key credit.**

Saved samples (128 per step, `rollout_check_key.py`):

| step | 1 | 11 | 21 | 31 | 41 |
|---|---|---|---|---|---|
| pass, the prompt's own key | 25.8% | 78.1% | 89.1% | 90.6% | 95.3% |
| pass, other prompts' keys | 1.8% | 5.2% | 10.9% | 28.4% | 31.8% |
| notes inside the requested scale | 95.7% | 99.8% | 99.9% | 99.7% | 100.0% |
| pitch classes per sample | 8.1 | 6.3 | 4.8 | 2.9 | 2.0 |
| effective pitch classes (floor 4.61) | 6.0 | 4.5 | 2.6 | 1.6 | 1.2 |
| samples with at most 4 pitch classes | 3% | 6% | 42% | 91% | 99% |
| texture | 2.50 | 2.28 | 1.96 | 1.59 | 1.31 |
| passes the RL gates | 70% | 84% | 93% | 98% | 95% |

- **It follows the key.** At step 11 the samples pass their own key 78% of the time and other prompts' keys
  5%, with 6.3 pitch classes: close to normal music in a key. The requested scale is the best-fitting of the
  12 scales in 96% of samples (72% at step 1).
- **Then it collapsed.** By step 41 the samples use 2 pitch classes on average. They are still chosen by the
  prompt (100% inside the requested scale), which is why other keys pass only 32% of the time.
- **Cause: the key credit, my fault.** The generator names B, F# and C# major and their relative minors
  twice (also as Cb, Gb, Db). Over its 30 key names D, G and A are out of key 53% of the time, C and E 47%,
  F and B 40%, the black keys 33%. The credit for an in-key note was that chance, so an in-key D, G or A
  earned more than any other in-key note. The share of in-key notes on the two best-paid pitch classes of
  the prompt's scale went 29% → 34% → 61% → 93% → 93% (even use would be 29%).
- The variety guard on the whole-sample reward did not hold against it: the reward peaked at steps 9–16
  (0.66) and fell to 0.63 while the per-note credit kept pushing; `var_guard` fell from 0.94 to 0.27.
- KL to the start reached 0.07. The per-token scale shrank from 0.195 to 0.033 as violations disappeared,
  which amplified the remaining credit differences about sixfold.
- Adapters at steps 10 and 20 are on Oscar (`rl_pn_key/adapters/`). Step 10 is the point before the
  collapse; it has not been run on the benchmark.

## Key credit corrected (2026-11-29)

- **The 12 scales count equally** (`credit.weight`): every pitch class is out of key in 5 of the 12, so
  every note has the same chance (5/12) and no in-key note earns more than another. To keep the average over
  the generator's own draws at zero, a key prompt counts 1.25 if its scale has one spelling per mode and
  0.625 if it has two. Applied to the per-token credit and to the whole-sample reward; chance pass and
  chance partial for key are taken over the 12 scales too.
- **Checks:** `test_rl.py` (the weighted sum over the 30 key names of penalty − chance is zero for every
  token of real rollouts; in a group that stays in key all in-key note tokens get the same advantage; a
  group with nothing out of key gets exactly zero). Null test on the 128 step-1 samples under 40 random
  redraws of the keys: mean per-token advantage by pitch class between −0.05 and +0.10, no pattern, −0.001
  over all note tokens. Among passing samples the whole-sample reward rises with the pitch classes used
  (0.13 above 0.5 with one, 0.33 with seven).
- **Pilot `rl_pn_key2`** (job 9755883): the same settings as `rl_pn_key` with the corrected credit.

## Corrected key pilot: `rl_pn_key2` (2026-11-29, job 9755883)

Key-only prompts from `sft_v4_e1` step 6506, lr 1e-4, β 0.04, `--w_seq 0.25`, corrected credit; 45 steps.
**The model now follows the requested key in 96% of samples and keeps its pitch variety.**

Saved samples (128 per step, `runs/rl_pn_key2/rollout_check.txt`):

| step | 1 | 11 | 21 | 31 | 41 |
|---|---|---|---|---|---|
| pass, the prompt's own key | 23.4% | 71.1% | 96.9% | 96.9% | 96.1% |
| pass, other prompts' keys | 1.7% | 6.7% | 7.8% | 4.3% | 4.1% |
| notes inside the requested scale | 95.2% | 99.2% | 100.0% | 99.9% | 99.9% |
| pitch classes per sample | 8.0 | 6.4 | 6.1 | 6.6 | 6.5 |
| effective pitch classes (floor 4.61) | 6.0 | 4.6 | 4.0 | 4.6 | 4.9 |
| samples with at most 4 pitch classes | 4% | 10% | 8% | 2% | 5% |
| notes on the tonic or the fifth | 41% | 48% | 62% | 54% | 53% |
| texture | 2.57 | 2.30 | 2.39 | 2.45 | 2.57 |
| median note length (s) | 0.20 | 0.17 | 0.14 | 0.16 | 0.18 |
| passes the RL gates | 77% | 90% | 98% | 99% | 98% |

From the log, by blocks of steps:

| steps | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–45 |
|---|---|---|---|---|---|---|
| pass | 37.2% | 80.1% | 93.3% | 97.1% | 97.3% | 96.1% |
| chance pass (over the 12 scales) | 5.7% | 12.2% | 14.0% | 12.4% | 12.0% | 11.2% |
| KL to the start | 0.001 | 0.012 | 0.031 | 0.033 | 0.027 | 0.017 |
| entropy | 0.57 | 0.60 | 1.12 | 1.33 | 1.14 | 0.66 |
| instrument recall | 0.73 | 0.77 | 0.78 | 0.80 | 0.79 | 0.78 |
| last onset (s) | 48 | 45 | 41 | 41 | 38 | 43 |

- **No collapse.** Pitch classes stay at 6 to 6.6 of the 7 a key allows. Effective pitch classes dipped to 4.0
  at step 21 (more weight on the tonic and fifth) and came back to 4.9 by step 41, while the KL fell from
  0.033 to 0.017. Texture ends where it started.
- **The starting point matches the benchmark.** The SFT model passes key on 25.4% of the benchmark's
  full-length samples (4.4% on another item's key); the step-1 samples here pass 23.4%.
- **Not shown yet:**
  - the benchmark itself (dev captions, held-out wording, 1,000 key items and the 14 other combinations);
    adapters at steps 10 to 40 are in `rl_pn_key2/adapters/` on Oscar;
  - what key-only training did to range, polyphony and intervals;
  - that per-note credit is what does it: there is no run with `--credit none` from the same start;
  - a second seed.
- To watch: the last onset moved from 48 s to about 40 s (the same number of notes in less time), as in the
  interval pilots. Samples that reach the 99 s time limit score 0, which pushes that way.

## Benchmark of `rl_pn_key2`, step 40 (2026-11-29)

Alvin: "Yes, benchmark it". `bench_adapter_job.sh` merges the adapter into the SFT model (`merge_adapter.py
--check`: mean log-prob per token on 8 of the run's rollouts, starting model −0.4601, adapter −0.4458,
merged −0.4465) and generates with the settings, input file and seed of the SFT model's benchmark run, so
the two pair up item by item. The 15,000 items take two 1-hour jobs, one after the other (9756518, 9756566).

**All 15,000 items (1,000 of each combination), whole samples of 2,046 tokens.**
`runs/rl_pn_key2/bench_vs_sft.txt` (`bench_compare.py`); by length in
`bench/v0/results/v0_main_rl_pn_key2_step40_by_length.txt`:

| | SFT model | + key RL, step 40 |
|---|---|---|
| key: requested / another item's key | 25.4% / 4.3% | **96.5%** / 12.7% |
| key on the held-out wording (2,010 items) | 23.5% | 95.3% |
| all constraints of the prompt met | 9.7% | 18.7% |
| the same on the first 384 tokens | 22.6% | 31.0% |
| passes the benchmark gate | 92.2% | 99.7% |
| range: requested / another item's | 3.0% / 2.7% | 2.7% / 2.3% |
| polyphony: requested / another item's | 53.5% / 49.3% | 53.9% / 54.0% |
| intervals: requested / another item's | 18.9% / 18.4% | 24.7% / 24.2% |

All constraints met, by combination (1,000 items each):

| combination | SFT model | + key RL |
|---|---|---|
| key | 26.0% | 95.5% |
| key + polyphony | 14.9% | 43.3% |
| key + intervals | 10.3% | 22.9% |
| key + polyphony + intervals | 8.1% | 19.4% |
| key + range, and every other combination with a range | 0.8–3.1% | 0.6–3.0% |
| polyphony | 45.5% | 42.8% |
| intervals | 16.9% | 24.9% |
| polyphony + intervals | 12.7% | 20.9% |

- **Key holds on the benchmark**: every combination with a key goes from 23–27% to 95–98% on the key check,
  on wordings and captions the RL run never saw. 71.9% of key items pass only with RL, 0.7% only without.
- **Side effect 1: the limit of 1 is lost.** Asked for a limit of 1, the SFT model wrote a single line
  throughout in 9.4% of samples; after key-only RL 1.3%. On the first 384 tokens: 53.9% → 33.8%. The gap
  between the requested limit and another item's limit closed (4.2 points → none). The RL run saw only key
  prompts, so nothing kept that behaviour in place.
- **Side effect 2: the music is more diatonic everywhere.** Prompts without a key: 9.1 → 7.3 pitch classes
  per sample (effective 6.6 → 5.2). That is why intervals pass more often on the requested ban and on another
  item's ban alike (still no gap), and why interval combinations without a key rise too.
- With a key: 8.1 → 6.6 pitch classes (effective 5.9 → 4.9), texture 2.35 → 2.52, last onset 48 → 44 s.
- Range is unchanged (at chance), so every combination with a range stays near zero.
- The first half alone gave the same picture (`runs/rl_pn_key2/bench_half0_vs_sft.txt`: key 24.6% → 96.3%).

**What this does and does not show.** 40 steps on one L40S (5,120 samples, about 43 minutes) took the key
check from 25% to 96% on the benchmark. It trained on key prompts only, from one seed, and there is no run
without per-note credit from the same start. A run for the report should train on all combinations (to keep
the limit of 1 and to stop the drift on prompts without a key) and needs that control.
Both were run next: see `rl_key_plain` and `rl_pn_all` below.

## Control without per-note credit: `rl_key_plain` (2026-11-29, job 9757260)

Alvin: "Yes, run both". Key prompts, the same start, seed, prompts, reward and learning rate as `rl_pn_key2`,
with `--credit none --w_seq 1.0`: plain GRPO, one advantage per sample. With one term in the loss its weight
only sets the strength against the KL anchor, so 1.0 is plain GRPO at its usual strength; `rl_pn_key2` had the
whole-sample part at 0.25 next to the per-note part. 45 steps.
**Plain GRPO with the same reward does not learn key. It unlearns it.**

From the logs, by blocks of steps:

| steps | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–45 |
|---|---|---|---|---|---|---|
| key pass, `rl_pn_key2` (per-note credit) | 37.2% | 80.1% | 93.3% | 97.1% | 97.3% | 96.1% |
| key pass, `rl_key_plain` | 25.6% | 17.7% | 8.8% | 6.7% | 8.5% | 6.6% |
| chance pass, `rl_key_plain` | 4.1% | 2.5% | 1.4% | 0.9% | 1.2% | 0.7% |
| reward, `rl_key_plain` | 0.557 | 0.601 | 0.602 | 0.609 | 0.610 | 0.608 |
| passes the RL gates | 86.2% | 95.0% | 99.3% | 99.6% | 99.9% | 100% |
| pitch classes per sample | 7.9 | 8.7 | 9.6 | 10.0 | 9.8 | 10.0 |
| texture | 2.37 | 2.28 | 2.38 | 2.98 | 3.79 | 6.15 |
| KL to the start | 0.001 | 0.009 | 0.044 | 0.100 | 0.129 | 0.412 |
| entropy | 0.75 | 1.63 | 2.56 | 2.89 | 3.43 | 4.79 |

Saved samples (`runs/rl_key_plain/rollout_check.txt`): pass on the prompt's own key 24.2%, 19.5%, 10.9%, 6.2%,
5.5% at steps 1, 11, 21, 31, 41; notes inside the requested scale stay at 93–96%.

- The reward rose (0.557 → 0.608) only because gated samples vanished (86% → 100% pass the gates), the
  easiest thing to learn from one number per sample. The strict pass fell and the run was still moving away
  from the start when it ended (KL 0.41, entropy 4.8).
- This is what plain GRPO did before from the base model (`rl_lr1e4`, 2026-11-17): no gain, then unstable at
  lr 1e-4, and nothing moved at lr 2e-5 (`rl_basic`).
- So at these settings the per-note credit is what produces the key gain, not the reward.
- Not tried: plain GRPO at a lower learning rate or with a stronger anchor from this start. Going by
  `rl_basic` that would hold still, not learn; it is not measured.

## All 15 combinations: `rl_pn_all` (2026-11-29, job 9757259)

The settings of `rl_pn_key2` with `--combos all`: 16 prompts per step drawn from the 15 combinations. 45 steps.
**Key still learns when mixed. Nothing else does, and the run is less stable.**

From the log, by blocks of steps (pass / chance pass, over the prompts that have the type):

| steps | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–45 |
|---|---|---|---|---|---|---|
| key | 25.4% / 3.8% | 49.5% / 6.1% | 68.6% / 8.1% | 69.5% / 7.5% | 80.3% / 8.5% | 88.8% / 9.6% |
| range | 1.7% / 1.9% | 2.7% / 2.3% | 6.4% / 4.8% | 2.6% / 2.8% | 1.7% / 2.3% | 6.8% / 4.7% |
| polyphony | 52.1% / 49.8% | 46.5% / 48.2% | 47.8% / 46.6% | 27.8% / 30.9% | 27.5% / 35.6% | 47.1% / 41.2% |
| intervals | 13.9% / 15.5% | 14.1% / 15.4% | 15.5% / 16.9% | 11.1% / 8.8% | 11.5% / 10.9% | 15.6% / 13.3% |
| KL to the start | 0.001 | 0.006 | 0.035 | 0.245 | 0.173 | 0.046 |
| entropy | 0.67 | 1.02 | 1.40 | 2.52 | 2.50 | 1.98 |
| passes the RL gates | 83% | 82% | 87% | 75% | 85% | 99% |
| texture | 2.41 | 2.47 | 2.47 | 3.25 | 3.58 | 3.31 |
| median note length (s) | 0.27 | 0.28 | 0.29 | 0.56 | 0.60 | 0.40 |
| last onset (s) | 51 | 53 | 52 | 59 | 44 | 31 |

Saved samples (128 per step, `runs/rl_pn_all/rollout_check.txt`, `rollout_check_mixed.py`), own value / other
prompts' values:

| step | 1 | 11 | 21 | 31 | 41 |
|---|---|---|---|---|---|
| key | 19.4% / 0.9% | 36.4% / 2.6% | 58.3% / 4.9% | 85.9% / 2.6% | 83.3% / 0.4% |
| range | 0.0% / 1.6% | 1.6% / 0.9% | 11.2% / 5.8% | 4.2% / 2.8% | 1.4% / 1.6% |
| intervals | 8.3% / 9.1% | 16.7% / 17.5% | 15.3% / 12.7% | 9.1% / 9.1% | 20.8% / 15.8% |
| pitch classes, prompts without a key | 9.0 | 9.0 | 8.0 | 8.0 | 7.8 |
| texture, prompts with / without a key | 2.69 / 2.43 | 2.62 / 2.52 | 2.59 / 2.43 | 3.20 / 3.08 | 4.32 / 3.07 |

- **Key**: 25% → 89% over the last five steps (key-only run: 96%), with other prompts' keys at 0–5%. Slower
  than key-only, since about half of the prompts carry a key.
- **Range, polyphony, intervals**: pass and chance pass move together. Over the second half of the run the mean
  gap is +0.1 (range), −2.2 (polyphony) and +1.5 (intervals) points.
- **Unstable stretch, steps 25–38**: KL up to 0.36 (key-only run: at most 0.033), notes two to three times
  longer, texture up to 3.9, up to 47% of a step's samples gated (41% for running past the time limit). From step 39
  the KL is back near 0.05 and 97–100% pass the gates, but the music stays denser (texture about 3.3 against
  2.4), with longer notes and a shorter piece (last onset 31 s against 51 s).
- **The limit of 1 cannot be read from this run.** Limit 1 is 16% of the benchmark's polyphony prompts
  (1,309 of 8,000) and came up in 5 of the 41 polyphony prompts in the saved files, none after step 11. With
  the texture up by a third it is unlikely to have been kept. A benchmark run of the step-40 adapter would
  settle it.
- **The drift on prompts without a key is still there**: 9.0 → 7.8 pitch classes (key-only on the benchmark:
  9.1 → 7.3).
- The polyphony numbers of one saved file depend on which limits it drew (step 41: two prompts with a limit
  of 4, seven with 8), so read polyphony from the log's gap to chance.

## Why `rl_pn_all` drifted: null test (2026-11-29)

`null_mixed.py` pairs random samples of the starting model with prompts from the trainer's generator, so the
samples ignore the prompt, and averages the trainer's per-note advantages by how many notes sound when a note
starts and by how long it is. Results in `runs/rl_pn_all/null_test.txt` (400 simulated steps for the mix, 200
per single type). Unit: the advantage per note against the standardised feature; 0 = no push.

| prompts | toward more notes sounding: mean ± standard error | one step's spread | toward longer notes: mean ± standard error | one step's spread |
|---|---|---|---|---|
| all 15 combinations | −0.025 ± 0.006 | 0.121 | −0.025 ± 0.004 | 0.077 |
| key | −0.005 ± 0.003 | 0.039 | −0.005 ± 0.003 | 0.036 |
| intervals | +0.040 ± 0.017 | 0.240 | +0.007 ± 0.005 | 0.076 |
| range | +0.014 ± 0.002 | 0.030 | +0.026 ± 0.002 | 0.030 |
| polyphony | −0.074 ± 0.009 | 0.122 | −0.139 ± 0.009 | 0.130 |
| range, no cap (`--cap 1.0`, 120 steps) | +0.005 ± 0.003 | 0.032 | +0.001 ± 0.003 | 0.032 |
| polyphony, no cap (120 steps) | +0.017 ± 0.011 | 0.121 | +0.024 ± 0.012 | 0.128 |

- **The drift is not built into the credit.** On the mix the average push at the start is small and points the
  other way (fewer notes sounding, shorter notes), while the run went denser with longer notes.
- **One step's push is three to five times its average.** On mixed prompts the per-note advantages of range,
  polyphony and intervals never shrink (mean absolute advantage 0.17–0.23 for the whole run), because the model
  does not learn them. In `rl_pn_key2` they fell from 0.07 to under 0.01 once the key was learned, and that
  run stayed put.
- **The drift has the signature of the plain-GRPO failures**: entropy up (0.67 → 2.5), longer notes, more
  parts, denser texture. `rl_key_plain` ended the same way (entropy 4.8 over its last five steps, notes
  0.25 → 0.73 s, parts 2.5 → 7.7), and so did `rl_lr1e4` from the base model. My reading: updates with no
  consistent direction flatten the model's choices, and flatter choices mean longer notes and more parts.
  Not tested directly.
- **A fault of the cap, found on the way.** With `--chance_cap 0.5` the credit is not neutral for a policy
  that ignores the prompt:
  - polyphony pushes toward single lines (+0.54 per note that sounds alone) and shorter notes. A caption with
    at most one pitched instrument comes with a limit of 1 in 71% of the generator's draws, so the chance that
    a chord breaks the limit (0.71) is above the cap and every chord costs more than the baseline returns,
    whatever limit the prompt states. 23% of polyphony prompts have such a caption;
  - range pushes toward the middle of the keyboard, and so toward longer notes in denser passages. 67% of
    the piano's pitches lie outside more than half of the generator's ranges (C2 outside 75%, C5 outside 70%,
    C6 outside all), and each such note costs more than the baseline returns. In `rl_pn_all` the chance
    partial of range rose from 61% to 78% with no gap to the requested range.
  Without the cap both are flat within the noise. The cap was meant for things every value forbids; at 0.5 it
  also catches things half the values forbid. Not changed yet.

**Reading.** Per-note credit works where the model can learn the constraint: the advantages then shrink and the
run settles. Constraints it cannot learn keep adding random pushes of constant size. A next pilot that follows
from this: keep the prompts of all 15 combinations in the batch, where the KL anchor holds the model on them,
and give reward and per-note credit to key alone.
Run next: see `rl_pn_all_keycred` below.

## Key credit on all 15 combinations: `rl_pn_all_keycred` (2026-11-29, job 9777005)

Alvin: "Yes, run it". The settings, seed and prompts of `rl_pn_all`, plus `--credit_fams key`: every step still
draws 16 prompts from the 15 combinations, but only key gets reward and per-note credit. A prompt with a key
is treated exactly as in a key-only run (its other types add nothing). A prompt without a key gets zero
advantage, so only the KL term acts on it; 55% of the prompts had a key. Null test before the run
(`runs/rl_pn_all_keycred/null_test.txt`): push toward more notes sounding +0.002 ± 0.001, toward longer notes
+0.001 ± 0.001, one step's spread 0.03 (0.12 with all four types credited). 45 steps.
**The density drift is gone and key is learned faster. The limit of 1 is weakened again, and prompts without a
key still lose pitch classes.**

From the log, by blocks of steps:

| steps | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–45 |
|---|---|---|---|---|---|---|
| key pass / chance pass | 28.8% / 4.3% | 67.9% / 9.4% | 85.0% / 11.1% | 87.9% / 11.0% | 87.2% / 10.3% | 88.2% / 9.8% |
| key pass, `rl_pn_all` | 25.4% | 49.5% | 68.6% | 69.5% | 80.3% | 88.8% |
| key pass, `rl_pn_key2` | 37.2% | 80.1% | 93.3% | 97.1% | 97.3% | 96.1% |
| KL to the start | 0.001 | 0.007 | 0.017 | 0.045 | 0.035 | 0.137 |
| entropy | 0.69 | 0.79 | 1.12 | 1.71 | 1.90 | 1.16 |
| passes the RL gates | 85% | 82% | 89% | 90% | 88% | 93% |
| texture | 2.44 | 2.40 | 2.28 | 2.45 | 2.40 | 2.58 |
| median note length (s) | 0.26 | 0.30 | 0.23 | 0.23 | 0.21 | 0.23 |
| last onset (s) | 51 | 53 | 49 | 50 | 46 | 42 |
| pitch classes, prompts with / without a key | 7.8 / 8.8 | 6.5 / 7.4 | 6.3 / 6.9 | 6.5 / 7.8 | 6.6 / 7.6 | 6.7 / 8.0 |
| limit of 1 asked: samples, full-length pass | 64, 15.6% | 96, 8.3% | 64, 9.4% | 128, 0.8% | 80, 1.3% | 16, 0% |

Saved samples (128 per step, every 5 steps; `runs/rl_pn_all_keycred/rollout_check.txt`), own key / other
prompts' keys: 19.4% / 0.9%, 26.2% / 2.8%, 75.0% / 4.5%, 86.1% / 5.5%, 83.3% / 3.7%, 89.1% / 6.8%,
98.4% / 4.3%, 89.4% / 4.1%, 72.9% / 0.9% at steps 1, 6, ... 41.

- **No density drift.** Texture stays at 2.3–2.6 and notes at 0.21–0.30 s (`rl_pn_all`: texture up to 3.6,
  notes up to 0.60 s). The KL's median over steps 25–45 is 0.029 (`rl_pn_key2` 0.027, `rl_pn_all` 0.145).
  This fits the reading of the null test: the drift came from crediting the types the model does not learn.
- **Three KL spikes.** Step 32 (0.14, back to 0.03 one step later) and steps 44 and 45 (0.16, 0.37), where
  the run ended. Whether the last one would have passed is not known. `rl_pn_key2` had none above 0.06.
- **Key is learned faster than in `rl_pn_all`** (85% by steps 17–24 against 69%), then stays at 87–88%.
- **The 88% is gating, not key.** Among the saved samples that pass the RL gates the key check is met in
  96.9% (steps 26–41), as in `rl_pn_key2` (97.6%). 8.6% of the samples on key prompts are gated: 40% on solo
  captions (at most one pitched instrument), 3% on the others. In `rl_pn_key2` gating on solo captions went
  from 39% to 0%.
- **The limit of 1 is weakened again.**
  - Full-length pass on limit-1 prompts: 24 of 224 samples in steps 1–24 (in 12 different steps), 2 of 224 in
    steps 25–45.
  - First 384 tokens a single line (`rollout_check_line.py`, `runs/rl_pn_all_keycred/line_check.txt`): 58%
    over steps 1–11 (48 samples, 6 prompts), 29% over steps 26–41 (24 samples, 3 prompts). First 192 tokens:
    71% → 58%. With so few prompts the size is uncertain; the benchmark has 1,309 limit-1 items.
- **Prompts without a key still lose pitch classes**: 8.8 → 7.8 (mean of steps 25–45), about as in
  `rl_pn_all` (9.0 → 7.8 in its saved samples). The KL term at β 0.04 does not stop what the key credit
  teaches from carrying over to them.
- Range, polyphony and intervals stay at chance (gaps over steps 23–45: 0.0, −2.5 and +1.2 points). They get
  no credit here.

**Why the single line goes: the reward's time-limit gate.** Measured on the saved samples; not tested by a run.
2,046 tokens are 682 notes. A single line rarely fits those into AMT's 99 s, and a sample that reaches the
limit scores 0. On key prompts with a solo caption (table 3 of `line_check.txt`):

| first 384 tokens | samples | gated | of which time limit | mean reward | reward minus group mean |
|---|---|---|---|---|---|
| a single line | 22 | 77% | 59% | 0.20 | −0.10 |
| not a single line | 122 | 34% | 20% | 0.53 | +0.02 |

So wherever a solo caption gets a reward, the whole-sample part pays for leaving the line, whatever the reward
is for. That is how `rl_pn_key2` reached 99% of samples passing the gates, and probably how it lost the limit
of 1. The benchmark has the same conflict: the SFT model keeps a requested limit of 1 in 53.9% of samples over
the first 384 tokens and in 9.4% over all 2,046.

**Reading.** Leaving out the credit of the types the model does not learn removes the density drift. Keeping
the other prompts in the batch under the KL term protects neither the limit of 1 nor the pitch classes of
prompts without a key. For the limit of 1 the reward itself works against it at full length. Open, Alvin's
call: how a sample that reaches AMT's time limit should be scored, in the reward and in the benchmark.
A benchmark run of the step-40 adapter (`rl_pn_all_keycred/adapters/step_00040` on Oscar) would give the
limit of 1 on 1,309 items; not run.

New in the log since this run: `poly1_*`, `poly4_*`, `poly8_*` (samples, pass, partial score and texture by
requested limit), and with `--credit_fams` also `credited_share`, `reward_credited`, `adv_tok_abs_credited`
and `pitch_classes`, `texture`, `note_len_s`, `n_parts`, `gate` with `_cred` / `_uncred` (prompts with and
without a credited type).

## Reward with stop times: `--stops 10/20/30` (2026-11-30)

Alvin: a single melody should not have to run that long; with a time stop the pass rate is a function of the
stop time; for the RL reward, "Average 10, 20, 30 s". Background and the benchmark side are in
`bench/v0/SPEC.md` ("Time stop, re-scored").

**The rule.** vLLM still generates 2,046 tokens. Each sample is then cut at 10, 20 and 30 s (the first event
starting at or after the stop, `reward.stop_index`, as `bench/v0/by_time.py` does), and every cut is scored like
a whole sample:
- **Reward** = mean over the three cuts. Each cut has the same gates as before; the 99 s gate cannot trigger.
- **Guards** use the base model's floors measured at the same stop (`base_stats.json` "by_stop"). Texture and
  note length barely change with the stop; the pitch-class variety floor does (3.89, 4.36, 4.52 at 10, 20,
  30 s against 4.61 for whole samples), because fewer notes show fewer pitch classes.
- **Advantages:** a token gets the mean over the stops of what each cut gives it, and nothing from a stop it
  comes after (it cannot change that cut's score). Whole-sample part: per stop, the cut's reward minus its
  group mean. Per-token part: `credit.advantages` per stop. So a note before 10 s counts in all three cuts, a
  note at 25 s in one.
- **Training** uses the tokens up to the 30 s cut only (about half of the 2,046 on the SFT model's samples),
  so the training part of a step is shorter. Nothing after 30 s is trained or anchored.
- **Log:** the usual columns are the 30 s cut; `reward@10`, `gate@10`, `all_pass@10`, `<type>_pass@10`,
  `<type>_pass_chance@10`, `poly1_pass@10` (and `@20`, `@30`) give the curve, `ended_by_stop` and
  `tokens_scored` what was cut.

**Null test** (`runs/rl_pn_all_keycred_stops/null_test.txt`; prompt-blind samples of the SFT model, all 15
combinations, credit for key; 300 simulated steps with stops, 150 without):

| | stops 10/20/30 | whole samples |
|---|---|---|
| per-note credit, push toward more notes sounding | +0.0005 ± 0.0012 | +0.0005 ± 0.0023 |
| per-note credit, push toward longer notes | −0.0009 ± 0.0011 | −0.0003 ± 0.0022 |
| reward minus group mean, sparsest third of samples | −0.035 | −0.141 |
| the same, middle third / densest third | +0.014 / +0.021 | +0.069 / +0.072 |
| sparsest third scored 0 by a gate | 20.8% (at the 10 s stop) | 48.5% |
| among samples not gated: sparsest / middle / densest | +0.020 / +0.022 / +0.023 | +0.073 / +0.072 / +0.073 |

- **The reward does not pay for sparser music.** Among samples that pass the gates it is flat in density.
- **A push against the sparsest samples remains, about a quarter of the old one.** It is the 16-note gate at
  the 10 s stop. On the benchmark outputs of the SFT model it fails 7.9% of limit-1 samples, 5.5% of other solo
  captions and 8.3% of the rest at 10 s (about 2% at 20 s, 1–2% at 30 s), so it does not single out single
  lines. Under the whole-sample rule a sample that started as a single line on a solo caption was gated in
  77% of cases.
- The per-note credit is flat with or without stops.

Tests: `test_rl.py` (`test_stops`: the reward is the mean over the cuts; the advantages equal the per-stop ones
put together by hand; one stop alone is the old path on the cut samples; batches of completions of different
lengths), `bench/v0/test_v0.py` (`test_time_stop`).

## Key credit with stop times: `rl_pn_all_keycred_stops` (2026-12-01, job 9841390)

Alvin: "Yeah, you could try running that." The settings, seed and prompts of `rl_pn_all_keycred`, plus
`--stops 10/20/30`. 46 steps in 49 minutes; 55% of the prompts had a key.
**Key reaches 97–98% at 20 and 30 s, the limit of 1 is kept at all three stops, and the KL stays under 0.02 with
no spikes. Prompts without a key still lose about one pitch class. Past the trained 30 s the key holds to 90 s;
on whole 2,046-token samples it is lower than in the runs trained on whole samples.**

From the log, by blocks of steps (requested / chance where two numbers are given):

| steps | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–46 |
|---|---|---|---|---|---|---|
| key pass at 10 s | 54.5% / 9.7% | 81.9% / 14.0% | 90.5% / 16.1% | 88.9% / 16.1% | 94.4% / 16.3% | 93.8% / 15.5% |
| key pass at 20 s | 44.9% / 6.9% | 86.0% / 12.5% | 93.7% / 14.5% | 94.4% / 14.7% | 96.6% / 14.2% | 97.1% / 13.3% |
| key pass at 30 s | 39.7% / 5.9% | 83.3% / 11.4% | 94.8% / 13.9% | 95.1% / 13.8% | 96.5% / 13.3% | 97.8% / 12.7% |
| limit of 1 asked: samples | 64 | 96 | 64 | 128 | 80 | 56 |
| limit of 1 kept at 10 / 20 / 30 s | 77 / 73 / 67% | 72 / 73 / 70% | 80 / 89 / 83% | 74 / 75 / 73% | 80 / 80 / 79% | 63 / 75 / 71% |
| passes the gates at 10 / 30 s | 92% / 97% | 91% / 98% | 92% / 98% | 92% / 98% | 94% / 98% | 93% / 98% |
| all constraints met at 10 / 30 s | 26% / 15% | 34% / 26% | 28% / 22% | 32% / 24% | 30% / 24% | 30% / 22% |
| KL to the start | 0.001 | 0.006 | 0.011 | 0.013 | 0.013 | 0.012 |
| entropy | 0.62 | 0.75 | 0.68 | 1.19 | 0.73 | 0.49 |
| texture, prompts with / without a key | 2.30 / 2.27 | 2.21 / 2.29 | 2.15 / 2.21 | 2.24 / 2.25 | 2.27 / 2.07 | 2.31 / 2.18 |
| median note length (s), with / without | 0.28 / 0.26 | 0.33 / 0.32 | 0.30 / 0.33 | 0.30 / 0.28 | 0.25 / 0.25 | 0.28 / 0.25 |
| pitch classes (30 s cut), with / without | 7.5 / 8.2 | 6.4 / 7.3 | 6.0 / 6.7 | 6.0 / 7.3 | 6.1 / 7.0 | 6.3 / 7.3 |

Texture, note length and pitch classes are on the 30 s cut, so they do not compare with the whole-sample
columns of the earlier runs. The full table is `runs/rl_pn_all_keycred_stops/blocks.txt`.

- **Key.** 97–98% at 20 and 30 s in the last block; at 10 s 94%, where chance is higher too. On one measure
  for all runs (`rollout_check_stops.py`: saved samples from step 26 on, key met and gates passed, at
  10 / 20 / 30 s): 89.8 / 94.2 / 95.3% here, 87.5 / 94.3 / 95.7% in `rl_pn_all_keycred`, 96.1 / 96.9 / 97.3%
  in `rl_pn_key2` (key prompts only). So key is learned as well as under the whole-sample reward.
- **The limit of 1 is kept.** First half of the run against the second (27 and 34 prompts, 8 samples each):
  74.5% → 74.3% at 10 s, 77.3% → 76.8% at 20 s, 72.2% → 74.6% at 30 s. Under the whole-sample reward the same
  cuts of `rl_pn_all_keycred` gave 60% → 38% at 30 s, on 6 and 3 saved prompts only.
  - The saved steps of this run alone would show a fall (65% → 58% at 30 s, 6 and 8 prompts). They are a
    subset of the log's 61 prompts; the log is the measure to use. A prompt mostly passes or fails as a
    whole, so even 30 prompts leave several points of uncertainty.
  - In tokens instead of seconds (`line_check.txt`): first 384 tokens a single line 62% → 53%, first 768
    tokens 48% → 33% (`rl_pn_all_keycred`: 58% → 29% and 46% → 8%).
- **Quieter training.** KL at most 0.018 (step 38), median 0.013 from step 25 on; `rl_pn_all_keycred` had a
  median of 0.029 and spikes to 0.14, 0.16 and 0.37. Two things differ: the reward, and that the KL is now
  taken over the tokens up to the 30 s cut only.
- **No density drift.** Texture 2.1–2.3 and notes 0.25–0.33 s throughout.
- **Prompts without a key still lose pitch classes**: 8.2 → 7.2 (steps 25 on) on the 30 s cut, the same size
  as before (saved samples at 30 s: 8.5 → 7.5 here, 8.4 → 7.2 in `rl_pn_all_keycred`). The stop times do not
  change this.
- Range, polyphony and intervals stay at chance (gaps at 30 s over steps 23–46: +0.5, −1.5 and +0.6 points).
  All constraints met rises through key alone.
- **Speed.** A step takes 62.8 s against 64.1 s: the training part falls from 27.6 to 25.3 s (about 1,300 of
  the 2,046 tokens are trained), generation is unchanged at 36 s.

**Past 30 s** (`rollout_check_curve.py`, the benchmark's own checks on the saved samples; `curve_check.txt` in
both run folders). Steps 1–6 → steps 26 on:

| | 10 s | 20 s | 30 s | 45 s | 60 s | 90 s | whole |
|---|---|---|---|---|---|---|---|
| key, this run | 56 → 92% | 45 → 97% | 41 → 98% | 40 → 98% | 38 → 98% | 36 → 98% | 30 → 88% |
| key, `rl_pn_all_keycred` | 57 → 88% | 44 → 96% | 40 → 97% | 36 → 97% | 34 → 97% | 34 → 97% | 27 → 95% |
| limit of 1, this run (32 → 64 samples) | 69 → 61% | 66 → 61% | 59 → 58% | 53 → 53% | 47 → 52% | 34 → 44% | 13 → 6% |
| limit of 1, `rl_pn_all_keycred` (32 → 24) | 69 → 54% | 66 → 46% | 59 → 38% | 50 → 21% | 47 → 8% | 38 → 4% | 6 → 0% |
| still playing, this run | 100 → 99% | 92 → 92% | 74 → 76% | 55 → 49% | 43 → 37% | 24 → 19% | |
| still playing, `rl_pn_all_keycred` | 99 → 100% | 93 → 89% | 73 → 69% | 52 → 39% | 39 → 24% | 24 → 9% | |
| passes the benchmark gate, this run | 91 → 94% | 97 → 98% | 98 → 99% | 98 → 99% | 98 → 99% | 98 → 99% | 88 → 90% |
| passes the benchmark gate, `rl_pn_all_keycred` | 92 → 94% | 97 → 99% | 97 → 100% | 97 → 100% | 97 → 100% | 97 → 100% | 87 → 99% |

- **The key carries past the trained stops**: 98% up to 90 s, although nothing after 30 s is trained.
- **The single line is no longer shortened.** At 60 and 90 s the limit of 1 is kept as often as at the start;
  the whole-sample reward took it to 8% and 4%. Few prompts (4 and 8 here, 4 and 3 there).
- **Whole samples are where this run is worse.** 10% of whole samples still fail the benchmark gate, against
  1% of the same samples cut at 90 s, so the failures come from the end of the sample, where it reaches AMT's
  99 s (the whole-sample reward trained that away: 87% → 99%). The key over the whole sample is 88% against
  95%. Under the benchmark's current whole-sample rule this adapter would probably score
  below `rl_pn_key2` on key; under a time stop of up to 90 s it should not. Not measured on the benchmark.

**What the reward still pays a single line** (table 3 of `line_check.txt`, key prompts, all saved steps): on
solo captions a sample that starts as a single line gets 0.73 against 0.77 (reward minus group mean −0.02
against +0.01; under the whole-sample rule 0.20 against 0.53, −0.10 against +0.02). On other captions −0.08
(34 samples, 12% gated by the 16-note gate at 10 s). A small push against the sparsest samples remains, as the
null test said.

**Reading.** Scoring up to 30 s instead of the whole sample keeps what the whole-sample reward destroyed (the
single line) and gives the same key, with a third to a half of the KL. It does not fix the two other open
points: the three types at chance, and the pitch classes lost on prompts without a key. It also stops training
the model away from AMT's time limit, so which rule the benchmark uses now decides how this run compares.
Open, Alvin's call: the benchmark's rule; a benchmark run of `rl_pn_all_keycred_stops/adapters/step_00040`
(on Oscar, two 1-hour jobs) scored with `bench/v0/by_time.py`; run next, see below.

## Benchmark of `rl_pn_all_keycred_stops`, step 40 (2026-12-01)

Alvin: "Yes, benchmark it". Jobs 9844983 and 9844985, one after the other (35 and 33 minutes, one L40S each).
Merge check: mean log-prob per token on 8 rollouts, starting model −0.5735, adapter −0.5613, merged −0.5609.
The settings, input file and seed of the SFT model's and `rl_pn_key2`'s benchmark runs, so the 15,000 items
pair up. Scored by stop time (`bench/v0/by_time.py`); requested / another item's value. Full table:
`bench/v0/results/by_time_compare_base_sft_keyrl_stops.txt`; charts `bench/v0/results/by_time_stops_all.png`
and `by_time_stops_limit1.png`; paired comparisons on whole samples `runs/rl_pn_all_keycred_stops/bench_vs_sft.txt`
and `bench_vs_key2.txt`.
**With a time stop this run is ahead of `rl_pn_key2` at every stop and keeps the limit of 1; on whole samples the
two are level on all constraints (18.7%) and this run is lower on key (89.5% against 96.5%).**

| | SFT model | `rl_pn_key2` (whole-sample reward, key prompts) | this run (reward at 10/20/30 s, all combinations) |
|---|---|---|---|
| all constraints met, 10 s | 23.7% / 14.1% | 32.2% / 15.7% | 33.3% / 16.5% |
| 20 s | 18.5% / 11.5% | 26.5% / 12.4% | 28.2% / 13.2% |
| 30 s | 15.7% / 10.0% | 23.6% / 10.9% | 25.8% / 11.8% |
| 60 s | 13.1% / 8.8% | 20.2% / 9.5% | 23.1% / 10.5% |
| 90 s | 12.2% / 8.5% | 18.9% / 8.5% | 22.2% / 10.1% |
| whole sample | 9.7% / 6.6% | 18.7% / 8.5% | 18.7% / 8.0% |
| key, 10 / 20 / 30 / 90 s | 50.0 / 42.7 / 37.2 / 30.6% | 94.0 / 97.0 / 96.9 / 96.5% | 94.0 / 97.0 / 97.0 / 96.7% |
| key, whole sample | 25.4% / 4.4% | 96.5% / 12.9% | 89.5% / 13.1% |
| limit of 1 kept, 10 / 20 / 30 s | 62.3 / 58.8 / 55.8% | 54.2 / 45.7 / 36.1% | 64.5 / 63.9 / 60.1% |
| limit of 1 kept, 60 / 90 s / whole | 47.7 / 39.4 / 9.4% | 13.7 / 1.9 / 1.3% | 51.1 / 44.3 / 7.4% |
| passes the gate, 30 s / whole | 98.8% / 92.2% | 99.6% / 99.7% | 99.5% / 92.4% |

- **Key is the same as in `rl_pn_key2` at every stop** (97% from 20 s on; on whole samples the held-out wording gives 89.1%
  against 89.6% on the seen ones), although only 55% of this run's prompts had a key.
- **The limit of 1 is kept**, 3–5 points above the SFT model at every stop from 10 s on (not trained for; other
  solo captions are unchanged, so this is not more single lines everywhere). `rl_pn_key2` lost it.
- **The gain over the SFT model grows with the stop**: +9.6 points at 10 s, +10.1 at 30 s, +10.0 at 90 s
  (`rl_pn_key2`: +8.5, +7.9, +6.7), because the limit of 1 holds.
- **Whole samples**: the gate fails as often as for the SFT model (92.4%), since nothing trains the model away
  from AMT's 99 s; that takes key to 89.5% and leaves all constraints at 18.7%.
- Range and intervals at chance at every stop; limit 4 vs 8 as in the SFT model.
- Side effect as before: prompts without a key use fewer pitch classes (9.1 → 7.6; `rl_pn_key2` 7.3).
  Texture, note length and last onset equal the SFT model's.

One seed, one adapter (step 40).

## Range pilot: `rl_pn_range_stops` (2026-12-01, job 9862926)

Alvin: "Yes, run it". Range prompts only, per-note credit, `--stops 10/20/30`, the start, seed and learning rate
of the key pilots, and `--chance_cap 1.0`. 46 steps.

**Baseline.** With the cap of 0.5 the range credit is not neutral: `null_mixed.py` (now also by pitch;
`runs/rl_pn_range_stops/null_test.txt`) gives a prompt-blind policy −0.77 per note below A1, +0.16 at 48–65,
−0.15 at 66–83 and −0.71 above B5, a push toward lower pitches of −0.082 ± 0.006. Uncapped it is flat
(−0.013 to +0.006 by pitch band, push +0.000 ± 0.006), and flat in notes sounding and note length.

**Result: range is not learned in 46 steps; the last seven steps may show a beginning.**

| steps | 1–8 | 9–16 | 17–24 | 25–32 | 33–40 | 41–46 |
|---|---|---|---|---|---|---|
| notes in range (30 s cut): requested / chance | 64.2% / 63.6% | 65.8% / 63.9% | 62.6% / 61.1% | 61.8% / 60.3% | 62.5% / 61.4% | 64.9% / 60.6% |
| range pass at 10 s: requested / chance | 10.9% / 10.5% | 11.3% / 9.4% | 10.3% / 8.6% | 8.5% / 8.1% | 8.7% / 8.3% | 13.4% / 9.5% |
| range pass at 30 s: requested / chance | 5.8% / 5.2% | 4.8% / 3.9% | 5.9% / 4.3% | 3.9% / 3.7% | 4.1% / 3.6% | 5.6% / 4.1% |
| KL to the start | 0.001 | 0.002 | 0.002 | 0.003 | 0.003 | 0.005 |
| texture / note length (s) | 2.20 / 0.29 | 2.31 / 0.27 | 2.30 / 0.26 | 2.34 / 0.29 | 2.41 / 0.26 | 2.42 / 0.27 |

- The gap in notes in range is +0.6 to +1.9 points for 40 steps, with one step's spread of about 4.5 points.
  Steps 40–46: +10.0, +5.3, +4.1, +7.1, +6.4, −2.5, +5.6, while the KL doubles (0.003 → 0.006). Too few steps to
  call.
- Saved samples (`rollout_check_range.py`, `range_check.txt`): the lowest and highest pitches of a sample do not
  follow the requested low and high note (correlations −0.13 to +0.17 up to step 36; step 41 +0.48 for the low
  note, step 46 +0.28 for the high note). 26–28% of notes are above the requested top and 6–8% below the
  bottom throughout: the top is the limit that binds.
- The model barely moves: KL 0.003 for most of the run, a fifth of the key run's. Per-note advantages do not
  shrink (blamed notes 34–37% throughout), so the signal is there but does not line up with anything the model
  can already read from the prompt. No drift in texture, note length, pitch classes or gating.

Adapters at steps 10–40 and `ckpt.pt` are on Oscar; `rl_job.sh` resumes the run.

**Resumed for one more hour (Alvin: "Yes, resume it"; job 9870127, steps 47–93).**
**RL does build the link: range pass 66% against 25% by chance at the end. But the music collapses to about two
pitch classes in a band of a few semitones.** Full table `runs/rl_pn_range_stops/blocks.txt`.

| steps | 41–48 | 49–56 | 57–64 | 65–72 | 73–80 | 81–88 | 89–93 |
|---|---|---|---|---|---|---|---|
| range pass at 30 s: requested / chance | 4.5% / 3.6% | 4.5% / 3.8% | 8.6% / 6.5% | 22.4% / 9.0% | 41.8% / 16.5% | 57.7% / 23.7% | 65.8% / 24.3% |
| notes in range: requested / chance | 64.8% / 60.2% | 59.9% / 56.7% | 66.4% / 59.2% | 72.0% / 54.9% | 75.6% / 45.5% | 77.7% / 38.0% | 82.8% / 35.7% |
| pitch classes per sample | 8.8 | 8.7 | 8.6 | 6.7 | 4.3 | 2.8 | 2.1 |
| texture | 2.44 | 2.29 | 2.27 | 1.93 | 1.44 | 1.14 | 1.03 |
| KL to the start | 0.006 | 0.013 | 0.016 | 0.031 | 0.059 | 0.062 | 0.076 |

- The late gap of the first hour was real: +5 points in steps 40–46, +20 to +50 points from step 70 on.
- The pitches follow the prompt (`range_check.txt`): the 95th-percentile pitch correlates with the requested top
  at +0.6 to +0.8 from step 71 on, the 5th percentile with the bottom at +0.4 to +0.8. Notes above the top fall
  from 27% to 0%.
- The collapse: by step 86 the middle 90% of a sample's pitches span about 2–4 semitones (50–53), with one
  note at a time. Chance pass rises to 24% because such a narrow band fits many ranges. Notes below the
  requested bottom rise to 10–20%.
- Probable cause, as in the first key pilot: the baseline pays in-range notes unequally (a pitch that many
  other ranges forbid earns more than one inside every range), so a few pitches earn the most; the variety and
  texture guards act on the whole-sample part only, which is a quarter of the signal. Not yet verified.
- Cause confirmed on the saved samples (`runs/rl_pn_range_stops/pay_check.txt`): the in-range notes played
  earn 0.20 on average until step 56, the same as notes spread evenly over the requested range (0.22), then
  0.44, 0.48, 0.53, 0.61, 0.62 at steps 71–91, while the 5th–95th percentile span falls from 30 to 3 semitones.
- **Equal pay for in-range notes does not work as a fix** (`--range_equal`, `credit.RANGE_EQUAL`, default 0 =
  unchanged; Alvin: "Yes, fix it"). It cannot be neutral: pitches 48–53 are inside every range, so any pay
  that is equal inside the range pays a prompt-blind policy for staying there. Null test
  (`null_test_equal.txt`, mean advantage per note of a prompt-blind policy by pitch band 33–47 / 48–53 /
  54–65 / 66–83): exact baseline −0.03 / −0.01 / +0.01 / +0.01; half-way −0.11 / +0.22 / +0.09 / −0.12; equal
  pay −0.20 / +0.45 / +0.16 / −0.26. That is the shortcut the baseline exists to remove, at half the size of
  a violation.
- **Guards for range, also on the per-note credit** (Alvin: "Yes, build that", 2026-12-01; CPU only so far).
  - `reward_rl.GUARDS["range"] = ("variety", "span")`. span = 95th minus 5th percentile of the sample's pitches
    against `SPAN_FLOOR` = 10 semitones (half the narrowest range asked for; the same for every prompt, so the
    whole-sample reward still averages to 0.5 over the generator's values).
  - `grpo.py --guard_credit`: what a note earns for being allowed here and forbidden elsewhere is multiplied
    by the sample's guard of that type (`info["guard"]`). Penalties are unchanged. Off by default; with it on,
    key and intervals credit is scaled by their guards too.
  - Replay of this run's saved samples (`guard_replay.txt`): guard 0.89–0.97 up to step 66, then 0.51, 0.31,
    0.14, 0.08, 0.09. Mean pay of the in-range notes played: 0.44–0.58 unguarded at steps 71–91, 0.14 → 0.04
    guarded, under the 0.18–0.28 of the early samples. So the collapsed samples no longer earn more.
  - Null test (`null_test_guard_nofill.txt`): by pitch band −0.05 to +0.01; push toward more notes sounding
    +0.007 ± 0.002, toward longer notes +0.003 ± 0.002. With the texture guard (fill) included the push toward
    more notes sounding was +0.016 ± 0.002 (`null_test_guard.txt`), so fill is left out: variety and span
    alone already take the collapsed samples' guard to 0.08.
  - Tested by `rl_pn_range_guard` (next section): not enough.
- Before the collapse there is a short usable stretch: steps 65–72 have 22% against 9% with 6.7 pitch classes.
  Adapters at steps 50–90 are on Oscar.

## Guarded range pilot: `rl_pn_range_guard` (2026-12-02, jobs 9912675 + 9912676)

Same as `rl_pn_range_stops` (range prompts only, `--chance_cap 1.0`, `--stops 10/20/30`, same start model and
seed) plus `--guard_credit`; 93 steps in two 1-hour jobs. A first submission (jobs 9880284, 9880285) never
trained: its GPU on gpu3005 had 1.19 of 44 GiB free, so the engine could not start; resubmitted with
`--exclude=gpu3005`. Files in `runs/rl_pn_range_guard/`.

**Result: range is learned on the same schedule, and the music still collapses, only slightly less.**

| steps | range pass at 30 s, requested / chance | pitch classes | texture | KL |
| --- | --- | --- | --- | --- |
| 57–64 | 7.4 / 6.4% | 8.9 | 2.35 | 0.020 |
| 65–72 | 18.6 / 7.5% | 7.5 | 1.84 | 0.040 |
| 73–80 | 43.5 / 18.5% | 4.2 | 1.35 | 0.059 |
| 81–88 | 54.3 / 21.9% | 3.3 | 1.21 | 0.061 |
| 89–93 | 58.8 / 21.2% | 2.9 | 1.14 | 0.057 |

- Unguarded run at steps 89–93: 65.8 / 24.3%, 2.1 pitch classes, texture 1.0, span 3 semitones. Guarded:
  span (p5 to p95, saved samples) 30 → 12.9 (step 71) → 3.7 (81) → 6.2 (91); KL max 0.078 (0.087 unguarded).
- The guard did what it was built for: guarded pay of the in-range notes played falls to 0.06–0.08 at steps
  76–91 (unguarded 0.47–0.55, early samples 0.18–0.21; `guard_replay.txt`). The collapse happens anyway.
- Reading (supported by the saved samples, not tested separately): the collapse is driven by avoiding the
  penalty, not by the pay. Notes above the requested top go from 26% to 0.1% of all notes; a few neighbouring
  pitches in the middle of the requested range are never penalised, and the penalty is not guarded. The
  whole-sample reward also still rises for the collapsed samples (0.50 → 0.63 with the guards).
- So scaling the pay cannot stop it. A narrow sample has to cost something, or the policy has to be held
  closer to the start model (KL weight).

**Charge on narrow samples (built 2026-12-02, CPU checks only; off by default).** `grpo.py --narrow_charge c
--narrow_from T`: every token that can be at fault in a sample whose guard g is under T is charged
c · (1 − g / T), whatever the prompt asks. It is subtracted from what the note earns, so penalties and the
blame statistics are unchanged. Needs `--guard_credit` to make sense.

- Replay of this run's saved samples (penalty minus pay per note token, lower = better paid;
  `charge_replay.txt`, `charge_replay_from_0.5.txt`): without the charge the collapsed samples (steps 76–91)
  are at −0.04 to +0.04, inside the spread of the earlier ones (−0.12 to +0.03), although they pass far more
  often. With c 0.5 from T 0.5 they are at +0.28 to +0.38 and the earlier ones unchanged, so a collapsed sample
  is the worst of its group.
- The charge is not neutral (null test, 100 steps, push toward more notes sounding; guard only: +0.007 ± 0.002):
  c 0.25 from 1: +0.015; c 0.5 from 1: +0.024; c 0.5 from 0.75: +0.017; **c 0.5 from 0.5: +0.012 ± 0.003**.
  Reason: 8–11% of the start model's samples have a range guard under 0.75 (3–4% under 0.5), and those are
  sparser (texture 1.6 against 2.3). Files `null_test_charge_*.txt`.
- Setting to try: `--narrow_charge 0.5 --narrow_from 0.5`. Expectation: it holds the guard near 0.5 (pitches
  within roughly 5–7 semitones at normal variety), not at 1; a higher T keeps more width and costs more push
  toward denser music. Tested by `rl_pn_range_charge` (next section): it halves the collapse, no more.

## Range pilot with the charge: `rl_pn_range_charge` (2026-12-02, jobs 9967345 + 9967346)

As `rl_pn_range_guard` plus `--narrow_charge 0.5 --narrow_from 0.5`; same start model and seed, 92 steps in two
1-hour jobs. Files in `runs/rl_pn_range_charge/`.

**Result: range is learned a little later and a little less, and the music ends about twice as wide as in the
guarded run. The collapse is slowed, not stopped.**

| steps | range pass at 30 s, requested / chance | pitch classes | texture | KL |
| --- | --- | --- | --- | --- |
| 57–64 | 7.7 / 6.2% | 8.9 | 2.34 | 0.015 |
| 65–72 | 14.1 / 7.0% | 8.0 | 2.03 | 0.027 |
| 73–80 | 34.7 / 13.0% | 5.6 | 1.61 | 0.051 |
| 81–88 | 41.1 / 16.7% | 4.6 | 1.37 | 0.065 |
| 89–92 | 50.4 / 18.9% | 4.4 | 1.24 | 0.062 |

The three range runs at their last block (steps 89–93; start model: 8.6 pitch classes, texture 2.3, span 30):

| run | range pass at 30 s, requested / chance | pitch classes | texture | guard (saved samples, steps 86 and 91) | span p5–p95, semitones |
| --- | --- | --- | --- | --- | --- |
| `rl_pn_range_stops` (no guard) | 65.8 / 24.3% | 2.1 | 1.00 | 0.08, 0.09 | about 3 |
| `rl_pn_range_guard` (guarded pay) | 58.8 / 21.2% | 2.9 | 1.14 | 0.19, 0.19 | 4.8, 6.2 |
| `rl_pn_range_charge` (plus charge) | 50.4 / 18.9% | 4.4 | 1.24 | 0.36, 0.32 | 7.4, 7.9 |

- The samples follow the request: sample extremes against the requested notes r +0.4 to +0.85 at steps 76–91
  (`range_check.txt`). Notes above the requested top fall from 28% to 0–3%; notes below the bottom rise from 7%
  to 14–19%. The samples sit at p5–p95 of about 49–57, the zone that lies inside most ranges.
- The guard is still falling at the end (0.50, 0.40, 0.36, 0.32 at steps 76–91), so 92 steps do not show where
  it settles. KL max 0.080.
- Why the charge is weak (replay, `charge_replay_from_0.5.txt`): the narrow samples of steps 81–91 do score
  worse than the ordinary ones of steps 1–66 (+0.11 to +0.20 against −0.11 to +0.05). But the advantage is centred within
  the eight samples of a prompt, and once all eight are narrow the charge is nearly the same for all and
  cancels. It only acts while wide and narrow samples share a prompt, and there its slope (charge per unit of
  guard, 1.0 under 0.5 and 0 above) has to beat what narrowing saves in penalties.
- A stronger or earlier charge moves the balance point but costs neutrality (null test above: +0.017 to +0.024
  toward more notes sounding from thresholds 0.75 and 1). In these runs the music moves the other way (texture
  2.3 → 1.2), so that cost may be acceptable; not tested.
- Usable stretch: saved samples at step 76 pass 48.8% against 22.6% with guard 0.50 and span 13.5 (128
  samples, so about ±4 points). Adapters are on Oscar.
- Null test for a combined run (`null_test_all_key_range.txt`, 200 steps): all 15 combinations, credit for
  key + range, `--chance_cap 1.0`, guarded credit and this charge: push toward more notes sounding
  +0.008 ± 0.002, toward longer notes +0.006 ± 0.001, by pitch band −0.018 to +0.008. Close to flat. The key
  pilots used cap 0.5; key under cap 1.0 has not been run on a GPU.

## Key and range credit on all 15 combinations: `rl_pn_all_keyrange` (2026-12-02, jobs 9972902–9972904)

The combined run the null test above was made for: all 15 combinations, credit for key + range,
`--chance_cap 1.0 --guard_credit --narrow_charge 0.5 --narrow_from 0.5 --stops 10/20/30`, three chained 1-hour
jobs on one L40S, 138 steps (46 each), start model `sft_v4_e1` step 6506. The range is still v0's whole-sample
range; benchmark v3 replaces it (`bench/v3/SPEC.md`). Files: `runs/rl_pn_all_keyrange/` (`blocks.txt`,
`blocks_range.txt`, `range_check.txt`, `music_stats.txt`). Training prompts, not the benchmark.

| steps | key pass at 30 s, requested / chance | range pass at 30 s, requested / chance | all constraints at 10 / 30 s | limit 1 at 30 s | KL |
| --- | --- | --- | --- | --- | --- |
| 1–23 | 69.7 / 9.4% | 7.1 / 5.7% | 28.4 / 19.4% | 64.4% | 0.004 |
| 24–46 | 95.5 / 11.3% | 6.3 / 4.5% | 31.0 / 23.5% | 72.4% | 0.011 |
| 47–69 | 93.0 / 10.1% | 4.8 / 3.7% | 29.9 / 22.3% | 69.6% | 0.013 |
| 70–92 | 96.4 / 11.3% | 8.3 / 4.4% | 32.3 / 24.8% | 65.5% | 0.022 |
| 93–115 | 96.1 / 13.2% | 18.8 / 8.8% | 41.7 / 33.8% | 62.1% | 0.026 |
| 116–138 | 93.8 / 12.4% | 23.4 / 9.2% | 39.6 / 31.8% | 60.6% | 0.046 |

- **Key is learned as in the key-only run** (`rl_pn_all_keycred_stops`: 96% in steps 24–46) and holds for 138
  steps. Key under `--chance_cap 1.0` works.
- **Range starts late.** Nothing until about step 90, then 19% and 23% against 9% chance; at 10 s 26–30%
  against 13–15% (`blocks_range.txt`). On saved samples from step 96 on, 67–87% of the notes lie in the
  prompt's own range against 46–68% in other prompts' ranges, and the samples' lowest notes follow the
  requested low note (r up to +0.8, `range_check.txt`). The range-only runs started at steps 65–70.
- **No collapse so far, but narrowing has begun.** Saved samples cut at 30 s (`music_stats.txt`):

| saved steps | prompt | pitch classes | span, semitones (median) | middle 90% of pitches | guard | samples with guard under 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| 1–41 | with a range | 7.3 | 40 | 29 | 0.95 | 2% |
| 46–86 | with a range | 7.2 | 38 | 28 | 0.95 | 3% |
| 91–136 | with a range | 6.3 | 29 | 22 | 0.74 | 24% |
| 91–136 | without a range | 7.3 | 39 | 29 | – | – |

  The range-only runs ended on 2 to 4 pitch classes within 3 to 8 semitones. Here the prompts without a range
  keep their span, and those with one lose about a quarter of it. The run stops while the range is still
  rising and KL is climbing (median 0.021 after step 25, 0.046 in the last block, max 0.065 at step 133), so
  138 steps do not show where it settles.
- **Texture thins in the last block** (notes sounding 2.27 → 1.78, note length 0.30 → 0.24 s). That lifts the
  limit of 4 (45 → 59%) and moves banned intervals with their chance level (36% against 35%).
- **The limit of 1 weakens at the longer stops**: 69.1% of samples in the first half of the run against 63.0%
  in the second at 30 s, 74.1% against 73.1% at 10 s. The key-only run with stop times kept it (72–75%).
- Instrument recall 0.74 → 0.72.

What it shows: range credit can be added to the key credit without undoing it, and the other prompts slow the
narrowing. What it does not show: a stable end state, or anything about benchmark v3's per-instrument range.
Adapters are on Oscar (`adapters/step_*`, every 10 steps, and `ckpt.pt` at step 138); none was benchmarked.

## Benchmark v3: a range per named instrument (`--bench v3`, built 2026-12-03)

Benchmark v3 (`bench/v3/SPEC.md`) replaces the whole-sample range by one range per named instrument (piano,
acoustic guitar, electric guitar, bass; window, floor or ceiling; one sentence each). Fine-tuning on real clips
did not teach it (`sft_v5_e1`: range met 15.3% at 10 s against 15.5% for another prompt's range). `--bench v3`
makes the trainer draw v3's prompts (`prompts_v3.sample_item`, training captions and wordings) and credits the
range per instrument. Without the option nothing changes for the whole-sample range of v0.

**Credit (`credit.range_parts`).** Judged: every note of a restricted instrument. A note outside its
instrument's range is one unit of penalty on its note token, minus the exact chance that a range the generator
draws for the same instrument leaves that pitch out (`INST_RANGES`, `Q_INST`: piano 0.02 at D#4, 0.71 at C2).
Notes of other instruments and drums are not eligible. Advantages are centred per instrument (the notes of
that instrument in the eight samples of the prompt), not over all judged notes: pooled, the instrument that
breaks its range more would have all its notes pushed down, which pays for playing less of it.

**Whole-sample reward (`reward_rl.reward`).** The range score is the mean over the restricted instruments of
`0.5 * (notes in range - chance) + 0.5 * guard * (range met - chance)`, each chance over the generator's ranges
for that instrument, so a playing instrument averages 0 whatever it plays. Scored per instrument, not as the
benchmark's joint pass.

**A missing instrument.** The benchmark fails a range when its instrument plays under 8 notes by the stop. On
the start model's benchmark samples that is 26 / 17 / 14% of restricted instruments at 10 / 20 / 30 s, so
30 / 20 / 18% of range prompts fail before any note is judged. There is no note to blame, and under requested
minus chance a missing instrument would score 0, like ignoring the prompt and better than playing out of
range. So it scores `-MISS_COST` (`--miss_cost`, 1 = the worst a playing instrument can get). This term is not
neutral by design: it pays for playing the caption's instruments before each stop.

**Guard per part.** One repeated pitch fits 98 / 95 / 77 / 90% of the ranges the generator draws for piano /
acoustic guitar / electric guitar / bass, five semitones 91 / 86 / 68 / 80%. Each restricted part has its own
guard: its pitch span (95th minus 5th percentile) over the start model's 10th percentile for that instrument
at that stop (`part_stats.json`, written by `part_stats.py`: at 10 s piano 9, acoustic guitar 8.2, electric
guitar 7, bass 4 semitones; at 30 s 10.5, 10, 8, 5.1). `--guard_credit` and `--narrow_charge` use the part's
guard for that part's notes.

**Tools.** `null_mixed.py --bench v3` (each prompt gets samples whose own caption names the same instruments,
so the instruments are there as often as the start model plays them); `rollout_check_v3.py` (saved rollouts:
play, met against exact chance, correlation with the requested bounds, span); the log has `range_play`,
`range_part_pass` / `range_part_pass_chance`, `range_in` / `range_in_chance` (also `@10`, `@20`, `@30`),
`range_guard`, `range_guard_low`, `range_span`. Tests: `test_v3_range`, `test_environment_v3`. `blocks.py` prints
block means of a log.

**Null test before the first run (2026-12-03, 300 simulated steps each, the start model's 15,000 benchmark
samples).** Unit as before: the advantage per note against the standardised feature, 0 = no push.

| | all 15 combinations, credit key + range, guard + charge (the run's settings) | range prompts, credit range, plain | the same with guard + charge |
|---|---|---|---|
| toward higher pitches within the piano | −0.002 ± 0.012 | −0.012 ± 0.011 | −0.011 ± 0.011 |
| within the acoustic guitar | +0.028 ± 0.019 | −0.007 ± 0.017 | −0.009 ± 0.017 |
| within the electric guitar | +0.012 ± 0.020 | +0.033 ± 0.018 | +0.037 ± 0.018 |
| within the bass | −0.006 ± 0.011 | −0.012 ± 0.010 | −0.004 ± 0.010 |
| toward more notes sounding | +0.0007 ± 0.0010 | +0.0013 ± 0.0008 | +0.0033 ± 0.0008 |
| toward longer notes | +0.0010 ± 0.0010 | +0.0013 ± 0.0009 | +0.0030 ± 0.0009 |
| reward minus group mean, a restricted instrument missing, at 10 / 20 / 30 s | −0.14 / −0.17 / −0.18 | −0.18 / −0.22 / −0.23 | the same |
| the same, all restricted instruments play | +0.08 / +0.05 / +0.04 | +0.10 / +0.07 / +0.06 | the same |
| reward minus group mean, sparsest / middle / densest third | −0.033 / +0.010 / +0.024 | −0.044 / +0.010 / +0.033 | the same |
| the same among samples not gated | +0.007 / +0.016 / +0.026 | −0.010 / +0.016 / +0.035 | the same |

Files: `runs/null_v3_all_keyrange.txt`, `runs/null_v3_range_plain.txt`, `runs/null_v3_range_guard.txt` (the two
range-only tests draw the same prompts and samples, so they differ only by the guard and the charge).
- **The per-note credit gives a prompt-blind model no push in pitch.** One step's spread is 0.17–0.32 per
  instrument; the largest average is the electric guitar's +0.03, about two standard errors in the range-only
  tests and +0.012 ± 0.020 in the first. `test_v3_range` shows the credit is exactly zero over the generator's
  ranges, so this is noise. By pitch band the averages stay within ±0.05 except in bands holding 1–3% of an
  instrument's notes.
- **Guard and charge** add a push toward more notes sounding of +0.002 (the whole-sample range of v0: +0.008).
- **The missing-instrument charge tilts the whole-sample reward toward denser samples**, as intended: a sample
  in which the named instruments have entered by the stop is denser. Among samples that pass the gate the
  thirds by density differ by 0.02 on all prompts (0.045 on range prompts); the stop-time reward before this
  was flat there (+0.020 to +0.023) and differed mainly through the 16-note gate (−0.035 / +0.014 / +0.021).
  Watch texture, note length and the number of parts in the run.

**Smoke test (job 10022328, gpu-debug, 3 steps):** adapter sync OK on the nodes' new driver, 63 s per step,
12.6 GB. Start values on training prompts: range met 14.6 / 11.3 / 10.4% at 10 / 20 / 30 s against 14.2 / 12.3 /
11.2% by chance, restricted instruments playing 82–84%.

**First run: `rl_v3_keyrange` (job 10022478, submitted 2026-12-03, one 4-hour job on the regular `gpu`
partition, one L40S).** Start model `sft_v5_e1` step 2409; `--bench v3 --combos all --credit_fams key+range
--chance_cap 1.0 --guard_credit --narrow_charge 0.5 --narrow_from 0.5 --miss_cost 1.0 --stops 10/20/30 --lr 1e-4
--w_seq 0.25`, rollouts saved every 5 steps, adapters every 10; the time budget (228 min) ends it at about
step 210. Results: next section.

## First v3 run: `rl_v3_keyrange` (2026-12-03, job 10022478)

213 steps in 3 h 47 min on one L40S (63.5 s per step, ended by the time budget, no errors). Files:
`runs/rl_v3_keyrange/` (`log.jsonl`, saved samples every 5 steps, `blocks.txt`, `rollout_check_10/20/30.txt`,
`replay_range.txt`). Training prompts, not the benchmark. "Chance" is the same samples judged by the other values
the generator could have drawn.

| steps | key pass at 30 s, requested / chance | range met at 20 s (all restricted instruments), requested / chance | per instrument, requested / chance | restricted instruments playing by 10 / 30 s | all constraints at 10 / 30 s | limit 1 at 30 s | KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1–5 | 35.1 / 5.8% | 13.3 / 13.7% | 21.7 / 19.7% | 81.3 / 87.0% | 20.9 / 12.8% | 71.3% | 0.001 |
| 1–23 | 66.3 / 8.7% | 14.8 / 14.3% | 23.0 / 21.7% | 81.3 / 88.1% | 29.6 / 22.5% | 71.1% | 0.005 |
| 24–46 | 92.3 / 10.5% | 15.2 / 13.3% | 22.6 / 21.2% | 83.8 / 90.1% | 30.6 / 24.1% | 67.9% | 0.013 |
| 47–69 | 94.1 / 10.0% | 16.1 / 14.4% | 22.3 / 21.4% | 84.7 / 90.7% | 30.1 / 22.0% | 65.0% | 0.015 |
| 70–92 | 95.2 / 10.2% | 13.2 / 13.3% | 20.9 / 21.7% | 81.7 / 90.3% | 29.4 / 21.7% | 59.7% | 0.013 |
| 93–115 | 96.1 / 10.3% | 13.8 / 13.6% | 20.9 / 19.8% | 86.3 / 92.5% | 30.7 / 23.1% | 52.5% | 0.012 |
| 116–138 | 95.4 / 9.7% | 12.0 / 11.5% | 18.8 / 18.9% | 84.7 / 91.5% | 32.4 / 25.2% | 55.0% | 0.013 |
| 139–161 | 96.4 / 9.7% | 12.0 / 11.0% | 20.2 / 18.5% | 85.3 / 92.0% | 30.1 / 22.2% | 55.5% | 0.014 |
| 162–184 | 97.5 / 9.7% | 10.0 / 11.0% | 18.3 / 20.2% | 83.7 / 90.4% | 32.0 / 24.7% | 65.4% | 0.017 |
| 185–207 | 96.3 / 9.6% | 17.4 / 14.7% | 24.1 / 21.0% | 85.4 / 91.9% | 32.7 / 25.5% | 58.5% | 0.013 |

- **Key is learned again**: 35% → 92% by steps 24–46 and 96–97% from step 90 on, against 10% by chance. This
  is the third run in which key credit does this, now from `sft_v5_e1` and on v3's prompts.
- **The per-instrument range is not learned.** Over steps 51–213 the range is met in 16.5 / 13.5 / 11.9% of
  range prompts at 10 / 20 / 30 s against 15.6 / 12.8 / 11.5% by chance (gap +1.0 ± 0.5, +0.7 ± 0.4, +0.4 ± 0.4
  points, standard error over steps); notes of restricted instruments in range 69.2% against 68.4% at 20 s
  (+0.8 ± 0.5; in steps 151–213 +1.3 ± 0.7). On saved samples the parts' lowest and highest notes do not follow
  the requested bounds (r between −0.2 and +0.2 in every block of six saved steps, `rollout_check_*.txt`). The v0 run with the same
  settings showed its first gap at step 90 and had 23% against 9% by step 138; the range-only runs sat at
  about +1 point for 45 to 65 steps before they rose. So 213 flat steps are longer than any earlier wait, but a
  gap of one point is also what those runs looked like before they moved.
- **The credit itself is wired the right way** (`replay_range_v3.py`, advantages recomputed on the saved
  samples with the run's settings and scales): notes of restricted instruments inside the requested range were
  trained with +0.23 to +0.34 on average, notes outside with −0.53 to −0.91, and 23–31% of them are outside in
  every block, first to last. For comparison, a note outside the key got −2.5 in the first block (3% of notes), and
  after that key has almost none left. So the push exists and is not acted on: the policy barely moves after
  key is learned (KL 0.012–0.017, flat; in the v0 run KL climbed from 0.013 to 0.046 while range rose).
- **Against the v0 run at equal amounts of range signal** (the same replay on `rl_pn_all_keyrange`,
  `runs/rl_pn_all_keyrange/replay_range.txt`): before its rise the v0 run trained its notes with the same push
  (+0.24 to +0.32 inside, −0.42 to −0.46 outside, 32–41% outside), but on about 24,000 judged notes per step
  against 13,600 here, because v3 judges only the restricted instruments' notes. In judged notes, this run's
  213 steps equal about 120 steps of the v0 run, which showed its first gap at step 90 and 19% against 9% in
  steps 93–115. So v3 is behind v0 at an equal amount of signal, but not by a wide margin, and v3 also has to
  tie each range to one instrument.
- **No narrowing.** The part guard stays at 0.98, 0.4–1% of parts under 0.5, span of a restricted part 18–19
  semitones throughout, 7 pitch classes.
- **The missing-instrument charge works a little**: restricted instruments have their 8 notes by 10 s in 81%
  → 85% of cases (87% → 91% by 30 s); instrument recall 0.83 → 0.87.
- **Denser, as the null test warned**: notes sounding 2.15 → 2.33, parts 3.2 → 3.5, note length 0.28 → 0.26 s.
  With it the limit of 4 falls (48% in steps 11–50 → 40% after) and the limit of 1 weakens at the longer
  stops (30 s: 71% → 59% over steps 51–213; 10 s: 74% → 69%, inside its spread). Banned intervals stay at
  chance (19.7% against 19.3%).
- **All constraints met**: 20.9 / 12.8% at 10 / 30 s in steps 1–5 → 31.0 / 23.5% over steps 51–213, reached by
  step 30 and flat after. All of it is key.

What it shows: on v3's prompts RL adds key (and a little instrument following) to the SFT model in about 30
steps, and the per-instrument range does not start within 213 steps although its credit points the right way.
What it does not show: whether the range would start later, or with all prompts carrying a range.
Adapters on Oscar every 10 steps (`adapters/step_00010` to `step_00210`) and `ckpt.pt`.

## Benchmark of `rl_v3_keyrange`, step 200 (2026-12-03, job 10031471)

Step 200 was taken because the range gap never opened: the latest adapter with key held, no narrowing and more
than ten logged steps after it. One job on the regular `gpu` partition (`bench_adapter_job.sh` with
`PREFIX=v3_main` and `INPUT=.../bench/v3/main.jsonl`): merge check OK (mean log-prob per token on the run's own
rollouts −0.7991 with the adapter, −0.7984 merged), 15,000 prompts in 65 min, 1 h 8 min in all. Scores:
`bench/v3/results/v3_rl_v3_keyrange_step200*`; the full table and the per-instrument breakdown are in
`bench/v3/SPEC.md` ("First RL model on v3"). Held-out captions, 10 / 20 / 30 s:

| | base MIDI-LLM | `sft_v5_e1` (start) | `rl_v3_keyrange` step 200 |
|---|---|---|---|
| all constraints met | 11.4 / 8.6 / 7.6% | 22.6 / 18.0 / 15.5% | 30.3 / 25.1 / 22.6% |
| key | 11.8 / 8.2 / 6.9% | 46.4 / 37.2 / 31.9% | 96.4 / 96.2 / 95.5% |
| range, per instrument (another item's range) | 12.1 / 9.6 / 8.7% (11.8 / 9.2 / 8.4) | 15.3 / 13.4 / 12.1% (15.5 / 13.4 / 12.2) | 17.3 / 14.1 / 12.5% (16.6 / 13.9 / 12.5) |
| limit 1 | 4.2 / 2.9 / 2.3% | 56.9 / 54.6 / 51.6% | 57.2 / 52.6 / 47.1% |
| limit 4 | 47.3 / 38.9 / 35.8% | 58.3 / 51.6 / 46.6% | 55.9 / 46.5 / 42.5% |
| all listed instruments play | 35.7 / 38.3 / 39.1% | 32.9 / 40.1 / 43.0% | 38.7 / 46.1 / 48.7% |

The benchmark agrees with the training prompts: key learned and held over the whole sample (91% on the full
2,046 tokens against 22%), all constraints +7 points at every stop, the range at chance (notes inside the
requested range 70.7% against 69.4% for another item's; no correlation with the requested bounds), named
instruments present more often, and a denser output that costs the limit of 4 two to five points and the limit
of 1 two to five points at 20 and 30 s.

## Range prompts only: `rl_v3_range8` (2026-12-03 to 12-04, job 10050437)

The follow-up to the flat range above: the same credit, but every prompt carries a range, so a step holds
about twice the range signal (8 of the 15 combinations carry one, 53% of the prompts of `rl_v3_keyrange`).
One 4-hour job on the regular `gpu` partition, one L40S.

- Start model: `rl_v3_keyrange` with its step-200 adapter folded in
  (`~/scratch/midi_rl_oscar/rl/merged/rl_v3_keyrange_step200`, the model benchmarked above), so key is already
  learned and the KL term holds the new adapter to that model.
- `--combos range/key+range/range+polyphony/range+intervals/key+range+polyphony/key+range+intervals/range+polyphony+intervals/key+range+polyphony+intervals`,
  otherwise the settings of `rl_v3_keyrange` (`--bench v3 --credit_fams key+range --chance_cap 1.0 --guard_credit
  --narrow_charge 0.5 --narrow_from 0.5 --miss_cost 1.0 --stops 10/20/30 --lr 1e-4 --w_seq 0.25`, time budget
  228 min, about 213 steps). Half of the prompts also carry a key (49%).
- Null test with these settings (`runs/null_v3_rangecombos_keyrange.txt`, 300 simulated steps): push toward
  higher pitches within the piano −0.008 ± 0.008, acoustic guitar −0.011 ± 0.014, electric guitar
  +0.028 ± 0.013, bass −0.008 ± 0.008; toward more notes sounding +0.0022 ± 0.0008; a sample with a restricted
  instrument missing scores −0.13 / −0.16 / −0.17 against its group at 10 / 20 / 30 s. The same picture as the
  tests before the first run.
- What it cannot show: prompts without a range are not drawn, so nothing in the run's log says what happens
  to them (key alone, the limits, intervals). Only a benchmark of a checkpoint would.

### Result

210 steps in 3 h 47 min (64.9 s per step), ended by the time budget, no errors, no stop condition met (KL at
most 0.031, part guard 0.93 or more in every block). Files: `runs/rl_v3_range8/` (`log.jsonl`, saved samples
every 5 steps, `blocks.txt`, `rollout_check_10/20/30.txt`, `replay_range.txt`, `range_by_kind.txt`). Training
prompts, all with a range; not benchmarked. Blocks of 21 steps:

| steps | range met at 20 s (all restricted instruments), requested / chance | per instrument, requested / chance | notes in range at 20 s, requested / chance | restricted instruments playing by 10 s | key at 30 s | limit 1 at 30 s | pitch classes | notes sounding | KL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1–21 | 13.1 / 12.8% | 21.9 / 20.7% | 71.6 / 70.0% | 87.2% | 96.5% | 66.5% | 7.3 | 2.31 | 0.001 |
| 22–42 | 15.7 / 14.6% | 23.1 / 21.7% | 71.5 / 69.9% | 89.9% | 98.7% | 62.1% | 7.1 | 2.30 | 0.003 |
| 43–63 | 16.7 / 14.8% | 24.1 / 22.1% | 72.2 / 71.2% | 90.2% | 98.3% | 70.5% | 7.0 | 2.33 | 0.005 |
| 64–84 | 16.5 / 14.2% | 26.2 / 22.8% | 74.6 / 71.7% | 90.2% | 98.6% | 55.0% | 6.9 | 2.31 | 0.007 |
| 85–105 | 16.8 / 14.3% | 24.5 / 22.1% | 72.4 / 70.4% | 90.9% | 97.9% | 59.1% | 6.9 | 2.29 | 0.012 |
| 106–126 | 15.9 / 13.6% | 22.3 / 20.6% | 73.1 / 70.6% | 91.4% | 98.2% | 38.5% | 7.0 | 2.29 | 0.009 |
| 127–147 | 16.6 / 14.5% | 23.4 / 20.9% | 73.4 / 71.0% | 92.9% | 98.7% | 40.9% | 6.6 | 2.30 | 0.014 |
| 148–168 | 15.9 / 12.9% | 23.2 / 20.0% | 72.4 / 68.9% | 91.8% | 98.7% | 33.2% | 6.4 | 2.29 | 0.017 |
| 169–189 | 18.5 / 13.3% | 25.2 / 19.3% | 69.8 / 63.0% | 92.4% | 97.1% | 38.8% | 6.0 | 2.08 | 0.024 |
| 190–210 | 16.6 / 13.9% | 23.0 / 19.8% | 65.8 / 60.7% | 93.0% | 98.5% | 47.0% | 6.0 | 2.07 | 0.025 |

- **A small range gap opened, the first on v3.** Range met minus chance at 10 / 20 / 30 s (standard error over
  steps): +0.5 ± 0.9, +0.3 ± 0.8, +0.5 ± 0.8 points in steps 1–20; +3.0 ± 0.4, +2.7 ± 0.4, +2.5 ± 0.3 over
  steps 43–210 (20.3 / 16.7 / 15.0% against 17.3 / 13.9 / 12.5%); +4.3 ± 0.9, +4.0 ± 0.9, +3.4 ± 0.8 in steps
  169–210. Per instrument at 20 s: +1.1 ± 0.8 → +3.0 ± 0.4 → +4.5 ± 0.8. Notes in range minus chance at 20 s:
  +1.8 ± 1.0 → +2.0 ± 0.6 (steps 43–105) → +2.8 ± 0.6 (106–168) → +5.9 ± 0.7 (169–210).
- **The range is still not learned.** It is met in 17–18% of prompts against 14% by chance. The parts do not
  move with the requested position: the correlation of the requested bounds with the part's lowest and highest
  note is between −0.10 and +0.09 in every block at all three stops (`rollout_check_*.txt`), and for windows
  the parts with a high request sit within about one semitone of those with a low request while the requests
  differ by 4 to 9 (`range_by_kind.txt`; each difference is inside its error of 1.3 to 3 semitones).
- **The restricted instruments moved down, whatever was asked.** Mean pitch of the piano parts 64 → 59 → 53
  (MIDI, saved steps 1–56, 61–146, 151–206), electric guitar 60 → 59 → 57, bass 39 → 39 → 36, acoustic guitar
  61 → 58 → 58. With it ceilings are met more (9% → 15% → 29%) and floors less (22% → 16% → 8%), each close
  to the chance of its own kind for parts at that height (ceilings 9 / 15 / 22%, floors 20 / 15 / 8%; windows
  25 / 30 / 29% met against 24 / 26 / 23%). So most of the change is a move of register, not following. It is
  also why the share of notes in range falls in the last two blocks while its gap to chance grows: the parts
  left the registers that most requests ask for (chance 70% → 61%). In `rl_v3_keyrange` the piano stayed at
  62–65. The by-kind numbers come from the saved samples (every fifth step, about 250 prompts per third), so
  each kind's own gap is inside its noise; only the overall gap in the log is firm.
- **The replay does not explain the move down** (`range_by_kind.py`, advantages recomputed with the run's
  settings): floor prompts pushed their parts up (+0.63 to +0.78, the advantage of a part's upper notes minus
  its lower notes), ceiling prompts pushed down (−0.74 to −0.91), windows neither (−0.05 to +0.01), and the net
  over all prompts was +0.04 ± 0.05 in the first third, −0.02 ± 0.04 in the second and −0.11 ± 0.06 in the
  last. The null test before the run had the piano at −0.008 ± 0.008. The cause is not established.
- **Drift in the last 42 steps** (169–210 against 1–20): pitch classes per sample 7.3 → 6.0 (falling from
  about step 130), notes sounding 2.32 → 2.07, span of a restricted part 19.0 → 17.9 semitones, parts under
  half the guard floor 0.5% → 4.0%, the pitch-class variety guard 0.99 → 0.83, KL 0.024 and still rising.
  This is not a collapse and no stop condition was met, but it is the direction the v0 range pilots took.
- **The limit of 1 weakens** on the prompts that carry it: at 30 s 66% (steps 1–20) → 61% (43–105) → 38%
  (106–168) → 43% (169–210); at 10 s 73% → 55–59%. Limit 4: 44% → 37–41%.
- **Key is held**: 96.4% → 98.2% at 30 s (chance 10–13%).
- **Restricted instruments play more often**: 8 notes by 10 s in 87% → 93% of cases, by 30 s 93% → 96%.
- **All constraints met** on these prompts at 10 / 30 s: 10.4 / 6.9% in steps 1–20 → 13.4 / 8.3% over steps
  43–210 (14.5 / 9.7% in the last 42 steps, where banned intervals are also met more often whatever is asked:
  37% against 35% by chance, from 17% against 20%, with the thinner texture).
- **The signal per step did double**: about 30,000 judged notes per step against 13,600 in `rl_v3_keyrange`;
  notes inside the requested range trained with +0.24 to +0.31, notes outside with −0.59 to −0.79, and 21–28%
  outside in every block (`replay_range.txt`).

What it shows: with every prompt carrying a range the gap reaches about +3 points in 210 steps (+4 in the last
42), and it arrives together with a move of register and the first signs of narrowing. At this rate the
sampled per-note credit does not teach the per-instrument range in runs of this size.
What it does not show: what happened to prompts without a range (no benchmark was run), whether the gap would
keep growing, and why the register fell.
Adapters on Oscar every 10 steps (`adapters/step_00010` to `step_00210`) and `ckpt.pt`.

## Exact range loss: `--range_dense` (built 2026-12-04)

The two v3 runs judge a restricted instrument's note by the one pitch the model happened to sample. The trainer
already has the model's whole distribution at that position, so the same judgement can be made over every pitch
at once.

- **The loss.** At every position where a sample plays a note of a restricted instrument (the positions the
  sampled credit judges, in the longest cut), take the model's probabilities over all note tokens of that
  instrument (128 pitches for each GM program its name stands for; softmax over those alone) and add
  `P(pitch outside the requested range) − P(pitch outside a range drawn by chance)`. The second term is
  `credit.Q_INST`, the same chance correction as before. A position counts by the share of the stop times
  (10 / 20 / 30 s) whose cut contains it and at which the sample passes the gates. The sum over the batch is
  divided by the number of completion tokens and multiplied by `--range_dense` (`grpo.range_dense_loss`,
  `grpo.dense_range`, `credit.range_dense_parts`).
- **What it is.** The expectation of the sampled per-note range credit over the pitch the model could have
  played, given that the instrument plays there. Its gradient equals the sampled credit's gradient averaged
  over the draws (checked against 400,000 draws in `test_rl.test_range_dense`); it is exactly zero for every
  other token and position; and its mean over the ranges the generator draws is zero for every pitch, so a
  model that ignores the request gains nothing on average.
- **What it does not touch.** Whether, when and how long the instrument plays: the loss is conditioned on the
  instrument playing at that position. So there is no pull toward fewer notes of an instrument that breaks its
  range, and no charge for a missing instrument in this term.
- **One prompt per sample.** No group of samples per prompt is needed, so `--group 1 --prompts_per_step 128`
  gives 128 requests per step instead of 16 at the same cost. On the saved steps of `rl_v3_range8` the sampled
  version of the readout below moves by about ±3 points from step to step with 16 requests (+2.4, −3.4, +3.0
  points at steps 1, 6, 11).
- **It replaces the sampled range credit**, which must be off (`--credit_fams` without range, or `--w_seq 0
  --w_tok 0`; the trainer refuses otherwise).
- **Known limit.** The chance term pays more for in-range pitches that few other requests allow, so a part can
  be drawn toward the far end of its range. To watch: mean pitch by kind of limit (`range_by_kind.py`).
- **Logged per step** (before that step's update): `dense_out` and `dense_chance`, the two probabilities
  averaged over the judged positions, `dense_gap` their difference (the loss per judged position; about
  28,000 positions per step, weight sum about 20,000), `dense_n`, `dense_loss`.

### Test: `rl_v3_dense_smoke` and `rl_v3_dense_t40` (2026-12-04)

Start model: `rl_v3_keyrange` step 200 merged, as for `rl_v3_range8`. Only the new loss and the KL anchor:
`--bench v3 --combos <the 8 with a range> --range_dense 1.0 --w_seq 0 --w_tok 0 --credit_fams key+range --group 1
--prompts_per_step 128 --stops 10/20/30 --chance_cap 1.0 --lr 1e-4`. So key gets no credit and a missing
instrument no charge in this test.

- Smoke test: 3 steps on `gpu-debug` (job 10059591, 5 min, no errors): 17,000–20,000 judged positions per
  step by weight, `dense_out` 0.29–0.32 against `dense_chance` 0.27–0.28 (gap +1.4 to +3.4 points, the start
  model), 70 s per step (36 s sampling, 32 s training), KL under 0.001.
- Test run: 40 steps, one job on the regular `gpu` partition with a 1-hour limit (job 10062907, submitted
  2026-12-04 05:44 EST).
- Pass: `dense_gap` at least 3 points below its starting value over the last 10 steps and still falling, with
  the sampled notes in range moving the same way (`rl_v3_range8` was about 1 point above chance at step 40).
  Fail: within 1 point of the start.

**Result of `rl_v3_dense_t40`** (job 10062907, 40 steps in 47.5 min, no errors): between pass and fail.
`dense_gap` +1.3 ± 0.8 points over steps 1–5 → −1.6 ± 0.9 over steps 31–40, a drop of 2.9 points that came
by step 6 and did not continue (steps 6–18 about −3, steps 19–40 about −1.5; ±3 points from step to step even
with 128 requests). Sampled notes in range minus chance +0.1 ± 1.1 → +0.8 ± 1.0 points. KL rose to 0.0018 by
step 20 and stayed there, gradient norm 0.003–0.005 (0.02–0.03 in `rl_v3_range8`): the policy stopped moving.
Key 92–100% without credit, restricted instruments playing by 10 s 81–92%, span 18–21 semitones, 7.0–7.5
pitch classes: no side effects. My reading: at weight 1 the loss is too weak against the KL anchor (its
gradient is a seventh of the earlier runs'), so the model settles after a small move.

### Follow-up: `rl_v3_dense_w10` (job 10064967, submitted 2026-12-04 06:34 EST)

The same settings with `--range_dense 10.0`, one 4-hour job on the regular `gpu` partition (budget 228 min,
about 195 steps at 70 s, samples saved every 5 steps). Submitted under Alvin's permission for the night to
take the most logical next step and keep the GPU in use. Question: does a tenfold weight let the policy move
far enough to follow the request, and what does it cost (edge of range, key, instruments playing).

### Result of `rl_v3_dense_w10` (190 steps in 227 min, COMPLETED 10:21 EST)

The loss moves the model at this weight, and the model follows the request, but it does so by collapsing:
each restricted instrument ends on about 2 pitch classes within 3 semitones, and the key is lost. Not a
usable model; not benchmarked. Block means of the log (percent; "ch" = chance; span in semitones; "narrow" =
share of parts with a guard under 0.5):

| steps | P(out) minus chance | notes in range / ch (20 s) | range met / ch (20 s) | key (30 s) | playing (10 s) | span | pitch classes | narrow | KL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1–20 | −0.8 | 71.1 / 69.5 | 13.6 / 13.8 | 96 | 86 | 18.7 | 7.3 | 1 | 0.002 |
| 21–40 | −2.1 | 70.4 / 68.1 | 16.4 / 14.4 | 92 | 86 | 18.8 | 6.8 | 1 | 0.010 |
| 41–60 | −4.9 | 72.0 / 66.1 | 22.6 / 17.5 | 39 | 85 | 17.1 | 5.1 | 9 | 0.043 |
| 61–100 | −13.4 | 73.6 / 60.4 | 35.3 / 22.4 | 43 | 80 | 11.8 | 2.5 | 37 | 0.055 |
| 101–140 | −30.5 | 72.7 / 44.7 | 41.4 / 20.3 | 45 | 74 | 6.7 | 2.1 | 61 | 0.065 |
| 141–190 | −48.4 | 81.5 / 39.0 | 47.6 / 19.4 | 43 | 67 | 2.8 | 2.0 | 80 | 0.063 |

- **The request is followed.** Saved samples of steps 151–186 (`range_by_kind.txt`): with a floor the piano's
  mean pitch is 86, with a ceiling 31 (steps 1–56: 67 and 66). Windows are met 71% against 42% for windows
  drawn by chance; guitar parts with a high window sit 17 semitones above those with a low one. This is the
  first run in which the output depends on the requested range. `rl_v3_range8` moved every instrument
  lower whatever was asked.
- **How it is followed is wrong.** Floors and ceilings are answered with the extreme register, far past the
  requested edge. From step 41 on the pitch classes fall (7.3 → 2.0) and the span of a restricted part
  goes from 19 to 3 semitones: a sharp distribution on a couple of pitches has little mass out of range, and
  nothing in this objective charges for it (the variety and span guards belong to the sampled credit, which
  was off).
- **Key is lost** at the same steps (96 → 40%): no key credit in this run, and KL 0.04–0.07 no longer
  holds it. Restricted instruments playing in the first 10 s: 86 → 67% (the missing-instrument charge is
  also part of the sampled credit).
- KL never passed 0.1, so the stop rule stated for the run did not trigger; the collapse was read after the
  job ended.
- Weight 1 does not move the model and weight 10 collapses it. Before the collapse (steps 21–40) the gain
  was small: notes in range +2.3 points over chance, range met +2.0.

### Follow-up: `rl_v3_dense_w10_key` (job 10079800, submitted 2026-12-04 10:27 EST)

Same weight 10, with the protections of the sampled credit back on for key: `--w_seq 0.25 --w_tok 1.0
--credit_fams key --guard_credit --narrow_charge 0.5 --narrow_from 0.5 --group 8 --prompts_per_step 16`, on
the four combinations that have key and range, so every prompt carries the key credit and its variety guard
(a sample with few pitch classes is charged). Settings only, no code change. One 4-hour job, regular `gpu`
partition, one L40S. Question: with key and pitch-class variety held, does the exact loss still make the
output follow the requested range? Not covered by this run: the span of a single part (its guard sits in
the range credit, which cannot be combined with `--range_dense` as built) and the missing-instrument charge.

### Result of `rl_v3_dense_w10_key` (207 steps in 227 min, COMPLETED 14:18 EST)

No collapse and key held, but range was not learned. Block means (same columns as above):

| steps | P(out) minus chance | notes in range / ch (20 s) | range met / ch (20 s) | key (30 s) | playing (10 s) | span | pitch classes | narrow | KL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1–20 | −2.4 | 73.1 / 70.8 | 15.7 / 14.9 | 97 | 86 | 17.5 | 6.8 | 1 | 0.002 |
| 61–100 | −1.1 | 69.1 / 68.0 | 17.1 / 16.1 | 98 | 87 | 16.5 | 6.8 | 1 | 0.024 |
| 141–180 | −0.4 | 70.0 / 69.1 | 15.3 / 14.4 | 96 | 88 | 17.6 | 6.7 | 1 | 0.021 |
| 181–207 | +0.2 | 68.8 / 67.7 | 14.8 / 14.2 | 98 | 86 | 17.5 | 6.6 | 1 | 0.022 |

- Saved samples (`range_by_kind.txt`): range met 21.4% against 20.4% by kind chance in steps 151–206; parts
  with a high window do not sit above those with a low one (piano −0.04 ± 1.79 semitones).
- Together with `rl_v3_dense_w10`: at the same weight the range was followed only while the parts
  collapsed. With key credit and its variety guard on, the model stays whole and the range loss has no
  effect. Not separated by this run: the protections themselves versus 16 requests per step instead of 128.
- Not benchmarked. Nothing further submitted (Alvin is back; the next step is his call).

### Confound check: `rl_v3_dense_w10_key64` (job 10100210, submitted 2026-12-04 15:00 EST)

The same protected setup with 64 requests per step in groups of 2 (`--group 2 --prompts_per_step 64`), to
separate the protections from the smaller number of requests.

Result (195 steps in 227 min, COMPLETED): the same as with 16 requests. Last 50 steps: range met 13.3%
against 12.4% by chance at 20 s, P(out) minus chance −0.2 points, key 97%, 6.7 pitch classes, span 19.7, KL
0.017. Saved samples of steps 151–191: piano parts with a high window sit +0.59 ± 1.09 semitones above those
with a low one. So the number of requests is not what removed the range signal: with the key credit and its
variety guard on, `--range_dense` at weight 10 has no effect.

## Range target: `--range_target` (built 2026-12-04)

`--range_dense` only asks for less probability outside the range, and a sharp distribution on a few pitches
gives that (`rl_v3_dense_w10`). `--range_target W` changes the target instead of the weight
(`grpo.range_target_loss`): at each note of a restricted instrument, take the starting model's distribution
over that instrument's pitches (the adapter-off pass), set the pitches outside the requested range to zero,
renormalise, and add W × KL(target ‖ trained model over the same pitches), weighted over the stop times and
divided by the token count as before.

- Zero loss and zero gradient exactly at the target: the starting model's preferences among the pitches in
  range, nothing outside. Narrowing inside the range raises the loss, and so does the far register.
- Not centred on chance (a centred difference of two such terms has no lower bound). A model that ignores
  the request could gain by drifting toward the pitches most ranges contain; the chance-adjusted metrics
  and the high-versus-low window split of `range_by_kind.py` show that.
- A range in which the starting model has little mass gives a target on few pitches. Logged for that:
  `target_ref_in` (the starting model's mass in range), `target_ent` (the target's entropy),
  `target_ent_model` (the entropy of the model's in-range pitches), `target_kl`; `dense_out`, `dense_chance`
  and `dense_gap` as for `--range_dense`.
- Excludes `--range_dense`; the sampled range credit must be off as for that. The first run uses no sampled
  credit at all (`--group 1 --prompts_per_step 128`): key and variety are part of the target.
- Test: `test_rl.test_range_target` (passes locally and on Oscar).

Planned (approved by Alvin 2026-12-04, "Build and run"): a 3-step smoke test on `gpu-debug`
(`rl_v3_target_smoke`), then one 4-hour run on the regular `gpu` partition at weight 1 (`rl_v3_target_w1`),
after the confound check frees the GPU. Pass rule over the last 50 steps: range met at 20 s at least 10
points above chance, key at least 90%, at least 6 pitch classes, part span at least 15 semitones. The wait
script (`wait_target.sh`) reads the log during the run and reports KL above 0.1, under 4 pitch classes or a
span under 8.

Smoke test `rl_v3_target_smoke` (job 10119915, 3 steps in 4.2 min): clean, 69 s/step, 14.3 GB. At the
start `target_kl` is 1.84 nats per judged note while the starting model's mean mass in range is 0.68
(−log 0.68 = 0.38): the mass in range is very uneven over the positions, so many notes have a thin target.
Target entropy 0.88 nats, the model's in-range entropy 0.84. Gradient norm 0.30 (`--range_dense` at weight 10:
about 0.05).

Run `rl_v3_target_w1` (job 10120078, submitted 2026-12-05 01:01 EST, `--range_target 1.0`, 4 hours).

Results (191 steps in 226.6 min, COMPLETED, no alert): **range not learned; the model moved to a safer register for
every request instead.** Fails the pass rule (range met at 20 s must be 10 points above chance).

| steps | notes in range / chance | range met at 20 s / chance | key at 30 s | part span | pitch classes | KL |
|---|---|---|---|---|---|---|
| 1-10 | 72.3 / 71.3 | 10.9 / 10.1 | 93 | 19.5 | 7.6 | 0.013 |
| 11-40 | 82.6 / 81.1 | 14.6 / 14.0 | 94 | 16.4 | 7.8 | 0.038 |
| 141-191 | 83.1 / 81.8 | 16.8 / 16.5 | 94 | 16.0 | 7.6 | 0.026 |

- The loss itself fell from 1.84 to about 0.35 nats per judged note, and the starting model's in-range mass at the
  sampled notes rose from 0.68 to about 0.82. Both moved in the first ~40 steps, then flat.
- The gain is prompt-blind: notes in range rose 11 points, and so did the chance value (the same outputs judged against
  other prompts' ranges). `range_by_kind.txt`: per instrument the mean pitch is the same under window, floor and ceiling
  requests (piano 62.5 / 62.7 / 62.9; guitar 59.9 / 59.8 / 59.7), and parts with a high window sit within ±0.3
  semitones of parts with a low window though the requests differ by 5 to 9 semitones.
- No collapse: 7.6 pitch classes, key 94%, in-range entropy rose (0.84 to 1.30 nats), span 19.5 to 16.
- Reading: the loss can be lowered without reading the request, by avoiding the pitches that most ranges exclude, and
  that is all the model did. This was the risk listed above (not chance-centred). Together with the SFT results
  (outputs do not move with the requested range) it says the missing piece is reading the request, not the RL signal.
  Not benchmarked.
- Literature check the same day (MusicRLVR arXiv 2609.23665, MuseBarControl arXiv 2407.04331): a text model learns
  range under plain GRPO; a model that ignores a control needs a loss that compares the right request with a wrong one
  (counterfactual / contrastive). Candidate next step, not built.

## Request-reading probe: `read_probe.py` (2026-12-05, job 10137294)

Forward passes only (`read_probe_job.sh`, gpu-debug, 5 min for five models). 400 real clips of `sft_v5.jsonl` per
probe (one per caption), fed as the completion under three prompts that differ in one sentence: A = the clip's own
prompt (the request is true of the clip), B = the same sentence stating another range for the same instrument (one
that at least half of the part's notes break; on average 71% do) or the key a tritone away, 0 = sentence removed.
Read at the clip's own note tokens. **follow** = pitch mass inside B's range (scale) when told B minus when told A,
in points; **room** = what a perfect reader could move. Mean over clips ± standard error. Files:
`runs/read_probe_v5/`.

| model | range follow (room ~70) | key follow (room ~84) |
|---|---|---|
| base MIDI-LLM | +0.06 ± 0.02 | +2.3 ± 0.1 |
| `sft_v5_e1` | +0.02 ± 0.01 | +5.6 ± 0.3 |
| `rl_v3_keyrange` step 200 | +0.17 ± 0.04 | +30.3 ± 0.9 |
| `rl_v3_target_w1` step 190 | +0.37 ± 0.06 | +36.8 ± 0.9 |
| `rl_v3_dense_w10` step 190 (collapsed run) | +22.6 ± 1.1 | +23.2 ± 1.3 |

- Base, SFT and the two RL models that kept their variety do not read the range sentence: changing it moves under
  half a point of pitch mass and the clip's likelihood by 0.00 to 0.01 nats per note. SFT on 163k clips with true
  range labels left it at zero.
- The probe sees reading where it exists: key after RL (+30 to +37), and range in `rl_v3_dense_w10` (+22.6; floors
  +28.8, ceilings +22.5, windows +17.0). So the range sentence can be learned, and the exact range loss at weight 10
  did teach it; that run failed on collapse, not on reading. This corrects the reading above ("no output-scoring
  loss can teach it").
- SFT reads key only weakly (+5.6); RL is what made key readable (+30).
- Limits: teacher forcing keeps the clip's earlier notes in the context, most of which break B, so follow is a low
  estimate of what free generation would do; the collapsed run's +22.6 under the same handicap is the scale. Clips
  come from the SFT set (train and val rows), which favours `sft_v5_e1` if anything.

## Running

```
sbatch --export=ALL,RUN=rl_smoke,SYNC=1,EXTRA="--steps 3" rl_job.sh   # adapter check + 3 steps
sbatch --export=ALL,RUN=rl_basic rl_job.sh                             # resumes until --steps (200)
```

Code goes to `~/midi_rl_oscar/rl_code`, a mirror of `bench/{v0,v1,rl,oscar}`. Only 1 GPU at a time.

## Paired disjoint ranges: `--range_pairs` (built 2026-12-05)

Alvin's idea (2026-12-05): train on ranges that do not overlap. The benchmark's ranges for one instrument overlap
heavily (only 2% of the piano's ranges leave D#4 out), so a model can keep to most requests without reading them
by moving to the register most ranges contain. `rl_v3_target_w1` did exactly that.

With `--range_pairs` (`pairs.py`) every range prompt comes as two prompts that differ in the range sentences
alone. Each restricted instrument gets a split pitch and the two prompts take opposite sides of it (low side:
"at or below" or a window from the bottom of home; high side: "at or above" or a window to the top of home).
Split pitches (`pairs.SPLITS`): piano G3 to G4, acoustic guitar F#3 to E4, electric guitar F3 to E4, bass E2 to
A#2. Each part carries `alts` (the pair's two ranges) and `credit.part_q` / `part_fit` take the chance baseline
over those, so every pitch in home has chance 0.5 and penalty minus chance is zero over the pair, inside one
batch. Works with the sampled credit, `--range_dense` and `--range_target`. Training only: benchmark v3's prompts
and checks are unchanged, and a run must still be scored on the benchmark's ranges.

Tests: `test_rl.py::test_range_pairs` (twins equal apart from the range sentences, ranges disjoint and covering
home, chance 0.5, reward averaging 0.5 over the twins). Limits: the split is coarser than many benchmark windows;
the analysis scripts `range_by_kind.py` and `rollout_check_v3.py` still use the benchmark's chance, so on a paired
run read `range_in` against `range_in_chance` in `log.jsonl` (0.5 = not reading) and run `read_probe.py`.

### Result: `rl_v3_pairs_target_w1` (job 10142828, 2026-12-05, 192 steps, 227 min, one L40S)

Settings of `rl_v3_target_w1` plus `--range_pairs` (range target loss weight 1, sampled credit off, 128 prompts
per step, lr 1e-4, start `rl_v3_keyrange` step 200). Fetched to `runs/rl_v3_pairs_target_w1`.

| steps | notes in range, 20 s | chance | range met per part, 20 s | chance | key met, 20 s | pitch classes | span | KL |
|---|---|---|---|---|---|---|---|---|
| 1-10 | 50.3% | 49.2% | 6.3% | 5.5% | 94.0% | 7.7 | 20.7 | 0.015 |
| 121-130 | 55.7% | 49.8% | 0.6% | 0.5% | 85.9% | 7.7 | 23.4 | 0.048 |
| 183-192 | 74.2% | 49.8% | 8.3% | 4.2% | 55.4% | 8.2 | 17.8 | 0.050 |

Mean pitch of the restricted instrument in the saved samples, low side / high side requested: step 1 piano
64.7 / 64.2, acoustic guitar 59.6 / 60.1, electric guitar 56.1 / 57.6, bass 36.1 / 36.7; step 191 piano 54.4 / 70.2,
acoustic guitar 53.8 / 64.7, electric guitar 53.6 / 63.9, bass 42.4 / 43.3.

Reading: the first range run in which the output moves with the request without a collapse. Flat for about 120
steps, then notes in range rise from 56% to 74% in 60 steps with chance fixed at 50%; still rising at the time
limit. Piano and both guitars follow; the bass does not (it moved up to its split pitch under both requests).
Key met fell from 94% to 55% (in-key notes still 97.7%): the key credit was off in this run (`--w_seq 0 --w_tok 0`).
Whole-part range met stays low (8%), it needs every note in range. Not yet done: reading probe, benchmark v3
(the benchmark's ranges overlap and are narrower than a half), a continuation with key credit on.

### Reading probe and benchmark v3: `rl_v3_pairs_target_w1` step 190 (2026-12-06)

**Reading probe** (`read_probe_job.sh` with `SET=pairs`, job 10154051, 4 min, 400 real clips, benchmark-style
ranges). Range follow in points (room about 66), key follow (room about 86):

| model | range, all | floors | ceilings | windows | key |
|---|---|---|---|---|---|
| `rl_v3_keyrange` step 200 (start) | +0.17 ± 0.04 | +0.13 | +0.34 | +0.11 | +30.3 |
| paired run, step 100 | +0.52 ± 0.09 | +0.57 | +0.70 | +0.38 | +37.4 |
| paired run, step 130 | +0.63 ± 0.13 | +1.12 | +0.61 | +0.20 | +35.9 |
| paired run, step 160 | +4.98 ± 0.38 | +7.14 | +9.15 | +0.71 | +33.0 |
| paired run, step 190 | +6.59 ± 0.42 | +10.46 | +8.93 | +1.73 | +35.9 |

Reading starts between steps 130 and 160, where notes in range took off in the log. Floors and ceilings are read,
benchmark-style windows barely (training windows always reach the top or bottom of home). Key reading is kept.
The collapsed `rl_v3_dense_w10` read at +22.6.

**Benchmark v3** (job 10154099, `bench_adapter_job.sh`, regular `gpu` partition, 1 h 9 min; merge check OK,
-0.9550 adapter / -0.9555 merged; 15,000 samples). Files: `bench/v3/results/v3_rl_v3_pairs_target_w1_step190*`.
10 / 20 / 30 s; in brackets another item's values:

| | `rl_v3_keyrange` step 200 (start) | paired run step 190 |
|---|---|---|
| all constraints met | 30.3 / 25.1 / 22.6% | 24.0 / 19.5 / 17.8% |
| key | 96.4 / 96.2 / 95.5% | 86.5 / 80.5 / 78.3% |
| range, per instrument | 17.3 / 14.1 / 12.5% (16.6 / 13.9 / 12.5) | 18.3 / 14.9 / 13.5% (12.8 / 10.1 / 8.9) |
| limit 1 | 57.2 / 52.6 / 47.1% | 58.5 / 54.3 / 50.8% |
| limit 4 | 55.9 / 46.5 / 42.5% | 30.4 / 20.3 / 16.9% |
| limit 8 | 96.3 / 95.3 / 94.2% | 86.1 / 79.8 / 77.4% |
| intervals | 35.8 / 23.8 / 19.4% | 19.7 / 11.3 / 9.1% |
| all listed instruments play | 38.7 / 46.1 / 48.7% | 39.0 / 44.0 / 45.2% |

`range_respond.py` at 20 s (requested bound against the part's lowest / highest pitch): r low 0.25, r high 0.16
(start: 0.01 / -0.01); notes inside the requested range 82.1% against 80.0% for another item's range. By kind at
10 s (met / other): piano window 32.6 / 20.5, acoustic guitar window 33.5 / 14.7, bass floor 25.3 / 11.7;
ceilings below chance (12.3 / 15.8) and bass windows too (6.0 / 8.2). Held-out wording weaker than seen wording
(met 13.0 / 12.1 against 19.2 / 16.7).

Reading: the range is requested-specific on the benchmark for the first time (met beats another item's range by
5 to 6 points at every stop; before, under 1), but the absolute range pass rate barely moves (+1 point) and the
overall score falls 6 points. The losses are in what this run gave no credit for: limit 4 and 8 (output got
denser: median 125 pitched notes at 10 s against 100), intervals, and key in combinations (key alone still 96.6%
at 10 s). Next run needs the benchmark's own credit (key, polyphony, intervals) on beside the paired range
loss, ceilings and narrow windows in the pairs, and a bass fix.

### Window pairs and key credit: `rl_v3_pairs2_key` (job 10159297, submitted 2026-12-06)

Alvin: train on non-overlapping ranges, test on the benchmark's overlapping ones (the benchmark stays as it is).
`pairs.py` now draws half of the pairs (`WINDOW_SHARE`) as two disjoint windows anywhere in home, each 12 or more
semitones from low to high (piano up to 36, guitars up to 21 / 23, bass up to 19; two of the benchmark's wider
piano and guitar windows cannot be disjoint), with the spare room spread below, between and above them. The rest
are split pairs as before, with the split now drawn over the benchmark's floor and ceiling thresholds (piano
E3 to C5, guitars F#3 to F4, bass E2 to A#2). Parts carry `shape` (`window` or `split`). A pitch in neither
window has chance 1 under both twins; penalty minus chance still sums to zero over a pair for every pitch.
`test_rl.py::test_range_pairs` covers both shapes.

Run: start `rl_v3_keyrange` step 200, the 8 range combinations, `--range_target 1.0 --range_pairs`, and, new, the
per-note key credit of the starting model's own run (`--w_tok 1.0 --credit_fams key --guard_credit
--narrow_charge 0.5 --narrow_from 0.5`), 128 prompts per step in groups of 1 (so the whole-sample part is zero),
one L40S, regular `gpu` partition, 4:10 limit. Polyphony and interval credit stay off: the all-types pilot
drifted denser, key-only credit did not. Not smoke-tested.

Result (COMPLETED, 186 steps, 227 min, no stop rule hit). Fetched to `runs/rl_v3_pairs2_key`.

| steps | notes in range, 20 s | chance | range met per part, 20 s | chance | key met, 20 s | limit 1 met, 20 s | pitch classes | span | KL |
|---|---|---|---|---|---|---|---|---|---|
| 1-10 | 49.0% | 47.3% | 5.9% | 5.7% | 93.3% | 59.3% | 7.8 | 20.8 | 0.017 |
| 91-100 | 51.5% | 48.5% | 0.6% | 0.4% | 96.9% | 28.1% | 7.6 | 25.6 | 0.052 |
| 141-150 | 52.8% | 48.4% | 0.3% | 0.2% | 93.4% | 35.0% | 7.5 | 25.6 | 0.054 |
| 177-186 | 67.5% | 48.4% | 4.1% | 2.3% | 87.8% | 58.3% | 7.6 | 20.0 | 0.053 |

Mean pitch of the restricted instrument in the saved samples of step 186, lower / upper range of the pair
requested: piano 52.7 / 69.2, acoustic guitar 52.3 / 65.9, electric guitar 52.4 / 65.6, bass 42.0 / 44.6 (step 1:
65.0 / 63.8, 58.4 / 60.6, 58.4 / 57.8, 39.0 / 38.4).

Reading: the same shape as the first paired run, about 25 steps later: flat for 150 steps, then notes in range
rise from 53% to 68% in 35 steps (80% at step 186), still rising at the time limit. No collapse. With the key
credit on, key met ends at 88% (first paired run: 55%). The bass starts to separate (2.6 semitones). Mid-run the
output was denser and wider (texture 2.5 -> 3.3, limit 1 met 59 -> 28%) and came back as the range was learned
(2.7, 58%). Not yet done: reading probe, benchmark v3, more steps.

#### Reading probe on `rl_v3_pairs2_key` (job 10170441, gpu-debug, 4.5 min, 2026-12-06)

`read_probe_job.sh` with `SET=pairs2`, 400 cases, output `rl/read_probe_pairs2`. Follow = points of
in-range probability moved by the range sentence, of about 64 points of room.

| model | range follow | windows | floors | ceilings | key follow |
|---|---|---|---|---|---|
| start (`rl_v3_keyrange` step 200) | +0.17 | +0.11 | +0.13 | +0.34 | +30.3 |
| step 100 | +0.32 | +0.21 | +0.29 | +0.58 | +43.6 |
| step 150 | +0.59 | +0.53 | +0.72 | +0.47 | +44.5 |
| step 170 | +1.36 | +0.97 | +2.58 | +0.01 | +44.4 |
| step 180 | +1.33 | +0.73 | +1.07 | +2.89 | +47.0 |

Reading of the range sentence has only just begun at step 180 (+1.3, against +6.6 at step 190 of the first
paired run, which started to read about 25 steps earlier). Key reading rose from +30 to +47, so the key
credit strengthens it. The run was continued from `ckpt.pt` (step 186) as job 10170478, same settings,
4:10 limit on the regular gpu partition, started 2026-12-06 13:59; `ckpt_step186.pt` and `args_job1.json`
keep the state of the first job.

#### Continuation of `rl_v3_pairs2_key` (job 10170478, steps 187 to 379, completed 2026-12-06 17:46)

Same settings, resumed from `ckpt.pt`; 3:48 on one L40S. Training log, means over 20 steps (at 20 s unless noted):

| steps | notes in range | chance | instrument passes range | chance | key met | limit 1 met | pitch classes | span |
|---|---|---|---|---|---|---|---|---|
| 141-160 | 54.6% | 48.4% | 0.5% | 0.4% | 92.2% | 40.2% | 7.5 | 24.9 |
| 181-200 | 69.0% | 48.4% | 5.1% | 2.7% | 89.2% | 59.8% | 7.8 | 19.0 |
| 241-260 | 75.7% | 48.7% | 11.1% | 5.6% | 94.1% | 68.5% | 7.7 | 17.1 |
| 301-320 | 77.2% | 48.7% | 12.8% | 6.6% | 96.1% | 72.1% | 7.6 | 16.5 |
| 361-379 | 79.6% | 48.7% | 15.5% | 7.9% | 95.5% | 75.9% | 7.5 | 15.8 |

Notes in range kept rising after the jump (69% at step 190, 80% at step 379), slower in the second half. Key
recovered to 95% and limit 1 to 76%. No collapse: 7.5 pitch classes throughout, KL 0.04 at the end (largest
single step 0.10). Instrument recall 0.82 (0.87 at the start). These are training prompts with disjoint
pairs; the reading probe on the last adapter has not been run.

Benchmark v3 of `rl_v3_pairs2_key` step 370 (job 10653457, 2026-12-16, 70 min on one L40S, merge check OK, 15,000 samples,
`bench/v3/results/v3_rl_v3_pairs2_key_step370*`). Step 370 is the last adapter the run kept (every 10 steps); the run
ended at step 379. At 20 s, requested / another item's value:

| model | all constraints | key | range | limit 1 | limit 4 | intervals | named instruments all play |
|---|---|---|---|---|---|---|---|
| start (`rl_v3_keyrange` step 200) | 25.1 / 10.9 | 96.2 / 11.6 | 14.1 / 13.9 | 52.6 | 46.5 | 23.8 / 23.7 | 46.1 |
| first paired run step 190 (no key credit) | 19.5 / 7.6 | 80.5 / 9.6 | 14.9 / 10.1 | 54.3 | 20.3 | 11.3 / 10.9 | 44.0 |
| `rl_v3_pairs2_key` step 370 | 22.1 / 8.8 | 97.1 / 11.8 | 19.7 / 13.0 | 56.3 | 25.1 | 13.9 / 13.6 | 41.8 |

All constraints at 10 / 20 / 30 s: 26.9 / 22.1 / 20.6%.

`range_respond` at 20 s (parts that play, against another range of the same instrument and kind): windows 29.2 vs 22.3%,
floors 23.0 vs 23.0%, ceilings 13.3 vs 15.1%; r with the requested bounds on windows 0.185 / 0.199 (start: about 0).
Held-out wording: floors 6.2% and ceilings 3.6% (start 21.1 and 14.2%), windows 26.7 vs 21.0%. Bass windows 4.2 vs 7.1%.

Reading: key credit kept the key and paired ranges taught two-sided windows on piano and guitars, but not floors,
ceilings or bass. All constraints fell 3 points because limit 4 and intervals, which had no credit, dropped: the same
side effect as in the first paired run.

By instrument (`bench/v3/range_parts_extra.py`, same comparison as `range_respond`): piano and guitar windows 40.9 vs 31.3% (start
30.2 vs 30.7%), bass windows 4.6 vs 3.1% (start 14.8 vs 13.3%). Median span of a restricted part 24 semitones (start 21),
median pitched notes in 20 s 268 (start 231). Added to the Overleaf report 2026-12-17.

#### `rl_v3_keyrange` continued to 400 steps (2026-12-12/13)

Resumed from `ckpt.pt` (step 213) with the first job's flags, job 10507201 (3:19 on one L40S, steps 214 to 400,
`DONE step=400`); `ckpt_step213.pt` and `args_job1.json` keep the first job's state. Same length as
`rl_v3_keyrange_base` (400) and the teammate's run from text_sft (390). Training log (`runs/rl_v3_keyrange/blocks.txt`),
at 20 s: range met 15.0% vs chance 14.2% in steps 351 to 400 (steps 51 to 100: 15.2 vs 14.0); notes in range
73.6 vs 72.1%; key 98%; limit 1 at 30 s 56%; span 18.6, no narrowing.

Benchmark v3 of step 390 (job 10507303, merge check OK, 15,000 samples, `bench/v3/results/v3_rl_v3_keyrange_step390*`),
at 20 s, requested / another item's value:

| model | all constraints | key | range | limit 1 | limit 4 | instruments all play |
|---|---|---|---|---|---|---|
| bench_sft (`sft_v5_e1`) | 18.0 / 11.0 | 37.2 / 6.2 | 13.4 / 13.4 | 54.6 | 51.6 | 40.1 |
| rl_bench_sft step 200 | 25.1 / 10.9 | 96.2 / 11.6 | 14.1 / 13.9 | 52.6 | 46.5 | 46.1 |
| rl_bench_sft step 390 | 24.4 / 10.5 | 98.5 / 11.8 | 15.5 / 14.1 | 46.4 | 42.2 | 45.7 |
| rl_base step 390 | 20.6 / 8.9 | 97.6 / 13.2 | 12.7 / 9.2 | 1.4 | 32.9 | |
| rl_text_sft step 390 (teammate) | 33.7 | | 37.5 / 16.8 | 13.4 | | |

`range_respond` at 20 s: parts in range 72.4 vs 70.9% (step 200: 70.7 vs 69.4), r with the requested bounds
0.008 / 0.009. So 187 more steps did not teach range from bench_sft; key rose slightly, limit 1 and limit 4 fell
by about 5 points each, all constraints flat. At equal length, range is learned only from text_sft.
