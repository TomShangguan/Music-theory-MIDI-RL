# eval/: CLaMP 3 text–music alignment by duration

How well does a generated piece match its text description, and how does that change with how much of the
piece is scored? Each checkpoint (base / SFT / RL) answers the same 2,000 benchmark v3 items twice: from the
caption alone and from caption + constraint. Each piece is scored against **its caption** with CLaMP 3 (C2
weights), as MIDI and as rendered audio, on its first 10 / 20 / 30 / 60 s and in full.

- **matched**: cosine(piece, its own caption)
- **chance**: mean cosine(piece, each of the other 1,999 captions), per piece
- **delta** = matched − chance; 95% intervals are bootstrap over pieces

## Run one checkpoint (Oscar)

```bash
bash ~/vmtr/eval/submit_all.sh sft_2000 sft /path/to/sft_checkpoint
```

This chains four Slurm jobs, roughly half a day in all for 2 × 2,000 pieces:

| job | script | what |
|---|---|---|
| gen (GPU, L40S) | `gen.sh` | vLLM generation with `bench/oscar/gen_vllm.py`: 2,046 tokens, no time stop, T=1, top-p 0.98, top-k 50, seed 0; decode to MIDI |
| stage 2 (GPU) | `stage2_midi.sh` | cut MIDI (`truncate_midi.py`), caption texts, CLaMP 3 embeddings, `aggregate.py` |
| stage 3 (CPU) | `stage3_audio.sh` | FluidSynth + FluidR3_GM render, cut audio (`render_audio.py`) |
| stage 4 (GPU) | `stage4_audio_score.sh` | MERT + CLaMP 3 embeddings for audio, `aggregate.py` again |

- The checkpoint must load in vLLM: merged weights and a tokenizer, not a LoRA adapter.
- The items are copied from `base_2000` so every model gets the same prompts.
- Results are written to `~/scratch/eval/<RUN>/results/`: `summary.csv`, `scores.csv` (one row per piece × modality × duration) and `alignment.png`.

Put all models in one chart:

```bash
python eval/compare.py ~/scratch/eval/{base,sft,rl}_2000 --out compare.png
python eval/compare.py ~/scratch/eval/{base,sft,rl}_2000 --delta --out compare_delta.png
```

### Caption + key only

`make_key_items.py` keeps the 1,068 of the 2,000 items that have a key constraint and prompts them with the
caption and that item's key sentence alone (same template, same spelling of the tonic; the other constraint
sentences are dropped). Put `items_key.jsonl` and a copy of `items_constraint.jsonl` (the captions, and the
chance level over all 2,000 of them) in a new run folder, then submit with `KINDS=key`:

```bash
R=~/scratch/eval/base_key; mkdir -p $R
python ~/vmtr/eval/make_key_items.py ~/scratch/eval/base_2000/items_constraint.jsonl $R/items_key.jsonl
cp ~/scratch/eval/base_2000/items_constraint.jsonl $R/
KINDS=key bash ~/vmtr/eval/submit_all.sh base_key base
```

Copying `text_caption/` and `feat/text_caption/` from `base_2000` as well skips embedding the captions again.
Key-only ids end in `_key`; `aggregate.py` maps `<id>_key_s0` back to `<id>`, so the scores line up item by item
with the `caption` and `constraint` rows of the `_2000` run. Every stage takes `KINDS` (default
`caption constraint`).

## Figures across models

Run folders and `summary.csv` keep the old labels (`base`, `sft_v0`, `rl_v3_s200`, `rl_v3_s390`, `sft_v5`).
Figures use the names in `model_names.py`: `text_sft`, `rl_bench_sft_s200`, `rl_text_sft_s390`, `bench_sft`
(base unchanged). The two RL checkpoints start from different SFT models, so s200 and s390 are not two points
of one training run. `compare.py`, `plot_paired.py` and `plot_constraint_by_time.py` all read that file.

```bash
cd ~/vmtr; E=~/scratch/eval
python eval/compare.py $E/{base,sft_v0,rl_v3_s200,rl_v3_s390,sft_v5}_2000 --delta --subset long_enough --out d.png
python eval/plot_paired.py $E figs/        # key_only_paired.png, five_models_full.png (needs the _key runs)
sbatch eval/constraint_by_time.sh $E/_bytime
python eval/plot_constraint_by_time.py $E/_bytime figs/constraint_pass_by_time.png
```

- `plot_paired.py`: `key_only_paired.png` is, per model, the paired change in full-length delta from adding
  the key sentence (`_key` run vs caption only) and from adding the other constraints (constraint vs `_key`),
  on the same 1,068 items. `five_models_full.png` is full-length delta, caption only vs caption + constraint.
- `constraint_by_time.sh` runs `bench/v0/by_time.py` on each run's `out_constraint.jsonl`: key, range and
  polyphony pass rates on the generated tokens, cut at 5–90 s and full, with a chance level (the same samples
  checked against another item's value). `by_time.py` writes into `bench/v0/results/`; the script moves the
  outputs to the folder given. `plot_constraint_by_time.py` draws the three pass rates with 95% Wilson
  intervals and prints the table.
- At "full" the time tokens of 8–12% of SFT/RL samples (1% of base) have wrapped back near 100 s, so the
  full point also scores those later events. That is most of the dip at "full".

## Setup (once)

- `bench/oscar/setup_env.sh`: generation venv (`~/envs/midillm-vllm`).
- `setup_clamp3.sh`: CLaMP 3 repo at `~/clamp3`, venv `~/envs/clamp3`, C2 weights, xlm-roberta and MERT.
  Then copy `clamp3_config_c2.py` over `~/clamp3/code/config.py`, because the repo defaults to SAAS weights.
- FluidSynth at `~/envs/fluidsynth/bin/fluidsynth` (installed with micromamba) and FluidR3_GM at
  `~/soundfonts/FluidR3_GM/FluidR3_GM.sf2` (taken from Debian's `fluid-soundfont-gm`).
- `make_items.py` picked the 2,000 items: `--n 2000 --seed 0`, round-robin over the 15 constraint combos,
  distinct captions.

## Things to know

- **CLaMP 3 reads the MIDI encoding** (tracks, tempo, ticks), not just the notes. Every duration, full
  included, is therefore rewritten through the same pretty_midi path (`truncate_midi.py`); the decoded
  originals are kept in `midi_orig_<kind>`.
- **`clamp3_embd.py` shares `~/clamp3/temp` and caches by folder name.** Embed one folder at a time, which
  the `embed` helper in `clamp3_env.sh` does, and keep folder names unique. Two embedding jobs must never run
  at once, from any runs: `submit_all.sh` names stage 2 and stage 4 `clamp3-embed` with
  `--dependency=singleton`, so they run one after another in submission order. Give an embedding job submitted
  by hand the same `-J clamp3-embed --dependency=singleton`; `scontrol update` cannot add `singleton` to a job
  already queued, so resubmit it instead.
- **FluidSynth sometimes hangs on a file**: 22 of 3,994 in base_2000. `render_audio.py` stops it when the
  output passes the last note + 30 s, stops growing for 30 s, or takes 10 minutes. It keeps up to the last
  note + 5 s and logs each stopped file. Such a file can miss the end of the piece: one 152 s piece stopped
  at 99.5 s. `fix_long_renders.py` / `stage5_fix_audio.sh` repaired base_2000, which was rendered before
  this guard existed.
- **Most pieces are short** (base: median 27 s, 12% reach 60 s), so in the `all` subset the 30 s, 60 s
  and full points mostly score the same audio. In `long_enough` each point keeps only pieces at least that
  long, so each point is a different set of pieces.
- **Disk.** Full-length WAVs are large, so delete `wav_*` once stage 4 has finished. The embeddings in
  `feat/` are what the scores use.
- **Paths.** The scripts assume the repo at `~/vmtr` and data in `~/scratch/eval`. Run `submit_all.sh`
  to get logs in `eval/logs/`.
