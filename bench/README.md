# bench/: constraint benchmark and RL for MIDI-LLM

Everything here evaluates or trains `slseanwu/MIDI-LLM_Llama-3.2-1B` on verifiable music-theory constraints.
Expects the upstream [MIDI-LLM](https://github.com/slSeanWU/MIDI-LLM) repo checked out next to this one as `../MIDI-LLM` (for the tokenizer and helpers).

| dir / file | what |
|---|---|
| `v0/` | **Benchmark v0**: tempo-free constraints (key, range, per-instrument polyphony, banned intervals), 15 combos x 1,000 prompts. `SPEC.md` has the rules; `prompts.py` generates items, `reward.py` scores them, `main.jsonl` is the current item set, `results/` holds the scored reports. |
| `v1/` | **Benchmark v1** draft: bar-based constraints (N bars, target notes, tempo/meter). `SPEC.md`, `TEMPO_METER_RESEARCH.md`. |
| `v2/` | **Benchmark v2**: v0's prompts and checks, reported as the pass rate by stop time (10, 20, 30 s first) next to chance. `SPEC.md`, `score.py`, `results/`. |
| `v3/` | **Benchmark v3** (current): v2 with a pitch range per named instrument (piano, acoustic guitar, electric guitar, bass; a window, a floor or a ceiling) and an instrument-following score. `main.jsonl` has 15,000 items: v0's 7,000 without a range and 8,000 new ones with one (also in `main_range.jsonl`). `SPEC.md` has the rules and the results for the base model, the SFT model and the RL models; `prompts_v3.py` generates items, `score.py` scores a run, `results/` holds the reports. |
| `rl/` | **GRPO + LoRA** on the v0 and v3 constraints, one GPU. `README.md` has the reward (per-note credit, chance baseline, guards against narrowing), every run with its results, the range study (exact range loss, KL target, paired ranges in `pairs.py`) and the reading probe (`read_probe.py`); `runs/*/log.jsonl` are per-step training logs. |
| `sft/` | Benchmark-style SFT sets: real clips labelled with the constraints they already meet (`build_sft.py`). `results/` holds the build reports and the training logs of the short and full runs. |
| `oscar/` | vLLM sampling on Brown's Oscar cluster (Slurm jobs), caption stripping with Qwen, and per-run provenance/stats. The 10k stripped MidiCaps train captions used by RL and the stripped test captions the benchmark prompts are built from are in `oscar/captions/`. |
| top-level `*.py`, `RESULTS.md` | Earlier exploration: a MusicConstraintBench-style pilot (`build_items.py`, `verify.py`, `RESULTS.md`), pass@k, boundary, probe, structure, drum-sync and text-theory probes. |

## Models of the final report

Scores are in `v3/results/<name>.txt` and `.json`; training settings and logs in `rl/runs/<run>/` and `sft/results/`.

| model in the report | run | benchmark v3 results |
|---|---|---|
| MIDI-LLM (base) | `slseanwu/MIDI-LLM_Llama-3.2-1B` | `v3_base` |
| Constraint SFT | `sft_v5_e1`, step 2409 | `v3_sft_v5_e1_step2409` |
| Base + GRPO | `rl_v3_keyrange_base`, step 390 | `v3_rl_v3_keyrange_base_step390` |
| Constraint SFT + GRPO | `rl_v3_keyrange`, step 390 (step 200 in the range study) | `v3_rl_v3_keyrange_step390`, `..._step200` |
| Paired ranges, no key credit / with key credit | `rl_v3_pairs_target_w1`, step 190 / `rl_v3_pairs2_key`, step 370 | `v3_rl_v3_pairs_target_w1_step190` / `v3_rl_v3_pairs2_key_step370` |
| Reading probe | `rl/read_probe.py` | `rl/runs/read_probe_v5/` |
| Note-list SFT and GRPO from it | [`../train/`](../train/README.md), [`../scripts/`](../scripts) | |
| CLaMP 3 scores | [`../eval/`](../eval/README.md) | |

## Tests (CPU)

```
python bench/v0/test_v0.py
python bench/v1/test_v1.py
python bench/v3/test_v3.py
python bench/rl/test_rl.py
python bench/sft/test_build_sft.py
```

## Not committed (regenerable or too large)

- Raw generations and per-sample scores: `oscar/outputs/*/out_*.jsonl` (~2.9 GB), `v0/results/*_scored.jsonl`, `*_outputs/` MIDI folders, `rl/runs/*/step_*.jsonl` rollouts (except the two of `rl_basic` that `rl/test_rl.py` reads).
- Older v0 item-set variants (`v0/main_*.jsonl`) and intermediate caption files; the provenance files record their sha256.
- Per-clip tables and example MIDI clips of the SFT studies (`sft/results/yield_*.jsonl.gz`, `sft/examples/`).
- Downloaded third-party data (MusicConstraintBench parquet, Bach chorale references).

## Data licences

Captions come from [MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps) (CC BY-SA 4.0), rewritten by an LLM to remove musical attributes; CC BY-SA applies to the caption files and item sets built from them.
