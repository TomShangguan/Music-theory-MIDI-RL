# Training — `sft_v4_s1357`

- data `/users/xhuan175/scratch/midi_rl_oscar/sft/data/sft_v4_tokens.jsonl`; train 416,328 rows, val 21,465; filters: none
- train tokens/epoch 323,203,744 (label 289,699,347); length q50 475 / max 2048; label tokens q50 384 / max 2016
- batch 64 rows per step in passes of <= 10,000 tokens and <= 4,096 label tokens; 6506 steps/epoch; total 1357 steps (max-steps); warmup 41; batch order shuffled
- passes (epoch 1): 82,807 for 6506 steps (at most 32 in a step); rows per pass by level REPLAY 5.0; at most 9,840 tokens / 4,032 label tokens; padding 0.6%
- LoRA r 64 / alpha 128 / dropout 0.05 on q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj; trainable 45,088,768 of 1,768,974,336; lr 0.0002 cosine, warmup 0.03; seed 0; loss label positions only
- start loss on 2 longest examples: model 0.9724, label-only 0.9724 (OK)
- env: NVIDIA L40S | driver 575.57.08 | CUDA 12.8 | torch 2.8.0+cu128 | transformers 4.57.1 | peft 0.17.1 | host gpu3006.oscar.ccv.brown.edu | job 9707642
- this attempt (1): fresh; steps 0 -> 1357 (epoch 0.209); 136.6 min; ~8,225 input tokens/s; peak GPU memory 12.8 GiB; mean train loss of this attempt 0.7663

| step | train loss |
|---:|---:|
| 1 | 0.5666 |
| 10 | 0.7859 |
| 20 | 0.8169 |
| 30 | 0.7464 |
| 40 | 0.7607 |
| 50 | 0.9163 |
| 60 | 0.6122 |
| 70 | 0.8678 |
| 80 | 0.7527 |
| 90 | 0.8928 |
| 100 | 0.7640 |
| 110 | 0.8044 |
| 120 | 0.7171 |
| 130 | 0.8432 |
| 140 | 0.8496 |
| 150 | 0.8638 |
| 160 | 0.7502 |
| 170 | 0.8434 |
| 180 | 0.8377 |
| 190 | 0.7666 |
| 200 | 0.7963 |
| 210 | 0.8486 |
| 220 | 0.8091 |
| 230 | 0.7999 |
| 240 | 0.8294 |
| 250 | 0.6930 |
| 260 | 0.7353 |
| 270 | 0.8148 |
| 280 | 0.6451 |
| 290 | 0.8588 |
| 300 | 0.7387 |
| 310 | 0.8816 |
| 320 | 0.6953 |
| 330 | 0.7702 |
| 340 | 0.8010 |
| 350 | 0.7995 |
| 360 | 0.6346 |
| 370 | 0.5750 |
| 380 | 0.8480 |
| 390 | 0.6698 |
| 400 | 0.8119 |
| 410 | 0.5965 |
| 420 | 0.8391 |
| 430 | 0.6574 |
| 440 | 0.7112 |
| 450 | 0.7995 |
| 460 | 0.7911 |
| 470 | 0.8570 |
| 480 | 0.8411 |
| 490 | 0.8407 |
| 500 | 0.7171 |
| 510 | 0.7655 |
| 520 | 0.8712 |
| 530 | 0.7789 |
| 540 | 0.6616 |
| 550 | 0.8741 |
| 560 | 0.8173 |
| 570 | 0.7342 |
| 580 | 0.7551 |
| 590 | 0.8272 |
| 600 | 0.8463 |
| 610 | 0.8094 |
| 620 | 0.5696 |
| 630 | 0.7891 |
| 640 | 0.7839 |
| 650 | 0.7712 |
| 660 | 0.8558 |
| 670 | 0.8571 |
| 680 | 0.7762 |
| 690 | 0.8003 |
| 700 | 0.8467 |
| 710 | 0.7528 |
| 720 | 0.6672 |
| 730 | 0.7183 |
| 740 | 0.6659 |
| 750 | 0.7905 |
| 760 | 0.6345 |
| 770 | 0.7575 |
| 780 | 0.7220 |
| 790 | 0.7494 |
| 800 | 0.6696 |
| 810 | 0.8624 |
| 820 | 0.7053 |
| 830 | 0.7823 |
| 840 | 0.8196 |
| 850 | 0.7052 |
| 860 | 0.7244 |
| 870 | 0.6687 |
| 880 | 0.7945 |
| 890 | 0.6680 |
| 900 | 0.8812 |
| 910 | 0.7050 |
| 920 | 0.8741 |
| 930 | 0.7087 |
| 940 | 0.7473 |
| 950 | 0.8142 |
| 960 | 0.8087 |
| 970 | 0.8120 |
| 980 | 0.8364 |
| 990 | 0.7506 |
| 1000 | 0.7057 |
| 1010 | 0.8147 |
| 1020 | 0.7687 |
| 1030 | 0.6105 |
| 1040 | 0.7078 |
| 1050 | 0.6714 |
| 1060 | 0.7879 |
| 1070 | 0.7242 |
| 1080 | 0.6879 |
| 1090 | 0.7972 |
| 1100 | 0.7714 |
| 1110 | 0.7513 |
| 1120 | 0.8337 |
| 1130 | 0.7467 |
| 1140 | 0.7260 |
| 1150 | 0.6900 |
| 1160 | 0.8045 |
| 1170 | 0.8139 |
| 1180 | 0.8568 |
| 1190 | 0.9249 |
| 1200 | 0.7013 |
| 1210 | 0.6953 |
| 1220 | 0.7089 |
| 1230 | 0.7386 |
| 1240 | 0.8922 |
| 1250 | 0.7510 |
| 1260 | 0.7812 |
| 1270 | 0.6929 |
| 1280 | 0.7382 |
| 1290 | 0.8292 |
| 1300 | 0.7229 |
| 1310 | 0.5709 |
| 1320 | 0.7336 |
| 1330 | 0.7279 |
| 1340 | 0.6743 |
| 1350 | 0.8384 |

| epoch | `sft_v4_tokens.jsonl` (REPLAY, 21465 rows, 14,984,142 label tokens) |
|---:|---:|
| 0.000 | 0.6430 |
| 0.209 | 0.6307 |

Epoch 0 = the original model (before the first update). Train losses jump with batch length (steps of similar-length rows in random order; `label_tokens` in train_log.jsonl): compare val losses.

| step | epoch | label | checkpoint |
|---:|---:|---|---|
| 340 | 0.0523 | step340 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v4_s1357/checkpoint-340` |
| 680 | 0.1045 | step680 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v4_s1357/checkpoint-680` |
| 1020 | 0.1568 | step1020 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v4_s1357/checkpoint-1020` |
| 1357 | 0.2086 | step1357 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v4_s1357/checkpoint-1357` |
