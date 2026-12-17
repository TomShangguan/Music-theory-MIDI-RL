# Training — `sft_v3_s1357`

- data `/users/xhuan175/scratch/midi_rl_oscar/sft/data/sft_v3_tokens.jsonl`; train 757,589 rows, val 39,298; filters: none
- train tokens/epoch 707,363,178 (label 650,323,656); length q50 828 / max 2048; label tokens q50 768 / max 2016
- batch 64 rows per step in passes of <= 10,000 tokens and <= 4,096 label tokens; 11838 steps/epoch; total 1357 steps (max-steps); warmup 41; batch order shuffled
- passes (epoch 1): 184,864 for 11838 steps (at most 32 in a step); rows per pass by level REPLAY 4.1; at most 9,600 tokens / 4,032 label tokens; padding 0.5%
- LoRA r 64 / alpha 128 / dropout 0.05 on q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj; trainable 45,088,768 of 1,768,974,336; lr 0.0002 cosine, warmup 0.03; seed 0; loss label positions only
- start loss on 2 longest examples: model 0.9193, label-only 0.9193 (OK)
- env: NVIDIA L40S | driver 575.57.08 | CUDA 12.8 | torch 2.8.0+cu128 | transformers 4.57.1 | peft 0.17.1 | host gpu3106.oscar.ccv.brown.edu | job 9698868
- this attempt (1): fresh; steps 0 -> 1357 (epoch 0.115); 176.8 min; ~7,644 input tokens/s; peak GPU memory 12.8 GiB; mean train loss of this attempt 0.8092

| step | train loss |
|---:|---:|
| 1 | 0.5519 |
| 10 | 0.7648 |
| 20 | 0.8253 |
| 30 | 0.7467 |
| 40 | 0.8264 |
| 50 | 0.8218 |
| 60 | 0.7891 |
| 70 | 0.9481 |
| 80 | 0.8632 |
| 90 | 0.9087 |
| 100 | 0.8944 |
| 110 | 0.8314 |
| 120 | 0.7799 |
| 130 | 0.8293 |
| 140 | 0.7784 |
| 150 | 0.8175 |
| 160 | 0.8041 |
| 170 | 0.8830 |
| 180 | 0.7801 |
| 190 | 0.9211 |
| 200 | 0.7269 |
| 210 | 0.9546 |
| 220 | 0.7752 |
| 230 | 0.8801 |
| 240 | 0.8864 |
| 250 | 0.7627 |
| 260 | 0.8806 |
| 270 | 0.8748 |
| 280 | 0.8356 |
| 290 | 0.8453 |
| 300 | 0.8025 |
| 310 | 0.7671 |
| 320 | 0.7532 |
| 330 | 0.6941 |
| 340 | 0.8459 |
| 350 | 0.8354 |
| 360 | 0.7313 |
| 370 | 0.8369 |
| 380 | 0.8420 |
| 390 | 0.8046 |
| 400 | 0.8352 |
| 410 | 0.8180 |
| 420 | 0.7952 |
| 430 | 0.7528 |
| 440 | 0.8160 |
| 450 | 0.7370 |
| 460 | 0.8704 |
| 470 | 0.8541 |
| 480 | 0.7036 |
| 490 | 0.7191 |
| 500 | 0.7702 |
| 510 | 0.8937 |
| 520 | 0.8289 |
| 530 | 0.7757 |
| 540 | 0.8452 |
| 550 | 0.8029 |
| 560 | 0.8960 |
| 570 | 0.8552 |
| 580 | 0.7872 |
| 590 | 0.7971 |
| 600 | 0.8679 |
| 610 | 0.7195 |
| 620 | 0.8808 |
| 630 | 0.7934 |
| 640 | 0.8144 |
| 650 | 0.8294 |
| 660 | 0.7870 |
| 670 | 0.7901 |
| 680 | 0.7627 |
| 690 | 0.8176 |
| 700 | 0.6774 |
| 710 | 0.7386 |
| 720 | 0.8070 |
| 730 | 0.8732 |
| 740 | 0.7371 |
| 750 | 0.7076 |
| 760 | 0.9486 |
| 770 | 0.8605 |
| 780 | 0.8420 |
| 790 | 0.6778 |
| 800 | 0.7614 |
| 810 | 0.8925 |
| 820 | 0.8611 |
| 830 | 0.9116 |
| 840 | 0.8737 |
| 850 | 0.8122 |
| 860 | 0.7835 |
| 870 | 0.8431 |
| 880 | 0.7052 |
| 890 | 0.8235 |
| 900 | 0.8629 |
| 910 | 0.8020 |
| 920 | 0.7325 |
| 930 | 0.8647 |
| 940 | 0.8338 |
| 950 | 0.7554 |
| 960 | 0.7903 |
| 970 | 0.7280 |
| 980 | 0.7738 |
| 990 | 0.7164 |
| 1000 | 0.8126 |
| 1010 | 0.8142 |
| 1020 | 0.7701 |
| 1030 | 0.8315 |
| 1040 | 0.7945 |
| 1050 | 0.6956 |
| 1060 | 0.8000 |
| 1070 | 0.7537 |
| 1080 | 0.7802 |
| 1090 | 0.8313 |
| 1100 | 0.8767 |
| 1110 | 0.8312 |
| 1120 | 0.7757 |
| 1130 | 0.8417 |
| 1140 | 0.8273 |
| 1150 | 0.7903 |
| 1160 | 0.8067 |
| 1170 | 0.8674 |
| 1180 | 0.6601 |
| 1190 | 0.7143 |
| 1200 | 0.7664 |
| 1210 | 0.7514 |
| 1220 | 0.7744 |
| 1230 | 0.8345 |
| 1240 | 0.8920 |
| 1250 | 0.7919 |
| 1260 | 0.8099 |
| 1270 | 0.7950 |
| 1280 | 0.8760 |
| 1290 | 0.9615 |
| 1300 | 0.7853 |
| 1310 | 0.8166 |
| 1320 | 0.8052 |
| 1330 | 0.8399 |
| 1340 | 0.7552 |
| 1350 | 0.8285 |

| epoch | `sft_v3_tokens.jsonl` (REPLAY, 39298 rows, 33,814,320 label tokens) |
|---:|---:|
| 0.000 | 0.7197 |
| 0.115 | 0.7077 |

Epoch 0 = the original model (before the first update). Train losses jump with batch length (steps of similar-length rows in random order; `label_tokens` in train_log.jsonl): compare val losses.

| step | epoch | label | checkpoint |
|---:|---:|---|---|
| 340 | 0.0287 | step340 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v3_s1357/checkpoint-340` |
| 680 | 0.0574 | step680 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v3_s1357/checkpoint-680` |
| 1020 | 0.0862 | step1020 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v3_s1357/checkpoint-1020` |
| 1357 | 0.1146 | step1357 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v3_s1357/checkpoint-1357` |
