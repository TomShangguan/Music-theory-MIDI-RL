# Training — `sft_v2_s1357`

- data `/users/xhuan175/scratch/midi_rl_oscar/sft/data/sft_v2_tokens.jsonl`; train 694,614 rows, val 36,107; filters: none
- train tokens/epoch 671,433,280 (label 617,838,123); length q50 835 / max 2048; label tokens q50 768 / max 2019
- batch 64 rows per step in passes of <= 10,000 tokens and <= 4,096 label tokens; 10854 steps/epoch; total 1357 steps (max-steps); warmup 41; batch order shuffled
- passes (epoch 1): 175,736 for 10854 steps (at most 32 in a step); rows per pass by level REPLAY 4.0; at most 8,640 tokens / 4,032 label tokens; padding 0.5%
- LoRA r 64 / alpha 128 / dropout 0.05 on q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj; trainable 45,088,768 of 1,768,974,336; lr 0.0002 cosine, warmup 0.03; seed 0; loss label positions only
- start loss on 2 longest examples: model 1.3598, label-only 1.3598 (OK)
- env: NVIDIA L40S | driver 575.57.08 | CUDA 12.8 | torch 2.8.0+cu128 | transformers 4.57.1 | peft 0.17.1 | host gpu2709.oscar.ccv.brown.edu | job 9682663
- this attempt (1): fresh; steps 0 -> 1357 (epoch 0.125); 186.0 min; ~7,520 input tokens/s; peak GPU memory 12.7 GiB; mean train loss of this attempt 0.7964

| step | train loss |
|---:|---:|
| 1 | 0.5652 |
| 10 | 0.8787 |
| 20 | 0.8392 |
| 30 | 0.8551 |
| 40 | 0.8853 |
| 50 | 0.8050 |
| 60 | 0.9742 |
| 70 | 0.8680 |
| 80 | 0.7775 |
| 90 | 0.8366 |
| 100 | 0.7514 |
| 110 | 0.8202 |
| 120 | 0.7428 |
| 130 | 0.7962 |
| 140 | 0.8801 |
| 150 | 0.8290 |
| 160 | 0.7572 |
| 170 | 0.7924 |
| 180 | 0.8405 |
| 190 | 0.7942 |
| 200 | 0.8148 |
| 210 | 0.7933 |
| 220 | 0.8224 |
| 230 | 0.7824 |
| 240 | 0.7872 |
| 250 | 0.7426 |
| 260 | 0.8303 |
| 270 | 0.8459 |
| 280 | 0.8448 |
| 290 | 0.7314 |
| 300 | 0.7880 |
| 310 | 0.8849 |
| 320 | 0.7194 |
| 330 | 0.7435 |
| 340 | 0.7233 |
| 350 | 0.7691 |
| 360 | 0.7526 |
| 370 | 0.7846 |
| 380 | 0.9503 |
| 390 | 0.8161 |
| 400 | 0.8086 |
| 410 | 0.8224 |
| 420 | 0.8260 |
| 430 | 0.7447 |
| 440 | 0.7681 |
| 450 | 0.8182 |
| 460 | 0.8305 |
| 470 | 0.8206 |
| 480 | 0.8582 |
| 490 | 0.8000 |
| 500 | 0.7478 |
| 510 | 0.8662 |
| 520 | 0.8051 |
| 530 | 0.7398 |
| 540 | 0.8281 |
| 550 | 0.7676 |
| 560 | 0.7469 |
| 570 | 0.8605 |
| 580 | 0.7793 |
| 590 | 0.7285 |
| 600 | 0.8600 |
| 610 | 0.7699 |
| 620 | 0.8743 |
| 630 | 0.7479 |
| 640 | 0.7827 |
| 650 | 0.7929 |
| 660 | 0.8935 |
| 670 | 0.7718 |
| 680 | 0.8764 |
| 690 | 0.7095 |
| 700 | 0.7458 |
| 710 | 0.7871 |
| 720 | 0.7306 |
| 730 | 0.7004 |
| 740 | 0.7767 |
| 750 | 0.7956 |
| 760 | 0.7281 |
| 770 | 0.8236 |
| 780 | 0.7934 |
| 790 | 0.8342 |
| 800 | 0.8143 |
| 810 | 0.8700 |
| 820 | 0.8271 |
| 830 | 0.7790 |
| 840 | 0.7677 |
| 850 | 0.8271 |
| 860 | 0.8183 |
| 870 | 0.8001 |
| 880 | 0.8342 |
| 890 | 0.8261 |
| 900 | 0.7275 |
| 910 | 0.7518 |
| 920 | 0.8068 |
| 930 | 0.7439 |
| 940 | 0.8088 |
| 950 | 0.7090 |
| 960 | 0.8701 |
| 970 | 0.7398 |
| 980 | 0.8444 |
| 990 | 0.7237 |
| 1000 | 0.6844 |
| 1010 | 0.8004 |
| 1020 | 0.8115 |
| 1030 | 0.7468 |
| 1040 | 0.8065 |
| 1050 | 0.7841 |
| 1060 | 0.7617 |
| 1070 | 0.7643 |
| 1080 | 0.8100 |
| 1090 | 0.7796 |
| 1100 | 0.8387 |
| 1110 | 0.7804 |
| 1120 | 0.7135 |
| 1130 | 0.8701 |
| 1140 | 0.7566 |
| 1150 | 0.8012 |
| 1160 | 0.7427 |
| 1170 | 0.8474 |
| 1180 | 0.7421 |
| 1190 | 0.7755 |
| 1200 | 0.7926 |
| 1210 | 0.7997 |
| 1220 | 0.7615 |
| 1230 | 0.7491 |
| 1240 | 0.7436 |
| 1250 | 0.8625 |
| 1260 | 0.8957 |
| 1270 | 0.8146 |
| 1280 | 0.8245 |
| 1290 | 0.8299 |
| 1300 | 0.6683 |
| 1310 | 0.7739 |
| 1320 | 0.7587 |
| 1330 | 0.8157 |
| 1340 | 0.6815 |
| 1350 | 0.8370 |

| epoch | `sft_v2_tokens.jsonl` (REPLAY, 36107 rows, 32,165,493 label tokens) |
|---:|---:|
| 0.000 | 0.7218 |
| 0.125 | 0.7095 |

Epoch 0 = the original model (before the first update). Train losses jump with batch length (steps of similar-length rows in random order; `label_tokens` in train_log.jsonl): compare val losses.

| step | epoch | label | checkpoint |
|---:|---:|---|---|
| 340 | 0.0313 | step340 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v2_s1357/checkpoint-340` |
| 680 | 0.0626 | step680 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v2_s1357/checkpoint-680` |
| 1020 | 0.0940 | step1020 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v2_s1357/checkpoint-1020` |
| 1357 | 0.1250 | step1357 | `/users/xhuan175/scratch/midi_rl_oscar/sft/ckpt/sft_v2_s1357/checkpoint-1357` |
