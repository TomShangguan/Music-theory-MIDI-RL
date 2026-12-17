## qwen38_27b

- model `Qwen/Qwen3.8-27B-FP8` revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, quantization fp8 (e4m3), vLLM 0.32.0
- settings: no_thinking True, language_model_only True, max_num_seqs 128, gpu_mem 0.94, max_model_len 4096
- 141547 captions, startup [102.9, 74.0, 80.1, 74.9, 75.3, 73.2, 74.9, 74.2, 73.5, 74.0, 73.4, 74.9, 73.2, 73.8, 74.9] s per part, generation 34304.0 s, 5869545 generated tokens
- captions/s: 4.26 (round 0), 4.13 (incl. repairs)
- round-0 finish reasons: {'stop': 141547}
- after round 0: 3240 with problems (key 367, tempo 1373, meter 42, chord 1466, added 102)
- after round 1: 99 with problems (key 1, tempo 21, meter 1, chord 72, added 5); 3240 sent, 947.9 s
- after round 2: 61 with problems (key 1, tempo 11, chord 48, added 1); 99 sent, 59.3 s
- after round 3: 49 with problems (key 1, tempo 8, chord 40); 61 sent, 47.5 s
- kept 141498, rejected 49 (key 1, tempo 8, chord 40)
- kept by repair round: {'0': 138307, '1': 3141, '2': 38, '3': 12}
- soft flags on kept: {'lost_instrument': 40} (all rows: {'lost_instrument': 40})

