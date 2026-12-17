## qwen38_27b

- model `Qwen/Qwen3.8-27B-FP8` revision `c3a462cc3d38cf351f3b26cbd763469eeb74ef81`, quantization fp8 (e4m3), vLLM 0.32.0
- settings: no_thinking True, language_model_only True, max_num_seqs 128, gpu_mem 0.94, max_model_len 4096
- 10000 captions, startup [118.2, 77.7] s per part, generation 2430.8 s, 414157 generated tokens
- captions/s: 4.26 (round 0), 4.11 (incl. repairs)
- round-0 finish reasons: {'stop': 10000}
- after round 0: 228 with problems (key 31, tempo 92, meter 2, chord 108, added 5)
- after round 1: 12 with problems (key 1, tempo 2, chord 9); 228 sent, 68.1 s
- after round 2: 8 with problems (tempo 1, chord 7); 12 sent, 8.1 s
- after round 3: 5 with problems (chord 5); 8 sent, 5.7 s
- kept 9995, rejected 5 (chord 5)
- kept by repair round: {'0': 9772, '1': 216, '2': 4, '3': 3}
- soft flags on kept: {'lost_instrument': 3} (all rows: {'lost_instrument': 3})

