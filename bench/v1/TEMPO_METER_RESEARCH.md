# Tempo, beat, downbeat and meter estimation for MIDI-LLM outputs

Research notes, 2026-11-14. Scope: estimating tempo, beats, bar lines and time signature from MIDI with no usable tempo/meter metadata (AMT tokens → seconds at 10 ms, dummy 120 BPM, 100 ticks/s), for a constraint verifier and RL reward. "Unverified" marks claims I could not check against a primary source.

---

## 1. Bottom line

**Top recommendation: write our own symbolic hypothesis scorer.** Enumerate (quarter-note tempo × bar template × downbeat phase), score each hypothesis with a generative metrical-grid likelihood (Temperley/Cemgil family) using salience cues (drums, bass, durations, chord changes), apply a soft prior from the stated tempo and time signature, and fit the few dozen parameters on Lakh data round-tripped through AMT. It is fast (ms-scale once vectorised), deterministic, transparent and prior-aware. It also handles octave and 3:2 cases explicitly, because each alternative is a named hypothesis with a margin. No existing tool does this for multi-instrument, quantised-ish pop MIDI: every maintained symbolic tracker is piano/guitar-performance specific. Details in §6.

**Runner-up / fallback: the audio route.** Render with FluidSynth, then run Beat This! (CPJKU, MIT code and weights, ~20 M params). It scores GTZAN beat F1 89.1 and downbeat F1 78.3 with no DBN, and has the best off-the-shelf downbeats for pop with drums. Use it to cross-check a validation subsample and as a second opinion when the symbolic margin is low. Don't use it as the per-sample reward path unless GPU throughput has been measured. It gives no meter label and no notated-level (octave) choice, so the same prior logic is still needed afterwards.

**Not recommended as primary:**
- pretty_midi `estimate_tempo` returns the commonest inter-onset interval (IOI), i.e. usually the tatum.
- partitura `estimate_time` is a Dixon multi-agent tracker that returns only the time-signature numerator and no downbeats.
- PM2S is classical-piano performance; its time-signature output is just 4-based vs 3-based.
- MIDI2ScoreTransformer is piano only.
- Murgul & Heizmann 2025 has no code.
- McLeod met-align is Java, piano/Bach, and assumes voice-separated input.

**Our current `estimate_beat` mostly returns the prior** (§2), so the "~36 % within 5 % of 120 BPM" and "97–149 BPM" figures should be re-measured with a validated estimator before anyone relies on them.

---

## 2. What is wrong with the current estimator (`bench/verify.py::estimate_beat`)

Concrete problems, read from the code (lines 61–79) and confirmed with a throwaway probe on synthetic, 10 ms-quantised patterns:

1. **The objective is flat.** It scores only the fraction of onsets within ±25 ms of a 16th grid, chance-corrected. Any period whose 16th grid contains the true tatum gets a perfect 1.0. The loop keeps the first maximum, so the *smallest* such period (often 0.25 s = 240 BPM) wins, and the octave snap then folds it toward 120 BPM. The answer is decided by the tie-break and the prior, not by the music.
2. **There are no ternary hypotheses.** Triplet/swing material is read through a 16th grid at a 4:3-related tempo. True 150 BPM waltz → 112.8 BPM; true 90 BPM dotted rhythm → 120 BPM.
3. **Phase is the first onset.** There is no downbeat search: a pickup shifts every bar line. Bars are always 4 beats, and there is no meter.
4. **Drums are dropped** (`pitched_notes` skips `is_drum`), which throws away the strongest beat and downbeat cue in pop MIDI.
5. **The absolute 25 ms tolerance is loose.** The input is 10 ms-quantised, so true jitter for clean output is ≤5 ms. At 160 BPM, ±25 ms covers 53 % of each 16th cell.

Probe results (9 synthetic patterns, 8 bars). The prototype column is a quick untuned Temperley-style generative grid scorer with explicit binary/ternary and 2/3/4-beat hypotheses, empty grid positions scored, and a log-normal prior centred on 120 BPM with σ = 0.25 octave:

| case (true BPM) | verify.py | pretty_midi `estimate_tempo` | prototype |
|---|---|---|---|
| 4/4 straight 8ths + quarter bass (120) | 120 | 240 (tatum) | 120 |
| 4/4 quarters + half-note bass (100) | **104.2** | 100 | 99.9 |
| 4/4 triplet 8ths (120) | 120 (by tie-break) | 180 | **179.9 (3:2)** |
| 4/4 swing 8ths (120) | 120 | 179 | 120 |
| 3/4 waltz (150) | **112.8 (4:3)** | 150 | 149.8 |
| 6/8, quarter = 120 | 120 | 240 | 120, but read as 3/4 |
| 4/4 8ths, 15 ms jitter (120) | 120 | 249 | 120 |
| 4/4 with 3-beat pickup (120) | 120, **bar phase wrong** | 240 | 120, phase correct mod 2 beats |
| 4/4 dotted-8th + 16th (90) | **120 (4:3)** | 143 | 89.9 |

What the probe shows:
- verify.py is right exactly when the truth equals the prior.
- Scoring empty grid positions (the generative term) removes the flat-objective problem.
- With onset-only features, 3:2 (triplets ↔ 1.5× straight), 2/4 vs 4/4, 3/4 vs 6/8 and downbeat phase remain ambiguous. These need salience cues (bass, drums, durations, harmony) and learned weights, which is why §6 calibrates on Lakh.
- The naive Python prototype took ~0.9 s per clip. It is unvectorised (~19 k hypotheses per clip), and vectorising over phase and tempo should bring it to tens of ms (estimate, not measured).

---

## 3. Comparison table

F = F-measure at ±70 ms unless noted.

| Method | Type / input | Outputs | Reported accuracy (data) | Code / weights / licence | Fit for us |
|---|---|---|---|---|---|
| **verify.py `estimate_beat`** (ours) | onset grid fit | tempo, phase = first onset | none (§2) | n/a | Replace |
| **pretty_midi 0.2.11** `estimate_tempi` / `estimate_tempo` | Dixon-2001-style IOI clustering, no tracking | tempo candidates + weights | none. IOIs folded to 0.2–2 s, returns the most frequent cluster, so 8th/triplet tatum errors. Cluster update uses `np.argmin(clusters - interval)` with no `abs` (bug) | installed; `.venv/Lib/site-packages/pretty_midi/pretty_midi.py` L488–552 | No |
| pretty_midi `estimate_beat_start`, `get_beats`, `get_downbeats` | read the file's tempo/TS map | beat/downbeat times from metadata; 4/4 if no TS | n/a | same file L554–791 | Only for ground truth on original Lakh files, or after we write an estimated tempo map |
| **partitura** `musicanalysis.estimate_time` | Dixon (2001) multi-agent beat tracker | `{tempo, meter_numerator, beats}`; numerator from {2,3,4,6,9,12,24}; no downbeats returned | none published | Apache-2.0, maintained ([docs](https://partitura.readthedocs.io/en/latest/modules/partitura.musicanalysis.html), [source](https://github.com/CPJKU/partitura/blob/main/partitura/musicanalysis/meter.py)); not installed | Baseline only |
| **music21 10.5** | — | `meter.bestTimeSignature(measure)` fits a TS to an *already barred* measure; `Stream.quantize` needs known quarter length | n/a | installed (`music21/meter/base.py` L59, `stream/base.py` L9300) | No estimator |
| miditoolkit, symusic, muspy | metadata readers | beats/bars from existing tempo/TS events only (`muspy.infer_barlines*` raise without a TS) | n/a | [miditoolkit](https://github.com/YatingMusic/miditoolkit), [symusic](https://symusic.readthedocs.io/en/latest/introduction.html), [muspy](https://github.com/salu133445/muspy/blob/main/muspy/music.py) | No estimator found |
| Longuet-Higgins & Steedman (1971) | rule-based, monophonic, quantised | meter | historical (Bach fugue subjects) | no maintained code | Concepts only |
| Temperley Melisma "Meter" (2001/03); probabilistic model (2007/09) | note list with ms on/off times, polyphonic | beat hierarchy (tatum/beat/bar) | McLeod & Steedman's re-run: metrical F 67.65 (metronomic) / 47.62 (live) | [Melisma](http://www.link.cs.cmu.edu/melisma/) C source, UNIX, terms unstated | Model family to copy, not code to use |
| Dixon BeatRoot (2001) | multi-agent; audio or MIDI | tempo, beats | expressive piano (2001 paper) | Java, GPL, last release 0.5.8 (2011) ([page](https://webspace.eecs.qmul.ac.uk/s.e.dixon/beatroot/index.html)) | No (GPL, stale, no downbeats) |
| Cemgil & Kappen (JAIR 2003) | Bayesian tempo tracking + quantisation (SMC/MCMC) | tempo curve, quantised onsets | small piano sets | paper only ([doi](https://doi.org/10.1613/jair.1121)) | Model idea (tempo-drift state) |
| Inner Metric Analysis → **PRIMA** (de Haas & Volk, ISMIR 2016) | needs quantised onsets on a known grid | meter + first-downbeat "rotation" | FMpop (89 pop MIDI test pieces): duple/triple 94 %; 4-way {3/4, 4/4, 6/8, 12/8} meter 94 %, rotation 91 %, both 87 %. Ragtime: 5 meters, both 82 %. MIDI Toolbox autocorrelation baseline 74 % duple/triple | "available on request" ([paper](https://archives.ismir.net/ismir2016/paper/000033.pdf)) | Good evidence that meter and phase are learnable from pop MIDI once the grid is known. Whole pieces ≥ 4 bars, not short clips |
| Toiviainen & Eerola (JASA 2006) autocorrelation | quantised melodies | meter class | duple/triple 96 %, 9 classes 75 % (≈13 k folk melodies; from abstract) | MIDI Toolbox (MATLAB) ([ISMIR 2005 version](https://archives.ismir.net/ismir2005/paper/000049.pdf)) | Concepts only |
| **McLeod & Steedman** met-detection (SMC 2017, lexicalised PCFG) / **met-align** (ISMIR 2018, HMM + LPCFG) | voice-separated MIDI; met-align handles performance | tatums, sub-beats, beats, downbeats, meter (e.g. `M_4,2`), anacrusis | metrical F (ISMIR 2018): 80.5 metronomic (Bach WTC + misc), 56.5 live, vs Temperley 67.7 / 47.6 ([paper](https://ismir2018.ismir.net/doc/pdfs/136_Paper.pdf)) | Java. met-detection MIT ([repo](https://github.com/apmcleod/met-detection)); met-align licence unstated ([repo](https://github.com/apmcleod/met-align)); low activity | Too slow/awkward; piano/Bach-trained |
| Chuang & Su (APSIPA 2020) | BLSTM on piano roll | beat, downbeat | claims symbolic BLSTM beats audio trackers run on synthesised audio (abstract only; numbers unverified) | no code found ([IEEE](https://ieeexplore.ieee.org/document/9306494)) | No |
| **PM2S** (Liu, Kong, Morfi, Benetos, ISMIR 2022) | CRNN on performance-MIDI note sequence, 10 ms resolution, 40–240 BPM | beats, downbeats, tempo; time signature **binary: 4-based vs 3-based** (majority vote); key; quantised onsets/values; hands | MAPS ENSTDkCl test: beat F 86.2, downbeat F 69.8; pianoroll RNN+DBN baseline 66.9/57.6. MV2H meter F 61.7 vs Finale 9.9 / MuseScore 15.3 ([paper](https://zenodo.org/records/7316682)). Murgul 2025 re-test: A-MAPS 83.9/68.9, ASAP 83.0/**14.1** | MIT ([repo](https://github.com/cheriell/PM2S)); weights on [Zenodo 10520196](https://zenodo.org/records/10520196); 87 stars, low activity | Classical piano only; worth a baseline run, not primary |
| MIDI2ScoreTransformer (Beyer & Dai, ISMIR 2024) | seq2seq, piano performance MIDI | MusicXML-like tokens incl. measure lengths (TS mostly recoverable); no beats | ASAP MUSTER E_avg 11.30 (best of compared) ([arXiv](https://arxiv.org/abs/2410.00210)) | [repo](https://github.com/TimFelixBeyer/MIDI2ScoreTransformer): no licence file; checkpoint "in Releases" (none visible); custom forks | No |
| **Murgul & Heizmann** (SMC 2025) | encoder-decoder transformer on MIDI tokens | beats, downbeats | A-MAPS 98.0/76.6, ASAP 78.1/27.8, GuitarSet 52.4/23.0, Leduc jazz guitar 57.7/29.8 ([arXiv](https://arxiv.org/abs/2507.00466)) | **no code or weights**; only beat annotations released ([klangio/midi-beat-tracking](https://github.com/klangio/midi-beat-tracking)) | No (but its numbers show symbolic downbeats are still weak out of domain) |
| Wachter, Murgul, Heizmann (AES 2025 LBD) | T5 quantiser given beats | quantised score | MUSTER SOTA claim ([arXiv](https://arxiv.org/abs/2508.19262)) | — | Needs beats; we already have near-grid onsets |
| **Beat This!** (Foscarin, Schlüter, Widmer, ISMIR 2024) | audio transformer, 22.05 kHz, 50 fps; 20 M (full) / 2 M (small) params | beats + downbeats; no TS label | GTZAN beat F1 89.1 / downbeat 78.3 (no DBN), 88.1/77.4 with DBN. Small model 88.8/77.2. Weakest on classical: ASAP downbeat 61.2 ([arXiv](https://arxiv.org/abs/2407.21658)) | **MIT code + weights**, active; DBN optional (needs git madmom) ([repo](https://github.com/CPJKU/beat_this)). No published runtime (unverified: CPU likely ≲1 s per 30 s clip, GPU ≪0.1 s) | **Runner-up** |
| **madmom** RNN + `DBNDownBeatTrackingProcessor` (Böck, Krebs, Widmer, ISMIR 2016) | audio; DBN also accepts any activation function | beats + beat numbers; meter by picking the best of `beats_per_bar=[3,4]` | beat/downbeat F (cross-val): Ballroom .938/.863, Beatles .918/.832, RWC-Pop .943/.861 ([paper](https://archives.ismir.net/ismir2016/paper/000186.pdf)) | code BSD, **models CC BY-NC-SA 4.0**; PyPI release only supports Python < 3.10, use git install ([repo](https://github.com/CPJKU/madmom), [downbeats.py](https://github.com/CPJKU/madmom/blob/main/madmom/features/downbeats.py)). Default tempo range 55–215 BPM forces doubling of slow pieces ([arXiv 2605.12287](https://arxiv.org/abs/2605.12287)) | Its DBN is usable as a decoder over *symbolic* activations (that is PM2S's baseline). NC licence on models |
| librosa `beat.beat_track` (Ellis 2007 DP) | onset envelope (can be **built from MIDI onsets**, `onset_envelope=`) | tempo + beats; no downbeats | — | ISC; `prior=` takes a scipy tempo prior ([source](https://github.com/librosa/librosa/blob/main/librosa/beat.py)) | Cheap beat baseline, no meter |
| Masked-diffusion beat tracking (Foscarin, Korzeniowski, Vogl, 2026) | likely audio (unverified) | coherent beats/downbeats | fewer erratic grids (abstract) | no code listed ([arXiv](https://arxiv.org/abs/2608.04624)) | Watch |

Gap: I found **no published tracker trained on multi-instrument, sequenced (Lakh-style) MIDI**. All modern symbolic trackers target piano or guitar performance, and their downbeat F falls to 14–30 % off their training domain.

---

## 4. Time signature from short excerpts

- **2/4 vs 4/4 (vs 2/2):** not identifiable from rhythm in 4–8 bars. The difference is mostly notational or hypermetric. PRIMA's ragtime accuracy drops from 96 % (duple/triple) to 82 % once 2/2, 2/4 and 4/4 are separated, and even over full pieces. **Don't score it.** Take the bar length from the prompt (4/4 if unstated) and only check that the music doesn't contradict it.
- **3/4 vs 4/4:** separable when bass, harmony or drums mark bars. Full-piece results: 94–97 % duple/triple (PRIMA), 96 % (Toiviainen & Eerola). PM2S's classifier is exactly this binary. Expect lower on 4 bars (unverified). The evidence is roughly 4 bar repetitions.
- **3/4 vs 6/8:** both have six 8ths per bar. Only the grouping differs (2+2+2 vs 3+3: bass and chord changes on the dotted quarter, beamed melodic groups). Ambiguous when the texture is uniform 8ths (our prototype read the 6/8 case as 3/4).
- **6/8 / 12/8 vs 4/4 with triplets at 1.5× notated tempo:** this is the 3:2 problem. Acoustically identical, it differs only in which note is called the beat. PM2S's own demo shows a 6/8 piece predicted as "4/4 with triplets". The **stated quarter-note tempo is the only real disambiguator**: MidiCaps captions take BPM from the MIDI `set_tempo` (quarter notes, via mido) and the TS from music21 ([MidiCaps §3](https://arxiv.org/abs/2406.02255)).
- **Practical policy:** classify into {duple-simple, triple-simple, compound} at most. Use the prompted TS as a strong prior, and frame meter as "is the output consistent with the requested TS, and by what posterior margin?", not as blind classification.

---

## 5. Octave, 3:2 and the stated-tempo prior

**Same-tatum families.** These readings produce identical onset grids:
- {binary at T, ternary at ¾T, binary at ½T, …}
- {ternary at T ("120 + triplets"), binary at 1.5T ("180 straight"), binary at ¾T ("90 with 16ths")}

Onset fit cannot separate them. Accent/salience structure plus the prior must.

**Is a 0.7–1.4× window sound?**
- 1.4 / 0.7 = 2, so the window contains exactly one representative of every tempo octave. It **forces the octave**, which is what we want for notation: the prompt's BPM is the file's quarter-note BPM, the same reference the note-value constraints use.
- **It does not settle 3:2.** The 3:2 alternates of an output at tempo t (relative to stated) sit at 1.5t and t/1.5. They fall inside the window when t ≤ 0.933 or t ≥ 1.05, i.e. for any output more than 5–7 % off the stated tempo, which is most outputs by our (unreliable) current estimate.
- **4:3 alternates** (¾t, 4⁄3t) are inside the window for every t in [0.933, 1.05].
- Hard edges also make estimates jump: 0.69× folds to 1.38×.

**Recommendation:**
1. **Soft log-normal prior** on the quarter-note period, centred on the stated BPM, σ ≈ 0.2–0.3 octave (calibrate it). This makes octave changes cost ≈ 5–12 nats while leaving 4:3 and 3:2 decisions mostly to the data.
2. **Hard octave fold only when *measuring tempo adherence***, and with a flat prior inside the fold. The soft prior pulls estimates toward the stated tempo, so it must not be used for a "within 4 % of stated" check, or the metric becomes circular.
3. **Name every confusion class explicitly** (×2, ×½, ×3/2, ×2/3, ×4/3, ×3/4, phase ±1 beat, 3/4↔6/8) and report the log-posterior margin of the MAP over the best rival in each.
4. **Never pick the hypothesis by whether the constraint passes.** For RL, either score under the MAP and abstain (mark "unverifiable") below a margin threshold, or use the posterior-expected pass rate, Σ_h P(h | x) · pass(h). The expected pass rate penalises ambiguity smoothly instead of rewarding it.
5. **Phase prior:** "downbeat at the first onset" is a reasonable prior with a learned weight, not a rule. MIDI convention puts the first downbeat at tick 0 ([Raffel & Ellis 2016](https://archives.ismir.net/ismir2016/paper/000105.pdf)). But AMT's own tokeniser shifts each training chunk so its first event is at t = 0 (`anticipation/tokenize.py` L199–201), and the MIDI-LLM paper doesn't say whether its SFT sequences start at file start ([arXiv 2511.03942](https://arxiv.org/abs/2511.03942)).

**Drift.** Lakh files mostly have one tempo event (Raffel & Ellis 2016, Fig. 1), so a global grid is the right first model. Afterwards, refine with a local DP/Viterbi over beat times with a tempo-change penalty (Ellis-style), or fit a linear time-warp. Report residual drift (%) and flag clips above a threshold instead of silently re-gridding.

---

## 6. Recommended verifier design

**Hypotheses.** Quarter-note period T on a 0.25 % log grid over [0.6, 1.7]× stated, so the prior, not the window, does the work. Combine with bar templates expressed on the quarter-note grid:
- 4/4, 2/4, 3/4 with 16th subdivision
- 4/4 and 3/4 with 8th-triplet subdivision
- 6/8, 12/8 (beat = dotted quarter)

and with downbeat phases anchored at the first few onset groups.

**Evidence streams, per onset group.** Note count; max duration; bass (lowest voice); GM drums by class (kick 35/36, snare 38/40, hats 42/44/46; AMT instrument 128); pitch-class-set change (chord change); new-instrument entry. Merge onsets within ~15 ms (given 10 ms quantisation).

**Score.** Temperley-style generative likelihood:
- every grid position in [first onset, last onset] contributes log π_stream(level) if it has an onset, else log(1 − π) — the term the current estimator lacks;
- Gaussian timing term (σ ≈ 5–10 ms) for matched onsets;
- small off-grid penalty;
- plus log prior(T | stated BPM) + log prior(template | stated TS) + log prior(phase).

Fit π per stream and level, σ and the prior widths by maximum likelihood on the Lakh round-trip set. Alternatively, train a logistic-regression ranker over hypotheses (a few dozen parameters, auditable).

**Search.** Two stages: tempo with phase marginalised (comb/tempogram over the onset-salience train), then template × phase at the top-k tempi. Then local beat refinement for drift.

**Outputs.**
- tempo (and drift)
- beat and downbeat times
- template / TS
- quantised note values on that grid (plain/dotted/triplet)
- per-class margins
- residual timing error
- an "unverifiable" flag

**Upgrade path, if downbeat or meter accuracy falls short.** Replace the hand-designed salience with a small learned symbolic downbeat-activation net (CRNN or transformer over 10 ms frames, trained on Lakh round-trip data, which gives ~170 k files of free labels). Keep the explicit hypothesis decoder and prior on top, as madmom's RNN+DBN and PM2S's baseline do. Keeping the decoder and prior explicit, rather than end-to-end, also makes it harder for an RL policy to exploit the verifier.

**Design-around (unverified feasibility).** MIDI-LLM's TheoryTab training gives a Click track (beats and downbeats, mapped to drums) as anticipated controls. If the released checkpoint accepts such controls alongside text, conditioning generation on a click track would make tempo and bars *given* rather than estimated.

---

## 7. Validation plan

**Round-trip set (primary).**
- Source: Lakh MIDI (176,581 files; [LMD](https://colinraffel.com/projects/lmd/)), ideally the MidiCaps subset.
- Keep files with exactly one tempo, one TS at tick 0, TS ∈ {2/4, 3/4, 4/4, 6/8, 12/8, 2/2}, and ≥ 8 bars of notes.
- Cut 4- and 8-bar excerpts: (a) at file start, (b) at random downbeats, (c) at random non-downbeat offsets (phase stress).
- Convert with `anticipation.convert.midi_to_compound` → `compound_to_midi` (10 ms, dummy 120 BPM; the converter reads `set_tempo` and drops the meter). Shift so the first onset is at t = 0.
- Ground truth: `pretty_midi.get_beats` / `get_downbeats` on the original file (note that pretty_midi's compound-meter "beats" are dotted quarters; keep the quarter grid separately for note values) and the TS meta event.
- **Label noise is real:**
  - about half of the TS events in a 178 k-file scrape were not 4/4 ([Raffel & Ellis 2016](https://archives.ismir.net/ismir2016/paper/000105.pdf));
  - PRIMA's authors corrected meter/rotation by hand in 3–4 of 89 pop test pieces;
  - so hand-audit ~200 excerpts to estimate the GT error rate.

**Stress tests.** Gaussian jitter (5/10/20 ms), linear tempo ramps (±2–5 %), random note deletion (10–30 %), drums removed, single-instrument only.

**Real outputs (essential, because of domain shift).** Two annotators mark beats, downbeats, TS and notated tempo on 150–300 MIDI-LLM outputs; report inter-annotator agreement and treat it as the ceiling.

**Metrics:**
- Tempo: Acc1 = within 4 % of the true quarter BPM (Gouyon et al., IEEE TASLP 2006, doi 10.1109/TSA.2005.858509; not re-fetched), and Acc2 also accepting ×2, ×½, ×3, ×⅓.
- **Error-class confusion matrix:** ×2, ×½, ×3/2, ×2/3, ×4/3, ×3/4, other.
- Beat F and downbeat F at ±70 ms, CMLt/AMLt ([mir_eval.beat](https://github.com/mir-evaluation/mir_eval/blob/main/mir_eval/beat.py)). **Call `f_measure`/`continuity` directly**: `mir_eval.beat.evaluate` trims the first 5 s, which discards a large share of an 8–30 s clip.
- Bar-phase accuracy (downbeat offset correct modulo the bar).
- Meter accuracy: exact TS, and the 3-way duple/triple/compound class.
- **Task-level metrics, which decide acceptance:**
  - note-value agreement: share of melody notes whose (value, dotted/triplet) class matches GT;
  - **constraint-verdict agreement**: false-pass and false-fail rates of each constraint checker under the estimated grid vs the GT grid;
  - accuracy vs coverage as the abstention margin varies.

**Suggested gates (my proposal, not from the literature):** on the round-trip set, tempo Acc1 ≥ 97 % with octave errors ≤ 1 %, downbeat F ≥ 90 %, constraint-verdict agreement ≥ 95 % at ≥ 90 % coverage. Then confirm on the hand-annotated outputs.

**Existing annotated sets** (none multi-instrument generated MIDI, so secondary):
- [ASAP](https://github.com/fosfrancesco/asap-dataset): 1,067 piano performance MIDIs with beats, downbeats and TS; CC BY-NC-SA 4.0.
- A-MAPS: MAPS plus rhythm annotations (Ycart & Benetos 2018; URL not verified).
- Leduc jazz-guitar MIDI beats ([klangio](https://github.com/klangio/midi-beat-tracking)).
- [POP909](https://github.com/music-x-lab/POP909-Dataset): pop piano arrangements with beat files and beats-per-measure in `index.xlsx`; MIT.

Use ASAP and POP909 only as sanity checks.

**Cross-check.** Run Beat This! (synthesised) on ~1–2 k validation clips. Where it and the symbolic estimator disagree, that is where to inspect by hand.

---

## 8. Open risks

- **Domain shift:** round-trip Lakh is cleaner than MIDI-LLM output (drift, jitter, sparse drums, odd entries). Acceptance must rest on hand-annotated real outputs.
- **Irreducible ambiguity:** 2/4 vs 4/4, 12/8 vs 4/4 triplets and some 3/4 vs 6/8 cases have no unique notation. Constraints whose verdict flips across these readings should be abstained on or posterior-weighted, not forced.
- **Prior circularity:** a stated-tempo prior inflates tempo-adherence numbers. Keep prior-free (octave-fold only) metrics for reporting adherence.
- **Reward hacking:** a policy can drift toward rhythmically trivial or ambiguous textures that the verifier scores easily. Posterior-weighted rewards, explicit margins and a transparent decoder reduce this but don't remove it. Audit samples periodically.
- **Ground-truth noise** in Lakh TS and tempo metadata (see §7).
- **Unverified numbers:** runtimes for Beat This!, madmom and FluidSynth; whether MIDI-LLM SFT sequences start at file start; Chuang & Su accuracy; masked-diffusion modality; A-MAPS URL. All are cheap to check or measure before committing.
