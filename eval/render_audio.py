"""Render whole MIDI files to audio with FluidSynth, then cut each to its first T seconds.

  python render_audio.py RUN_DIR --kinds caption constraint --durations 10 20 30 60 --workers 8

Reads  RUN_DIR/midi_full_<kind>/*.mid
Writes RUN_DIR/wav_full_<kind>/<name>.wav       44.1 kHz, FluidR3_GM, the whole piece
       RUN_DIR/wav_t<T>_<kind>/<name>.wav       first T seconds of it
Rendering the whole piece once and cutting the audio keeps note tails and reverb as they sound.

Guard: FluidSynth sometimes never stops on a file (in base_2000, 22 of 3994 ran until a 16 GiB cap of silence).
It renders to raw PCM and is killed when the output passes the piece's last note + --max_tail seconds, stops
growing for --stall seconds, or the render takes longer than --timeout seconds; the audio written so far is kept up
to the last note + --tail seconds. Normal renders end 2-15 s after the last note and finish in a few seconds.
"""

import argparse
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

FLUIDSYNTH = os.path.expanduser("~/envs/fluidsynth/bin/fluidsynth")
SOUNDFONT = os.path.expanduser("~/soundfonts/FluidR3_GM/FluidR3_GM.sf2")
SR = 44100


def render(job):
    mid, wav, tail, max_tail, stall, timeout = job
    if wav.exists() and wav.stat().st_size > 0:
        return mid.name, "kept"
    length = pretty_midi.PrettyMIDI(str(mid)).get_end_time()
    limit = int((length + max_tail) * SR) * 4  # bytes: 2 channels x 16 bit
    raw = wav.with_suffix(".raw")
    p = subprocess.Popen([FLUIDSYNTH, "-ni", "-q", "-g", "0.6", "-r", str(SR), "-T", "raw", "-O", "s16",
                          "-E", "little", "-F", str(raw), SOUNDFONT, str(mid)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    killed, start, size, grew = False, time.time(), -1, time.time()
    while p.poll() is None:
        now = time.time()
        cur = raw.stat().st_size if raw.exists() else 0
        if cur != size:
            size, grew = cur, now
        if cur > limit or now - grew > stall or now - start > timeout:
            p.kill()
            killed = True
            break
        time.sleep(0.2)
    err = p.communicate()[1]
    if (p.returncode != 0 and not killed) or not raw.exists():
        raw.unlink(missing_ok=True)
        return mid.name, f"FAILED {err.strip()[:200]}"
    audio = np.fromfile(raw, dtype="<i2")
    audio = audio[: len(audio) // 2 * 2].reshape(-1, 2)
    if killed:
        audio = audio[: int((length + tail) * SR)]
    sf.write(str(wav), audio, SR, subtype="PCM_16")
    raw.unlink()
    if killed:
        return mid.name, f"stopped: {len(audio) / SR:.1f} s of audio kept, last note at {length:.1f} s"
    return mid.name, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--kinds", nargs="+", default=["caption", "constraint"])
    ap.add_argument("--durations", nargs="+", type=float, default=[10, 20, 30, 60])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tail", type=float, default=5.0, help="seconds kept after the last note when stopped")
    ap.add_argument("--max_tail", type=float, default=30.0, help="stop FluidSynth this far past the last note")
    ap.add_argument("--stall", type=float, default=30.0, help="stop FluidSynth when its output stops growing this long")
    ap.add_argument("--timeout", type=float, default=600.0, help="stop FluidSynth after this many seconds")
    a = ap.parse_args()
    run = Path(a.run_dir).expanduser()

    for kind in a.kinds:
        full = run / f"wav_full_{kind}"
        full.mkdir(exist_ok=True)
        jobs = [(m, full / (m.stem + ".wav"), a.tail, a.max_tail, a.stall, a.timeout) for m in sorted((run / f"midi_full_{kind}").glob("*.mid"))]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(render, jobs, chunksize=8))
        failed = [(n, s) for n, s in res if s.startswith("FAILED")]
        stopped = [(n, s) for n, s in res if s.startswith("stopped")]
        print(f"{kind}: rendered {len(res) - len(failed)} of {len(res)}, {len(stopped)} stopped by the guard")
        for n, s in stopped:
            print(f"  {n}: {s}")
        for n, s in failed[:20]:
            print(f"  {n}: {s}")
        for t in a.durations:
            d = run / f"wav_t{int(t)}_{kind}"
            d.mkdir(exist_ok=True)
            for wav in sorted(full.glob("*.wav")):
                info = sf.info(str(wav))
                audio, sr = sf.read(str(wav), frames=int(t * info.samplerate), always_2d=False)
                sf.write(str(d / wav.name), audio, sr)
        print(f"{kind}: cut to {a.durations}")


if __name__ == "__main__":
    main()
