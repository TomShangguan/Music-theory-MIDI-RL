"""Repair renders where FluidSynth never stopped (the file hit its 16 GiB cap of silence after the music).

  python fix_long_renders.py RUN_DIR --durations 10 20 30 60 --tail 5

For every wav_full_<kind>/<name>.wav longer than the piece by more than --max_extra seconds:
  - keep only its first length_s + --tail seconds (normal renders end ~2-15 s after the last note, median ~5 s)
  - rewrite wav_t<T>_<kind>/<name>.wav from the trimmed audio, as render_audio.py does
  - copy the repaired files into fixwav_<full|tT>_<kind>/ so only they are re-embedded
Prints the repaired names; writes RUN_DIR/fixed_renders.txt.
"""

import argparse
import csv
from pathlib import Path

import soundfile as sf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--kinds", nargs="+", default=["caption", "constraint"])
    ap.add_argument("--durations", nargs="+", type=float, default=[10, 20, 30, 60])
    ap.add_argument("--tail", type=float, default=5.0)
    ap.add_argument("--max_extra", type=float, default=60.0)
    a = ap.parse_args()
    run = Path(a.run_dir).expanduser()
    lengths = {(r["kind"], r["file"]): float(r["length_s"]) for r in csv.DictReader(open(run / "lengths.csv"))}

    fixed = []
    for kind in a.kinds:
        for wav in sorted((run / f"wav_full_{kind}").glob("*.wav")):
            length = lengths.get((kind, wav.stem))
            info = sf.info(str(wav))
            if length is None or info.duration <= length + a.max_extra:
                continue
            keep = length + a.tail
            audio, sr = sf.read(str(wav), frames=int(keep * info.samplerate), always_2d=False)
            tmp = wav.with_suffix(".tmp.wav")
            sf.write(str(tmp), audio, sr, subtype=info.subtype)
            tmp.replace(wav)
            outs = {"full": audio}
            for t in a.durations:
                outs[f"t{int(t)}"] = audio[: int(t * sr)]
            for dur, x in outs.items():
                if dur != "full":
                    sf.write(str(run / f"wav_{dur}_{kind}" / wav.name), x, sr, subtype=info.subtype)
                fd = run / f"fixwav_{dur}_{kind}"
                fd.mkdir(exist_ok=True)
                sf.write(str(fd / wav.name), x, sr, subtype=info.subtype)
            fixed.append(f"{kind},{wav.stem},{length},{info.duration:.0f}")
            print(f"fixed {kind} {wav.stem}: piece {length:.1f} s, render was {info.duration / 3600:.1f} h, now {keep:.1f} s")
    (run / "fixed_renders.txt").write_text("kind,file,length_s,old_render_s\n" + "\n".join(fixed) + "\n")
    print(f"{len(fixed)} renders repaired")



if __name__ == "__main__":
    main()
