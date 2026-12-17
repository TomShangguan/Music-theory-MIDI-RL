"""Generate in-domain (MidiCaps-style) samples for the rhythm/structure probe.

  python bench/structure_gen.py cuda:1 [n=16]

Earlier outputs all came from "solo piano melody" prompts, which are unlike
MidiCaps captions. These prompts are the README's validation-set captions and
creative prompts, plus MidiCaps-style captions in the same phrasing.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "structure_outputs"
MAX_NEW = 1023

PROMPTS = {
    "rock_pop": "A melodic and energetic rock song with a touch of pop influence, featuring synth strings, piano, "
                "distortion guitar, synth voice, and drums, all contributing to a blend of happy and dark moods. Set in "
                "the key of A minor with a 4/4 time signature, this fast-paced track showcases a chord progression of "
                "Bm, Cmaj7, and Gmaj7.",
    "classical_organ": "A slow and relaxing classical piece featuring a church organ and French horn, likely to be used "
                       "as a soundtrack in a dramatic or emotional film. Written in A minor and 4/4 time. The chord "
                       "progression of E7, Am, and E contributes to the piece's sentimental atmosphere.",
    "pop_roadtrip": "An energetic and motivating pop song you love to hear on a long road trip.",
    "jazz_picnic": "Upbeat and playful jazz music with lively saxophones, like you're going out on a Sunday picnic.",
    "electronic": "An electronic dance track with a driving beat, featuring synth bass, synth lead, and drums. The song "
                  "is in C minor with a 4/4 time signature and a fast tempo of 128 bpm, built on a chord progression "
                  "of Cm, Ab, and Bb.",
    "piano_ballad": "A slow, emotional pop ballad performed on acoustic grand piano, in the key of C major with a 4/4 "
                    "time signature at a moderate tempo of 72 bpm. The chord progression of C, G, Am, and F creates a "
                    "nostalgic and romantic mood.",
}


def main(device, n):
    import torch
    from anticipation.convert import events_to_midi
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from generate import MODEL, generate
    from passk import watchdog

    watchdog(5.0)
    OUT.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL, pad_token="<|eot_id|>")
    # load straight onto the GPU: loading on CPU first needed ~9 GiB of system RAM
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device).eval()
    for name, text in PROMPTS.items():
        (OUT / f"{name}.prompt.txt").write_text(text)
        missing = [i for i in range(n) if not (OUT / f"{name}_s{i}.tokens.json").exists()]
        if not missing:
            continue
        t0 = time.time()
        for i, seq in zip(missing, generate(tok, model, [text], len(missing), MAX_NEW, 1.0, 0.98)):
            stem = OUT / f"{name}_s{i}"
            try:
                events_to_midi(seq).save(f"{stem}.mid")
            except Exception as e:
                Path(f"{stem}.mid.err").write_text(repr(e))
            Path(f"{stem}.tokens.json").write_text(json.dumps(seq))
        print(f"{name}: {len(missing)} samples in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
