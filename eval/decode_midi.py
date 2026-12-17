"""Decode gen_vllm.py output (AMT token ids) into .mid files.

  python decode_midi.py OUT.jsonl MIDI_DIR

Writes MIDI_DIR/<id>_s<sample>.mid for every line and prints a short summary.
"""

import json
import sys
from pathlib import Path

from anticipation.convert import events_to_midi


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    ok = bad = 0
    for line in src.open():
        r = json.loads(line)
        path = dst / f"{r['id']}_s{r.get('sample', 0)}.mid"
        try:
            mid = events_to_midi(r["tokens"])
            mid.save(str(path))
            ok += 1
            print(f"{path.name}: {r['n_tokens']} tokens, {mid.length:.1f} s, finish={r['finish_reason']}")
        except Exception as e:  # report, do not drop silently
            bad += 1
            print(f"{path.name}: FAILED {type(e).__name__}: {e}")
    print(f"decoded {ok}, failed {bad} -> {dst}")


if __name__ == "__main__":
    main()
