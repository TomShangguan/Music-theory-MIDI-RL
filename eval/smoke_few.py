"""A few real MidiCaps test pairs (MIDI + original caption) scored with CLaMP 3, to see absolute cosine values.

  python smoke_few.py fetch OUT --n 20     stream the start of midicaps.tar.gz, keep the first N test-split files
  (embed OUT text_few midi_few midi_few_orig)
  python smoke_few.py score OUT
"""

import json
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://huggingface.co/datasets/amaai-lab/MidiCaps/resolve/main/midicaps.tar.gz"
CAPS = Path("~/vmtr/bench/oscar/captions/midicaps_test_stripped_qwen38_27b.jsonl").expanduser()


class Counted:
    def __init__(self, f):
        self.f, self.n = f, 0

    def read(self, k=-1):
        b = self.f.read(k)
        self.n += len(b)
        return b


def fetch(out, n, max_mb=60):
    import pretty_midi
    sys.path.insert(0, str(Path(__file__).parent))
    from truncate_midi import cut

    caps = {json.loads(l)["caption_id"]: json.loads(l) for l in open(CAPS)}
    for d in ("midi_few", "midi_few_orig", "text_few"):
        (out / d).mkdir(parents=True, exist_ok=True)
    src = Counted(urllib.request.urlopen(URL))
    got, seen = [], 0
    with tarfile.open(fileobj=src, mode="r|gz") as tar:
        for m in tar:
            if len(got) >= n or src.n > max_mb * 2**20:
                break
            if not m.isfile() or not m.name.endswith(".mid"):
                continue
            seen += 1
            r = caps.get(Path(m.name).stem)
            if r is None:
                continue
            name = f"p{len(got):02d}"
            raw = out / "midi_few_orig" / f"{name}.mid"
            raw.write_bytes(tar.extractfile(m).read())
            try:
                cut(pretty_midi.PrettyMIDI(str(raw)), float("inf")).write(str(out / "midi_few" / f"{name}.mid"))
            except Exception as e:
                print(f"skip {m.name}: {e}")
                raw.unlink()
                continue
            (out / "text_few" / f"{name}.txt").write_text(r["original"].strip() + "\n")
            got.append((name, m.name, r["original"]))
    with open(out / "pairs.tsv", "w") as f:
        for g in got:
            f.write("\t".join(g) + "\n")
    print(f"read {src.n / 2**20:.1f} MB, {seen} MIDI files, kept {len(got)} test-split pairs -> {out}")


def load(d):
    out = {}
    for p in sorted(d.glob("*.npy")):
        v = np.load(p).reshape(-1).astype(np.float64)
        out[p.stem] = v / np.linalg.norm(v)
    return out


def score(out):
    caps = {l.split("\t")[0]: l.split("\t")[2].strip() for l in open(out / "pairs.tsv")}
    text = load(out / "feat" / "text_few")
    for mdir, label in [("midi_few", "MIDI rewritten as in our pipeline"), ("midi_few_orig", "original MIDI file")]:
        music = load(out / "feat" / mdir)
        ids = sorted(set(text) & set(music))
        S = np.stack([music[i] for i in ids]) @ np.stack([text[i] for i in ids]).T
        n = len(ids)
        matched = np.diag(S)
        chance = (S.sum(1) - matched) / (n - 1)
        rank = (S > matched[None, :]).sum(0) + 1  # each caption ranks the n pieces
        print(f"\n== {label}: {n} pairs")
        if mdir == "midi_few":
            for i, k in enumerate(ids):
                print(f"  {k}  matched {matched[i]:+.4f}  chance {chance[i]:+.4f}  rank {rank[i]:2d}/{n}  {caps[k][:90]}")
        print(f"  mean matched {matched.mean():+.4f}  mean chance {chance.mean():+.4f}  delta {(matched - chance).mean():+.4f}"
              f"  MRR {(1 / rank).mean():.3f} (random {np.mean(1 / np.arange(1, n + 1)):.3f})")
    print("\nbase_2000 for reference (full length, caption only): matched +0.0647  chance -0.0103  delta +0.0750")


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2]).expanduser()
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 20
    fetch(out, n) if mode == "fetch" else score(out)
