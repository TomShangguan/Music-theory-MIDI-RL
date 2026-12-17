"""Did RL on key prompts learn the requested key, or a shortcut? Reads saved rollouts (key-only prompts).

  python bench/rl/rollout_check_key.py bench/rl/runs/RUN/step_00001.jsonl bench/rl/runs/RUN/step_00041.jsonl ...

Per file (gated samples count as failing; the other columns are over samples that pass the RL gates):
  req / other   pass rate against the prompt's own key / against the other prompts' keys in the file
                (prompts with the same scale are skipped). Equal rates mean the output does not depend on the key.
  in / in_oth   share of notes inside the requested scale / inside the other prompts' scales (mean over samples)
  best          share of samples for which no other of the 12 scales fits more notes than the requested one
  pcs, variety  distinct pitch classes and effective pitch classes (reward_rl.variety), mean over samples
  <=2, <=4      share of samples with at most 2 / at most 4 distinct pitch classes
  1, 5, 3       share of all notes on the requested key's tonic, fifth, third (major or minor third by mode)
  rest, out     share of notes on the other four scale degrees / outside the scale
  notes         notes per sample (mean)
  len_s         median over samples of the median note length
  texture       mean notes sounding at an onset, per part (reward_rl.texture)
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v1"))
import credit as C  # noqa: E402
import reward_rl as RR  # noqa: E402
from vocab import parse_pc, scale_pcs  # noqa: E402

SCALES = sorted({frozenset(scale_pcs(t, "major")) for t in ("C", "G", "D", "A", "E", "B", "F#", "C#", "F", "Bb", "Eb", "Ab")},
                key=sorted)


def load(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        v = r["params"]["key"]
        _, info = RR.reward(r["tokens"], {"params": r["params"]})
        notes, _, _ = C.parse(r["tokens"])
        hist = np.bincount([n.pitch % 12 for n in notes], minlength=12)
        lens = [n.end - n.start for n in notes]
        out.append({"prompt": r["prompt"], "scale": frozenset(scale_pcs(v["tonic"], v["mode"])),
                    "tonic": parse_pc(v["tonic"]), "third": 4 if v["mode"] == "major" else 3,
                    "gated": "gate_why" in info, "hist": hist, "n": len(notes),
                    "variety": info.get("variety", 0.0), "texture": info.get("texture", 0.0),
                    "len": float(np.median(lens)) if lens else 0.0})
    return out


def inside(s, scale):
    return sum(s["hist"][pc] for pc in scale)


def row(S):
    ok = [s for s in S if not s["gated"]]
    scales = {s["prompt"]: s["scale"] for s in S}                   # one key per prompt
    passes = lambda s, sc: (not s["gated"]) and inside(s, sc) == s["n"]  # noqa: E731
    others = [(s, sc) for s in S for p, sc in scales.items() if p != s["prompt"] and sc != s["scale"]]
    deg = np.zeros(5)
    for s in ok:
        t = s["tonic"]
        one, five, three = s["hist"][t], s["hist"][(t + 7) % 12], s["hist"][(t + s["third"]) % 12]
        into = inside(s, s["scale"])
        deg += (one, five, three, into - one - five - three, s["n"] - into)
    pcs = [int((s["hist"] > 0).sum()) for s in ok]
    return {"n": len(S), "gate": len(ok) / len(S),
            "req": float(np.mean([passes(s, s["scale"]) for s in S])),
            "other": float(np.mean([passes(s, sc) for s, sc in others])),
            "in": float(np.mean([inside(s, s["scale"]) / s["n"] for s in ok])),
            "in_oth": float(np.mean([inside(s, sc) / s["n"] for s, sc in others if not s["gated"]])),
            "best": float(np.mean([inside(s, s["scale"]) == max(inside(s, sc) for sc in SCALES) for s in ok])),
            "pcs": float(np.mean(pcs)), "variety": float(np.mean([s["variety"] for s in ok])),
            "<=2": float(np.mean([p <= 2 for p in pcs])), "<=4": float(np.mean([p <= 4 for p in pcs])),
            **dict(zip(("1", "5", "3", "rest", "out"), deg / deg.sum())),
            "notes": float(np.mean([s["n"] for s in ok])),
            "len_s": float(np.median([s["len"] for s in ok])),
            "texture": float(np.mean([s["texture"] for s in ok]))}


if __name__ == "__main__":
    cols = ["n", "gate", "req", "other", "in", "in_oth", "best", "pcs", "variety", "<=2", "<=4",
            "1", "5", "3", "rest", "out", "notes", "len_s", "texture"]
    print(f"{'file':28s}" + "".join(f"{c:>8s}" for c in cols))
    for path in sys.argv[1:]:
        r = row(load(path))
        name = "/".join(Path(path).parts[-2:])
        print(f"{name:28s}" + "".join(f"{r[c]:8d}" if c == "n" else f"{r[c]:8.3f}" for c in cols))
