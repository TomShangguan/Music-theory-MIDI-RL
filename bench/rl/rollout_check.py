"""Did RL on interval prompts learn the requested ban, or a shortcut? Reads saved rollouts (interval-only prompts).

  python bench/rl/rollout_check.py bench/rl/runs/RUN/step_00001.jsonl bench/rl/runs/RUN/step_00041.jsonl ...

Per file, over the samples that pass the RL gates:
  req / other   pass rate against the prompt's own ban / against the other prompts' bans in the file
                (prompts with the same ban are skipped). Equal rates mean the output does not depend on the ban.
  bannable      overlapping pairs per 100 notes at any distance the generator can ban (vocab.INTERVAL_CANDIDATES)
  pairs/note    overlapping pairs of different pitches per note; no_pairs = share of samples with none
  oct           share of overlapping pairs at a multiple of 12 semitones
  pcs, pitches  distinct pitch classes and pitches per sample (mean)
  len_s         median over samples of the median note length
  texture       mean notes sounding at an onset, per part (reward_rl.texture)
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v1"))
import credit as C  # noqa: E402
import reward_rl as RR  # noqa: E402
from vocab import INTERVAL_CANDIDATES  # noqa: E402


def distances(notes):
    """Counter of semitone distances over the pairs the interval check judges."""
    dist = Counter()
    for i, a in enumerate(notes):
        for b in notes[i + 1:]:
            if b.start >= a.end - C.TOL:
                break
            if min(a.end, b.end) - max(a.start, b.start) <= C.TOL or a.pitch == b.pitch:
                continue
            dist[abs(a.pitch - b.pitch)] += 1
    return dist


def load(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        _, info = RR.reward(r["tokens"], {"params": r["params"]})
        notes, _, _ = C.parse(r["tokens"])
        lens = [n.end - n.start for n in notes]
        out.append({"prompt": r["prompt"], "ban": frozenset(r["params"]["intervals"]["semitones"]),
                    "gated": "gate_why" in info, "dist": distances(notes), "n": len(notes),
                    "pcs": len({n.pitch % 12 for n in notes}), "pitches": len({n.pitch for n in notes}),
                    "len": float(np.median(lens)) if lens else 0.0, "texture": info["texture"]})
    return out


def row(S):
    ok = [s for s in S if not s["gated"]]
    bans = {s["prompt"]: s["ban"] for s in S}                       # one ban per prompt
    passes = lambda s, ban: (not s["gated"]) and all(s["dist"][d] == 0 for d in ban)  # noqa: E731
    other = [passes(s, ban) for s in S for p, ban in bans.items() if p != s["prompt"] and ban != s["ban"]]
    tot = Counter()
    for s in ok:
        tot.update(s["dist"])
    notes, pairs = sum(s["n"] for s in ok), sum(tot.values())
    return {"n": len(S), "gate": len(ok) / len(S),
            "req": float(np.mean([passes(s, s["ban"]) for s in S])), "other": float(np.mean(other)),
            "bannable": 100 * sum(tot[d] for d in INTERVAL_CANDIDATES) / max(notes, 1),
            "pairs/note": pairs / max(notes, 1),
            "no_pairs": float(np.mean([not s["dist"] for s in ok])),
            "oct": sum(v for d, v in tot.items() if d % 12 == 0) / max(pairs, 1),
            "pcs": float(np.mean([s["pcs"] for s in ok])), "pitches": float(np.mean([s["pitches"] for s in ok])),
            "len_s": float(np.median([s["len"] for s in ok])),
            "texture": float(np.mean([s["texture"] for s in ok]))}


if __name__ == "__main__":
    cols = ["n", "gate", "req", "other", "bannable", "pairs/note", "no_pairs", "oct", "pcs", "pitches", "len_s", "texture"]
    print(f"{'file':42s}" + "".join(f"{c:>11s}" for c in cols))
    for path in sys.argv[1:]:
        r = row(load(path))
        name = "/".join(Path(path).parts[-2:])
        print(f"{name:42s}" + "".join(f"{r[c]:11d}" if c == "n" else f"{r[c]:11.3f}" for c in cols))
