"""Saved rollouts of a run on mixed prompts (--combos all): does each constraint type follow its prompt?

  python bench/rl/rollout_check_mixed.py bench/rl/runs/RUN/step_00001.jsonl bench/rl/runs/RUN/step_00041.jsonl ...

Per file and constraint type, over the samples whose prompt has that type (gated samples count as failing):
  n             samples
  own / other   pass rate against the prompt's own value / against the values of the other prompts in the file
                that have the type (equal values are skipped). Equal rates mean the output does not depend on it.
Polyphony also by the limit asked for: "line" is the share of samples that are a single line throughout (they
pass a limit of 1), for prompts that ask for a limit of 1 and for prompts that ask for 4 or 8.
Then the music over the samples that pass the RL gates: pitch classes, effective pitch classes, texture,
median note length, last onset; split into prompts with and without a key.
A file has 16 prompts, so one type has about 8 prompts (64 samples): read trends over several files.
"""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reward_rl as RR  # noqa: E402

R = RR.R


def load(path):
    rows = [json.loads(line) for line in open(path)]
    for r in rows:
        _, r["info"] = RR.reward(r["tokens"], {"params": r["params"]})
        r["gated"] = "gate_why" in r["info"]
        r["cache"] = {}
    return rows


def passes(r, fam, v):
    if r["gated"]:
        return False
    key = (fam, json.dumps(v, sort_keys=True))
    if key not in r["cache"]:
        r["cache"][key] = bool(R.score(r["tokens"], {"params": {fam: v}, "window_s": None})["checks"][fam][0])
    return r["cache"][key]


def what(fam, v):
    """What the check reads from a value: two key names with the same scale ask for the same thing."""
    if fam == "key":
        return frozenset(R.v1.scale_pcs(v["tonic"], v["mode"]))
    if fam == "intervals":
        return frozenset(v["semitones"])
    if fam == "polyphony":
        return v["max"]
    return (v["low"], v["high"])


def report(path):
    rows = load(path)
    name = "/".join(Path(path).parts[-2:])
    print(f"== {name}: {len(rows)} samples, {np.mean([not r['gated'] for r in rows]):.0%} pass the RL gates")
    for fam in RR.FAMILIES:
        sel = [r for r in rows if fam in r["params"]]
        if not sel:
            continue
        vals = {r["prompt"]: r["params"][fam] for r in sel}
        own = np.mean([passes(r, fam, r["params"][fam]) for r in sel])
        oth = [passes(r, fam, v) for r in sel for p, v in vals.items()
               if p != r["prompt"] and what(fam, v) != what(fam, r["params"][fam])]
        line = f"  {fam:10s} n {len(sel):3d}   own {own:6.1%}   other {np.mean(oth) if oth else float('nan'):6.1%}"
        if fam == "polyphony":
            one = [r for r in sel if r["params"][fam]["max"] == 1]
            more = [r for r in sel if r["params"][fam]["max"] != 1]
            lim1 = {**sel[0]["params"][fam], "max": 1}
            for label, grp in (("asked for 1", one), ("asked for 4 or 8", more)):
                if grp:
                    line += f"   line when {label}: {np.mean([passes(r, fam, lim1) for r in grp]):6.1%} (n {len(grp)})"
        print(line)
    for label, test in (("with a key", lambda r: "key" in r["params"]), ("without a key", lambda r: "key" not in r["params"])):
        ok = [r["info"] for r in rows if test(r) and not r["gated"]]
        if ok:
            m = lambda k: np.mean([i[k] for i in ok])  # noqa: E731
            print(f"  music, prompts {label:13s} (n {len(ok):3d}): pitch classes {m('pitch_classes'):.2f}, effective {m('variety'):.2f}, "
                  f"texture {m('texture'):.2f}, note length {np.median([i['note_len_s'] for i in ok]):.2f} s, "
                  f"last onset {m('last_onset_s'):.0f} s")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        report(p)
