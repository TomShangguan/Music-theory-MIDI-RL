#!/usr/bin/env python3
"""What the stages of the RL runs from sft_v0 print for pasting back (train/jobs/rl_v3_sftv0.sh and
train/jobs/full_v3.sh, report ...), and two runs' training tables side by side.
Standard library only, so it runs with a login node's python3 (3.8 or newer).

  python3 train/rl_report.py args RUN_DIR REF_ARGS_JSON [--allow steps]
      The run's args.json (written by the teammate's bench/rl/grpo.py) against the args.json of the teammate's run
      whose recipe it repeats: every setting must be the same except run_dir, model, the captions path (the same
      file name is required) and check_sync; options added to grpo.py after their run must be at their defaults
      (off), which is their code path.
  python3 train/rl_report.py log RUN_DIR [--ref REF_LOG] [--block 8]
      log.jsonl step by step (up to 10 steps) or by blocks of steps, and the teammate's run on the same steps.
      A log of a --bench v3 run (it has range_play) gets v3's columns: range met per prompt and per instrument
      against chance, and whether the restricted instruments play.
  python3 train/rl_report.py v3 RUN_DIR [RUN_DIR ...]
      The table of bench/rl/README.md ("First v3 run") for each run: steps 1-5, then blocks of 23 steps (those of
      the first run; the others on the same steps).
  python3 train/rl_report.py side OURS_DIR THEIRS_DIR [--tables DIR] [--out FILE]
      Two runs' training tables side by side, ours above theirs on the same steps: the v3 table, block means of
      the columns of bench/rl/blocks.py (from both log.jsonl, blocks of 23 steps), and the rows of
      rollout_check_10/20/30.txt and replay_range.txt (ours from --tables, default OURS_DIR: a run continued
      after its tables were made keeps the new ones in a subfolder, e.g. runs/rl_v3_sftv0/to400).
  python3 train/rl_report.py out FILE [FILE ...]
      gen_vllm.py outputs: samples, ids, tokens per sample, finish reasons, AMT token range.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

NOT_COMPARED = ("run_dir", "model")          # what may differ: where the run is, and the starting model
SHOWN_ONLY = {                               # shown when they differ, not compared
    "time_budget_min": "when a job stops to save (follows the job's time limit); not the recipe",
    "check_sync": "the adapter hand-off check runs as its own process before the run; not the recipe",
}
NEW_OPTIONS = {"guard_credit": False, "range_equal": 0.0}   # added to grpo.py after rl_pn_all_keycred_stops; off = their path
AMT_MAX = 55026                              # AMT ids 0..55025 (gen_vllm.py has already subtracted 128256)
BLOCKS_PY = Path(__file__).resolve().parent.parent / "bench" / "rl" / "blocks.py"
TEXT_TABLES = ("rollout_check_10.txt", "rollout_check_20.txt", "rollout_check_30.txt", "replay_range.txt")


def load_log(path: Path) -> list:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def one_per_step(rows: list) -> list:
    """One row per step, in step order. A job that resumes from ckpt.pt (saved every 10 steps) redoes the steps after
    that checkpoint and logs them again; the later row is the one the run went on from, so it is kept."""
    last = {r["step"]: r for r in rows}
    return [last[s] for s in sorted(last)]


def run_args(run_dir: Path) -> dict:
    try:
        return json.loads((run_dir / "args.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_label(run_dir: Path) -> str:
    """The run's name (the last part of its run_dir in args.json), else the folder's name."""
    return Path(run_args(run_dir).get("run_dir") or run_dir.resolve()).name


def start_model(run_dir: Path) -> str:
    return Path(run_args(run_dir).get("model") or "?").name


def mean(rows: list, key: str, weight: str | None = None):
    """Mean of a log column over steps; with `weight`, weighted by that column (poly1_n: samples asked for a limit
    of 1 in the step, as the teammate's blocks.txt counts the limit of 1)."""
    pairs = [(r[key], r.get(weight, 1) if weight else 1) for r in rows if isinstance(r.get(key), (int, float))]
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if pairs and total else None


def pct(x) -> str:
    return "  -  " if x is None else f"{100 * x:5.1f}"


def num(x, fmt: str = "6.3f") -> str:
    return "-".rjust(len(format(0.0, fmt))) if x is None else format(x, fmt)


def cmd_args(a: argparse.Namespace) -> int:
    path = Path(a.run_dir) / "args.json"
    if not path.exists():
        print(f"no {path}: grpo.py writes it once the model is loaded")
        return 1
    ours = json.loads(path.read_text(encoding="utf-8"))
    theirs = json.loads(Path(a.ref).read_text(encoding="utf-8"))
    ref_name = Path(a.ref).resolve().parent.name
    allow = set(a.allow or [])
    bad, compared = [], 0
    print(f"model: {ours.get('model')}")
    print(f"  (theirs: {theirs.get('model')})")
    for k in sorted(set(ours) | set(theirs)):
        if k in NOT_COMPARED:
            continue
        if k in SHOWN_ONLY:
            if ours.get(k) != theirs.get(k):
                print(f"{k}: ours {ours.get(k)!r}, theirs {theirs.get(k)!r} ({SHOWN_ONLY[k]})")
            continue
        compared += 1
        if k == "captions":
            same = Path(str(ours.get(k))).name == Path(str(theirs.get(k))).name
            print(f"captions: {Path(str(ours.get(k))).name} ({'same file name' if same else 'DIFFERENT from theirs'})")
            if not same:
                bad.append(k)
        elif k not in theirs:
            off = k in NEW_OPTIONS and ours[k] == NEW_OPTIONS[k]
            print(f"{k} = {ours[k]!r}: added to grpo.py after their run; "
                  + ("at its default (off), so their code path" if off else "NOT at its default"))
            if not off:
                bad.append(k)
        elif k not in ours:
            print(f"{k}: in theirs ({theirs[k]!r}) but not in ours")
            bad.append(k)
        elif ours[k] != theirs[k]:
            print(f"{k}: ours {ours[k]!r}, theirs {theirs[k]!r}" + (" (allowed for this run)" if k in allow else ""))
            if k not in allow:
                bad.append(k)
    print(f"RECIPE SAME as {ref_name} ({compared} settings compared)"
          + (f" except {', '.join(sorted(allow))}" if allow else "")
          if not bad else f"RECIPE DIFFERS from {ref_name}: {', '.join(bad)}")
    return 0 if not bad else 1


# (header, log key or keys, format). The v2 runs (old recipe) and the v3 runs (rl_v3_sftv0.sh) log different things.
COLUMNS_V2 = [
    ("reward", "reward", "num"), ("r@10", "reward@10", "num"), ("r@20", "reward@20", "num"), ("r@30", "reward@30", "num"),
    ("gate@10", "gate@10", "pct"), ("gate@20", "gate@20", "pct"), ("gate@30", "gate@30", "pct"),
    ("key@10 req/ch", ("key_pass@10", "key_pass_chance@10"), "pair"),
    ("key@20 req/ch", ("key_pass@20", "key_pass_chance@20"), "pair"),
    ("key@30 req/ch", ("key_pass@30", "key_pass_chance@30"), "pair"),
    ("all@10", "all_pass@10", "pct"), ("all@30", "all_pass@30", "pct"),
    ("1line@10/20/30", ("poly1_pass@10", "poly1_pass@20", "poly1_pass@30"), "triple"),
    ("cut@30", "ended_by_stop", "pct"), ("tokens", "tokens_scored", "tok"),
    ("kl", "kl", "kl"), ("entropy", "entropy_mb0", "num"),
    ("t_gen/train/step", ("t_gen", "t_train", "t_step"), "times"),
]
COLUMNS_V3 = [
    ("reward", "reward", "num"),
    ("gate@10/20/30", ("gate@10", "gate@20", "gate@30"), "pcts"),
    ("key@10 req/ch", ("key_pass@10", "key_pass_chance@10"), "pair"),
    ("key@30 req/ch", ("key_pass@30", "key_pass_chance@30"), "pair"),
    ("range@10 req/ch", ("range_pass@10", "range_pass_chance@10"), "pair"),
    ("range@20 req/ch", ("range_pass@20", "range_pass_chance@20"), "pair"),
    ("range@30 req/ch", ("range_pass@30", "range_pass_chance@30"), "pair"),
    ("inst@20 req/ch", ("range_part_pass@20", "range_part_pass_chance@20"), "pair"),
    ("play@10/20/30", ("range_play@10", "range_play@20", "range_play@30"), "pcts"),
    ("all@10/30", ("all_pass@10", "all_pass@30"), "pcts"),
    ("1line@30", "poly1_pass@30", "pct"),
    ("kl", "kl", "kl"),
    ("t_gen/train/step", ("t_gen", "t_train", "t_step"), "times"),
]
# bench/rl/README.md, "First v3 run": its table's columns (block means over steps, as blocks.py takes them)
V3_TABLE = [
    ("key@30 req/ch", ("key_pass@30", "key_pass_chance@30"), "pair"),
    ("range met@20 req/ch", ("range_pass@20", "range_pass_chance@20"), "pair"),
    ("per inst@20 req/ch", ("range_part_pass@20", "range_part_pass_chance@20"), "pair"),
    ("play by 10/30 s", ("range_play@10", "range_play@30"), "pcts"),
    ("all at 10/30 s", ("all_pass@10", "all_pass@30"), "pcts"),
    ("limit 1@30", "poly1_pass@30", "pct"),
    ("KL", "kl", "kl3"),
]


def cell(rows: list, key, kind: str) -> str:
    if kind == "num":
        return num(mean(rows, key))
    if kind == "pct":
        return pct(mean(rows, key))
    if kind == "pcts":
        return "/".join(pct(mean(rows, k)).strip() for k in key)
    if kind == "kl":
        return num(mean(rows, key), "6.4f")
    if kind == "kl3":
        return num(mean(rows, key), "5.3f")
    if kind == "tok":
        return num(mean(rows, key), "6.0f")
    if kind == "pair":
        return f"{pct(mean(rows, key[0]))}/{pct(mean(rows, key[1])).strip()}"
    if kind == "triple":
        return "/".join(pct(mean(rows, k, "poly1_n")).strip() for k in key)
    if kind == "times":
        return "/".join(num(mean(rows, k), ".0f") for k in key)
    raise ValueError(kind)


def aligned(head: list, body: list) -> list:
    widths = [max(len(r[j]) for r in [head] + body) for j in range(len(head))]
    return ["  ".join(x.rjust(w) for x, w in zip(r, widths)) for r in [head] + body]


def table(title: str, groups: list, columns: list) -> None:
    print(title)
    head = ["steps"] + [c[0] for c in columns]
    body = [[label] + [cell(rows, key, kind) for _, key, kind in columns] for label, rows in groups]
    print("\n".join(aligned(head, body)))


def blocks(rows: list, size: int, per_step: bool) -> list:
    if per_step:
        return [(str(r["step"]), [r]) for r in rows]
    out = []
    for i in range(0, len(rows), size):
        b = rows[i:i + size]
        out.append((f"{b[0]['step']}-{b[-1]['step']}", b))
    return out


def cmd_log(a: argparse.Namespace) -> int:
    path = Path(a.run_dir) / "log.jsonl"
    if not path.exists():
        print(f"no {path} yet")
        return 1
    raw = load_log(path)
    rows = one_per_step(raw)
    if not rows:
        print(f"{path} is empty")
        return 1
    v3 = any("range_play@10" in r for r in rows)
    columns = COLUMNS_V3 if v3 else COLUMNS_V2
    per_step = len(rows) <= 15
    last = raw[-1]                                   # the latest row written, so the latest job
    head = (f"{Path(a.run_dir).name}: {len(rows)} steps logged (last step {last['step']}, {last.get('elapsed_min')} min "
            f"into its job, GPU peak {last.get('gpu_mem_gb')} GB). Rewards are 0..1 (0.5 = as good as ignoring the "
            f"prompt); gate = passes the gates at that stop; ")
    if v3:
        head += ("req/ch = met when asked / the same samples against the generator's other values; key = key met; "
                 "range = every restricted instrument keeps its range (range prompts); inst = per restricted "
                 "instrument; play = restricted instruments with 8+ notes by the stop; all = every constraint met; "
                 "1line = limit of 1 kept when asked; t = seconds for generation / training / the whole step.")
    else:
        head += ("key = key met when asked / met against other keys; 1line = limit of 1 kept when asked; cut@30 = "
                 "sample ended by the 30 s stop; tokens = tokens up to the 30 s cut (trained on).")
    print(head)
    if len(raw) > len(rows):
        print(f"({len(raw) - len(rows)} steps were logged twice: a job resumed from the last checkpoint and redid "
              f"them; the later rows are used)")
    table("ours", blocks(rows, a.block, per_step), columns)
    if a.ref and Path(a.ref).exists():
        ref = one_per_step(load_log(Path(a.ref)))
        steps = {r["step"] for r in rows}
        same = [r for r in ref if r["step"] in steps]
        table(f"theirs ({Path(a.ref).parent.name}, from {start_model(Path(a.ref).parent)}), the same steps",
              blocks(same, a.block, per_step), columns)
    if any(r.get("credited_share") is not None for r in rows):
        what = "a credited constraint (key or range)" if v3 else "a key"
        print(f"share of prompts with {what}: {pct(mean(rows, 'credited_share')).strip()}%; gate causes (whole 30 s "
              f"cut): benchmark {pct(mean(rows, 'gated_benchmark')).strip()}%, drums "
              f"{pct(mean(rows, 'gated_drums')).strip()}%, time limit {pct(mean(rows, 'gated_time_limit')).strip()}%"
              + (f"; instrument recall {num(mean(rows, 'instrument_recall'))}" if v3 else ""))
    return 0


def v3_groups(rows: list, size: int = 23, first: int = 5) -> list:
    """Step ranges of the README table: steps 1-5, then blocks of `size` steps (by position after one_per_step)."""
    out = []
    head = [r["step"] for r in rows if r["step"] <= first]
    if head:
        out.append((head[0], head[-1]))
    for i in range(0, len(rows), size):
        b = (rows[i]["step"], rows[min(i + size, len(rows)) - 1]["step"])
        if b not in out:
            out.append(b)
    return out


def v3_lines(dirs: list) -> list:
    runs = [(run_label(d), one_per_step(load_log(d / "log.jsonl"))) for d in dirs]
    lines = ["Training prompts (the same per step in every run). Block means over steps; req/ch = met when asked / the "
             "same samples judged by the generator's other values; range met = every restricted instrument keeps its "
             "range; per inst = per restricted instrument; play = restricted instruments with 8+ notes by the stop; "
             "limit 1 = mean over steps (as blocks.py)."]
    lines += [f"  {name}: from {start_model(d)}, {len(rows)} steps" for d, (name, rows) in zip(dirs, runs)]
    head = ["steps", "run"] + [c[0] for c in V3_TABLE]
    body = []
    for lo, hi in v3_groups(runs[0][1]):
        for name, rows in runs:
            b = [r for r in rows if lo <= r["step"] <= hi]
            if b:
                label = f"{b[0]['step']}-{b[-1]['step']}"
                body.append([label, name] + [cell(b, key, kind) for _, key, kind in V3_TABLE])
    return lines + aligned(head, body)


def cmd_v3(a: argparse.Namespace) -> int:
    dirs = [Path(d) for d in a.runs]
    missing = [str(d / "log.jsonl") for d in dirs if not (d / "log.jsonl").exists()]
    if missing:
        print("no " + ", ".join(missing))
        return 1
    print("\n".join(v3_lines(dirs)))
    return 0


def blocks_keys(path: Path) -> list:
    """The column list KEYS of the teammate's bench/rl/blocks.py, read without importing it (it needs numpy)."""
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "KEYS" for t in node.targets):
            return list(ast.literal_eval(node.value))
    raise SystemExit(f"no KEYS in {path}")


def fmt_block(x) -> str:
    return f"{'':>9s}" if x is None else (f"{x:9.1f}" if abs(x) >= 1000 else f"{x:9.4f}")


def block_lines(ours: Path, theirs: Path, keys: list, size: int = 23) -> list:
    """blocks.py's table for both runs: blocks of `size` steps (ours), each column's mean over the block's steps."""
    a, b = (one_per_step(load_log(d / "log.jsonl")) for d in (ours, theirs))
    ranges = [(a[i]["step"], a[min(i + size, len(a)) - 1]["step"]) for i in range(0, len(a), size)]
    na, nb = run_label(ours), run_label(theirs)
    w = max(len(na), len(nb), 6)
    lines = [f"blocks of {size} steps, column means (bench/rl/blocks.py); {na}: {len(a)} steps, {nb}: {len(b)} steps",
             f"{'':26s}{'':{w + 1}s}" + "".join(f"{f'{lo}-{hi}':>9s}" for lo, hi in ranges)]

    def row(rows, key):
        vals = []
        for lo, hi in ranges:
            v = [r[key] for r in rows if lo <= r["step"] <= hi and isinstance(r.get(key), (int, float))]
            vals.append(statistics.fmean(v) if v else None)
        return vals

    for k in keys:
        va, vb = row(a, k), row(b, k)
        if all(x is None for x in va + vb):
            continue
        lines.append(f"{k:26s}{na:<{w}s} " + "".join(fmt_block(x) for x in va))
        lines.append(f"{'':26s}{nb:<{w}s} " + "".join(fmt_block(x) for x in vb))
    for name, rows in ((na, a), (nb, b)):
        kl = [r.get("kl") or 0.0 for r in rows]
        lines.append(f"kl per step (x1000), {name}: " + " ".join(f"{1000 * x:.0f}" for x in kl))
    return lines


LABEL = re.compile(r"^\s*(\d+)-(\d+)\s")


def interleave(ours: Path, theirs: Path, name: str, tables: Path | None = None) -> list:
    """Rows of the same steps from two runs' text tables (rollout_check_*.txt, replay_range.txt), ours first;
    ours from `tables` if given, else from the run's folder."""
    na, nb = run_label(ours), run_label(theirs)
    w = max(len(na), len(nb))
    files = [(na, (tables or ours) / name), (nb, theirs / name)]
    lines, rows, order = [], {}, []
    for who, f in files:
        if not f.exists():
            lines.append(f"(no {f})")
            continue
        for ln in f.read_text(encoding="utf-8").splitlines():
            m = LABEL.match(ln)
            if not m:
                if ln.startswith("=="):
                    lines.append(ln)
                elif who == na or not any(x.strip() == ln.strip() for x in lines):
                    lines.append(f"{'':{w}s} {ln}")
                continue
            key = (int(m.group(1)), int(m.group(2)))
            if key not in rows:
                rows[key] = {}
                order.append(key)
            rows[key][who] = ln
    for key in sorted(order):
        for who in (na, nb):
            if who in rows[key]:
                lines.append(f"{who:<{w}s} {rows[key][who]}")
    return lines


def cmd_side(a: argparse.Namespace) -> int:
    ours, theirs = Path(a.ours), Path(a.theirs)
    tables = Path(a.tables) if a.tables else None
    for d in (ours, theirs):
        if not (d / "log.jsonl").exists():
            print(f"no {d / 'log.jsonl'}")
            return 1
    if tables and not tables.is_dir():
        print(f"no folder {tables}")
        return 1
    out = [f"Training tables of {run_label(ours)} (from {start_model(ours)}) and {run_label(theirs)} (from "
           f"{start_model(theirs)}), side by side: ours first, then theirs, on the same steps. Made by "
           f"train/rl_report.py side from both runs' log.jsonl and the tables the teammate's scripts wrote "
           f"(bench/rl/blocks.py, rollout_check_v3.py, replay_range_v3.py)"
           + (f"; our tables from {tables}." if tables else "."), "",
           "== 1. The table of bench/rl/README.md (\"First v3 run\")"]
    out += v3_lines([ours, theirs])
    out += ["", "== 2. Block means of the log (bench/rl/blocks.py's columns)"]
    out += block_lines(ours, theirs, blocks_keys(Path(a.blocks_py)))
    for i, name in enumerate(TEXT_TABLES, 3):
        out += ["", f"== {i}. {name}"] + interleave(ours, theirs, name, tables)
    text = "\n".join(out) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
        print(f"wrote {a.out} ({len(out)} lines)")
    else:
        sys.stdout.write(text)
    return 0


def cmd_out(a: argparse.Namespace) -> int:
    rc = 0
    for f in a.files:
        p = Path(f)
        if not p.exists():
            print(f"{p}: missing")
            rc = 1
            continue
        n, ids, lens, fin, bad = 0, Counter(), [], Counter(), 0
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                n += 1
                ids[r["id"]] += 1
                t = r["tokens"]
                lens.append(len(t))
                fin[r.get("finish_reason")] += 1
                if len(t) % 3 or any(not (0 <= x < AMT_MAX) for x in t):
                    bad += 1
        if not n:
            print(f"{p}: empty")
            rc = 1
            continue
        print(f"{p.name}: {n} samples, {len(ids)} ids ({sum(c > 1 for c in ids.values())} repeated); tokens per sample "
              f"median {statistics.median(lens):.0f} (min {min(lens)}, max {max(lens)}); finish {dict(fin)}; "
              f"bad token rows {bad}")
    return rc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("args")
    g.add_argument("run_dir")
    g.add_argument("ref")
    g.add_argument("--allow", nargs="*", help="settings allowed to differ (the smoke run: steps)")
    lg = sub.add_parser("log")
    lg.add_argument("run_dir")
    lg.add_argument("--ref", help="the teammate's log.jsonl of the run whose recipe this one repeats")
    lg.add_argument("--block", type=int, default=8)
    v = sub.add_parser("v3")
    v.add_argument("runs", nargs="+")
    s = sub.add_parser("side")
    s.add_argument("ours")
    s.add_argument("theirs")
    s.add_argument("--out")
    s.add_argument("--tables", help="folder of our rollout_check_*.txt and replay_range.txt (default: OURS)")
    s.add_argument("--blocks_py", default=str(BLOCKS_PY))
    o = sub.add_parser("out")
    o.add_argument("files", nargs="+")
    a = ap.parse_args(argv)
    return {"args": cmd_args, "log": cmd_log, "v3": cmd_v3, "side": cmd_side, "out": cmd_out}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
