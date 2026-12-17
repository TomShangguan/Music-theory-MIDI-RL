"""How much OSCAR our account has used: GPU-hours by purpose and by GPU model.

    python scripts/42_oscar_usage.py --fetch --user <brown-user>   # pull job records again over the shared SSH connection
    python scripts/42_oscar_usage.py             # summarize runs/oscar_usage/{sacct,nodes}.psv -> usage.md

--fetch needs the shared connection the user opens in the Terminal (ControlPath ~/.ssh/cm-%r@%h-%p).
--user is the OSCAR login (default: $OSCAR_USER).
Without it, run these two on OSCAR and save the output under runs/oscar_usage/:
    sacct -u <brown-user> -S 2026-09-01 -E now -X -P -n \
          --format=JobID,JobName%40,Partition,AllocTRES%80,ElapsedRaw,State,Start,End,NodeList,Submit > sacct.psv
    sinfo -N -h -n <the gpu nodes in sacct.psv> -o '%N|%G|%f' | sort -u > nodes.psv
Only our account: the teammate's jobs (their RL runs, the Constraint SFT model) run under their own login.
A job still running counts its time so far.
"""
import argparse
import collections
import datetime as dt
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "oscar_usage"
HOST = "ssh.ccv.brown.edu"
FIELDS = "JobID,JobName%40,Partition,AllocTRES%80,ElapsedRaw,State,Start,End,NodeList,Submit"
GPU_NAME = {"l40s": "L40S 48GB", "nvidia_a40": "A40 48GB", "nvidia_rtx_a6000": "A6000 48GB",
            "nvidia_rtx_a5000": "A5000 24GB", "a5500": "A5500 24GB", "nvidia_geforce_rtx_3090": "RTX 3090 24GB"}
# What each job was for, by job name (train/jobs/*.sbatch, train/jobs/rl_*.sh set these names).
PURPOSES = [
    ("SFT training", lambda n: n.startswith(("l1_", "mt_", "sft_", "s5d_", "s1_smoke"))),
    ("SFT val/test generation", lambda n: n.startswith(("ev", "te_", "dg_", "baseline", "s1_original"))),
    ("benchmark generation", lambda n: n.startswith(("bench_", "pk_", "smk_gen", "bst", "brl", "v3_", "seed_gen"))),
    ("RL training (v3, final)", lambda n: n == "rl_v3_sftv0"),
    ("RL training (v2 recipe, dropped)", lambda n: n in ("rl_smk", "rl_sftv0")),
    ("LoRA merge", lambda n: n == "merge_sft"),
]
KEY_JOBS = {"9415152": "sft_v0 (3 epochs, 1,383 steps)", "10094601": "RL v3 steps 1-215",
            "10111353": "RL v3 steps 216-400", "10094600": "benchmark v3, SFT model (15,000 prompts)",
            "10100181": "benchmark v3, RL step 200 (+ merge)", "10111430": "benchmark v3, RL step 390 (+ merge)",
            "10133487": "benchmark v3, base model", "10186416": "full-data SFT, 1,383 steps",
            "10186415": "full-data SFT, 1 epoch (10,486 steps)"}


def fetch(user):
    OUT.mkdir(parents=True, exist_ok=True)
    SSH = ["ssh", "-o", "ControlPath=~/.ssh/cm-%r@%h-%p", "-o", "ControlMaster=no", "-o", "BatchMode=yes",
           f"{user}@{HOST}"]
    cmd = f"sacct -u {user} -S 2026-09-01 -E now -X -P -n --format={FIELDS}"
    sacct = subprocess.run(SSH + [cmd], capture_output=True, text=True, check=True).stdout
    (OUT / "sacct.psv").write_text(sacct)
    nodes = sorted({r.split("|")[8] for r in sacct.splitlines() if r.split("|")[8].startswith("gpu")})
    cmd = f"sinfo -N -h -n {','.join(nodes)} -o '%N|%G|%f' | sort -u"
    (OUT / "nodes.psv").write_text(subprocess.run(SSH + [cmd], capture_output=True, text=True, check=True).stdout)
    print(f"[42] fetched {len(sacct.splitlines())} jobs, {len(nodes)} GPU nodes")


def purpose(name, partition):
    if partition == "batch":
        return "CPU only (data building, scoring)"
    for p, test in PURPOSES:
        if test(name):
            return p
    raise SystemExit(f"[42] no purpose for job name {name!r}: add it to PURPOSES")


def summarize(user=None):
    rows = [r.split("|") for r in (OUT / "sacct.psv").read_text().splitlines() if r.strip()]
    gpu = {}
    for line in (OUT / "nodes.psv").read_text().splitlines():
        node, gres, _ = line.split("|")
        gpu[node] = GPU_NAME[gres.split(":")[1]]
    by_p, by_gpu, cores, n_jobs = (collections.defaultdict(float), collections.defaultdict(float),
                                   collections.defaultdict(float), collections.Counter())
    odd, key = [], []
    for jid, name, part, tres, el, state, start, end, node, _ in rows:
        hours = int(el) / 3600
        alloc = dict(x.split("=", 1) for x in tres.split(","))
        n_gpu, n_cpu = int(alloc.get("gres/gpu", 0)), int(alloc["cpu"])
        p = purpose(name, part)
        n_jobs[p] += 1
        by_p[p] += hours * n_gpu
        cores[p] += hours * n_cpu
        if n_gpu:
            by_gpu[gpu[node]] += hours * n_gpu
        if state != "COMPLETED":
            odd.append(f"{jid} {name} {state} {hours:.2f} h")
        if jid in KEY_JOBS:
            key.append((start, f"| {KEY_JOBS[jid]} | {hours:.2f} | 1× {gpu[node]} | {start[:10]} |"
                        + (" still running |" if state == "RUNNING" else " |")))
    total = sum(by_p.values())
    first = min(r[6] for r in rows)[:10]
    L = [f"# OSCAR use{f', account {user}' if user else ''} ({first} to {dt.date.today()})", "",
         f"{len(rows)} jobs, every GPU job on 1 GPU. **{total:.1f} GPU-hours**; "
         f"CPU-only jobs {cores['CPU only (data building, scoring)']:.1f} core-hours. "
         "The teammate's jobs (their own login) are not included.", "",
         "| purpose | GPU-hours | jobs |", "|---|---:|---:|"]
    for p in sorted(n_jobs, key=lambda p: (-by_p[p], p)):
        L.append(f"| {p} | {by_p[p]:.1f} | {n_jobs[p]} |")
    L += ["", "| GPU | GPU-hours |", "|---|---:|"]
    L += [f"| {g} | {h:.1f} |" for g, h in sorted(by_gpu.items(), key=lambda x: -x[1])]
    L += ["", "| main run | hours | GPU | date | |", "|---|---:|---|---|---|"] + [k for _, k in sorted(key)]
    L += ["", "Not completed: " + ("; ".join(odd) if odd else "none")]
    (OUT / "usage.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true", help="pull sacct/sinfo over the shared SSH connection first")
    ap.add_argument("--user", default=os.environ.get("OSCAR_USER"), help="OSCAR login (default: $OSCAR_USER)")
    a = ap.parse_args()
    if a.fetch:
        if not a.user:
            ap.error("--fetch needs --user <brown-user> (or OSCAR_USER)")
        fetch(a.user)
    summarize(a.user)
