"""Every OSCAR run of ours in one table with how long it ran, for the presentation's compute resources.

    python scripts/42_oscar_usage.py --fetch --user <brown-user>   # refresh runs/oscar_usage/{sacct,nodes}.psv first
    python scripts/45_compute_table.py            # -> docs/compute/compute_table.{csv,md}

Each job in sacct (our account only; the teammate's jobs run under their own login) goes to one row by its job name;
a name no row knows stops the script. Hours are the jobs' elapsed times added up. Every GPU job had one GPU, so on
GPU rows hours = GPU-hours, split into training and generation / evaluation. A job still running counts its time
so far. Failed jobs count too (they held the GPU or CPUs).
"""
import csv
import datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USAGE = ROOT / "runs" / "oscar_usage"
OUT = ROOT / "docs" / "compute"
GPU = {"l40s": "L40S", "nvidia_a40": "A40", "nvidia_rtx_a6000": "A6000", "nvidia_rtx_a5000": "A5000",
       "a5500": "A5500", "nvidia_geforce_rtx_3090": "RTX 3090"}
TRAIN = {"s1_smoke", "s5d_mix", "s5d_parity", "l1_full", "l1_q90", "l1_full_shuf", "l1_mido", "mt_full", "mt_shared",
         "mt_mido_shared", "mt_shared_e7", "mt_mido_shared_e7", "sft_v0_r10", "sft_v0_r20", "rl_smk", "rl_sftv0",
         "rl_v3_sftv0", "sft_all_r10", "sft_all_s1383_r10"}
# (stage, run, what it is, job names)
ROWS = [
    ("准备", "冒烟测试", "训练和生成脚本的冒烟测试（含 1 次失败）", {"s1_smoke", "s5d_mix", "s5d_parity"}),
    ("原模型", "baseline", "原模型（不微调）：原版检查，验证集、测试集上生成", {"s1_original", "baseline", "te_base"}),
    ("SFT 写法和数据量对比", "l1_full", "单声部，全部 14,312 条，3 epoch", {"l1_full", "ev_l1_full"}),
    ("SFT 写法和数据量对比", "l1_q90", "单声部，只用切得整齐的 9,098 条", {"l1_q90", "ev_l1_q90"}),
    ("SFT 写法和数据量对比", "l1_full_shuf", "单声部，全部数据，打乱顺序", {"l1_full_shuf", "ev_l1_full_shuf"}),
    ("SFT 写法和数据量对比", "l1_mido", "单声部，mido 写法", {"l1_mido", "ev_l1_mido"}),
    ("SFT 写法和数据量对比", "mt_full", "多声部，全部 12,232 条，3 epoch", {"mt_full", "ev_mt_full"}),
    ("SFT 写法和数据量对比", "mt_shared", "多声部，共有的 5,023 条，小节写法", {"mt_shared", "ev_mt_shared"}),
    ("SFT 写法和数据量对比", "mt_mido_shared", "多声部，共有的 5,023 条，mido 写法", {"mt_mido_shared", "ev_mt_mido_shared"}),
    ("SFT 写法和数据量对比", "mt_shared_e7", "同 mt_shared，7 epoch", {"mt_shared_e7", "ev_mt_shared_e7"}),
    ("SFT 写法和数据量对比", "mt_mido_shared_e7", "同 mt_mido_shared，7 epoch", {"mt_mido_shared_e7", "ev_mt_mido_shared_e7"}),
    ("SFT 写法和数据量对比", "测试集（参照）", "l1_full_shuf、mt_full 在测试集上生成", {"te_ref"}),
    ("SFT 模型", "sft_v0_r10", "SFT 模型：单声部 + 多声部 + 10% 原任务数据，3 epoch（1,383 步）；验证集、测试集上生成",
     {"sft_v0_r10", "ev3_r10", "ev12_r10", "te_sft"}),
    ("SFT 模型", "sft_v0_r20", "同上，原任务数据占 20%", {"sft_v0_r20", "ev3_r20", "ev12_r20"}),
    ("SFT 模型", "退化检查", "只给风格描述的 200 题：原模型和 4 个 SFT 模型", {"dg_base_l1", "dg_mt", "dg_s5d"}),
    ("约束基准 v0", "3,000 题", "原模型、SFT 模型各 3,000 题", {"bench_base", "bench_sft"}),
    ("约束基准 v0", "pass@k", "300 题 × 16 个样本，原模型、SFT 模型", {"pk_base", "pk_sft"}),
    ("约束基准 v0", "按长度打分", "3,000 题按长度打分", {"bench_bylen"}),
    ("RL 准备", "合并 SFT 模型", "合并 LoRA、vLLM 冒烟（v2、v3 共用）", {"merge_sft", "smk_gen"}),
    ("RL（v2 配方，作废）", "v2 基准起点", "SFT 模型，15,000 题（分两片）", {"bst0", "bst1"}),
    ("RL（v2 配方，作废）", "RL 训练", "冒烟 3 步，第 1–46 步，续到第 200 步", {"rl_smk", "rl_sftv0"}),
    ("RL（v2 配方，作废）", "v2 基准第 40 步", "RL 第 40 步，15,000 题（分两片）", {"brl0", "brl1"}),
    ("RL（v3，最终）", "RL 训练", "v3 配方，400 步（两个作业接着跑）", {"rl_v3_sftv0"}),
    ("RL（v3，最终）", "v3 基准", "原模型、SFT 模型、RL 第 200 / 390 步各 15,000 题（RL 两步含合并）",
     {"v3_start", "v3_rl200", "v3_rl390", "v3_orig"}),
    ("RL（v3，最终）", "训练统计表", "训练过程的统计表", {"rl_v3_tables"}),
    ("开头小节测试", "生成", "原模型、SFT 模型、RL 第 200 / 390 步各 6,030 条", {"seed_gen"}),
    ("开头小节测试", "打分", "打分和重复检查", {"seed_score", "seed_repeat"}),
    ("全量数据 SFT", "构建数据", "全量数据（11 万个文件）切片段、写成训练样本（含 1 次失败）、查重",
     {"build_v0chk", "build_all", "dups"}),
    ("全量数据 SFT", "sft_all_r10", "全量数据 1 epoch（10,486 步）；验证集、测试集上生成", {"sft_all_r10", "ev_all", "te_all"}),
    ("全量数据 SFT", "sft_all_s1383_r10", "全量数据只训 1,383 步（计算量同 SFT 模型）；验证集、测试集上生成",
     {"sft_all_s1383_r10", "ev_s1383", "te_s1383"}),
    ("全量数据 SFT", "打分", "1,383 步那个的打分（含 1 次失败）", {"sc_s1383"}),
]


def hours(x: float) -> str:
    return "—" if x == 0 else f"{x:.2f}"


def main():
    gpu_of = {}
    for line in (USAGE / "nodes.psv").read_text().splitlines():
        node, gres, _ = line.split("|")
        gpu_of[node] = GPU[gres.split(":")[1]]
    jobs = [r.split("|") for r in (USAGE / "sacct.psv").read_text().splitlines() if r.strip()]
    row_of = {}
    for i, (*_, names) in enumerate(ROWS):
        for n in names:
            assert n not in row_of, n
            row_of[n] = i
    agg = [{"n": 0, "train": 0.0, "gen": 0.0, "cpu": 0.0, "gpus": [], "cores": set(), "running": 0} for _ in ROWS]
    for jid, name, part, tres, el, state, start, end, node, _ in jobs:
        if name not in row_of:
            raise SystemExit(f"[45] job {jid} {name!r} has no row: add it to ROWS")
        a = agg[row_of[name]]
        h = int(el) / 3600
        alloc = dict(x.split("=", 1) for x in tres.split(","))
        a["n"] += 1
        a["running"] += state == "RUNNING"
        if int(alloc.get("gres/gpu", 0)):
            a["train" if name in TRAIN else "gen"] += h
            if gpu_of[node] not in a["gpus"]:
                a["gpus"].append(gpu_of[node])
        else:
            a["cpu"] += h
            a["cores"].add(int(alloc["cpu"]))
    head = ["阶段", "run", "做什么", "资源", "作业数", "训练（GPU 小时）", "生成和评测（GPU 小时）", "合计（小时）"]
    table = []
    for (stage, run, what, _), a in zip(ROWS, agg):
        if a["n"] == 0:
            raise SystemExit(f"[45] row {run} has no job")
        if a["cpu"]:
            c = sorted(a["cores"])
            res = f"CPU {c[0]} 核" if len(c) == 1 else f"CPU {c[0]}–{c[-1]} 核"
            tr, ge, tot = "—", "—", hours(a["cpu"])
        else:
            res = "1× " + " / ".join(a["gpus"])
            tr, ge, tot = hours(a["train"]), hours(a["gen"]), hours(a["train"] + a["gen"])
        table.append([stage, run, what + ("（还在跑，算到现在）" if a["running"] else ""), res, a["n"], tr, ge, tot])
    t_train = sum(a["train"] for a in agg)
    t_gen = sum(a["gen"] for a in agg)
    t_cpu_core = 0.0
    for jid, name, part, tres, el, *_ in jobs:
        alloc = dict(x.split("=", 1) for x in tres.split(","))
        if not int(alloc.get("gres/gpu", 0)):
            t_cpu_core += int(el) / 3600 * int(alloc["cpu"])
    first = min(j[6] for j in jobs)[:10]
    table.append(["合计", "", f"{first} 至 {dt.date.today()}，我们的账号；GPU 作业每个 1 张卡", "", len(jobs),
                  f"{t_train:.2f}", f"{t_gen:.2f}", f"GPU {t_train + t_gen:.2f}"])
    table.append(["", "", "只用 CPU 的作业", "", sum(a["n"] for a in agg if a["cpu"]), "", "",
                  f"CPU {t_cpu_core:.0f} 核小时"])
    table.append(["", "", "显存：L40S、A40、A6000 48 GB；A5000、A5500、RTX 3090 24 GB", "", "", "", "", ""])
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "compute_table.csv", "w", newline="", encoding="utf-8-sig") as fh:
        csv.writer(fh).writerows([head] + table)
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * 4 + "---:|" * 4]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in table]
    (OUT / "compute_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
