#!/usr/bin/env python
"""一页 PPT：SFT 部分，中文版和英文版（--lang zh / en）版式相同。只放用户要的三样：
  1. loss 怎么算：用户给的例子（7 个 token，概率为示意），−ln(概率) 和平均值在这里重算核对；
  2. 数据划分：一句话（训练 / 验证 / 测试各多少、占多少）；
  3. 约束基准：docs/bench_v0/bench_v0_report.pdf 图 1 和图 4 的「前 15 秒」那一半（3,000 道题；图 4 是其中 300 道），
     用 28 的数据和同样的配色重画，字号按幻灯片放大，每张图另存 PNG（300 dpi）和 PDF（矢量）；英文版的图用英文标注。
     题数只在标题写一次（3,000 道），图里和图 4 的标题不写题数（用户 12-07 要求）。

做法和 scripts/38_dataset_slide.py 一样：本机没有 python-pptx / pptxgenjs，用 38 的标准库 OOXML 工具写一页 16:9，
再把两张图作为图片放进去。数都从项目文件里读：数据划分 = 37 的 collect()，图 = 28 的 load() / by_k() / pk()。
正文不用内部代号：原模型 = base，SFT 模型 = sft_v0（sft_v0_r10 ep3），碰运气 = 28 的 chance。

  python scripts/39_sft_slide.py              # 中文，默认 --out docs/sft_summary/sft_slide.pptx（图 sft_slide_fig1/2.png/.pdf）
  python scripts/39_sft_slide.py --lang en    # 英文，默认 --out docs/sft_summary/sft_slide_en.pptx（图 sft_slide_en_fig1/2.png/.pdf）
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import math
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, stem: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D38 = _load("dataset_slide", "38_dataset_slide")   # OOXML helpers and colours; D38.R = 37 (collect, check)
B28 = _load("bench_v0_report", "28_bench_v0_report")  # the benchmark report's numbers, fonts and colours
check, emu = D38.check, D38.emu
Slide, para, run = D38.Slide, D38.para, D38.run
INK, INK2, NAVY, CARD, CODE = D38.INK, D38.INK2, D38.NAVY, D38.CARD, D38.CODE
BLUE_BG, BLUE_INK, ORANGE_BG, ORANGE_INK = D38.BLUE_BG, D38.BLUE_INK, D38.ORANGE_BG, D38.ORANGE_INK
plt, Patch, Line2D = B28.plt, B28.Patch, B28.Line2D
(BASE, _, C_BASE), (SFT, _, C_SFT) = B28.MODELS
FINK, FINK2, FGRID = B28.INK, B28.INK2, "#e1e0d9"
VIEW = "_w15"  # the first 15 seconds

# the user's example: the probability the model gives each answer token (illustrative)
PROBS = (0.99, 0.95, 0.90, 0.98, 0.97, 0.50, 0.80)
SLOW = 5  # the token the model is unsure about (0.50), highlighted

# figure sizes in inches = their size on the slide, so the font sizes below are the sizes on the slide
FIG1_W, FIG1_H, FIG2_W, FIG2_H = 6.98, 1.85, 6.98, 1.85

TEXT = {
    "zh": {
        "title": "SFT：训练和约束基准结果",
        "loss_head": "loss 怎么算",
        "rule": ("loss 衡量模型有多「确定」标准答案：对答案里每个 token 取 ", "−ln(模型给它的概率)", "，再求平均。"),
        "example": "例：提示「钢琴 C4 四分音符，E4 四分音符」",
        "cols": ("标准答案", "概率", "−ln(概率)"),
        "tokens": ("起音 0.0", "时值 0.5", "钢琴·C4", "起音 0.5", "时值 0.5", "钢琴·E4", "结束"),
        "mean": "这条样本的 loss = 7 个数的平均 ≈ {mean:.2f}",
        "note": "概率越接近 1，loss 越接近 0；表中概率为示意",
        "bench_head": "约束基准：只看前 15 秒，测了 {n:,} 道题",
        "fig1_title": ("所有约束都做到的比例：", "{base} {b:.1f}% → {sft} {s:.1f}%"),
        "fig1_names": ("原模型", "SFT 模型"),
        "fig2_title": ("每道题写 {k} 段，至少一段全过：", "{b:.1f}% → {s:.1f}%"),
        "fig1_alt": "所有约束都做到的比例，按约束条数分组，前 15 秒，原模型和 SFT 模型，黑线为碰运气",
        "fig2_alt": "每道题写 k 段、至少一段全过的比例，前 15 秒，虚线为碰运气",
        "data": ("数据：", "共 {tot:,} 条，按 MIDI 文件划分 —— 训练 ", "（{tr:,} 条）、验证 ", "（{va:,} 条）、测试 ",
                 "（{te:,} 条）"),
        # the figures
        "font": None,  # the report's font (PingFang SC, set by 26)
        "models": ("原模型", "SFT 模型"),
        "chance": "碰运气：同一段音乐，换成同组合别的题的约束",
        "group": lambda k: "全部" if k is None else f"{k} 条约束",
        "solid": "实线：实际",
        "dashed": "虚线：碰运气",
        "end_chance": "{m}碰运气 {v:.1f}%",
        "xlabel": "每道题写几段（k）",
    },
    "en": {
        "title": "SFT: training and constraint benchmark results",
        "loss_head": "How the loss works",
        "rule": ("Loss: how sure the model is of each correct token, i.e. ", "−ln(probability)", ", averaged."),
        "example": "Example prompt: \"piano C4 quarter, E4 quarter\"",
        "cols": ("Correct token", "Prob.", "−ln(prob.)"),
        "tokens": ("onset 0.0", "duration 0.5", "piano C4", "onset 0.5", "duration 0.5", "piano E4", "end"),
        "mean": "Loss of this example = mean of the 7 ≈ {mean:.2f}",
        "note": "Prob. 1 → loss 0. Probabilities are illustrative.",
        "bench_head": "Constraint benchmark: first 15 s, {n:,} prompts",
        "fig1_title": ("All constraints met: ", "{base} {b:.1f}% → {sft} {s:.1f}%"),
        "fig1_names": ("base", "SFT"),
        "fig2_title": ("At least 1 of {k} samples meets all: ", "{b:.1f}% → {s:.1f}%"),
        "fig1_alt": "All constraints met by the number of constraints, first 15 s, base and SFT model, black ticks = chance",
        "fig2_alt": "Share of prompts with at least one of k samples meeting all constraints, first 15 s, dashed = chance",
        "data": ("Data: ", "{tot:,} examples, split by MIDI file — train ", " ({tr:,}), validation ", " ({va:,}), test ",
                 " ({te:,})"),
        "font": "Arial",
        "models": ("Base model", "SFT model"),
        "chance": "Chance: same music, another prompt's constraints",
        "group": lambda k: "All" if k is None else f"{k} constraint" + ("s" if k > 1 else ""),
        "solid": "Solid: actual",
        "dashed": "Dashed: chance",
        "end_chance": "{m}, chance {v:.1f}%",
        "xlabel": "Samples per prompt (k)",
    },
}


# --------------------------------------------------------------------------- numbers

def collect() -> dict:
    D = D38.R.collect()
    X = D["x"]
    sft = X["sft"]
    test = sft["l1_test_rest"]["n"]["test"] + sft["mt_test_rest"]["n"]["test"]
    split = (X["train_total"], X["val_total"], test)
    check(X["train_total"] == sum(sft[k]["n"]["train"] for k in ("l1_v0_rest", "mt_v0_rest", "replay_r10")),
          "训练合计 = 单轨 + 多轨 + 原任务")

    R = B28.load(ROOT / "runs/bench_v0", ROOT, ROOT / "runs/bench_v0_passk")
    K = B28.by_k(R, VIEW)
    check(K[0]["k"] is None and K[0]["n"] == 3000, "3,000 道题")
    check(K[0]["sft"] > K[0]["base"] and K[0]["lo"] > 0, "前 15 秒 SFT 更高，配对区间不含 0")
    check(R["passk"] is not None, "有 pass@k 的数据")
    P = B28.pk(R)
    check(P["items"] == 300, "pass@k 是其中 300 道题")
    n = P["ks"][-1]
    check(P["curve"][SFT, VIEW][-1] > P["curve"][BASE, VIEW][-1], f"写 {n} 段：SFT 更高")

    losses = [-math.log(p) for p in PROBS]
    mean = sum(losses) / len(losses)
    check(abs(round(mean, 2) - 0.16) < 1e-9, "例子的平均 loss ≈ 0.16")
    return {"split": split, "K": K, "P": P, "n": n, "losses": losses, "mean": mean}


# --------------------------------------------------------------------------- the two figures

def fig_font(T: dict):
    return plt.rc_context({"font.family": [T["font"]]}) if T["font"] else contextlib.nullcontext()


def save(fig, path: Path):
    """PNG (300 dpi, for the slide) and a vector PDF with the same name; fonts embedded as TrueType (26 sets
    pdf.fonttype 42)."""
    fig.savefig(path, dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def fig_all_pass(K: list[dict], path: Path, T: dict):
    """Figure 1 of the report, the first-15-seconds half: all constraints met, by the number of constraints,
    original model and SFT model, a black tick at each bar's chance level."""
    with fig_font(T):
        fig = plt.figure(figsize=(FIG1_W, FIG1_H))
        ax = fig.add_axes([0.01, 0.17, 0.98, 0.65])
        bw = 0.36
        ymax = max(max(g["base"], g["sft"], g["cb"], g["cs"]) for g in K) * 1.25
        for i, g in enumerate(K):
            for j, (m, ck, col) in enumerate(((BASE, "cb", C_BASE), (SFT, "cs", C_SFT))):
                x = i + (j - 0.5) * bw
                ax.bar(x, g[m], width=bw, color=col, edgecolor="white", linewidth=1.0, zorder=2)
                ax.plot([x - bw / 2, x + bw / 2], [g[ck]] * 2, color=FINK, lw=2.0, solid_capstyle="butt", zorder=3)
                ax.text(x, max(g[m], g[ck]) + ymax * 0.03, f"{g[m]:.1f}%", ha="center", va="bottom", fontsize=10.5,
                        color=FINK)
        ax.set_xticks(range(len(K)))
        ax.set_xticklabels([T['group'](g['k']) for g in K], fontsize=11, color=FINK)
        ax.tick_params(axis="x", length=0, pad=5)
        ax.set_xlim(-0.6, len(K) - 0.4)
        ax.set_ylim(0, ymax)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        fig.legend(handles=[Patch(facecolor=C_BASE, label=T["models"][0]), Patch(facecolor=C_SFT, label=T["models"][1]),
                            Line2D([], [], color=FINK, lw=2.0, label=T["chance"])],
                   loc="upper left", bbox_to_anchor=(0.005, 1.0), ncol=3, frameon=False, fontsize=10.5,
                   handlelength=1.3, handletextpad=0.5, columnspacing=1.4)
        save(fig, path)


def fig_passk(P: dict, path: Path, T: dict):
    """Figure 4 of the report, the first-15-seconds half: write k samples per item, the share of items with at least
    one sample that meets all constraints; dashed = chance."""
    with fig_font(T):
        fig = plt.figure(figsize=(FIG2_W, FIG2_H))
        ax = fig.add_axes([0.075, 0.26, 0.6, 0.58])
        ks, xs = P["ks"], list(range(len(P["ks"])))
        ymax = max(max(P[w][m, VIEW]) for w in ("curve", "chance") for m in (BASE, SFT)) * 1.12
        ends, labels = [], []
        for (m, _, col), lab in zip(B28.MODELS, T["models"]):
            ax.plot(xs, P["chance"][m, VIEW], color=col, lw=1.6, ls=(0, (3, 2)), zorder=2)
            ax.plot(xs, P["curve"][m, VIEW], color=col, lw=2.2, marker="o", ms=5.5, mec="white", mew=1.0, zorder=3)
            ends += [P["curve"][m, VIEW][-1], P["chance"][m, VIEW][-1]]
            labels += [(f"{lab} {P['curve'][m, VIEW][-1]:.1f}%", FINK),
                       (T["end_chance"].format(m=lab, v=P["chance"][m, VIEW][-1]), FINK2)]
        for y, yl, (txt, ink) in zip(ends, B28.spread(ends, ymax * 0.2, ymax * 0.02, ymax * 0.98), labels):
            ax.annotate(txt, (xs[-1], y), xytext=(xs[-1] + 0.35, yl), textcoords="data", ha="left", va="center",
                        fontsize=10.5, color=ink, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="#898781", lw=0.7, shrinkA=0, shrinkB=4))
        ax.set_xticks(xs, [str(k) for k in ks])
        ax.tick_params(axis="both", labelsize=10.5, labelcolor=FINK, length=0)
        ax.set_xlabel(T["xlabel"], fontsize=10.5, color=FINK2, labelpad=3)
        ax.set_xlim(-0.25, xs[-1] + 0.25)
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_formatter(B28.PCT)
        ax.yaxis.set_major_locator(B28.MaxNLocator(3))
        ax.grid(axis="y", color=FGRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        fig.legend(handles=[Line2D([], [], color=FINK2, lw=2.2, marker="o", ms=5, label=T["solid"]),
                            Line2D([], [], color=FINK2, lw=1.6, ls=(0, (3, 2)), label=T["dashed"])],
                   loc="upper left", bbox_to_anchor=(0.005, 1.0), ncol=2, frameon=False, fontsize=10.5,
                   handlelength=2.2, handletextpad=0.5, columnspacing=1.6)
        save(fig, path)


# --------------------------------------------------------------------------- the slide

def picture(s: Slide, name: str, rid: str, x: float, y: float, w: float, h: float, alt: str):
    sid = s._id()
    s.items.append(
        f'<p:pic><p:nvPicPr><p:cNvPr id="{sid}" name="{escape(name)}" descr="{escape(alt)}"/>'
        '<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')


def cell(s: Slide, name: str, x: float, y: float, w: float, h: float, text: str, size: float, color: str = INK,
         bold: bool = False, align: str = "l"):
    s.shape(name, x, y, w, h, [para([run(text, size, color, bold=bold)], size, align=align)],
            anchor="ctr", inset=(0.08, 0, 0.08, 0))


def build(D: dict, lang: str) -> str:
    D38._lang = lang  # run() / para() read it
    T = TEXT[lang]
    s = Slide()
    s.text("Title", 0.5, 0.36, 12.33, 0.62, [para([run(T["title"], 32, INK, bold=True)], 32)])

    # left: how the loss is computed
    lx, ly, lw, lh = 0.5, 1.2, 4.75, 5.1
    s.shape("Loss card", lx, ly, lw, lh, prst="roundRect", fill=CARD, radius=3000)
    x, w = lx + 0.2, lw - 0.4
    s.text("Loss head", x, ly + 0.14, w, 0.4, [para([run(T["loss_head"], 20, NAVY, bold=True)], 20)])
    a, b, c = T["rule"]
    s.text("Loss rule", x, ly + 0.6, w, 0.64, [para([run(a, 14, INK), run(b, 14, INK, bold=True), run(c, 14, INK)],
                                                    14, line=1.05)])
    s.text("Loss example label", x, ly + 1.3, w, 0.28, [para([run(T["example"], 12, INK2)], 12)])
    cw = (1.85, 1.1, 1.4)
    cx = [x + sum(cw[:k]) for k in range(len(cw))]
    ty, rh = ly + 1.64, 0.33
    s.shape("Loss table head", x, ty, w, rh, prst="rect", fill=CODE)
    for k, col in enumerate(T["cols"]):
        cell(s, "Loss head cell", cx[k], ty, cw[k], rh, col, 12, INK2, bold=True, align="l" if k == 0 else "r")
    for r_, (tok, p, l) in enumerate(zip(T["tokens"], PROBS, D["losses"])):
        y = ty + rh * (r_ + 1)
        slow = r_ == SLOW
        s.shape("Loss row", x, y, w, rh, prst="rect", fill=ORANGE_BG if slow else "FFFFFF")
        ink = ORANGE_INK if slow else INK
        cell(s, "Loss token", cx[0], y, cw[0], rh, tok, 13, ink, bold=slow)
        cell(s, "Loss prob", cx[1], y, cw[1], rh, f"{p:.2f}", 13, ink, bold=slow, align="r")
        cell(s, "Loss value", cx[2], y, cw[2], rh, f"{l:.2f}", 13, ink, bold=slow, align="r")
    y = ty + rh * 8 + 0.12
    s.text("Loss mean", x, y, w, 0.34, [para([run(T["mean"].format(mean=D["mean"]), 14, INK, bold=True)], 14)])
    s.text("Loss note", x, y + 0.36, w, 0.28, [para([run(T["note"], 12, INK2)], 12)])

    # right: the benchmark, first 15 seconds (two figures of the report)
    rx, rw = 5.45, 7.38
    s.shape("Bench card", rx, ly, rw, lh, prst="roundRect", fill=CARD, radius=3000)
    x, w = rx + 0.2, rw - 0.4
    K, P, n = D["K"], D["P"], D["n"]
    s.text("Bench head", x, ly + 0.14, w, 0.4,
           [para([run(T["bench_head"].format(n=K[0]["n"]), 20, NAVY, bold=True)], 20)])
    t1, t2 = T["fig1_title"]
    nb, ns = T["fig1_names"]
    s.text("Fig 1 title", x, ly + 0.62, w, 0.3, [para([
        run(t1, 14, INK, bold=True),
        run(t2.format(base=nb, sft=ns, b=K[0]["base"], s=K[0]["sft"]), 14, BLUE_INK, bold=True)], 14)])
    picture(s, "Figure 1, first 15 s", "rId2", x, ly + 0.95, FIG1_W, FIG1_H, T["fig1_alt"])
    pb, pf = P["curve"][BASE, VIEW][-1], P["curve"][SFT, VIEW][-1]
    u1, u2 = T["fig2_title"]
    s.text("Fig 2 title", x, ly + 2.9, w, 0.3, [para([
        run(u1.format(k=n), 14, INK, bold=True),
        run(u2.format(b=pb, s=pf), 14, BLUE_INK, bold=True)], 14)])
    picture(s, "Figure 4, first 15 s", "rId3", x, ly + 3.22, FIG2_W, FIG2_H, T["fig2_alt"])

    # bottom: the data, one sentence
    tr, va, te = D["split"]
    tot = tr + va + te
    pc = [f"{100 * v / tot:.1f}%" for v in (tr, va, te)]
    head, d0, d1, d2, d3 = T["data"]
    v = {"tot": tot, "tr": tr, "va": va, "te": te}
    s.shape("Data", 0.5, 6.45, 12.33, 0.52, [para([
        run(head, 14, BLUE_INK, bold=True), run(d0.format(**v), 14, INK),
        run(pc[0], 14, INK, bold=True), run(d1.format(**v), 14, INK),
        run(pc[1], 14, INK, bold=True), run(d2.format(**v), 14, INK),
        run(pc[2], 14, INK, bold=True), run(d3.format(**v), 14, INK)], 14)],
        prst="roundRect", fill=BLUE_BG, radius=12000, anchor="ctr", inset=(0.2, 0.03, 0.2, 0.03))
    return s.xml()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=sorted(TEXT), default="zh")
    ap.add_argument("--out", help="default docs/sft_summary/sft_slide.pptx (zh) or sft_slide_en.pptx (en)")
    a = ap.parse_args(argv)
    out = Path(a.out or f"docs/sft_summary/sft_slide{'' if a.lang == 'zh' else '_' + a.lang}.pptx")
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    T = TEXT[a.lang]
    D = collect()
    figs = (out.with_name(out.stem + "_fig1.png"), out.with_name(out.stem + "_fig2.png"))
    fig_all_pass(D["K"], figs[0], T)
    fig_passk(D["P"], figs[1], T)
    parts = D38.package(build(D, a.lang), T["title"])
    png = '<Default Extension="png" ContentType="image/png"/>'
    parts["[Content_Types].xml"] = parts["[Content_Types].xml"].replace('<Default Extension="xml"',
                                                                        png + '<Default Extension="xml"')
    rt = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    parts["ppt/slides/_rels/slide1.xml.rels"] = parts["ppt/slides/_rels/slide1.xml.rels"].replace(
        "</Relationships>", "".join(f'<Relationship Id="rId{i + 2}" Type="{rt}/image" Target="../media/image{i + 1}.png"/>'
                                    for i in range(len(figs))) + "</Relationships>")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["[Content_Types].xml"] + [k for k in parts if k != "[Content_Types].xml"]:
            z.writestr(name, parts[name])
        for i, p in enumerate(figs):
            z.write(p, f"ppt/media/image{i + 1}.png")
    import xml.dom.minidom  # every XML part parses
    with zipfile.ZipFile(out) as z:
        for name in z.namelist():
            if name.endswith((".xml", ".rels")):
                xml.dom.minidom.parseString(z.read(name))
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"[39] {shown}: 1 slide ({a.lang}), {len(parts)} parts + {len(figs)} pictures, all well-formed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
