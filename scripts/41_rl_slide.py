#!/usr/bin/env python
"""一页 PPT：RL 的结果（用户 12-07 要的：根据 RL 报告写一页，不讲怎么训，只展示结果），中文版和英文版（--lang zh / en）
版式相同。

内容只取 docs/rl_v3/rl_v3_report.pdf 里截在 20 秒的结果，数都由 train/rl_v3_report.py 的 collect() 算（和报告同一份）：
  图 1（左）= 报告图 3：所有约束都做到的比例，按约束条数分组；
  图 2（右）= 报告图 2 的两格：调、音域各自的满足率（带这项约束的题里）；
  两张图分开画（用户 12-07：「分两张图」），各存 PNG（300 dpi）和 PDF（矢量）；图例只在图 1（用户：「fig2上面就不用带
  legend了」，两张图在幻灯片上并排，共用图 1 的图例）；两张图一样高、纵轴比例相同、柱子一样宽（图 2 上方图例的位置留空），
  并排放在幻灯片上和原来一张图时看起来一样；
  底部一句代价 = 报告图 7 左（上下限都给时受限声部的音高跨度中位数，和要求的宽度中位数）和带鼓的输出比例。
三个模型：原模型、SFT 模型、RL 模型（= 报告里的「RL 第 390 步」，报告测过的两个检查点里靠后的那个；第 200 步不放）。
黑线 = 报告的随机水平（这里叫「碰运气」，同 SFT 那页）。不写题数（用户 12-07：「不要写多少题，没必要」），不写训练过程。
柱子上的数带 %（用户 12-07 要的）：一组三根柱子之间留一点空，label_room() 核对每个数不碰别的数、不压到别的柱子，
数和柱子都不碰图例，图例不出图。
版式、字号、配色同 scripts/39_sft_slide.py：原模型橙、SFT 模型蓝（和 SFT 那页一致），RL 模型绿（26 的 AQUA）；
三色过了 dataviz 的配色检查（绿色对白底 2.82:1，所以每根柱子都标数）。英文版的图用 Arial。

  python scripts/41_rl_slide.py              # 中文，默认 --out docs/rl_v3/rl_slide.pptx（图 rl_slide_fig1/2.png / .pdf）
  python scripts/41_rl_slide.py --lang en    # 英文，默认 --out docs/rl_v3/rl_slide_en.pptx（图 rl_slide_en_fig1/2.png / .pdf）
"""
from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S39 = _load("sft_slide", ROOT / "scripts" / "39_sft_slide.py")     # picture(), save(), fig_font(), colours
RLR = _load("rl_v3_report", ROOT / "train" / "rl_v3_report.py")    # collect(): the report's numbers
D38 = S39.D38
check = D38.check
Slide, para, run = D38.Slide, D38.para, D38.run
INK, NAVY, CARD, BLUE_BG, BLUE_INK = D38.INK, D38.NAVY, D38.CARD, D38.BLUE_BG, D38.BLUE_INK
plt, Patch, Line2D = S39.plt, S39.Patch, S39.Line2D
FINK = S39.FINK

MODELS = ("orig", "sft", "rl390")  # the report's keys: original, SFT, RL step 390
COLOR = {"orig": S39.C_BASE, "sft": S39.C_SFT, "rl390": S39.B28.S.AQUA}
GROUPS_A = ("all", "k1", "k2", "k3", "k4")  # figure 1: all prompts, then by the number of constraints
GROUPS_B = ("t:key", "t:range")             # figure 2: one constraint type, prompts that have it, that constraint met

# the figures, in inches = their size on the slide, side by side in the card (11.93 in inside it); the same height,
# margins and y-limits (so the same scale) and the same inches per group (so the same bar width) in both
FIG_H = 4.0
A_IN, GAP_IN = 7.3, 0.35
B_IN = 11.93 - A_IN - GAP_IN
A_SPAN = len(GROUPS_A) + 0.1               # x-limits of figure 1, in groups
B_SPAN = B_IN / (A_IN / A_SPAN)            # figure 2: the same inches per group
BOTTOM_IN, TOP_IN = 0.36, 0.7              # below the axes: the group names; above: two legend rows (empty in fig 2)
ROW_IN = 0.27                              # legend row: the models, then the chance tick under them
BW, STEP = 0.22, 0.31                      # bar width and distance between the bars of a group, in groups (a gap)
YMAX = 106.0                               # room above the tallest bar (key, ~97%) for its label
LABEL_PT = 11

TEXT = {
    "zh": {
        "title": "RL：约束基准结果",
        "head": "约束基准 v3：只看前 20 秒",
        "names": {"orig": "原模型", "sft": "SFT 模型", "rl390": "RL 模型"},
        "chance": "碰运气：同一段音乐，换成别的题的同类约束",
        "groups": {"all": "全部", "k1": "1 条约束", "k2": "2 条约束", "k3": "3 条约束", "k4": "4 条约束",
                   "t:key": "调", "t:range": "音域"},
        "a_title": ("所有约束都做到的比例：", "SFT 模型 {s:.1f}% → RL 模型 {r:.1f}%"),
        "b_title": ("调 ", "{k0:.1f}% → {k1:.1f}%", "，音域 ", "{r0:.1f}% → {r1:.1f}%"),
        "cost": ("代价：", "声部变窄（上下限都给时，音高跨度中位数 ", "{a:g} → {b:g} 个半音", "，要求的宽度 {w:g}），带鼓的输出变多（",
                 "{d0:.1f}% → {d1:.1f}%", "）"),
        "alt1": "所有约束都做到的比例，按约束条数分组，前 20 秒，原模型、SFT 模型、RL 模型，黑线为碰运气",
        "alt2": "调、音域各自的满足率，前 20 秒，原模型、SFT 模型、RL 模型，黑线为碰运气",
        "font": None,  # the reports' font (PingFang SC)
    },
    "en": {
        "title": "RL: constraint benchmark results",
        "head": "Constraint benchmark v3: first 20 s",
        "names": {"orig": "Base model", "sft": "SFT model", "rl390": "RL model"},
        "chance": "Chance: same music, another prompt's constraints",
        "groups": {"all": "All", "k1": "1 constraint", "k2": "2 constraints", "k3": "3 constraints",
                   "k4": "4 constraints", "t:key": "Key", "t:range": "Range"},
        "a_title": ("All constraints met: ", "SFT {s:.1f}% → RL {r:.1f}%"),
        "b_title": ("Key ", "{k0:.1f}% → {k1:.1f}%", ", range ", "{r0:.1f}% → {r1:.1f}%"),
        "cost": ("Cost: ", "narrower parts (two-sided ranges: median span ", "{a:g} → {b:g} semitones",
                 ", {w:g} asked), more outputs with drums (", "{d0:.1f}% → {d1:.1f}%", ")"),
        "alt1": "All constraints met, by the number of constraints, first 20 s; base, SFT and RL model; "
                "black ticks = chance",
        "alt2": "Key and range alone, first 20 s; base, SFT and RL model; black ticks = chance",
        "font": "Arial",
    },
}


# --------------------------------------------------------------------------- numbers

def collect() -> dict:
    D = RLR.collect()
    rate = {(g, k): D["by"]["rate"][g, k] for g in GROUPS_A + GROUPS_B for k in MODELS}  # (met %, chance %)
    out = {k: D["models"][k]["out"] for k in ("sft", "rl390")}
    span = {k: statistics.median(out[k]["spans"]) for k in out}
    drums = {k: 100 * out[k]["drum_samples"] for k in out}
    for g in GROUPS_A + GROUPS_B:
        check(rate[g, "rl390"][0] > rate[g, "sft"][0], f"{g}：RL 模型高于 SFT 模型")
        diff = D["by"]["diff"][g, "rl390", "sft"]["met"]
        check(diff[1] > 0, f"{g}：RL − SFT 的配对区间不含 0（{diff[1]:+.1f}, {diff[2]:+.1f}）")
    check(span["rl390"] < span["sft"] <= D["width_median"], "受限声部：RL 比 SFT 窄，都不超过要求的宽度")
    check(drums["rl390"] > drums["sft"], "带鼓的输出：RL 比 SFT 多")
    check(max(rate[g, k][0] for g in GROUPS_A + GROUPS_B for k in MODELS) < YMAX - 6, "最高的柱子上面放得下数")
    return {"rate": rate, "span": span, "width": D["width_median"], "drums": drums}


# --------------------------------------------------------------------------- the figures

def label_room(fig, ax, labels: list, bars: list, pad_label: float = 1.0, pad_bar: float = 3.0):
    """Each bar's label clear of the other labels (labels of neighbours may sit staggered, one above the other) and of
    the other bars up to their chance tick (by pad_bar, so a label never looks glued to the next bar); labels and bars
    clear of the legends; the legends inside the figure. Pads in pixels at the canvas dpi (100 px per inch)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    box = lambda b: (b.x0, b.y0, b.x1, b.y1)  # noqa: E731
    hit = lambda a, b, pad=pad_label: (a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad  # noqa: E731
                                       and b[1] < a[3] + pad)
    legends = [box(g.get_window_extent(r)) for g in fig.legends]
    for g in legends:
        if g[0] < 0 or g[2] > fig.bbox.width or g[3] > fig.bbox.height:
            raise SystemExit(f"[41] a legend runs out of the figure ({g[2]:.0f} > {fig.bbox.width:.0f} px wide?)")
    boxes = [box(t.get_window_extent(r)) for t in labels]
    rects = [tuple(ax.transData.transform([(x - BW / 2, 0), (x + BW / 2, top)]).ravel()) for x, top in bars]
    for i, a in enumerate(boxes):
        bad = ([labels[j].get_text() for j, b in enumerate(boxes) if j != i and hit(a, b)]
               + [f"bar {j}" for j, b in enumerate(rects) if j != i and hit(a, b, pad_bar)]
               + ["a legend" for g in legends if hit(a, g)])
        if bad:
            raise SystemExit(f"[41] the label {labels[i].get_text()!r} runs into {', '.join(bad)}: widen the gaps "
                             "(STEP - BW), shrink LABEL_PT or raise TOP_IN")
    for j, b in enumerate(rects):
        if any(hit(b, g) for g in legends):
            raise SystemExit(f"[41] bar {j} runs into a legend: raise TOP_IN")


def fig_panel(D: dict, path: Path, T: dict, groups: tuple, w_in: float, xlim: tuple, legend: bool = True):
    """One figure: a bar per model in each group, a black tick at its chance level, every bar labelled with its
    percentage; with legend, the legend on top in two rows (the models; the chance tick), else that room stays
    empty so the scale matches the figure that has it."""
    with S39.fig_font(T):
        fig = plt.figure(figsize=(w_in, FIG_H))
        ax = fig.add_axes([0.0, BOTTOM_IN / FIG_H, 1.0, 1 - (BOTTOM_IN + TOP_IN) / FIG_H])
        labels, bars = [], []
        for i, g in enumerate(groups):
            for j, k in enumerate(MODELS):
                x = i + (j - (len(MODELS) - 1) / 2) * STEP
                met, ch = D["rate"][g, k]
                ax.bar(x, met, width=BW, color=COLOR[k], linewidth=0, zorder=2)
                ax.plot([x - BW / 2, x + BW / 2], [ch] * 2, color=FINK, lw=2.0, solid_capstyle="butt", zorder=3)
                labels.append(ax.text(x, max(met, ch) + YMAX * 0.015, f"{met:.1f}%", ha="center", va="bottom",
                                      fontsize=LABEL_PT, color=FINK))
                bars.append((x, max(met, ch)))
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([T["groups"][g] for g in groups], fontsize=12, color=FINK)
        ax.tick_params(axis="x", length=0, pad=6)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, YMAX)
        ax.set_yticks([])
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        if legend:
            style = dict(loc="upper left", frameon=False, fontsize=12, handlelength=1.3, handletextpad=0.5,
                         columnspacing=1.4, borderaxespad=0.0, borderpad=0.25)
            fig.legend(handles=[Patch(facecolor=COLOR[k], label=T["names"][k]) for k in MODELS],
                       bbox_to_anchor=(0.0, 1.0), ncol=len(MODELS), **style)
            fig.legend(handles=[Line2D([], [], color=FINK, lw=2.0, label=T["chance"])],
                       bbox_to_anchor=(0.0, 1 - ROW_IN / FIG_H), ncol=1, **style)
        label_room(fig, ax, labels, bars)
        S39.save(fig, path)


# --------------------------------------------------------------------------- the slide

def build(D: dict, lang: str) -> str:
    D38._lang = lang  # run() / para() read it
    T = TEXT[lang]
    s = Slide()
    s.text("Title", 0.5, 0.36, 12.33, 0.62, [para([run(T["title"], 32, INK, bold=True)], 32)])
    cx, cy, cw, ch = 0.5, 1.2, 12.33, 5.1
    s.shape("Results card", cx, cy, cw, ch, prst="roundRect", fill=CARD, radius=3000)
    x, w = cx + 0.2, cw - 0.4
    xb = x + A_IN + GAP_IN
    s.text("Head", x, cy + 0.14, w, 0.4, [para([run(T["head"], 20, NAVY, bold=True)], 20)])
    r = D["rate"]
    a1, a2 = T["a_title"]
    s.text("Figure 1 title", x, cy + 0.62, A_IN, 0.3, [para([
        run(a1, 14, INK, bold=True),
        run(a2.format(s=r["all", "sft"][0], r=r["all", "rl390"][0]), 14, BLUE_INK, bold=True)], 14)])
    b1, b2, b3, b4 = T["b_title"]
    s.text("Figure 2 title", xb, cy + 0.62, B_IN, 0.3, [para([
        run(b1, 14, INK, bold=True),
        run(b2.format(k0=r["t:key", "sft"][0], k1=r["t:key", "rl390"][0]), 14, BLUE_INK, bold=True),
        run(b3, 14, INK, bold=True),
        run(b4.format(r0=r["t:range", "sft"][0], r1=r["t:range", "rl390"][0]), 14, BLUE_INK, bold=True)], 14)])
    S39.picture(s, "Figure 1, first 20 s", "rId2", x, cy + 0.95, A_IN, FIG_H, T["alt1"])
    S39.picture(s, "Figure 2, first 20 s", "rId3", xb, cy + 0.95, B_IN, FIG_H, T["alt2"])

    c0, c1, c2, c3, c4, c5 = T["cost"]
    v = {"a": D["span"]["sft"], "b": D["span"]["rl390"], "w": D["width"], "d0": D["drums"]["sft"],
         "d1": D["drums"]["rl390"]}
    s.shape("Cost", 0.5, 6.45, 12.33, 0.52, [para([
        run(c0, 14, BLUE_INK, bold=True), run(c1, 14, INK), run(c2.format(**v), 14, INK, bold=True),
        run(c3.format(**v), 14, INK), run(c4.format(**v), 14, INK, bold=True), run(c5, 14, INK)], 14)],
        prst="roundRect", fill=BLUE_BG, radius=12000, anchor="ctr", inset=(0.2, 0.03, 0.2, 0.03))
    return s.xml()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=sorted(TEXT), default="zh")
    ap.add_argument("--out", help="default docs/rl_v3/rl_slide.pptx (zh) or rl_slide_en.pptx (en)")
    a = ap.parse_args(argv)
    out = Path(a.out or f"docs/rl_v3/rl_slide{'' if a.lang == 'zh' else '_' + a.lang}.pptx")
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    T = TEXT[a.lang]
    D = collect()
    figs = (out.with_name(out.stem + "_fig1.png"), out.with_name(out.stem + "_fig2.png"))
    fig_panel(D, figs[0], T, GROUPS_A, A_IN, (-0.55, A_SPAN - 0.55))
    fig_panel(D, figs[1], T, GROUPS_B, B_IN, (0.5 - B_SPAN / 2, 0.5 + B_SPAN / 2), legend=False)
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
    print(f"[41] {shown}: 1 slide ({a.lang}), {len(parts)} parts + {len(figs)} pictures, all well-formed; "
          "labels and legends clear")
    r = D["rate"]
    for g in GROUPS_A + GROUPS_B:
        print(f"  {g:8s}", "  ".join(f"{k} {r[g, k][0]:5.1f} ({r[g, k][1]:4.1f})" for k in MODELS))
    print(f"  span median sft {D['span']['sft']:g} rl {D['span']['rl390']:g} (asked {D['width']:g}); "
          f"drums sft {D['drums']['sft']:.1f}% rl {D['drums']['rl390']:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
