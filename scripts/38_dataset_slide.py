#!/usr/bin/env python
"""一页 PPT：训练数据是怎么来的（MidiCaps → 筛选、切片段 → 写成文字 → 训练样本，底部一个框：掺入 10% 原任务样本）。

中文版和英文版（--lang zh / en）版式相同，只换文字。
数和例子都用 scripts/37_dataset_report.py 的 collect() 读，和数据 PDF 同一套核对（不手抄）。
本机没有 python-pptx / pptxgenjs，所以直接用标准库写 OOXML：一个母版、一个空白版式、一页 16:9。
字体：中文 PingFang SC（Windows 上 PowerPoint 会换成本机的中文字体），英文 Arial，例子 Courier New。
正文不用内部代号（对应关系见 37 的说明）。

  python scripts/38_dataset_slide.py               # 中文，默认 --out docs/dataset/dataset_slide.pptx
  python scripts/38_dataset_slide.py --lang en     # 英文，默认 --out docs/dataset/dataset_slide_en.pptx
"""
from __future__ import annotations

import argparse
import importlib.util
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


R = _load("dataset_report", "37_dataset_report")  # collect(), check(), the 26 helpers as R.S
S, check = R.S, R.check

# --------------------------------------------------------------------------- OOXML helpers

EMU = 914400
W_IN, H_IN = 13.333, 7.5
LATIN, EA, MONO = "Arial", "PingFang SC", "Courier New"
INK, INK2, MUTED, LINE = "0B0B0B", "52514E", "898781", "C3C2B7"
NAVY, CARD, CODE, GRIDC = "22304A", "F3F3F0", "E7E6E1", "E1E0D9"
BLUE, BLUE_BG, BLUE_INK = "2A78D6", "E8F1FC", "1B5FAF"
ORANGE, ORANGE_BG, ORANGE_INK = "EB6834", "FDEEE6", "B4471A"
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
RT = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
GRP = ('<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
       '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/>'
       '<a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>')
RUN_LANG = {"zh": 'lang="zh-CN" altLang="en-US"', "en": 'lang="en-US"'}
_lang = "zh"  # set by build()


def emu(inches: float) -> int:
    return int(round(inches * EMU))


def run(text: str, size: float, color: str = INK, bold: bool = False, mono: bool = False) -> str:
    face = MONO if mono else LATIN
    b = ' b="1"' if bold else ' b="0"'
    return (f'<a:r><a:rPr {RUN_LANG[_lang]} sz="{int(round(size * 100))}"{b} dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            f'<a:latin typeface="{face}"/><a:ea typeface="{EA}"/><a:cs typeface="{face}"/></a:rPr>'
            f'<a:t>{escape(text)}</a:t></a:r>')


def para(runs: list[str], size: float, align: str = "l", bullet: bool = False, after: float = 0,
         line: float = 1.0) -> str:
    """One paragraph; ``after`` in points, ``line`` as a multiple of single spacing."""
    attrs = f' algn="{align}"'
    inner = f'<a:lnSpc><a:spcPct val="{int(line * 100000)}"/></a:lnSpc>'
    if after:
        inner += f'<a:spcAft><a:spcPts val="{int(after * 100)}"/></a:spcAft>'
    if bullet:
        attrs = f' marL="{emu(0.17)}" indent="{-emu(0.17)}"' + attrs
        inner += f'<a:buClr><a:srgbClr val="{INK2}"/></a:buClr><a:buFont typeface="Arial"/><a:buChar char="&#8226;"/>'
    else:
        inner += '<a:buNone/>'
    end = f'<a:endParaRPr {RUN_LANG[_lang]} sz="{int(round(size * 100))}" dirty="0"/>'
    return f'<a:p><a:pPr{attrs}>{inner}</a:pPr>{"".join(runs)}{end}</a:p>'


class Slide:
    def __init__(self):
        self.items: list[str] = []
        self.next_id = 2

    def _id(self) -> int:
        self.next_id += 1
        return self.next_id - 1

    def shape(self, name: str, x: float, y: float, w: float, h: float, paras: list[str] | None = None,
              prst: str = "rect", fill: str | None = None, line: str | None = None, line_w: float = 1.0,
              radius: int | None = None, anchor: str = "t", inset: tuple = (0.1, 0.06, 0.1, 0.06)):
        sid = self._id()
        gd = f'<a:gd name="adj" fmla="val {radius}"/>' if radius is not None else ""
        geom = f'<a:prstGeom prst="{prst}"><a:avLst>{gd}</a:avLst></a:prstGeom>'
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        if line:
            ln = f'<a:ln w="{int(line_w * 12700)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln>'
        else:
            ln = "<a:ln><a:noFill/></a:ln>"
        tx = ' txBox="1"' if paras is not None and not fill and not line else ""
        body = ""
        if paras is not None:
            l, t, r, b = (emu(v) for v in inset)
            body = (f'<p:txBody><a:bodyPr wrap="square" lIns="{l}" tIns="{t}" rIns="{r}" bIns="{b}" rtlCol="0" '
                    f'anchor="{anchor}"><a:noAutofit/></a:bodyPr><a:lstStyle/>{"".join(paras)}</p:txBody>')
        self.items.append(
            f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)}"/><p:cNvSpPr{tx}/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/><a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
            f'{geom}{fill_xml}{ln}</p:spPr>{body}</p:sp>')

    def text(self, name: str, x: float, y: float, w: float, h: float, paras: list[str], anchor: str = "t"):
        self.shape(name, x, y, w, h, paras, anchor=anchor, inset=(0, 0, 0, 0))

    def arrow(self, x1: float, x2: float, y: float, color: str = MUTED, width_pt: float = 2.0):
        sid = self._id()
        self.items.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{sid}" name="Arrow {sid}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x1)}" y="{emu(y)}"/><a:ext cx="{emu(x2 - x1)}" cy="0"/></a:xfrm>'
            '<a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{int(width_pt * 12700)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            '<a:tailEnd type="triangle" w="med" len="med"/></a:ln></p:spPr></p:cxnSp>')

    def vline(self, x: float, y1: float, y2: float, color: str = MUTED, width_pt: float = 1.5, head: bool = True):
        sid = self._id()
        tail = '<a:tailEnd type="triangle" w="med" len="med"/>' if head else ""
        self.items.append(
            f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{sid}" name="Line {sid}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{emu(x)}" y="{emu(y1)}"/><a:ext cx="0" cy="{emu(y2 - y1)}"/></a:xfrm>'
            '<a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom>'
            f'<a:ln w="{int(width_pt * 12700)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{tail}</a:ln>'
            '</p:spPr></p:cxnSp>')

    def xml(self) -> str:
        return (f'{XML}<p:sld {NS}><p:cSld><p:spTree>{GRP}{"".join(self.items)}</p:spTree></p:cSld>'
                '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')


def package(slide_xml: str, title: str) -> dict[str, str]:
    """Every part of a one-slide 16:9 deck (one master, one blank layout, a plain theme)."""
    rels = lambda items: (f'{XML}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'  # noqa: E731
                          + "".join(f'<Relationship Id="{i}" Type="{t}" Target="{g}"/>' for i, t, g in items)
                          + "</Relationships>")
    ct = "application/vnd.openxmlformats-officedocument.presentationml"
    styles = "".join(
        f'<p:{k}><a:lvl1pPr><a:defRPr sz="{sz}"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill>'
        f'<a:latin typeface="+{m}-lt"/><a:ea typeface="+{m}-ea"/><a:cs typeface="+{m}-cs"/></a:defRPr></a:lvl1pPr></p:{k}>'
        for k, sz, m in (("titleStyle", 4400, "mj"), ("bodyStyle", 2400, "mn"), ("otherStyle", 1800, "mn")))
    clr = "".join(f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>' for k, v in (
        ("dk1", INK), ("lt1", "FFFFFF"), ("dk2", NAVY), ("lt2", CARD), ("accent1", BLUE), ("accent2", ORANGE),
        ("accent3", "1BAF7A"), ("accent4", "B5179E"), ("accent5", MUTED), ("accent6", LINE), ("hlink", BLUE),
        ("folHlink", "B5179E")))
    font = f'<a:latin typeface="{LATIN}"/><a:ea typeface="{EA}"/><a:cs typeface="{LATIN}"/>'
    solid = '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    theme = (f'{XML}<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Dataset">'
             f'<a:themeElements><a:clrScheme name="Dataset">{clr}</a:clrScheme>'
             f'<a:fontScheme name="Dataset"><a:majorFont>{font}</a:majorFont><a:minorFont>{font}</a:minorFont></a:fontScheme>'
             f'<a:fmtScheme name="Dataset"><a:fillStyleLst>{solid * 3}</a:fillStyleLst><a:lnStyleLst>'
             + "".join(f'<a:ln w="{w}">{solid}</a:ln>' for w in (6350, 12700, 19050))
             + '</a:lnStyleLst><a:effectStyleLst>' + '<a:effectStyle><a:effectLst/></a:effectStyle>' * 3
             + f'</a:effectStyleLst><a:bgFillStyleLst>{solid * 3}</a:bgFillStyleLst></a:fmtScheme></a:themeElements>'
             '<a:objectDefaults/><a:extraClrSchemeLst/></a:theme>')
    master = (f'{XML}<p:sldMaster {NS}><p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>'
              f'<p:spTree>{GRP}</p:spTree></p:cSld>'
              '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" '
              'accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
              '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
              f'<p:txStyles>{styles}</p:txStyles></p:sldMaster>')
    layout = (f'{XML}<p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{GRP}</p:spTree>'
              '</p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
    pres = (f'{XML}<p:presentation {NS} saveSubsetFonts="1">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            '<p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>'
            f'<p:sldSz cx="{emu(W_IN)}" cy="{emu(H_IN)}"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>')
    return {
        "[Content_Types].xml": (
            f'{XML}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/ppt/presentation.xml" ContentType="{ct}.presentation.main+xml"/>'
            f'<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="{ct}.slideMaster+xml"/>'
            f'<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="{ct}.slideLayout+xml"/>'
            f'<Override PartName="/ppt/slides/slide1.xml" ContentType="{ct}.slide+xml"/>'
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
            f'<Override PartName="/ppt/presProps.xml" ContentType="{ct}.presProps+xml"/>'
            f'<Override PartName="/ppt/viewProps.xml" ContentType="{ct}.viewProps+xml"/>'
            f'<Override PartName="/ppt/tableStyles.xml" ContentType="{ct}.tableStyles+xml"/>'
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
            '</Types>'),
        "_rels/.rels": rels([
            ("rId1", f"{RT}/officeDocument", "ppt/presentation.xml"),
            ("rId2", "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties", "docProps/core.xml"),
            ("rId3", f"{RT}/extended-properties", "docProps/app.xml")]),
        "docProps/core.xml": (
            f'{XML}<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f'<dc:title>{escape(title)}</dc:title></cp:coreProperties>'),
        "docProps/app.xml": (
            f'{XML}<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
            'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"><Slides>1</Slides></Properties>'),
        "ppt/presentation.xml": pres,
        "ppt/_rels/presentation.xml.rels": rels([
            ("rId1", f"{RT}/slideMaster", "slideMasters/slideMaster1.xml"),
            ("rId2", f"{RT}/slide", "slides/slide1.xml"),
            ("rId3", f"{RT}/presProps", "presProps.xml"),
            ("rId4", f"{RT}/viewProps", "viewProps.xml"),
            ("rId5", f"{RT}/theme", "theme/theme1.xml"),
            ("rId6", f"{RT}/tableStyles", "tableStyles.xml")]),
        "ppt/presProps.xml": f"{XML}<p:presentationPr {NS}/>",
        "ppt/viewProps.xml": (f'{XML}<p:viewPr {NS}><p:normalViewPr><p:restoredLeft sz="15620"/>'
                              '<p:restoredTop sz="94660"/></p:normalViewPr><p:gridSpacing cx="76200" cy="76200"/></p:viewPr>'),
        "ppt/tableStyles.xml": (f'{XML}<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                                'def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>'),
        "ppt/theme/theme1.xml": theme,
        "ppt/slideMasters/slideMaster1.xml": master,
        "ppt/slideMasters/_rels/slideMaster1.xml.rels": rels([
            ("rId1", f"{RT}/slideLayout", "../slideLayouts/slideLayout1.xml"),
            ("rId2", f"{RT}/theme", "../theme/theme1.xml")]),
        "ppt/slideLayouts/slideLayout1.xml": layout,
        "ppt/slideLayouts/_rels/slideLayout1.xml.rels": rels([
            ("rId1", f"{RT}/slideMaster", "../slideMasters/slideMaster1.xml")]),
        "ppt/slides/slide1.xml": slide_xml,
        "ppt/slides/_rels/slide1.xml.rels": rels([
            ("rId1", f"{RT}/slideLayout", "../slideLayouts/slideLayout1.xml")]),
    }


# --------------------------------------------------------------------------- the words

# Placeholders are filled from the data in build(); same layout for both languages.
TEXT = {
    "zh": {
        "title": "训练数据怎么来的：MIDI → 逐音描述 → 训练样本",
        "subtitle": "从现成的 MIDI 文件出发，用程序把短片段逐音写成文字，和 MIDI 配成训练样本，用来微调 MIDI-LLM",
        "heads": [("MidiCaps", "{total:,} 个 MIDI 文件"), ("筛选、切片段", "合格 {kept:,} 个文件"),
                  ("MIDI 写成文字", "单轨 {l1w:,} 段 · 多轨 {mtw:,} 段"), ("训练样本", "共 {train:,} 条")],
        "c1": "取自 Lakh MIDI 数据集。每个文件配一段自动生成的英文风格描述：风格、情绪、乐器、调、速度、和弦。",
        "c1_label": "例子：一个文件的描述",
        "c2_label": "筛选条件（举例）",
        "rules": ["只用 MidiCaps 的训练划分（测试划分含评测文件）", "时长在 10 秒到 15 分钟之间",
                  "有 4/4 拍；切出的片段整段 4/4、不变速", "没有按下后不松开的音", "不放鼓"],
        "sample": ("随机抽 {sampled:,} 个文件", "切成 1–4 小节的片段", "每个文件最多 3 段"),
        "rule": ("每个音写成 ", "音名八度@拍位 (时长)", " = 第 1 拍的中央 C，长 1 拍"),
        "single": "单轨片段",
        "multi": "多轨片段（每个小节里按声部写，前面是 GM 乐器名）",
        "pair": "一条训练样本",
        "in_tag": "输入",
        "out_tag": "输出：MIDI（{k3} 个 token + 结束符）",
        "mix": "{train:,} 条训练样本的构成",
        "mix_seg": "{seg_pct}  逐音描述 → MIDI · {seg:,} 条",
        "mix_rp": "{rp_pct}  风格描述 → MIDI · {rp:,} 条",
        "box": "为了避免 Catastrophic Forgetting，我们掺入了 10% 的原任务样本（风格描述 → MIDI）",
    },
    "en": {
        "title": "Training data: MIDI → note-level text → training pairs",
        "subtitle": "Short segments of existing MIDI files are written out note by note and paired with their MIDI "
                    "to fine-tune MIDI-LLM",
        "heads": [("MidiCaps", "{total:,} MIDI files"), ("Filter & cut", "{kept:,} files pass"),
                  ("Write MIDI as text", "{l1w:,} single · {mtw:,} multi-track"), ("Training pairs", "{train:,} in total")],
        "c1": "From the Lakh MIDI dataset. Each file has an auto-generated caption (genre, mood, instruments, key, "
              "tempo, chords).",
        "c1_label": "Example: one file's caption",
        "c2_label": "Filters (examples)",
        "rules": ["Train split only (the test split holds the eval files)", "Duration 10 s – 15 min",
                  "4/4 only; one tempo per segment", "No hanging notes (note-on, no note-off)", "No drums"],
        "sample": ("{sampled:,} files sampled", "cut into 1–4-bar segments", "≤ 3 per file"),
        "rule": ("Each note → ", "pitch@beat (duration)", " = middle C, beat 1, 1 beat long"),
        "single": "Single-track segment",
        "multi": "Multi-track segment (per bar, per part)",
        "pair": "One training pair",
        "in_tag": "Input",
        "out_tag": "Output: MIDI ({k3} tokens + end)",
        "mix": "Mix of the {train:,} pairs",
        "mix_seg": "{seg_pct}  note-text → MIDI · {seg:,}",
        "mix_rp": "{rp_pct}  caption → MIDI · {rp:,}",
        "box": "To avoid catastrophic forgetting, we mixed in 10% original-task pairs (caption → MIDI)",
    },
}


def whole_pct(a: int, b: int) -> str:
    p = 100 * a / b
    check(abs(p - round(p)) < 0.05, f"{a}/{b} 是整百分数")
    return f"{round(p)}%"


# --------------------------------------------------------------------------- the slide


def build(D: dict, lang: str) -> str:
    global _lang
    _lang = lang
    T = TEXT[lang]
    W, X, n = D["data"], D["x"], D["n"]
    rp = X["sft"]["replay_r10"]["n"]["train"]
    seg = n["l1_train"] + n["mt_train"]
    check(seg + rp == X["train_total"], "训练样本 = 片段样本 + 原任务样本")
    valid = lambda m: S.deg(D, m, "不许", R.VALID)  # noqa: E731
    orig, only_l1, only_mt, final = (valid(m) for m in ("原版", "l1_full_shuf ep3", "mt_full ep3", "sft_v0_r10 ep3"))
    check(orig > 90 and only_l1 < 20 and only_mt < 20 and final > 80, "只用片段掉到很低，掺入后回来")
    v = {"total": W["total"], "kept": W["kept"], "sampled": W["sampled"], "l1w": W["l1"]["windows"],
         "mtw": W["mt"]["windows"], "train": X["train_total"], "l1t": n["l1_train"], "mtt": n["mt_train"], "rp": rp,
         "seg": seg, "k3": 3 * len(X["tok"]["trip"]),
         "seg_pct": whole_pct(seg, X["train_total"]), "rp_pct": whole_pct(rp, X["train_total"]),
         "orig": orig, "only_l1": only_l1, "only_mt": only_mt, "final": final}
    check(v["rp_pct"] == "10%", "掺入的是 10%")
    f = lambda s: s.format(**v)  # noqa: E731
    # the multi-track example, shortened: every piece must be in the real text
    mt_text = X["roll"]["text"]
    head = mt_text.split("Notes: ")[0] + "Notes: "
    pieces = ["acoustic grand piano: G3@1 (1.5), B3@1 (1.5), E4@1 (1.5)", "overdriven guitar: G5@1 (0.75)",
              "electric bass (finger): E2@1 (1), E2@2 (1), E2@3 (1), E2@4 (1)"]
    check(all(p in mt_text for p in pieces) and mt_text.startswith(head), "多轨例子是真实文字的节选")
    mt_short = f"{head}Bar 1: {pieces[0]}, …; {pieces[1]}; {pieces[2]}. Bar 2: …"

    s = Slide()
    s.text("Title", 0.5, 0.34, 12.33, 0.6, [para([run(T["title"], 28, INK, bold=True)], 28)])
    s.text("Subtitle", 0.5, 0.95, 12.33, 0.34, [para([run(T["subtitle"], 13, INK2)], 13)])

    xs, ws = (0.5, 3.21, 6.07, 10.05), (2.45, 2.6, 3.72, 2.783)
    y_head, h_head, y_card, h_card = 1.5, 0.8, 2.45, 3.5
    for i, ((name, sub), x, w) in enumerate(zip(T["heads"], xs, ws)):
        s.shape(f"Step {i + 1}", x, y_head, w, h_head, prst="roundRect", fill=NAVY, radius=12000)
        s.shape(f"Step {i + 1} number", x + 0.16, y_head + 0.19, 0.42, 0.42,
                [para([run(str(i + 1), 15, NAVY, bold=True)], 15, align="ctr")],
                prst="ellipse", fill="FFFFFF", anchor="ctr", inset=(0, 0, 0, 0))
        s.text(f"Step {i + 1} label", x + 0.72, y_head + 0.1, w - 0.82, h_head - 0.2,
               [para([run(name, 15, "FFFFFF", bold=True)], 15), para([run(f(sub), 11, "D5DBE6")], 11)], anchor="ctr")
        s.shape(f"Step {i + 1} card", x, y_card, w, h_card, prst="roundRect", fill=CARD, radius=4000)
        if i:
            s.arrow(xs[i - 1] + ws[i - 1] + 0.05, x - 0.05, y_head + h_head / 2)

    pad = 0.15
    # 1  MidiCaps
    x, w = xs[0] + pad, ws[0] - 2 * pad
    s.text("MidiCaps text", x, y_card + 0.14, w, 1.1, [para([run(T["c1"], 11.5, INK)], 11.5, line=1.05)])
    s.text("MidiCaps label", x, y_card + 1.3, w, 0.25, [para([run(T["c1_label"], 10.5, INK2, bold=True)], 10.5)])
    s.shape("MidiCaps example", x, y_card + 1.56, w, 1.8, [para([run(X["caption"], 10, INK)], 10, line=1.0)],
            prst="roundRect", fill=CODE, radius=5000, inset=(0.08, 0.06, 0.08, 0.06))

    # 2  filters and sampling
    x, w = xs[1] + pad, ws[1] - 2 * pad
    s.text("Filters label", x, y_card + 0.14, w, 0.25, [para([run(T["c2_label"], 10.5, INK2, bold=True)], 10.5)])
    s.text("Filters", x, y_card + 0.42, w, 2.05, [para([run(r, 12, INK)], 12, bullet=True, after=3, line=1.0)
                                                    for r in T["rules"]])
    s.shape("Sampling", x, y_card + 2.56, w, 0.8, [
        para([run(f(T["sample"][0]), 12, INK, bold=True)], 12, after=2)]
        + [para([run(line, 10.5, INK2)], 10.5) for line in T["sample"][1:]],
        prst="roundRect", fill="FFFFFF", line=LINE, radius=8000, anchor="ctr", inset=(0.1, 0.05, 0.1, 0.05))

    # 3  writing MIDI as text
    x, w = xs[2] + pad, ws[2] - 2 * pad
    a, b, c = T["rule"]
    s.text("Notation", x, y_card + 0.14, w, 0.6, [
        para([run(a, 12, INK), run(b, 12, INK, bold=True)], 12, after=3),
        para([run("C4@1 (1)", 11, INK, mono=True), run(c, 11, INK2)], 11)])
    s.text("Single label", x, y_card + 0.82, w, 0.25, [para([run(T["single"], 10.5, INK2, bold=True)], 10.5)])
    s.shape("Single example", x, y_card + 1.08, w, 0.55, [para([run(W["example"]["note"], 10, INK, mono=True)], 10)],
            prst="roundRect", fill=CODE, radius=8000, inset=(0.08, 0.05, 0.08, 0.05))
    s.text("Multi label", x, y_card + 1.72, w, 0.25, [para([run(T["multi"], 10.5, INK2, bold=True)], 10.5)])
    s.shape("Multi example", x, y_card + 1.97, w, 1.44, [para([run(mt_short, 10, INK, mono=True)], 10)],
            prst="roundRect", fill=CODE, radius=5000, inset=(0.08, 0.05, 0.08, 0.05))

    # 4  training pairs: one real pair (input -> output), then what the pairs are made of
    x, w = xs[3] + pad, ws[3] - 2 * pad
    tok = X["tok"]
    check(W["example"]["note"].startswith(f"{tok['bpm']} BPM") and len(tok["notes"]) == len(tok["trip"]),
          "输入和输出是同一个单轨例子")
    s.text("Pair label", x, y_card + 0.1, w, 0.24, [para([run(T["pair"], 10.5, INK2, bold=True)], 10.5)])
    s.shape("Pair input", x, y_card + 0.36, w, 1.05, [
        para([run(T["in_tag"], 9, INK2, bold=True)], 9, after=1),
        para([run(R.sftfmt.SYSTEM, 9.5, MUTED), run(W["example"]["note"], 9.5, INK, mono=True)], 9.5)],
        prst="roundRect", fill=CODE, radius=6000, inset=(0.08, 0.05, 0.08, 0.05))
    s.vline(x + w / 2, y_card + 1.43, y_card + 1.6)
    oy, oh = y_card + 1.62, 0.95
    s.shape("Pair output", x, oy, w, oh, [para([run(f(T["out_tag"]), 9, INK2, bold=True)], 9)],
            prst="roundRect", fill="FFFFFF", line=LINE, radius=6000, inset=(0.08, 0.05, 0.08, 0.05))
    rx, rw, ry, rh = x + 0.42, w - 0.54, oy + 0.36, oh - 0.5  # the same notes as a tiny piano roll
    span = 4 * 60 / tok["bpm"] * 100  # one bar, in the tokens' 10 ms steps
    pitches = [t["pitch"] for t in tok["trip"]]
    lo, hi, bar_h = min(pitches), max(pitches), 0.1
    ypos = {p: ry + (rh - bar_h) * (hi - p) / max(1, hi - lo) for p in set(pitches)}
    for p, yy in ypos.items():
        s.text(f"Pitch {p}", x + 0.1, yy - 0.03, 0.3, 0.16, [para([run(R.textfmt.pitch_to_name(p), 8.5, INK2)], 8.5)])
    for beat in range(1, 4):
        s.vline(rx + rw * beat / 4, ry - 0.03, ry + rh + 0.03, color=GRIDC, width_pt=0.75, head=False)
    for t in tok["trip"]:
        s.shape("Note", rx + rw * t["t"] / span, ypos[t["pitch"]], rw * t["d"] / span * 0.94, bar_h,
                prst="roundRect", fill=BLUE, radius=20000)
    s.text("Mix label", x, y_card + 2.7, w, 0.22, [para([run(f(T["mix"]), 9.5, INK2, bold=True)], 9.5)])
    bw = w * seg / X["train_total"]
    s.shape("Mix note-text", x, y_card + 2.94, bw, 0.17, fill=BLUE)
    s.shape("Mix caption", x + bw, y_card + 2.94, w - bw, 0.17, fill=ORANGE)
    s.text("Mix legend", x, y_card + 3.16, w, 0.3, [
        para([run("■ ", 9.5, BLUE), run(f(T["mix_seg"]), 9.5, INK)], 9.5),
        para([run("■ ", 9.5, ORANGE), run(f(T["mix_rp"]), 9.5, INK)], 9.5)])

    # the box at the end
    s.shape("Forgetting box", 0.5, 6.15, 12.33, 0.62, [para([run(T["box"], 16, INK, bold=True)], 16)],
            prst="roundRect", fill=ORANGE_BG, line=ORANGE, line_w=1.5, radius=12000, anchor="ctr",
            inset=(0.25, 0.04, 0.25, 0.04))
    return s.xml()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=sorted(TEXT), default="zh")
    ap.add_argument("--out", help="default docs/dataset/dataset_slide.pptx (zh) or dataset_slide_en.pptx (en)")
    a = ap.parse_args(argv)
    out = Path(a.out or f"docs/dataset/dataset_slide{'' if a.lang == 'zh' else '_' + a.lang}.pptx")
    out = out if out.is_absolute() else ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    parts = package(build(R.collect(), a.lang), TEXT[a.lang]["title"])
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["[Content_Types].xml"] + [k for k in parts if k != "[Content_Types].xml"]:
            z.writestr(name, parts[name])
    import xml.dom.minidom  # every part parses as XML
    with zipfile.ZipFile(out) as z:
        for name in z.namelist():
            xml.dom.minidom.parseString(z.read(name))
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"[38] {shown}: 1 slide ({a.lang}), {len(parts)} parts, all well-formed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
