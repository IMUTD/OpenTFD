"""Write the six-page conference note from the joint-match scores."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from docx import Document
from lxml import etree
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, Twips

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "cluster_bench"))

from score import hungarian_accuracy  # noqa: E402

OUT = HERE / "振动信号终身识别会议论文.docx"
BASE = HERE / "runs_mix20_baselines"
# Exact line spacing in points. Tuned so Word lays the note out on six pages.
LINE = 28
FIG = HERE / "图1_流程.png"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

OURS = {
    "name": "本文方法",
    "sessions": [0.9900, 0.6750, 0.6800, 0.7087, 0.7105],
    "mean": 0.7529,
}
BASELINES = [
    ("PromptCCD", "promptccd"),
    ("IGCD-u", "igcd"),
    ("NCD-DLT", "ncddlt"),
    ("OpenGCD", "opengcd"),
]


def joint_row(folder: str) -> list[float]:
    scores = []
    for session in range(5):
        stored = np.load(BASE / folder / "Vibration" / f"s{session}.npz")
        scores.append(float(hungarian_accuracy(stored["test_y"], stored["pred_raw"])))
    return scores


def set_run_font(run, east_asia: str, size_pt: float, bold: bool = False) -> None:
    run.bold = bold
    run.font.size = Pt(size_pt)
    run.font.name = "Times New Roman"
    r_pr = run._element.get_or_add_rPr()
    fonts = r_pr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        r_pr.append(fonts)
    fonts.set(qn("w:ascii"), "Times New Roman")
    fonts.set(qn("w:hAnsi"), "Times New Roman")
    fonts.set(qn("w:eastAsia"), east_asia)


def set_paragraph_format(paragraph, *, before=0, after=0, line=LINE, first_cm=0.0, align="left") -> None:
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(before)
    fmt.space_after = Pt(after)
    fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    fmt.line_spacing = Pt(line)
    if first_cm:
        fmt.first_line_indent = Cm(first_cm)
    else:
        fmt.first_line_indent = Cm(0)
    paragraph.alignment = {
        "left": WD_ALIGN_PARAGRAPH.LEFT,
        "center": WD_ALIGN_PARAGRAPH.CENTER,
        "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
    }[align]


def add_text(paragraph, text: str, east_asia: str, size_pt: float, bold: bool = False) -> None:
    run = paragraph.add_run(text)
    set_run_font(run, east_asia, size_pt, bold)


def add_body(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    set_paragraph_format(paragraph, before=0, after=2, first_cm=0.74, align="justify")
    add_text(paragraph, text, "宋体", 12)


def _m(tag: str):
    return etree.Element(f"{{{M_NS}}}{tag}")


def _mrun(text: str):
    run = _m("r")
    token = _m("t")
    token.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    token.text = text
    run.append(token)
    return run


def _sub(base: str, sub: str):
    node = _m("sSub")
    base_node = _m("e")
    base_node.append(_mrun(base))
    sub_node = _m("sub")
    sub_node.append(_mrun(sub))
    node.append(base_node)
    node.append(sub_node)
    return node


def _as_math(child):
    return _mrun(child) if isinstance(child, str) else child


def _bars(*children):
    node = _m("d")
    props = _m("dPr")
    begin = _m("begChr")
    begin.set(f"{{{M_NS}}}val", "‖")
    end = _m("endChr")
    end.set(f"{{{M_NS}}}val", "‖")
    props.append(begin)
    props.append(end)
    node.append(props)
    holder = _m("e")
    for child in children:
        holder.append(_as_math(child))
    node.append(holder)
    return node


def _norm(symbol: str):
    return _bars(symbol)


def _frac(numerator, denominator):
    node = _m("f")
    num = _m("num")
    den = _m("den")
    num.append(numerator)
    den.append(denominator)
    node.append(num)
    node.append(den)
    return node


def _pow(base, exp):
    node = _m("sSup")
    base_node = _m("e")
    base_node.append(_as_math(base))
    exp_node = _m("sup")
    exp_node.append(_as_math(exp))
    node.append(base_node)
    node.append(exp_node)
    return node


def _func(name, arg):
    node = _m("func")
    fname = _m("fName")
    fname.append(_as_math(name))
    node.append(fname)
    holder = _m("e")
    holder.append(_as_math(arg))
    node.append(holder)
    return node


def _abs(child):
    node = _m("d")
    props = _m("dPr")
    begin = _m("begChr")
    begin.set(f"{{{M_NS}}}val", "|")
    end = _m("endChr")
    end.set(f"{{{M_NS}}}val", "|")
    props.append(begin)
    props.append(end)
    node.append(props)
    holder = _m("e")
    holder.append(_as_math(child))
    node.append(holder)
    return node


def _ceil(child):
    node = _m("d")
    props = _m("dPr")
    begin = _m("begChr")
    begin.set(f"{{{M_NS}}}val", "⌈")
    end = _m("endChr")
    end.set(f"{{{M_NS}}}val", "⌉")
    props.append(begin)
    props.append(end)
    node.append(props)
    holder = _m("e")
    holder.append(_as_math(child))
    node.append(holder)
    return node


def _nary_sum(lower, upper, body):
    node = _m("nary")
    props = _m("naryPr")
    char = _m("chr")
    char.set(f"{{{M_NS}}}val", "∑")
    place = _m("limLoc")
    place.set(f"{{{M_NS}}}val", "undOvr")
    props.append(char)
    props.append(place)
    node.append(props)
    sub = _m("sub")
    sub.append(_as_math(lower))
    sup = _m("sup")
    sup.append(_as_math(upper))
    holder = _m("e")
    pieces = body if isinstance(body, list) else [body]
    for piece in pieces:
        holder.append(_as_math(piece))
    node.append(sub)
    node.append(sup)
    node.append(holder)
    return node


def add_equation(doc: Document, nodes: list, number: str) -> None:
    paragraph = doc.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(1)
    fmt.space_after = Pt(1)
    fmt.line_spacing_rule = WD_LINE_SPACING.SINGLE
    fmt.first_line_indent = Cm(0)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    math_para = _m("oMathPara")
    math = _m("oMath")
    for node in nodes:
        math.append(node)
    math_para.append(math)
    paragraph._p.append(math_para)
    add_text(paragraph, f"    ({number})", "Times New Roman", 12)


def draw_flow(path: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(7.4, 3.15), dpi=200)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 68)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def box(x, y, w, h, text):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=1.1",
                linewidth=0.9,
                edgecolor="#222222",
                facecolor="#F4F4F4",
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color="#111111")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=0.8,
                color="#333333",
            )
        )

    ax.text(2, 62, "分类", fontsize=8, color="#444444")
    box(2, 42, 20, 12, "窗口")
    box(32, 50, 28, 11, "TS2Vec  320维")
    box(32, 35, 28, 11, "锋曲线")
    box(72, 42, 18, 12, "拼接")
    box(100, 42, 20, 12, "余弦头")
    box(130, 42, 26, 12, "取最大头")
    arrow(22, 52, 32, 55)
    arrow(22, 44, 32, 40)
    arrow(60, 55, 72, 50)
    arrow(60, 40, 72, 46)
    arrow(90, 48, 100, 48)
    arrow(120, 48, 130, 48)

    ax.text(2, 28, "发现", fontsize=8, color="#444444")
    box(2, 14, 22, 12, "到达包")
    box(32, 14, 32, 12, "探针 + 锋曲线")
    box(72, 14, 16, 12, "聚类")
    box(96, 14, 24, 12, "随机新行")
    box(128, 14, 28, 12, "与记忆更新")
    arrow(24, 20, 32, 20)
    arrow(64, 20, 72, 20)
    arrow(88, 20, 96, 20)
    arrow(120, 20, 128, 20)

    box(72, 1, 28, 10, "累计测试包")
    box(112, 1, 42, 10, "一次匈牙利配对")
    arrow(100, 6, 112, 6)
    arrow(143, 42, 143, 11)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def add_heading_cn(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    set_paragraph_format(paragraph, before=8, after=4, align="left")
    add_text(paragraph, text, "黑体", 14, True)


def shade_cell(cell, fill: str) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    shd.set(qn("w:val"), "clear")
    tc_pr.append(shd)


def set_cell_border(cell) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        element = OxmlElement(f"w:{edge}")
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), "4")
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "000000")
        borders.append(element)
    tc_pr.append(borders)


def write_cell(cell, text: str, *, bold=False, header=False) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    set_paragraph_format(paragraph, before=1, after=1, line=16, align="center")
    add_text(paragraph, text, "宋体", 10.5, bold or header)
    set_cell_border(cell)
    if header:
        shade_cell(cell, "F2F2F2")


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    set_run_font(run, "宋体", 9)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)


def build(rows: list[dict]) -> Document:
    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.3)
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)

    header = section.header.paragraphs[0]
    set_paragraph_format(header, align="center", line=16)
    add_text(header, "振动信号的终身类别发现与整包匹配评价", "宋体", 9)

    footer = section.footer.paragraphs[0]
    set_paragraph_format(footer, align="center", line=16)
    add_page_number(footer)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    title = doc.add_paragraph()
    set_paragraph_format(title, before=0, after=2, line=28, align="center")
    add_text(title, "振动信号的终身类别发现与整包匹配评价", "黑体", 18, True)

    meta = doc.add_paragraph()
    set_paragraph_format(meta, before=0, after=6, line=18, align="center")
    add_text(meta, "实验报告　　2026年12月", "宋体", 12)

    abstract_title = doc.add_paragraph()
    set_paragraph_format(abstract_title, before=0, after=2, align="left")
    add_text(abstract_title, "背景", "黑体", 12, True)

    add_body(
        doc,
        "工业振动监测面对的是持续运行的设备。传感器采到的是固定长度的单通道波形，故障类别却不是一次收集齐的：运行一段时间后会出现训练开始时没有的故障，已经出现过的故障也会再次到来。旧故障的窗口不能全部留下，新到达的一小批窗口里又常常混有旧类。测试时模型只看到波形，看不到“这个窗口属于旧类还是新类”。",
    )
    add_body(
        doc,
        "开放类别发现已有一批按会话推进的图像方法。它们通常把窗口改成图像，再把每个会话的预测和真实标签对齐后报告准确率。对齐如果先知道哪些类是旧类、哪些类是新类，再分别使用不同的头集合，计分就比预测当时知道得更多。振动窗口还有和图像不同的地方：不同故障共享机械背景，可分的信息很多集中在频谱的峰上。因此需要一种从第一轮保留下来的时序表征，并在评价时把每个累计测试包当作一个整体来配对。",
    )

    add_heading_cn(doc, "1  要解决的问题")
    add_body(
        doc,
        "设备运行一段时间后会出现训练开始时没有的故障，而旧故障的窗口又不能全部留下。终身识别要同时做两件事：在新到达的窗口里发现新类别，并在之后的测试里仍然认出旧类别。振动窗口长度固定，类别之间共享机械背景，差别很多留在频谱的峰上。因此表征需要同时保留时序上下文和峰的位置。",
    )
    add_body(
        doc,
        "数据共 14348 个窗口，形状为 1×1024，类别编号 0 到 19。各类数量并不均匀，最少的类别有 597 个窗口，最多的类别 3 有 1247 个窗口。每类先抽出 200 个窗口作为测试，这些窗口不进入任何训练包。其余窗口按类别编号分成五组，每组四类，依次是 0–3、4–7、8–11、12–15 和 16–19。会话 0 从第一组剩余窗口中不分层抽取 500 个，并用标签训练。会话 1 到 4 各从该组抽取 80 个新窗口，再从更早的训练池抽取 20 个旧窗口。被抽走的旧窗口从原池删除，全部训练下标互不重复。五个会话的累计测试规模为 800、1600、2400、3200 和 4000。会话 4 的测试包包含全部 20 个类别。",
    )
    add_body(
        doc,
        "主表使用种子 2026。这颗种子同时决定窗口怎么划分，以及模型里的随机数。Python、NumPy、PyTorch 和 CUDA 都从它重置，并启用确定性算法。因此同一种子下的划分和训练可以重复。",
    )
    add_body(
        doc,
        "预测时模型只看到波形，输出的是分类头编号。累计测试包里旧类和新类在一起。主指标是整包一次配对，见式(12)，五个会话再取算术平均。若先用真实标签把窗口分成两堆，再对旧类和新类使用不同的头集合，计分就用到了预测当时没有的信息。",
    )

    add_heading_cn(doc, "2  理论")
    add_body(
        doc,
        "符号只保留这些：u 是跨会话保留的编码器输出，ũ 是探针输出，二者都是 320 维；c 是锋曲线；h 是分类特征，g 是发现特征；w_j 是第 j 个余弦行，s_j 是它的得分，ŷ 是预测头；L 是损失，A 是一次累计测试的准确率。图 1 是这些量的路径。",
    )
    picture = doc.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.paragraph_format.space_before = Pt(2)
    picture.paragraph_format.space_after = Pt(0)
    picture.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    run = picture.add_run()
    run.add_picture(str(FIG), width=Cm(15.2))
    caption = doc.add_paragraph()
    set_paragraph_format(caption, before=0, after=2, line=18, align="center")
    add_text(caption, "图1  主路径：分类、发现和整包配对", "宋体", 10.5, True)

    sub = doc.add_paragraph()
    set_paragraph_format(sub, before=4, after=2, align="left")
    add_text(sub, "2.1  分类", "黑体", 12, True)
    add_body(
        doc,
        "锋曲线不经过编码器。对窗口做傅里叶变换并去掉直流后，在高于左右邻点、且不低于频谱峰值 0.2 倍的局部峰上各放一个高斯。a_p 是峰高，f_p 是峰的位置，σ_p 由该峰的半高宽决定。曲线长度为 512，最后归一化。",
    )
    add_equation(
        doc,
        [
            _mrun("c = "),
            _frac(_mrun("c̃"), _norm("c̃")),
            _mrun(",    c̃(f) = "),
            _nary_sum("p", "", _mrun("a_p exp(−(f−f_p)² / (2σ_p²))")),
        ],
        "1",
    )
    add_body(doc, "分类特征把归一化的 u 和 c 拼在一起。余弦头看到的是 h，打分时再把 h 和 w_j 各自归一化。关闭的头不进入式(4)。")
    add_equation(
        doc,
        [
            _mrun("h = ["),
            _frac(_mrun("u"), _norm("u")),
            _mrun(" ; c]"),
        ],
        "2",
    )
    add_equation(
        doc,
        [
            _sub("s", "j"),
            _mrun(" = 10 "),
            _frac(_mrun("h"), _norm("h")),
            _mrun(" · "),
            _frac(_sub("w", "j"), _bars(_sub("w", "j"))),
        ],
        "3",
    )
    add_equation(
        doc,
        [
            _mrun("ŷ = "),
            _func(_sub("argmax", "j 开放"), _sub("s", "j")),
        ],
        "4",
    )
    add_body(
        doc,
        "编码器深度为 10，隐层宽度为 64。会话 0 先在 500 个有标签窗口上对比预训练 600 次，再用类别均值交叉熵训练 u 和四个头，共 40 个周期。四个头的编号就是这四个类别在本组里的序号。会话 1 到 4 继续更新同一个编码器和分类头，每个会话 30 个周期。",
    )

    sub = doc.add_paragraph()
    set_paragraph_format(sub, before=4, after=2, align="left")
    add_text(sub, "2.2  发现", "黑体", 12, True)
    add_body(
        doc,
        "会话 1 到 4 的类别数不事先给定。发现只用当前到达的 100 个窗口。探针与持久编码器结构相同，随机种子为 2026 加 1000 再加会话号，训练结束就丢弃。发现特征与 h 的拼法相同，整段再归一化一次。",
    )
    add_equation(
        doc,
        [
            _mrun("g = "),
            _frac(_mrun("φ"), _norm("φ")),
            _mrun(",    φ = ["),
            _frac(_mrun("ũ"), _norm("ũ")),
            _mrun(" ; c]"),
        ],
        "5",
    )
    add_body(doc, "在 g 上做 KMeans，每个簇数只初始化一次。轮廓系数记为 sil。最大轮廓低于 0.10 时不拆分。样本数少于 5 的簇不登记。")
    add_equation(
        doc,
        [
            _mrun("k = "),
            _func(_sub("argmax", "k=2,…,8"), _func("sil", "k")),
        ],
        "6",
    )
    add_body(
        doc,
        "簇中心留在探针空间，不写入 w_j。新行的初值 ξ 取自标准差 0.02 的高斯。B 的行是当前开放旧头正交归一化后的方向。新行去掉在这些方向上的分量，每个更新步之后再投影一次。",
    )
    add_equation(
        doc,
        [
            _mrun("w = "),
            _frac(_mrun("(I−B⊤B)ξ"), _bars("(I−B⊤B)ξ")),
            _mrun(",    ξ ∼ N(0, 0.02² I)"),
        ],
        "7",
    )

    sub = doc.add_paragraph()
    set_paragraph_format(sub, before=4, after=2, align="left")
    add_text(sub, "2.3  更新与记忆", "黑体", 12, True)
    add_body(
        doc,
        "ℓ 是交叉熵。C 是这一批里出现的头，n_c 是头 c 的样本数。先在头内平均，再对头平均。记忆窗口的目标是记忆中保存的头编号，到达窗口的目标是簇登记的头编号。两项在同一步相加。原型项系数为 0，到达包的真实类别不进入 L。",
    )
    add_equation(
        doc,
        [
            _mrun("L = "),
            _frac(_mrun("1"), _abs("C")),
            _nary_sum(
                "c∈C",
                "",
                [
                    _frac(_mrun("1"), _sub("n", "c")),
                    _nary_sum("i∈c", "", "ℓ(s_i, t_i)"),
                ],
            ),
        ],
        "8",
    )
    add_body(doc, "记忆槽数记为 M，开放头的集合记为 J。每个头的配额向上取整，没用完的名额不转给其他头。")
    add_equation(
        doc,
        [
            _mrun("q = "),
            _ceil(_frac(_mrun("M"), _abs("J"))),
        ],
        "9",
    )
    add_body(
        doc,
        "挑选在归一化后的 h 上进行。μ 是该头全部候选均值再归一化的结果，r 是已选特征之和，开始为 0。第 k 个名额留下使已选均值离 μ 最远的窗口，然后把该窗口的特征加进 r。",
    )
    add_equation(
        doc,
        [
            _sub("i", "k"),
            _mrun(" = "),
            _func(
                _sub("argmax", "i"),
                _pow(
                    _bars(
                        _frac(_mrun("r + h_i"), _mrun("k")),
                        _mrun(" − μ"),
                    ),
                    "2",
                ),
            ),
        ],
        "10",
    )
    add_body(doc, "新头写入记忆前要确认。z_i 是窗口 i 被登记到的头。簇登记和式(4)一致、且这样的窗口不少于 5 个，该头才留下；否则关闭。")
    add_equation(
        doc,
        [
            _abs("{i : z_i = j, ŷ_i = j}"),
            _mrun(" ≥ 5"),
        ],
        "11",
    )

    sub = doc.add_paragraph()
    set_paragraph_format(sub, before=4, after=2, align="left")
    add_text(sub, "2.4  整包配对", "黑体", 12, True)
    add_body(doc, "测试输出式(4)的头编号。π* 是整包上命中最多的一次类别到头的配对，n 是该测试包的窗口数。旧类和新类使用同一次 π*。五个会话的 A 等权平均。")
    add_equation(
        doc,
        [
            _mrun("π* = "),
            _func(_sub("argmax", "π"), _nary_sum("i=1", "n", "1[π(y_i)=ŷ_i]")),
        ],
        "12",
    )
    add_equation(
        doc,
        [
            _mrun("A = "),
            _frac(_mrun("1"), _mrun("n")),
            _nary_sum("i=1", "n", "1[π*(y_i)=ŷ_i]"),
        ],
        "13",
    )
    add_body(
        doc,
        "种子 2026、记忆 500 的会话 4，同一份预测若按旧类和新类拆开配对，准确率是 0.6610；按式(13)是 0.7105。主表采用 0.7105。",
    )

    add_heading_cn(doc, "3  主表")
    add_body(
        doc,
        "对照包含四条基线：PromptCCD、IGCD-u、NCD-DLT 和 OpenGCD。它们与本文方法使用同一颗种子、同一套混合划分和同样的累计测试。基线把窗口拉直、补成方阵后放到 224 的三通道图像上；本文方法使用长度 1024 的原始窗口和锋曲线。输入形式不同，主表比较的是同一划分、同一种计分下的整套系统。",
    )
    add_body(
        doc,
        "四条基线的测试预测已经落盘。每个会话用测试标签和原始预测做一次整包匈牙利配对，得到表 1。基线原先公布的会话分数来自对齐函数，后几个会话与这次配对不一致，例如 OpenGCD 会话 2 的原分数低于整包配对。主表不再使用那些分数。本文方法一行来自记忆槽 500 的已保存预测，五个会话同样按整包配对计分，与结果表中的 0.9900、0.6750、0.6800、0.7087、0.7105 一致，平均 0.7529。",
    )

    caption = doc.add_paragraph()
    set_paragraph_format(caption, before=6, after=2, line=18, align="center")
    add_text(caption, "表1  振动数据上的每轮会话准确率（种子 2026，整包一次配对）", "宋体", 10.5, True)

    table = doc.add_table(rows=1 + len(rows), cols=7)
    table.autofit = False
    table.allow_autofit = False
    widths = [Cm(3.2), Cm(2.0), Cm(2.0), Cm(2.0), Cm(2.0), Cm(2.0), Cm(2.0)]
    headers = ["方法", "会话0", "会话1", "会话2", "会话3", "会话4", "平均"]
    for index, text in enumerate(headers):
        write_cell(table.rows[0].cells[index], text, header=True)
    for r_index, row in enumerate(rows, start=1):
        values = [row["name"]] + [f"{value:.4f}" for value in row["sessions"]] + [f"{row['mean']:.4f}"]
        bold = row["name"] == "本文方法"
        for c_index, text in enumerate(values):
            write_cell(table.rows[r_index].cells[c_index], text, bold=bold)
    for row in table.rows:
        for index, cell in enumerate(row.cells):
            cell.width = widths[index]
    tbl = table._tbl
    tbl_pr = tbl.tblPr if tbl.tblPr is not None else OxmlElement("w:tblPr")
    tbl_w = OxmlElement("w:tblW")
    tbl_w.set(qn("w:w"), str(int(sum(width.twips for width in widths))))
    tbl_w.set(qn("w:type"), "dxa")
    tbl_pr.append(tbl_w)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    tbl_pr.append(jc)

    note = doc.add_paragraph()
    set_paragraph_format(note, before=2, after=4, line=16, align="left")
    add_text(
        note,
        "注：每一列都是该会话的累计测试，窗口数依次为 800、1600、2400、3200 和 4000。平均是五个会话的算术平均。本文方法的记忆槽为 500。基线输入为 224 图像，本文方法输入为原始窗口。",
        "宋体",
        9,
    )
    add_body(
        doc,
        "会话 0 五条方法都在 0.93 以上。这一会话有标签，测试也只含最先的四个类别。从会话 1 开始，累计测试里同时出现旧类和新类，方法之间拉开距离。IGCD-u 会话 1 降到 0.4956，会话 4 为 0.4088。NCD-DLT 会话 4 为 0.2712，五会话平均 0.4945，是表中最低的一行。PromptCCD 五个会话平均 0.7204，是四条基线里最高的。它在会话 1 为 0.7306，高于本文方法的 0.6750；会话 2 仍有 0.7129，会话 3 降到 0.5641。OpenGCD 平均 0.7126，会话 4 为 0.6595，是基线里最后一轮最高的。",
    )
    add_body(
        doc,
        "本文方法会话 1 为 0.6750，低于 PromptCCD 和 OpenGCD 的会话 1。会话 2、会话 3 和会话 4 为 0.6800、0.7087 和 0.7105，没有随累计类别增多而继续下滑。五个会话平均 0.7529，高于 OpenGCD 的 0.7126，也高于 PromptCCD 的 0.7204。差距主要出现在会话 3 和会话 4：此时测试包已经累积到 16 个和 20 个类别。由于输入一个是图像、一个是原始窗口，这个差距不能单独归到分类头或聚类规则上。表 1 说明的是，在同一划分和同一次整包配对下，持久时序表征这条路线的五个会话平均更高，而且后几个会话更稳。",
    )

    add_heading_cn(doc, "4  结论")
    add_body(
        doc,
        "本文在振动窗口上完成了五会话终身识别。编码器从会话 0 保留到会话 4。锋曲线把频谱峰接进余弦头。新类由当前到达包的探针聚类发现，新行随机初始化并与旧方向正交。记忆按开放头分配，只写入预测与簇分配一致的窗口。累计测试包只做一次匈牙利配对，计分时不再先区分旧类和新类。",
    )
    add_body(
        doc,
        "在种子 2026 的划分上，记忆槽取 500 时，五个会话准确率为 0.9900、0.6750、0.6800、0.7087 和 0.7105，平均 0.7529。按同一配对重算的四条基线中，OpenGCD 平均 0.7126，PromptCCD 平均 0.7204。后几个会话上，本文方法维持在 0.68 到 0.71，基线则出现更明显的下降。",
    )

    add_heading_cn(doc, "参考文献")
    refs = [
        "[1] YUE Z, WANG Y, DUAN J, 等. TS2Vec: Towards universal representation of time series[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2022, 36(8): 8980-8987.",
        "[2] KUHN H W. The Hungarian method for the assignment problem[J]. Naval Research Logistics Quarterly, 1955, 2(1-2): 83-97.",
        "[3] ROUSSEEUW P J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis[J]. Journal of Computational and Applied Mathematics, 1987, 20: 53-65.",
    ]
    for ref in refs:
        paragraph = doc.add_paragraph()
        set_paragraph_format(paragraph, before=0, after=1, line=16, align="left")
        add_text(paragraph, ref, "宋体", 10.5)
    return doc


def main() -> None:
    rows = []
    for name, folder in BASELINES:
        sessions = joint_row(folder)
        rows.append({"name": name, "sessions": sessions, "mean": float(np.mean(sessions))})
        print(name, " ".join(f"{value:.4f}" for value in sessions), f"{np.mean(sessions):.4f}", flush=True)
    rows.append(OURS)
    print(
        OURS["name"],
        " ".join(f"{value:.4f}" for value in OURS["sessions"]),
        f"{OURS['mean']:.4f}",
        flush=True,
    )
    draw_flow(FIG)
    document = build(rows)
    try:
        document.save(OUT)
        print(f"wrote {OUT.name}", flush=True)
    except PermissionError:
        alt = OUT.with_name(OUT.stem + "_new.docx")
        document.save(alt)
        print(f"wrote {alt.name}", flush=True)


if __name__ == "__main__":
    main()
