"""Build both editable Fig. 2 plates from three MATLAB traces and two matrix maps.

Run python scripts/build_fig2_svg.py --lang both --blue-projection for the
light blue projection panel. The color variant is saved in outputs/blue.
The SVG canvas uses print points throughout. Chrome prints the SVG as vectors,
then PyMuPDF sets the exact physical page box and renders the 600 dpi proof.
"""

import argparse
import base64
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from xml.etree import ElementTree as ET

import fitz
from PIL import ImageFont


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
OUTPUT = ROOT / "outputs"
W, H = 496.06, 212.60
TOP, MAIN, LOW = 37.0, 94.5, 145.0
INPUT, OUTPUT_X = 40.0, W - 40.0
LEARNER, DICTIONARY, PROJECTION = 115.0, 169.5, 233.25
SUB1, SUB2 = 264.0, 411.0
RADIUS = 5.25
CARD_W, CARD_H = 64, 35
DICTIONARY_SIDE, PENALTY_SIDE = 32, 28
STAGE, LABEL, DETAIL, SCRIPT = 9.5, 8.5, 7.5, 6.0
INK = "#111B25"
BLUE, ORANGE = "#1E466E", "#C86D3B"
PROJECTION_FILL = "#FFFFFF"
SAND, BORDER = "#FBF0D9", "#D4955A"
TEAL, OCEAN, SKIP = "#B7D5DD", "#3B6D7C", "#4A7C8C"
ROMAN = "Times New Roman, TeX Gyre Termes, STIX Two Text, Nimbus Roman, serif"
SONG = "Noto Serif CJK SC, Songti SC, SimSun, serif"
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
NAMESPACE = "http://www.w3.org/2000/svg"


def num(value):
    return f"{value:.6f}".rstrip("0").rstrip(".")


def node(parent, tag, **attrs):
    values = {key.replace("_", "-"): num(val) if isinstance(val, (float, int)) else val
              for key, val in attrs.items()}
    return ET.SubElement(parent, tag, values)


def group(parent, name):
    return node(parent, "g", id=name)


def rect(parent, x, y, width, height, fill, edge=None):
    box = node(parent, "rect", x=x, y=y, width=width, height=height, fill=fill)
    if edge:
        box.attrib.update({"rx": "4.0", "stroke": edge, "stroke-width": "0.75"})
    return box


def points(pairs):
    return " ".join(f"{num(x)},{num(y)}" for x, y in pairs)


def stroke(parent, vertices, color, weight):
    return node(parent, "polyline", points=points(vertices), fill="none",
                stroke=color, stroke_width=weight, stroke_linejoin="miter")


def arrow(parent, name, vertices, color=BLUE):
    """Embed an explicit triangular tip so no editor-specific marker is needed."""
    item = group(parent, name)
    (x0, y0), (x, y) = vertices[-2:]
    length = math.hypot(x - x0, y - y0)
    ux, uy = (x - x0)/length, (y - y0)/length
    assert ux*uy == 0 and length >= 4.2
    bx, by = x - 4.2*ux, y - 4.2*uy
    weights = {BLUE: 1.0, ORANGE: 0.9, SKIP: 0.65}
    shaft = stroke(item, vertices[:-1] + [(bx + 0.35*ux, by + 0.35*uy)], color, weights[color])
    if color == ORANGE:
        shaft.set("stroke-dasharray", "3.0,2.2")
    node(item, "polygon", points=points([(x, y), (bx-1.5*uy, by+1.5*ux),
                                        (bx+1.5*uy, by-1.5*ux)]), fill=color)


@lru_cache(maxsize=None)
def typeface(size, bold):
    path = FONTS / ("timesbd.ttf" if bold else "times.ttf")
    return ImageFont.truetype(str(path), round(size*100))


def advance(value, size=LABEL, bold=False):
    return typeface(size, bold).getlength(value)/100


def text(parent, x, baseline, value, size=LABEL, *, chinese=False, color=INK, anchor="middle"):
    """A mixed-script label stays a single editable text object."""
    obj = node(parent, "text", x=x, y=baseline, text_anchor=anchor, fill=color,
               font_family=SONG if chinese else ROMAN, font_weight="400",
               font_size=size, font_style="normal")
    if isinstance(value, str):
        obj.text = value
    else:
        for part, family, weight in value:
            node(obj, "tspan", font_family=family, font_weight=weight).text = part
    return obj


def mixed_label(parent, x, baseline, prefix, symbol, zh):
    prefix += "（" if zh else " ("
    base = SONG if zh else ROMAN
    return text(parent, x, baseline, [(prefix, base, "400"), (symbol, ROMAN, "700"),
                                     ("）" if zh else ")", base, "400")], chinese=zh)


def unet_label(parent, x, baseline, prefix):
    return text(parent, x, baseline, [(prefix + " ", SONG, "400"), ("U-Net", ROMAN, "400")],
                chinese=True)


def equation(parent, baseline):
    # Small optical spaces at the two binary operators. All script positions
    # are absolute, so no renderer has to infer superscript scaling or offsets.
    tokens = [
        ("j", LABEL, True, 0, 0), ("1", SCRIPT, False, 1.95, 0.08),
        ("=", LABEL, False, 0, 1.15), ("B", LABEL, True, 0, 1.15),
        ("(", LABEL, False, 0, 0.15), ("B", LABEL, True, 0, 0),
        ("H", SCRIPT, False, -3.3, 0.15), ("B", LABEL, True, 0, 0.22),
        ("+", LABEL, False, 0, 0.88), ("Λ", LABEL, True, 0, 0.88),
        (")", LABEL, False, 0, 0), ("−1", SCRIPT, False, -3.3, 0.08),
        ("B", LABEL, True, 0, 0.18), ("H", SCRIPT, False, -3.3, 0.15),
        ("y", LABEL, True, 0, 0.16),
    ]
    span = sum(advance(s, size, bold) + gap for s, size, bold, _, gap in tokens)
    assert span < 76
    left = PROJECTION - span/2
    eq = group(parent, "closed-form-estimate")
    # Visio 2019 ignores baseline shifts within mixed-script text runs.
    # Give each term its own baseline and keep the entire expression grouped.
    x = left
    for value, size, bold, shift, gap in tokens:
        x += gap
        width = advance(value, size, bold)
        label = node(eq, "text", x=x+width/2, y=baseline+shift, text_anchor="middle",
                     font_family=ROMAN, font_size=size, fill=INK, font_style="normal",
                     font_weight="700" if bold else "400")
        node(label, "tspan", font_size=size).text = value
        x += width
    cx = left + advance("j", LABEL, True)/2
    node(eq, "path", d=f"M {num(cx-1.65)} {num(baseline-6.42)} l 1.65 -1.22 1.65 1.22",
         fill="none", stroke=INK, stroke_width=0.65, stroke_linejoin="round")


def background(svg, zh):
    panels = group(svg, "stage-panels")
    rect(panels, 0, 0, W, H, "#FFFFFF")
    columns = [
        (3.5, 76.5, "#EFEBF6", "输入", ["Input"]),
        (79.5, 284.5, "#E6F0FA", "第一阶段：证据门控变量投影",
         ["Stage 1: Evidence-Gated", "Variable Projection"]),
        (287.5, W-79.5, "#E6F4EC", "第二阶段：等变残差精修",
         ["Stage 2: Equivariant", "Residual Refinement"]),
        (W-76.5, W-3.5, "#FCE8E7", "输出", ["Output"]),
    ]
    for i, (left, right, color, title, en) in enumerate(columns):
        panel = group(panels, f"column-{i+1}")
        rect(panel, left, 4, right-left, 168.5, color)
        rect(panel, left, 175.5, right-left, 22.0, color)
        mid = (left+right)/2
        if zh:
            text(panel, mid, 190.0, title, STAGE, chinese=True)
        elif len(en)==1:
            text(panel, mid, 189.5, en[0], STAGE)
        else:
            text(panel, mid, 184.5, en[0], STAGE)
            text(panel, mid, 194.4, en[1], STAGE)


def pulse_card(parent, key, x, y, title, zh):
    block = group(parent, f"pulse-{key}")
    rect(block, x-CARD_W/2, y-CARD_H/2, CARD_W, CARD_H, "#FFFFFF", "#334E68")
    asset = ET.parse(ASSETS / f"asset_{key}.svg").getroot()
    trace = asset.find("{*}polyline")
    assert asset.get("viewBox") == "0 0 440 220" and trace.get("stroke") == "#1F5B99"
    coords = [tuple(map(float, pair.split(","))) for pair in trace.get("points").split()]
    assert len(coords) == (600 if key == "p" else 1800)
    # Direct coordinate conversion keeps each source vertex. The two receive
    # windows share the same height, offset, and physical amplitude scale.
    scale = 1/8
    line = stroke(block, [(x+(a-220)*scale, y+(b-110)*scale) for a, b in coords],
                  trace.get("stroke"), float(trace.get("stroke-width"))*scale)
    line.attrib.update({"id": f"trace-{key}", "stroke-linejoin": "round", "stroke-linecap": "round"})
    # An inward text box avoids spurious margins in Visio's SVG importer.
    if zh:
        text(block, x, y+27.15, title, chinese=True)
    elif key == "u":
        text(block, x+advance(title)/2, y+27.15, title, anchor="end")
    else:
        text(block, x-advance(title)/2, y+27.15, title, anchor="start")


def subtraction(parent, x, name):
    op = group(parent, name)
    node(op, "circle", cx=x, cy=TOP, r=RADIUS, fill="#FFFFFF", stroke=BLUE, stroke_width=0.75)
    stroke(op, [(x-2.58, TOP), (x+2.58, TOP)], BLUE, 0.85)
    text(op, x-9.25, TOP-3.85, "+", DETAIL, color=BLUE)
    text(op, x-6.85, TOP+11.0, "−", DETAIL, color=BLUE)


def matrix(parent, name, key, cx, cy, side):
    """Position MATLAB's cells without changing their colors, sizes or original order."""
    asset = ET.parse(ASSETS / f"asset_{key}.svg").getroot()
    if asset.get("viewBox") != f"0 0 {side} {side}":
        raise ValueError(f"Unexpected matrix dimensions for {key}")
    g = group(parent, name)
    # Use absolute coordinates to preserve editable subgroups in Visio.
    for item in asset:
        item.tag = item.tag.removeprefix(f"{{{NAMESPACE}}}")
        if item.tag not in ("rect", "line"):
            raise ValueError(f"Unexpected element in {key}: {item.tag}")
        for coord in ("x", "x1", "x2", "y", "y1", "y2"):
            if coord in item.attrib:
                center = cx if coord.startswith("x") else cy
                item.set(coord, num(center - side / 2 + float(item.get(coord))))
        g.append(item)


def stage_one(parent, zh):
    stage = group(parent, "evidence-gated-variable-projection")
    learner = group(stage, "delay-and-window")
    rect(learner, LEARNER-31.5, MAIN-17.75, 63, 35.5, SAND, BORDER)
    if zh:
        unet_label(learner, LEARNER, MAIN-2.3, "轻量")
        text(learner, LEARNER, MAIN+9, "（时延与窗形）", DETAIL, chinese=True)
    else:
        text(learner, LEARNER, MAIN-7.1, "Lightweight")
        text(learner, LEARNER, MAIN+2.9, "U-Net")
        text(learner, LEARNER, MAIN+12.5, "(Delay & Window)", DETAIL)

    matrix(stage, "dictionary", "B", DICTIONARY, MAIN, DICTIONARY_SIDE)
    mixed_label(stage, DICTIONARY, 122.9, "自适应字典" if zh else "Adaptive Dictionary", "B", zh)
    vp = group(stage, "variable-projection")
    rect(vp, PROJECTION-40.25, MAIN-20.5, 80.5, 41, PROJECTION_FILL, BLUE)
    if zh:
        text(vp, PROJECTION, MAIN-4.25, "闭式变量投影", chinese=True)
    else:
        text(vp, PROJECTION, MAIN-9.65, "Closed-Form")
        text(vp, PROJECTION, MAIN+0.20, "Variable Projection")
    equation(vp, MAIN+13.2)

    gate = group(stage, "evidence-gating")
    rect(gate, DICTIONARY-21.75, LOW-11.0, 43.5, 22, SAND, BORDER)
    if zh:
        text(gate, DICTIONARY, LOW+3.1, "证据门控", chinese=True)
    else:
        text(gate, DICTIONARY, LOW-2.1, "Evidence")
        text(gate, DICTIONARY, LOW+7.4, "Gating")
    matrix(stage, "regularization", "Lambda", PROJECTION, LOW, PENALTY_SIDE)
    mixed_label(stage, PROJECTION, 167.75, "逐原子正则" if zh else "Per-Atom Regularization", "Λ", zh)

    flow = group(stage, "projection-paths")
    arrow(flow, "template-to-unet", [(INPUT+CARD_W/2, MAIN), (LEARNER-31.5, MAIN)])
    arrow(flow, "features-to-unet", [(LEARNER, TOP), (LEARNER, MAIN-17.75)], ORANGE)
    arrow(flow, "unet-to-dictionary", [(LEARNER+31.5, MAIN), (DICTIONARY-DICTIONARY_SIDE/2, MAIN)])
    arrow(flow, "dictionary-to-solve", [(DICTIONARY+DICTIONARY_SIDE/2, MAIN), (PROJECTION-40.25, MAIN)])
    arrow(flow, "pulse-to-solve", [(213.0, TOP), (213.0, MAIN-20.5)])
    arrow(flow, "first-cancellation", [(SUB1, MAIN-20.5), (SUB1, TOP+RADIUS)])
    arrow(flow, "prior-to-evidence", [(LEARNER, MAIN+17.75), (LEARNER, LOW),
                                      (DICTIONARY-21.75, LOW)], ORANGE)
    # The caption is part of the dictionary block. Leave its glyphs clear.
    arrow(flow, "dictionary-to-evidence", [(DICTIONARY, 125.6), (DICTIONARY, LOW-11)], ORANGE)
    half = PENALTY_SIDE/2
    arrow(flow, "evidence-to-penalties", [(DICTIONARY+21.75, LOW), (PROJECTION-half, LOW)], ORANGE)
    arrow(flow, "penalties-to-solve", [(PROJECTION, LOW-half), (PROJECTION, MAIN+20.5)], ORANGE)


def stage_two(parent, zh):
    stage = group(parent, "equivariant-residual-refinement")
    x0, x1, x2, x3, x4, x5 = 295.5, 327.5, 331.0, 369.0, 372.5, 404.5
    outer, inner = 21.2, 11.5
    for name, left, right, h0, h1 in (("encoder", x0, x1, outer, inner),
                                       ("decoder", x4, x5, inner, outer)):
        node(stage, "polygon", id=name, points=points([(left, MAIN-h0), (right, MAIN-h1),
             (right, MAIN+h1), (left, MAIN+h0)]), fill=TEAL, stroke=OCEAN, stroke_width=0.75)
    bottle = rect(stage, x2, MAIN-11, x3-x2, 22, TEAL)
    bottle.attrib.update({"id": "dilated-bottleneck", "stroke": OCEAN, "stroke-width": "0.75"})
    stroke(stage, [(x1,MAIN), (x2,MAIN)], BLUE, 1)
    stroke(stage, [(x3,MAIN), (x4,MAIN)], BLUE, 1)
    centers = [(x0+x1)/2, (x2+x3)/2, (x4+x5)/2]
    words = [("复值", "编码器"), ("膨胀", "瓶颈"), ("复值", "解码器")] if zh else [
        ("Complex", "Encoder"), ("Dilated", "Bottleneck"), ("Complex", "Decoder")]
    for x, (top, bottom) in zip(centers, words):
        text(stage, x, MAIN-1.85, top, DETAIL, chinese=zh)
        text(stage, x, MAIN+6.65, bottom, DETAIL, chinese=zh)
    if zh:
        unet_label(stage, centers[1], 126.9, "复值残差")
    else:
        text(stage, centers[1], 126.9, "Complex Residual U-Net")

    for i, (offset, height) in enumerate(((6.0, 30.0), (21.0, 23.5))):
        x, end = x0+offset, x5-offset
        start = MAIN-outer + offset*(outer-inner)/(x1-x0)
        arrow(stage, f"encoder-skip-{i+1}", [(x,start), (x,MAIN-height),
                                             (end,MAIN-height), (end,start)], SKIP)
    arrow(stage, "bottleneck-skip", [(340,MAIN-11), (340,MAIN-17.15),
                                     (360,MAIN-17.15), (360,MAIN-11)], SKIP)
    arrow(stage, "estimate-to-encoder", [(PROJECTION+40.25, MAIN), (x0, MAIN)])
    arrow(stage, "residual-to-encoder", [(289.0, TOP), (289.0, MAIN)])
    arrow(stage, "second-cancellation", [(x5, MAIN), (SUB2, MAIN), (SUB2, TOP+RADIUS)])


def legend(parent, zh):
    g = group(parent, "path-key")
    labels = [("Complex Equivariant Path", "复值等变路径"),
              ("Real Phase-Invariant Path", "实值相位不变路径")]
    # Keep both arrow samples in the same slots in both language versions.
    widths = [advance(en, DETAIL) for en, _ in labels]
    left = W - 4.8 - sum(widths) - 2*21 - 13.5
    for i, ((en, cn), length) in enumerate(zip(labels, widths)):
        arrow(g, f"legend-path-{i}", [(left, 204.65), (left+17.7, 204.65)],
              ORANGE if i else BLUE)
        if zh:
            text(g, left+21, 207.0, cn, DETAIL, chinese=True, anchor="start")
        else:
            text(g, left+21+length, 206.8, en, DETAIL, anchor="end")
        left += 21+length+13.5


def chinese_font(svg):
    """Embed only the used glyphs when the local CJK collection is available."""
    from fontTools import subset
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    fallback = ("E:/Program Files/Microsoft Visual Studio/2022/Professional/Common7/IDE/"
                "Extensions/Xamarin/Android.Designer/java/data/fonts/NotoSerifCJK-Regular.ttc")
    collection = Path(os.environ.get("NOTO_SERIF_CJK_TTC", fallback))
    if not collection.is_file():
        if not (FONTS / "simsun.ttc").is_file():
            raise FileNotFoundError("Supply NotoSerifCJK-Regular.ttc in NOTO_SERIF_CJK_TTC")
        return
    font = TTFont(collection, fontNumber=2, recalcTimestamp=False)
    assert font["name"].getDebugName(1) == "Noto Serif CJK SC"
    glyphs = {ord(c) for t in svg.iter("text") for c in "".join(t.itertext()) if ord(c)>255}
    job = subset.Subsetter()
    job.populate(unicodes=glyphs | {32})
    job.subset(font)
    # Quadratic outlines preserve searchable embedded CID text in Chrome PDF.
    # Chrome otherwise converts CFF fonts to Type 3 at print time.
    builder = FontBuilder(font["head"].unitsPerEm, isTTF=True)
    builder.setupGlyphOrder(font.getGlyphOrder())
    builder.setupCharacterMap(font.getBestCmap())
    outlines = {}
    source = font.getGlyphSet()
    for name in font.getGlyphOrder():
        pen = TTGlyphPen(None)
        source[name].draw(Cu2QuPen(pen, max_err=0.5, reverse_direction=True))
        outlines[name] = pen.glyph()
    builder.setupGlyf(outlines)
    builder.setupHorizontalMetrics(font["hmtx"].metrics)
    builder.setupHorizontalHeader(ascent=font["hhea"].ascent, descent=font["hhea"].descent)
    for table in ("name", "OS/2"):
        builder.font[table] = font[table]
    builder.setupPost()
    builder.font.recalcTimestamp = False
    builder.font["head"].created = font["head"].created
    builder.font["head"].modified = font["head"].modified
    builder.font.flavor = "woff"
    stream = io.BytesIO()
    builder.font.save(stream)
    payload = base64.b64encode(stream.getvalue()).decode("ascii")
    style = node(node(svg, "defs"), "style", type="text/css")
    style.text = ("@font-face{font-family:'Noto Serif CJK SC';font-style:normal;font-weight:400;"
                  "src:url(data:font/woff;base64,"+payload+") format('woff')}")


def indent_groups(parent, depth=0):
    """Leave text and its inline spans untouched, including intentional spaces."""
    if parent.tag == "text" or not len(parent):
        return
    newline = "\n" + "  "*depth
    parent.text = newline + "  "
    for child in parent:
        indent_groups(child, depth+1)
        child.tail = newline + "  "
    parent[-1].tail = newline


def build(lang):
    zh = lang == "zh"
    svg = ET.Element("svg", {"xmlns": NAMESPACE, "width": "175mm", "height": "75mm",
                             "viewBox": "0 0 496.06 212.60", "version": "1.1",
                             "text-rendering": "geometricPrecision"})
    node(svg, "title").text = "ReCoVP-Hybrid 两阶段波形恢复" if zh else "ReCoVP-Hybrid waveform restoration"
    node(svg, "desc").text = (
        "第 20 个场景的第 2 个脉冲。两阶段依次相消。接收与恢复波形为同窗同标尺的脉压前同相分量。"
        "蓝色按 16 个原子的原始顺序展示自适应字典，每列自上而下覆盖 1800 点，每 15 点合计能量，"
        "以全图最高分箱能量为 0 dB，显示下限为 −40 dB。橙色按对数标度展示同序的 16 个正则系数，白色非对角元为零。" if zh else
        "Case 20, pulse 2. Two successive cancellations. Received and restored traces show "
        "the precompression I channel on identical axes. Each blue column shows one dictionary "
        "atom in selection order, with all 1800 samples running top to bottom. Energy in 15-sample "
        "bins is shown from -40 to 0 dB relative to the global peak bin. Orange shows the 16 "
        "corresponding penalties on a logarithmic scale. White off-diagonal entries are zero."
    )
    background(svg, zh)
    pulse_card(svg, "y", INPUT, TOP, "接收脉冲" if zh else "Received Pulse", zh)
    pulse_card(svg, "p", INPUT, MAIN, "发射模板" if zh else "Transmit Template", zh)
    pulse_card(svg, "u", OUTPUT_X, TOP, "恢复波形" if zh else "Restored Waveform", zh)
    stage_one(svg, zh)
    stage_two(svg, zh)
    rail = group(svg, "successive-cancellations")
    arrow(rail, "input-rail", [(INPUT+CARD_W/2, TOP), (SUB1-RADIUS, TOP)])
    arrow(rail, "interstage-rail", [(SUB1+RADIUS, TOP), (SUB2-RADIUS, TOP)])
    arrow(rail, "output-rail", [(SUB2+RADIUS, TOP), (OUTPUT_X-CARD_W/2, TOP)])
    subtraction(rail, SUB1, "subtract-first-estimate")
    subtraction(rail, SUB2, "subtract-refinement")
    legend(svg, zh)
    if zh:
        chinese_font(svg)
    indent_groups(svg)
    file = OUTPUT / f"Fig2_ReCoVP_Hybrid_{lang}.svg"
    file.write_text(ET.tostring(svg, encoding="unicode")+"\n", encoding="utf-8")
    return file


def publish(svg_path, work):
    chrome = os.environ.get("CHROME") or shutil.which("chrome") or "C:/Program Files/Google/Chrome/Application/chrome.exe"
    html = work / f"{svg_path.stem}.html"
    raw = html.with_suffix(".pdf")
    # An integer 21:9 print box avoids browser page-edge rounding at small sizes.
    css = ("@page{size:4032px 1728px;margin:0}body{margin:0}"
           "svg{display:block;width:4032px;height:1728px}")
    html.write_text(f'<!doctype html><meta charset="utf-8"><style>{css}</style>' +
                    svg_path.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run([chrome, "--headless", "--disable-extensions", "--disable-background-networking",
                    "--disable-gpu", "--disable-component-update", "--no-first-run",
                    "--no-default-browser-check", "--no-pdf-header-footer", "--virtual-time-budget=1500",
                    f"--user-data-dir={work/'browser'}", f"--print-to-pdf={raw}", html.as_uri()],
                   check=True, capture_output=True, timeout=55)
    with fitz.open(raw) as source, fitz.open() as dest:
        assert len(source)==1 and abs(source[0].rect.width/source[0].rect.height - 7/3)<1e-4
        page = dest.new_page(width=175*72/25.4, height=75*72/25.4)
        page.show_pdf_page(page.rect, source, 0, keep_proportion=False)
        fonts = [item[3] for item in page.get_fonts()]
        assert not page.get_images() and any("TimesNewRoman" in f for f in fonts), fonts
        assert all(row[2] != "Type3" for row in page.get_fonts())
        if svg_path.stem.endswith("zh"):
            assert any("NotoSerifCJKsc" in f or "SimSun" in f for f in fonts), fonts
        dest.set_metadata({"title": ET.parse(svg_path).findtext("{*}title"), "subject": "Figure 2"})
        dest.save(svg_path.with_suffix(".pdf"), garbage=4, deflate=True)
        page.get_pixmap(dpi=600).save(OUTPUT / (svg_path.stem+"_600dpi.png"))
        print(svg_path.name, "embedded vector fonts:", ", ".join(fonts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["en", "zh", "both"], default="both")
    parser.add_argument("--blue-projection", action="store_true",
                        help="Use a light blue fill for the closed-form projection block.")
    args = parser.parse_args()
    if args.blue_projection:
        PROJECTION_FILL = "#B3D5F2"
        OUTPUT = OUTPUT / "blue"
    evidence = json.loads((ASSETS/"verification.json").read_text(encoding="utf-8"))
    assert evidence["replayed_input_exact"] and evidence["copies_per_slice"] == 4
    matrices = json.loads((ASSETS/"matrix_verification.json").read_text(encoding="utf-8"))
    for field in ("case_id", "pulse_one_based", "seed", "epoch", "solver"):
        if matrices[field] != evidence[field]:
            raise ValueError(f"Pulse or model identity mismatch: {field}")
    for field in ("checkpoint_sha256", "case_sha256"):
        if matrices["provenance"][field] != evidence[field]:
            raise ValueError(f"Source mismatch: {field}")
    if matrices["matched_anchors_verified"] != 16 or matrices["stage1_relative_l2_error"] >= 1e-6:
        raise ValueError("Stage-1 replay failed")
    for key in ("y", "p", "u", "B", "Lambda"):
        content = (ASSETS / f"asset_{key}.svg").read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != matrices["svg_sha256"][key]:
            raise ValueError(f"Asset changed since the MATLAB replay: {key}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT, ignore_cleanup_errors=True) as tmp:
        for language in (["en", "zh"] if args.lang=="both" else [args.lang]):
            publish(build(language), Path(tmp))
