"""Draw Fig. 1 in Chinese and English.

Run `python generate_fig1_isrj_svg.py --svg-only` with the standard library.
Omit --svg-only to also print vector PDFs and 600 dpi PNGs using Chrome
and PyMuPDF. Set CHROME to the browser executable if necessary.
"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
WIDTH, HEIGHT = 1120, 560
PRINT_WIDTH_MM = 175
LEFT, TOP = 220, 134
SLOT, ROW, GAP = 68, 44, 34
PERIOD = 4 * SLOT
END = LEFT + 3 * PERIOD
AXIS_Y = TOP + 3 * (ROW + GAP) + ROW
ROMAN = "Times New Roman, STIX Two Text, Liberation Serif, Georgia, serif"
SONG = "SimSun, Songti SC, Noto Serif CJK SC, serif"
HEI = "Microsoft YaHei, SimHei, sans-serif"
INK, MUTED = "#1A1A1A", "#374151"
AXIS, EXTENSION, GUIDE = "#2C4A63", "#4A657B", "#B0BECB"
STYLES = {
    "sample": ("#FDE4C3", "#B87333", 1.6),
    "replay1": ("#AED0EE", "#2F5E8C", 1.6),
    "replay2": ("#B7D6D6", "#3B6E73", 1.6),
    "replay3": ("#F2C4C0", "#A85852", 1.6),
    "unsampled": ("#EEF1F6", "#B0BECB", 1.2),
    "idle": ("#F8FAFC", "#DCE4EC", 1.0),
}
LABELS = {
    "en": {
        "title": "Equal-slot sampling and replay schedules for ISRJ",
        "pulse": "Radar pulse",
        "descriptions": ("Sampling windows", "Direct replay", "Repeated replay", "Circular replay"),
        "time": "Time",
        "legend": ("Sampling", "Replay of S_1", "Replay of S_2", "Replay of S_3",
                   "Unsampled pulse", "Idle"),
        "note": "T_p = 3T_s = 12T_w; τ_f = T_g = 0. Circular replay: newest slice first.",
    },
    "zh": {
        "title": "间歇采样转发干扰的等时隙调度",
        "pulse": "雷达发射脉冲",
        "descriptions": ("采样窗口", "直接转发", "重复转发", "循环转发"),
        "time": "时间",
        "legend": ("切片采样", "转发 S_1", "转发 S_2", "转发 S_3", "未采样脉冲", "空闲时段"),
        "note": "T_p = 3T_s = 12T_w，τ_f = T_g = 0；ISCRJ 按最新切片优先顺序循环重放。",
    },
}


def schedule():
    """The first slot captures a slice. The remaining three may carry replays."""
    rows = {key: [] for key in ("pulse", "ISDRJ", "ISRRJ", "ISCRJ")}
    for k in range(1, 4):
        for row in rows.values():
            row.append(("sample", k))
        rows["pulse"].extend([("unsampled", None)] * 3)
        rows["ISDRJ"].extend([(f"replay{k}", k), ("idle", None), ("idle", None)])
        rows["ISRRJ"].extend([(f"replay{k}", k)] * 3)
        for stored in range(k, 0, -1):
            rows["ISCRJ"].append((f"replay{stored}", stored))
        rows["ISCRJ"].extend([("idle", None)] * (3 - k))
    return rows


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def line(parent, x1, y1, x2, y2, color, weight, **attrs):
    element(parent, "line", x1=x1, y1=y1, x2=x2, y2=y2, stroke=color,
            stroke_width=weight, **attrs)


def swatch(parent, name, x, y, width, height, state):
    fill, edge, weight = STYLES[state]
    element(parent, "rect", id=name, x=x, y=y, width=width, height=height,
            fill=fill, stroke=edge, stroke_width=weight)


def label(parent, x, y, content, size, *, anchor="middle", color=INK,
          font=ROMAN, bold=False, italic=False):
    text = element(parent, "text", x=x, y=y, text_anchor=anchor, fill=color,
                   font_family=font, font_size=size, font_weight=700 if bold else 400,
                   font_style="italic" if italic else "normal")
    text.text = content
    return text


def math_label(parent, x, y, content, size, *, anchor="middle", color=INK, bold_slice=False):
    """Keep editable, baseline-aligned spans in one centered SVG text object."""
    text = label(parent, x, y, None, size, anchor=anchor, color=color)
    tokens = re.split(r"([STτ]_[123pswfg]|[\u3000-\u9fff，；]+)", content)
    lowered = False
    for token in tokens:
        if not token:
            continue
        style = {"dy": -4} if lowered else {}
        lowered = "_" in token
        if lowered:
            symbol, sub = token.split("_")
            weight = 700 if bold_slice and symbol == "S" else 400
            element(text, "tspan", font_style="italic", font_weight=weight, **style).text = symbol
            element(text, "tspan", font_size="70%", dy=4,
                    font_style="normal" if sub.isdigit() else "italic").text = sub
        else:
            if ord(token[0]) >= 0x3000:
                style["font_family"] = SONG
            element(text, "tspan", **style).text = token


def draw_rows(svg, labels, zh):
    guides = element(svg, "g", id="period-guides")
    for i in range(4):
        x = LEFT + i * PERIOD
        line(guides, x, TOP, x, AXIS_Y, GUIDE, 1, stroke_dasharray="4,4")

    # Paint the pale cells first so that their outlines never obscure a replay.
    pale = element(svg, "g", id="unsampled-and-idle")
    active = element(svg, "g", id="sampling-and-replay")
    symbols = element(svg, "g", id="slice-symbols")
    headings = element(svg, "g", id="row-labels")
    for index, (name, row) in enumerate(schedule().items()):
        y = TOP + index * (ROW + GAP)
        middle = y + ROW / 2
        for slot, (state, k) in enumerate(row):
            x = LEFT + slot * SLOT
            swatch(active if k else pale, f"{name}-slot-{slot}", x, y, SLOT, ROW, state)
            if k:
                math_label(symbols, x + SLOT / 2, middle + 5.6, f"S_{k}", 23.5, bold_slice=True)

        first = index == 0
        label(headings, 196, middle - 3.5, labels["pulse"] if first else name,
              20.5 if zh and first else 22, font=HEI if zh and first else ROMAN,
              bold=True, anchor="end")
        label(headings, 196, middle + 18.8, labels["descriptions"][index],
              18.5 if zh else 19.5, color=MUTED, italic=first and not zh,
              font=SONG if zh else ROMAN, anchor="end")


def arrowhead(parent, x, y, direction):
    back = x - direction * 10
    element(parent, "polygon", points=f"{x},{y} {back},{y-4.6} {back},{y+4.6}", fill=AXIS)


def draw_dimensions(svg):
    group = element(svg, "g", id="time-dimensions")
    line(group, LEFT, 34, LEFT, TOP - 6, EXTENSION, 0.9)
    for sub, slots, y in (("p", 12, 41), ("s", 4, 77), ("w", 1, 113)):
        right = LEFT + slots * SLOT
        dim = element(group, "g", id=f"duration-T{sub}")
        line(dim, right, y - 7, right, TOP - 6, EXTENSION, 0.9)
        line(dim, LEFT + 9, y, right - 9, y, AXIS, 1.4)
        arrowhead(dim, LEFT, y, -1)
        arrowhead(dim, right, y, 1)
        math_label(dim, (LEFT + right) / 2, y - 11.5, f"T_{sub}", 21.5)


def draw_axis(svg, labels, zh):
    group = element(svg, "g", id="time-axis")
    line(group, LEFT, AXIS_Y, END + 15, AXIS_Y, AXIS, 1.5)
    arrowhead(group, END + 24, AXIS_Y, 1)
    for i, mark in enumerate(("0", "T_s", "2T_s", "3T_s")):
        x = LEFT + i * PERIOD
        line(group, x, AXIS_Y, x, AXIS_Y + 6, AXIS, 1.5)
        math_label(group, x, AXIS_Y + 29, mark, 20)
    label(group, END + 32, AXIS_Y + 6.5, labels["time"], 18.5 if zh else 19.5,
          font=SONG if zh else ROMAN, anchor="start")


def draw_key(svg, labels, zh):
    group = element(svg, "g", id="legend")
    # Shared swatch positions accommodate both the English and Chinese labels.
    positions = (120, 267, 421, 575, 729, 918)
    for x, state, caption in zip(positions, STYLES, labels["legend"], strict=True):
        swatch(group, f"key-{state}", x, 472, 24, 14, state)
        math_label(group, x + 32, 485, caption, 17.5 if zh else 18, anchor="start")
    note = element(svg, "g", id="time-assumptions")
    math_label(note, WIDTH / 2, 535, labels["note"], 17.5, color=MUTED)


def build(lang):
    zh = lang == "zh"
    labels = LABELS[lang]
    height_mm = PRINT_WIDTH_MM * HEIGHT / WIDTH
    svg = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg", "version": "1.1",
                             "width": f"{PRINT_WIDTH_MM}mm", "height": f"{height_mm}mm",
                             "viewBox": f"0 0 {WIDTH} {HEIGHT}", "text-rendering": "geometricPrecision"})
    element(svg, "title").text = labels["title"]
    element(svg, "rect", x=0, y=0, width=WIDTH, height=HEIGHT, fill="#FFFFFF")
    draw_rows(svg, labels, zh)
    draw_dimensions(svg)
    draw_axis(svg, labels, zh)
    draw_key(svg, labels, zh)

    # Whitespace inside a text element would add spaces between S and its index.
    for group in svg.iter("g"):
        group.text = "\n"
        for child in group:
            child.tail = "\n"
    for child in svg:
        child.tail = "\n"
    target = OUT / f"Fig1_isrj_schedule_{lang}.svg"
    target.write_text(ET.tostring(svg, encoding="unicode") + "\n", encoding="utf-8")
    return target


def publish(svg, work):
    """Print SVG text and shapes as vectors and rasterize the final page at 600 dpi."""
    import fitz

    chrome = (os.getenv("CHROME") or shutil.which("chrome") or shutil.which("chromium")
              or "C:/Program Files/Google/Chrome/Application/chrome.exe")
    html = work / f"{svg.stem}.html"
    pdf = html.with_suffix(".pdf")
    css = ("@page{size:4032px 2016px;margin:0}body{margin:0}"
           "svg{display:block;width:4032px;height:2016px;print-color-adjust:exact}")
    html.write_text(f'<!doctype html><meta charset="utf-8"><style>{css}</style>' +
                    svg.read_text(encoding="utf-8"), encoding="utf-8")
    subprocess.run([chrome, "--headless", "--disable-extensions", "--disable-background-networking",
                    "--disable-gpu", "--disable-component-update", "--no-first-run",
                    "--no-default-browser-check", "--no-pdf-header-footer",
                    f"--user-data-dir={work / 'browser'}", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, capture_output=True, timeout=55)
    with fitz.open(pdf) as source, fitz.open() as dest:
        if len(source) != 1 or abs(source[0].rect.width / source[0].rect.height - 2) > 1e-4:
            raise ValueError("Unexpected print size")
        width_pt = PRINT_WIDTH_MM * 72 / 25.4
        page = dest.new_page(width=width_pt, height=width_pt * HEIGHT / WIDTH)
        page.show_pdf_page(page.rect, source, 0, keep_proportion=False)
        if page.get_images() or not page.get_fonts():
            raise ValueError("Expected a vector page with live text")
        dest.set_metadata({"title": ET.parse(svg).findtext("{*}title"), "subject": "Figure 1"})
        dest.save(svg.with_suffix(".pdf"), garbage=4, deflate=True)
        page.get_pixmap(dpi=600).save(svg.with_name(svg.stem + "_600dpi.png"))
        print(svg.name, [font[3] for font in page.get_fonts()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("en", "zh", "both"), default="both")
    parser.add_argument("--svg-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    targets = [build(lang) for lang in (("en", "zh") if args.lang == "both" else (args.lang,))]
    if not args.svg_only:
        with tempfile.TemporaryDirectory(dir=ROOT, ignore_cleanup_errors=True) as tmp:
            for target in targets:
                publish(target, Path(tmp))
