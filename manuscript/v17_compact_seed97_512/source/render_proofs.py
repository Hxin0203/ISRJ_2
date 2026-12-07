"""Render compact print-ready bilingual reading proofs from v17 Markdown via XeLaTeX."""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Per-figure sizing preserving aspect ratio, legibility, and tight float packing
FIG_SPECS = {
    "Fig1_isrj_timing": (0.82, 0.235),
    "Fig2_overview_en": (0.95, 0.285),
    "Fig2_overview_zh": (0.95, 0.285),
    "Fig3": (0.80, 0.265),
    "Fig4": (0.91, 0.240),
    "Fig5": (0.88, 0.225),
    "Fig6": (0.81, 0.244),
    "Fig7": (0.81, 0.244),
    "Fig8": (0.81, 0.244),
    "Fig9_independent_ci_en": (0.90, 0.225),
    "Fig9_independent_ci_zh": (0.90, 0.225),
}


def fix_ascii_quotes(s: str) -> str:
    """Convert paired straight ASCII double quotes to TeX typographic quotes in PDF only."""
    out = []
    open_q = True
    for ch in s:
        if ch == '"':
            out.append("``" if open_q else "''")
            open_q = not open_q
        else:
            out.append(ch)
    return "".join(out)


def plain(s: str) -> str:
    s = fix_ascii_quotes(s)
    chars = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "−": r"\ensuremath{-}",
        "±": r"\ensuremath{\pm}",
        "×": r"\ensuremath{\times}",
        "→": r"\ensuremath{\to}",
        "≤": r"\ensuremath{\le}",
        "≥": r"\ensuremath{\ge}",
        "μ": r"\ensuremath{\mu}",
        "°": r"\ensuremath{^\circ}",
        "Δ": r"\ensuremath{\Delta}",
        "／": "/",
        "–": "--",
    }
    return "".join(chars.get(c, c) for c in s)


def inline(s: str) -> str:
    token_re = re.compile(
        r"(\$[^$\n]+\$|<https?://[^>]+>|<sup>[^<]+</sup>|`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*)"
    )
    parts = token_re.split(s)
    out = []
    for item in parts:
        if not item:
            continue
        if item.startswith("$"):
            out.append(item)
        elif item.startswith("<http"):
            out.append(r"\url{" + item[1:-1] + "}")
        elif item.startswith("<sup>"):
            out.append(r"\textsuperscript{" + plain(item[5:-6]) + "}")
        elif item.startswith("`"):
            inner = item[1:-1]
            if len(inner) >= 24 and re.fullmatch(r"[0-9a-fA-F_./-]+", inner):
                out.append(r"{\footnotesize\nolinkurl{" + inner + "}}")
            elif ("_" in inner or "/" in inner or inner.endswith((".md", ".csv", ".py"))) and " " not in inner:
                out.append(r"{\small\texttt{" + plain(inner) + "}}")
            else:
                out.append(plain(inner))
        elif item.startswith("**"):
            out.append(r"\textbf{" + inline(item[2:-2]) + "}")
        elif item.startswith("*") and len(item) >= 2:
            out.append(r"\textit{" + inline(item[1:-1]) + "}")
        else:
            out.append(plain(item))
    return "".join(out)


def tex_table(n: int, caption: str, raw: str, note: str | None = None, v16_style: bool = False) -> list[str]:
    cells = [[v.strip() for v in line.strip().strip("|").split("|")] for line in raw.splitlines()]
    cols = len(cells[0])
    assert all(len(row) == cols for row in cells), f"Table {n} column mismatch"
    stretch = "1.16" if v16_style else ("1.06" if n <= 2 else "1.08")
    pad = "4pt" if v16_style else "3.6pt"
    out = [
        r"\begin{table}[!htbp]\centering",
        r"\caption{" + inline(caption) + "}",
        rf"\footnotesize\renewcommand{{\arraystretch}}{{{stretch}}}\setlength{{\tabcolsep}}{{{pad}}}",
    ]
    text_table = n <= 2
    if text_table:
        col1 = ".22" if v16_style else ".195"
        out.append(
            rf"\begin{{tabularx}}{{\linewidth}}{{@{{}}>{{\raggedright\arraybackslash}}p{{{col1}\linewidth}}>{{\raggedright\arraybackslash}}X@{{}}}}"
        )
    else:
        out.extend([r"\begin{lrbox}{\tablesizebox}", r"\begin{tabular}{@{}l" + "c" * (cols - 1) + "@{}}"])
    out.extend([r"\toprule", " & ".join(inline(c) for c in cells[0]) + r"\\\midrule"])
    for ridx, row in enumerate(cells[2:]):
        if n == 4 and ridx in (6, 9):
            out.append(r"\midrule")
        if n == 6 and ridx == 7:
            out.append(r"\midrule")
        formatted = []
        for i, cell in enumerate(row):
            if n == 6 and i >= 2 and " [" in cell:
                point, ci = cell.split(" ", 1)
                formatted.append(
                    r"\shortstack{" + inline(point) + r"\\[-1.2pt]{\scriptsize " + inline(ci) + "}}"
                )
            else:
                formatted.append(inline(cell))
        row_end = (r"\\[2.2pt]" if v16_style else r"\\[1.4pt]") if n == 6 else r"\\"
        out.append(" & ".join(formatted) + row_end)
    out.append(r"\bottomrule")
    if text_table:
        out.append(r"\end{tabularx}")
    else:
        out.extend([
            r"\end{tabular}\end{lrbox}",
            r"\ifdim\wd\tablesizebox>\linewidth\resizebox{\linewidth}{!}{\usebox{\tablesizebox}}\else\usebox{\tablesizebox}\fi",
        ])
    if note:
        out.append(r"\par\vspace{2pt}\parbox{\linewidth}{\scriptsize\raggedright " + inline(note) + "}")
    out.append(r"\end{table}")
    return out


def resolve_fig(rel_path: str) -> str:
    p = Path(rel_path)
    pdf_cand = ROOT / p.with_suffix(".pdf")
    if pdf_cand.exists():
        return p.with_suffix(".pdf").as_posix()
    return p.as_posix()


def document(md: str, zh: bool, v16_style: bool = False) -> str:
    blocks = [b for b in md.strip().split("\n\n") if b.strip() and b.strip() != "---"]
    first = blocks.index("## 摘要" if zh else "## Abstract")

    if v16_style:
        doc_cls = (
            r"\documentclass[UTF8,10.5pt,a4paper,fontset=windows]{ctexart}"
            if zh
            else r"\documentclass[10.5pt,a4paper]{article}"
        )
        geom = r"\usepackage[top=20mm,bottom=22mm,left=20mm,right=20mm]{geometry}"
        spacing = [
            r"\captionsetup{font=small,labelfont=bf,labelsep=period,skip=5pt}",
            r"\setlength{\parskip}{2pt plus 1pt minus .5pt}\setlength{\parindent}{1.35em}",
            r"\setlength{\emergencystretch}{3.5em}\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}",
            r"\renewcommand{\floatpagefraction}{.78}\setcounter{totalnumber}{4}",
        ]
    else:
        doc_cls = (
            r"\documentclass[UTF8,10pt,a4paper,fontset=windows]{ctexart}"
            if zh
            else r"\documentclass[10pt,a4paper]{article}"
        )
        geom = r"\usepackage[top=15.2mm,bottom=16.2mm,left=16mm,right=16mm]{geometry}"
        heading_cfg = (
            [
                r"\ctexset{section={format=\large\bfseries\raggedright,beforeskip=9.5pt plus 2pt minus 1pt,afterskip=4.5pt plus 1pt},subsection={format=\normalsize\bfseries\raggedright,beforeskip=6.5pt plus 1.5pt minus 1pt,afterskip=3pt plus 1pt}}",
            ]
            if zh
            else [
                r"\makeatletter",
                r"\renewcommand\section{\@startsection{section}{1}{\z@}{-1.85ex plus -.4ex minus -.2ex}{0.9ex plus .2ex}{\normalfont\large\bfseries}}",
                r"\renewcommand\subsection{\@startsection{subsection}{2}{\z@}{-1.35ex plus -.3ex minus -.15ex}{0.55ex plus .15ex}{\normalfont\normalsize\bfseries}}",
                r"\makeatother",
            ]
        )
        spacing = [
            r"\captionsetup{font=footnotesize,labelfont=bf,labelsep=period,skip=3.5pt}",
            r"\setlength{\parskip}{1.4pt plus 0.6pt minus 0.3pt}\setlength{\parindent}{1.3em}",
            r"\setlength{\emergencystretch}{3.5em}",
            r"\setlength{\textfloatsep}{7.5pt plus 1.5pt minus 1.5pt}",
            r"\setlength{\floatsep}{6pt plus 1.5pt minus 1.5pt}",
            r"\setlength{\intextsep}{7.5pt plus 1.5pt minus 1.5pt}",
            r"\makeatletter",
            r"\g@addto@macro\normalsize{%",
            r"  \setlength\abovedisplayskip{5pt plus 1.2pt minus 1.2pt}%",
            r"  \setlength\belowdisplayskip{5pt plus 1.2pt minus 1.2pt}%",
            r"  \setlength\abovedisplayshortskip{2.8pt plus 1pt}%",
            r"  \setlength\belowdisplayshortskip{3.2pt plus 1pt}%",
            r"}",
            r"\makeatother",
            *heading_cfg,
            r"\renewcommand{\topfraction}{.90}\renewcommand{\bottomfraction}{.85}\renewcommand{\textfraction}{.08}",
            r"\renewcommand{\floatpagefraction}{.78}\setcounter{topnumber}{4}\setcounter{totalnumber}{6}",
        ]

    setup = [
        doc_cls,
        r"\usepackage{fontspec,amsmath,amssymb,graphicx,array,booktabs,tabularx,caption,placeins,xurl}",
        geom,
        r"\usepackage[unicode,hidelinks]{hyperref}",
        r"\setmainfont{TeX Gyre Termes}",
        *spacing,
        r"\pagestyle{plain}\raggedbottom\urlstyle{same}",
        r"\newsavebox{\tablesizebox}\newsavebox{\measureeq}",
        r"\newcommand{\fitmath}[1]{\sbox{\measureeq}{$\displaystyle #1$}\ifdim\wd\measureeq>.91\linewidth\resizebox{.91\linewidth}{!}{\usebox{\measureeq}}\else\usebox{\measureeq}\fi}",
    ]
    if zh:
        setup.append(r"\renewcommand{\figurename}{图}\renewcommand{\tablename}{表}")
    else:
        setup.append(r"\renewcommand{\figurename}{Fig.}\renewcommand{\tablename}{Table}")

    title_size = (
        r"\fontsize{12.8pt}{17.5pt}\selectfont\bfseries "
        if zh
        else r"\fontsize{13.5pt}{17pt}\selectfont\bfseries "
    )
    setup += [
        r"\begin{document}",
        r"\begin{center}{" + title_size + inline(blocks[0][2:]) + r"\par}\vspace{5pt}",
        inline(blocks[1]) + r"\par\vspace{2.5pt}" + (r"\scriptsize" if zh else r"\footnotesize"),
    ]
    setup.extend(inline(x) + r"\par" for x in blocks[2:first])
    setup += [
        r"\end{center}\vspace{-4pt}",
        r"\noindent\textbf{" + ("摘要：" if zh else "Abstract---") + "}" + inline(blocks[first + 1]) + r"\par",
        r"\smallskip\noindent{\small " + inline(blocks[first + 2]) + r"}\par",
    ]

    rest = blocks[first + 3 :]
    idx = 0
    refs = False
    while idx < len(rest):
        b = rest[idx]
        idx += 1
        if b.startswith("#"):
            level, title = b.split(" ", 1)
            refs = title in ("参考文献", "References")
            if level == "##":
                if v16_style or refs:
                    setup.append(r"\FloatBarrier")
                setup.append(r"\section*{" + inline(title) + "}")
            else:
                setup.append(r"\subsection*{" + inline(title) + "}")
            if refs:
                if v16_style:
                    setup.append(r"\small\setlength{\parindent}{0pt}\setlength{\parskip}{3pt}\raggedright")
                else:
                    setup.append(r"\footnotesize\setlength{\parindent}{0pt}\setlength{\parskip}{1.1pt}\raggedright")
            continue
        if b.startswith('<a id="'):
            continue
        if b.startswith("$$"):
            m_tag = re.search(r"\\tag\{(\d+)\}", b)
            eq = re.sub(r"\\tag\{\d+\}", "", b.strip("$\n ")).strip()
            if m_tag:
                n = m_tag.group(1)
                setup += [r"\begin{equation*}", r"\fitmath{" + eq + r"}\tag{" + n + r"}", r"\end{equation*}"]
            else:
                setup += [r"\begin{equation*}", r"\fitmath{" + eq + r"}", r"\end{equation*}"]
            continue
        if b.startswith("!["):
            raw_path = re.search(r"\]\(([^)]+)\)", b).group(1)
            name = resolve_fig(raw_path)
            stem = Path(raw_path).stem
            cap_block = rest[idx]
            idx += 1
            caption = re.sub(r"^\*\*(?:图|Fig\.) \d+\.\*\*\s+", "", cap_block)
            if v16_style:
                w_frac, h_frac = 0.96, 0.37
            else:
                w_frac, h_frac = FIG_SPECS.get(stem, (0.84, 0.24))
            setup += [
                r"\begin{figure}[!htbp]\centering",
                rf"\includegraphics[width={w_frac:.2f}\linewidth,height={h_frac:.3f}\textheight,keepaspectratio]{{{name}}}",
                r"\caption{" + inline(caption) + "}",
                r"\end{figure}",
            ]
            continue
        if re.match(r"^\*\*(?:表|Table) \d+\.", b):
            m_tbl = re.fullmatch(r"\*\*(?:表|Table) (\d+)\. (.+)\*\*", b.strip())
            assert m_tbl, f"Unparsed table caption: {b}"
            tbl_raw = rest[idx]
            idx += 1
            note = None
            if idx < len(rest) and re.match(r"^\*(?:注|Note)\*", rest[idx]):
                note = rest[idx]
                idx += 1
            setup.extend(tex_table(int(m_tbl[1]), m_tbl[2], tbl_raw, note, v16_style=v16_style))
            continue
        lines = b.splitlines()
        if all(re.match(r"^\d+\.\s+", ln) for ln in lines):
            sep = "2pt" if v16_style else "1pt"
            tsep = "" if v16_style else r"\setlength{\topsep}{2pt}"
            setup.append(rf"\begin{{enumerate}}\setlength{{\itemsep}}{{{sep}}}\setlength{{\parskip}}{{0pt}}\setlength{{\parsep}}{{0pt}}{tsep}")
            for ln in lines:
                body = re.sub(r"^\d+\.\s+", "", ln)
                setup.append(r"\item " + inline(body))
            setup.append(r"\end{enumerate}")
            continue
        if all(re.match(r"^- ", ln) for ln in lines):
            sep = "2pt" if v16_style else "1pt"
            tsep = "" if v16_style else r"\setlength{\topsep}{2pt}"
            setup.append(rf"\begin{{itemize}}\setlength{{\itemsep}}{{{sep}}}\setlength{{\parskip}}{{0pt}}\setlength{{\parsep}}{{0pt}}{tsep}")
            for ln in lines:
                setup.append(r"\item " + inline(ln[2:]))
            setup.append(r"\end{itemize}")
            continue
        prefix = r"\noindent\hangindent=1.7em\hangafter=1 " if refs else ""
        setup.append(prefix + inline(b) + r"\par")

    setup.append(r"\end{document}")
    return "\n".join(setup) + "\n"


def count_pdf_pages(pdf_path: Path) -> int:
    import fitz  # PyMuPDF
    with fitz.open(pdf_path) as doc:
        return len(doc)


def render(zh: bool, v16_style: bool = False, write_outputs: bool = True) -> dict:
    suffix = "zh" if zh else "en"
    md_path = ROOT / ("ReCoVP_Hybrid_终稿_v17_" + ("中文版" if zh else "英文版") + ".md")
    tex = document(md_path.read_text(encoding="utf-8"), zh, v16_style=v16_style)
    if write_outputs:
        (ROOT / "source" / f"main_{suffix}.tex").write_text(tex, encoding="utf-8", newline="\n")
    with tempfile.TemporaryDirectory(prefix=f"recovp-v17-{suffix}-") as td:
        d = Path(td)
        (d / "figures").mkdir()
        for f in (ROOT / "figures").iterdir():
            if f.suffix.lower() in (".pdf", ".png"):
                shutil.copyfile(f, d / "figures" / f.name)
        (d / "main.tex").write_text(tex, encoding="utf-8")
        for _ in range(2):
            proc = subprocess.run(
                ["xelatex", "-halt-on-error", "-interaction=nonstopmode", "main.tex"],
                cwd=d,
                capture_output=True,
                timeout=180,
            )
            if proc.returncode:
                tail = proc.stdout.decode("utf-8", errors="replace")[-2800:]
                raise RuntimeError(f"XeLaTeX failed ({suffix}):\n{tail}")
        log = (d / "main.log").read_text(encoding="utf-8", errors="replace")
        warnings = [
            s
            for s in log.splitlines()
            if re.search(r"Overfull|Missing character|undefined references|multiply defined", s)
        ]
        tmp_pdf = d / "main.pdf"
        pages = count_pdf_pages(tmp_pdf)
        size_b = tmp_pdf.stat().st_size
        out_name = md_path.with_suffix(".pdf").name
        if write_outputs:
            shutil.copyfile(tmp_pdf, md_path.with_suffix(".pdf"))
        return {
            "engine": "XeLaTeX",
            "passes": 2,
            "layout_profile": "v16_baseline_10.5pt" if v16_style else "v17_compact_10pt",
            "pdf": out_name,
            "pages": pages,
            "size_bytes": size_b,
            "layout_warnings": warnings,
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("language", choices=("zh", "en", "both"))
    ap.add_argument("--v16-diagnostic", action="store_true", help="Also report page count under exact v16 10.5pt/20mm layout without overwriting PDFs.")
    args = ap.parse_args()
    langs = ("zh", "en") if args.language == "both" else (args.language,)
    (ROOT / "quality").mkdir(exist_ok=True)
    for lg in langs:
        res = render(lg == "zh", v16_style=False, write_outputs=True)
        if args.v16_diagnostic:
            diag = render(lg == "zh", v16_style=True, write_outputs=False)
            res["v16_layout_pages_prose_only"] = diag["pages"]
        (ROOT / "quality" / f"proof_{lg}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(lg, json.dumps(res, ensure_ascii=False))
