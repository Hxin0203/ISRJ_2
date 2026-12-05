"""Render print-ready bilingual reading proofs from v16 Markdown via XeLaTeX."""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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


def tex_table(n: int, caption: str, raw: str, note: str | None = None) -> list[str]:
    cells = [[v.strip() for v in line.strip().strip("|").split("|")] for line in raw.splitlines()]
    cols = len(cells[0])
    assert all(len(row) == cols for row in cells), f"Table {n} column mismatch"
    out = [
        r"\begin{table}[htbp]\centering",
        r"\caption{" + inline(caption) + "}",
        r"\footnotesize\renewcommand{\arraystretch}{1.16}\setlength{\tabcolsep}{4pt}",
    ]
    text_table = n <= 2
    if text_table:
        out.append(
            r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{.22\linewidth}>{\raggedright\arraybackslash}X@{}}"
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
                    r"\shortstack{" + inline(point) + r"\\[-1pt]{\scriptsize " + inline(ci) + "}}"
                )
            else:
                formatted.append(inline(cell))
        out.append(" & ".join(formatted) + (r"\\[2.2pt]" if n == 6 else r"\\"))
    out.append(r"\bottomrule")
    if text_table:
        out.append(r"\end{tabularx}")
    else:
        out.extend([
            r"\end{tabular}\end{lrbox}",
            r"\ifdim\wd\tablesizebox>\linewidth\resizebox{\linewidth}{!}{\usebox{\tablesizebox}}\else\usebox{\tablesizebox}\fi",
        ])
    if note:
        out.append(r"\par\vspace{3pt}\parbox{\linewidth}{\scriptsize\raggedright " + inline(note) + "}")
    out.append(r"\end{table}")
    return out


def resolve_fig(rel_path: str) -> str:
    p = Path(rel_path)
    pdf_cand = ROOT / p.with_suffix(".pdf")
    if pdf_cand.exists():
        return p.with_suffix(".pdf").as_posix()
    return p.as_posix()


def document(md: str, zh: bool) -> str:
    blocks = [b for b in md.strip().split("\n\n") if b.strip() and b.strip() != "---"]
    first = blocks.index("## 摘要" if zh else "## Abstract")
    setup = [
        r"\documentclass[UTF8,10.5pt,a4paper,fontset=windows]{ctexart}"
        if zh
        else r"\documentclass[10.5pt,a4paper]{article}",
        r"\usepackage{fontspec,amsmath,amssymb,graphicx,array,booktabs,tabularx,caption,placeins,xurl}",
        r"\usepackage[top=20mm,bottom=22mm,left=20mm,right=20mm]{geometry}",
        r"\usepackage[unicode,hidelinks]{hyperref}",
        r"\setmainfont{TeX Gyre Termes}",
        r"\captionsetup{font=small,labelfont=bf,labelsep=period,skip=5pt}",
        r"\setlength{\parskip}{2pt plus 1pt minus .5pt}\setlength{\parindent}{1.35em}",
        r"\setlength{\emergencystretch}{3.5em}\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}",
        r"\pagestyle{plain}\raggedbottom\urlstyle{same}\renewcommand{\floatpagefraction}{.78}\setcounter{totalnumber}{4}",
        r"\newsavebox{\tablesizebox}\newsavebox{\measureeq}",
        r"\newcommand{\fitmath}[1]{\sbox{\measureeq}{$\displaystyle #1$}\ifdim\wd\measureeq>.91\linewidth\resizebox{.91\linewidth}{!}{\usebox{\measureeq}}\else\usebox{\measureeq}\fi}",
    ]
    if zh:
        setup.append(r"\renewcommand{\figurename}{图}\renewcommand{\tablename}{表}")
    else:
        setup.append(r"\renewcommand{\figurename}{Fig.}\renewcommand{\tablename}{Table}")

    title_size = r"\fontsize{13.2pt}{18.5pt}\selectfont\bfseries " if zh else r"\Large\bfseries "
    setup += [
        r"\begin{document}",
        r"\begin{center}{" + title_size + inline(blocks[0][2:]) + r"\par}\vspace{7pt}",
        inline(blocks[1]) + r"\par\vspace{4pt}\small",
    ]
    setup.extend(inline(x) + r"\par" for x in blocks[2:first])
    setup += [
        r"\end{center}",
        r"\subsection*{" + ("摘要" if zh else "Abstract") + "}",
        r"\noindent " + inline(blocks[first + 1]) + r"\par",
        r"\medskip\noindent " + inline(blocks[first + 2]) + r"\par",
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
                setup.append(r"\FloatBarrier")
                setup.append(r"\section*{" + inline(title) + "}")
            else:
                setup.append(r"\subsection*{" + inline(title) + "}")
            if refs:
                setup.append(r"\small\setlength{\parindent}{0pt}\setlength{\parskip}{3pt}\raggedright")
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
            cap_block = rest[idx]
            idx += 1
            caption = re.sub(r"^\*\*(?:图|Fig\.) \d+\.\*\*\s+", "", cap_block)
            setup += [
                r"\begin{figure}[htbp]\centering",
                r"\includegraphics[width=.96\linewidth,height=.37\textheight,keepaspectratio]{" + name + "}",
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
            setup.extend(tex_table(int(m_tbl[1]), m_tbl[2], tbl_raw, note))
            continue
        # Ordered list block
        lines = b.splitlines()
        if all(re.match(r"^\d+\.\s+", ln) for ln in lines):
            setup.append(r"\begin{enumerate}\setlength{\itemsep}{2pt}\setlength{\parskip}{0pt}\setlength{\parsep}{0pt}")
            for ln in lines:
                body = re.sub(r"^\d+\.\s+", "", ln)
                setup.append(r"\item " + inline(body))
            setup.append(r"\end{enumerate}")
            continue
        # Bullet list block
        if all(re.match(r"^- ", ln) for ln in lines):
            setup.append(r"\begin{itemize}\setlength{\itemsep}{2pt}\setlength{\parskip}{0pt}\setlength{\parsep}{0pt}")
            for ln in lines:
                setup.append(r"\item " + inline(ln[2:]))
            setup.append(r"\end{itemize}")
            continue
        prefix = r"\noindent\hangindent=1.8em\hangafter=1 " if refs else ""
        setup.append(prefix + inline(b) + r"\par")

    setup.append(r"\end{document}")
    return "\n".join(setup) + "\n"


def render(zh: bool) -> dict:
    suffix = "zh" if zh else "en"
    md_path = ROOT / ("ReCoVP_Hybrid_终稿_v16_" + ("中文版" if zh else "英文版") + ".md")
    tex = document(md_path.read_text(encoding="utf-8"), zh)
    (ROOT / "source" / f"main_{suffix}.tex").write_text(tex, encoding="utf-8", newline="\n")
    with tempfile.TemporaryDirectory(prefix=f"recovp-v16-{suffix}-") as td:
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
        out_pdf = md_path.with_suffix(".pdf")
        shutil.copyfile(d / "main.pdf", out_pdf)
        return {
            "engine": "XeLaTeX",
            "passes": 2,
            "pdf": out_pdf.name,
            "size_bytes": out_pdf.stat().st_size,
            "layout_warnings": warnings,
        }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("language", choices=("zh", "en", "both"))
    args = ap.parse_args()
    langs = ("zh", "en") if args.language == "both" else (args.language,)
    (ROOT / "quality").mkdir(exist_ok=True)
    for lg in langs:
        res = render(lg == "zh")
        (ROOT / "quality" / f"proof_{lg}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        print(lg, json.dumps(res, ensure_ascii=False))
