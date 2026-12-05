"""Render reading proofs from the bilingual Markdown, using the packaged vector figures."""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def plain(s):
    chars = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "−": r"\ensuremath{-}", "±": r"\ensuremath{\pm}", "×": r"\ensuremath{\times}",
        "→": r"\ensuremath{\to}", "≤": r"\ensuremath{\le}", "≥": r"\ensuremath{\ge}",
        "μ": r"\ensuremath{\mu}", "°": r"\ensuremath{^\circ}", "Δ": r"\ensuremath{\Delta}",
        "／": "/", "–": "--",
    }
    return "".join(chars.get(c,c) for c in s)


def inline(s):
    parts = re.split(r"(\$[^$\n]+\$|<https?://[^>]+>|<sup>[^<]+</sup>|\*\*[^*]+\*\*)", s)
    result = []
    for item in parts:
        if item.startswith("$"):
            result.append(item)
        elif item.startswith("<http"):
            result.append(r"\url{" + item[1:-1] + "}")
        elif item.startswith("<sup>"):
            result.append(r"\textsuperscript{" + plain(item[5:-6]) + "}")
        elif item.startswith("**"):
            result.append(r"\textbf{" + plain(item[2:-2]) + "}")
        else:
            result.append(plain(item))
    return "".join(result)


def tex_table(n, caption, raw):
    cells = [[v.strip() for v in line.strip().strip("|").split("|")] for line in raw.splitlines()]
    cols = len(cells[0])
    assert all(len(row) == cols for row in cells)
    out = [r"\begin{table}[htbp]\centering", r"\caption{" + inline(caption) + "}",
           r"\footnotesize\renewcommand{\arraystretch}{1.15}\setlength{\tabcolsep}{4pt}"]
    text_table = n <= 2
    if text_table:
        out.append(r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}p{.22\linewidth}>{\raggedright\arraybackslash}X@{}}")
    else:
        out.extend([r"\begin{lrbox}{\tablesizebox}",r"\begin{tabular}{@{}l" + "c"*(cols-1) + "@{}}"])
    out.extend([r"\toprule", " & ".join(inline(c) for c in cells[0]) + r"\\\midrule"])
    for row in cells[2:]:
        formatted = []
        for i, cell in enumerate(row):
            if n == 6 and i >= 2:
                point, ci = cell.split(" ",1)
                formatted.append(r"\shortstack{" + inline(point) + r"\\[-1pt]{\scriptsize " + inline(ci) + "}}")
            else:
                formatted.append(inline(cell))
        out.append(" & ".join(formatted) + r"\\")
    out.append(r"\bottomrule")
    out.extend([r"\end{tabularx}"] if text_table else [r"\end{tabular}\end{lrbox}",r"\ifdim\wd\tablesizebox>\linewidth\resizebox{\linewidth}{!}{\usebox{\tablesizebox}}\else\usebox{\tablesizebox}\fi"])
    out.append(r"\end{table}")
    return out


def document(md, zh):
    blocks = md.strip().split("\n\n")
    first = blocks.index("## 摘要" if zh else "## Abstract")
    setup = [
        r"\documentclass[UTF8,11pt,a4paper,fontset=windows]{ctexart}" if zh else r"\documentclass[11pt,a4paper]{article}",
        r"\usepackage{fontspec,amsmath,amssymb,graphicx,array,booktabs,tabularx,caption,placeins,xurl}",
        r"\usepackage[top=21mm,bottom=23mm,left=22mm,right=22mm]{geometry}",
        r"\usepackage[unicode,hidelinks]{hyperref}",r"\setmainfont{TeX Gyre Termes}",
        r"\captionsetup{font=small,labelfont=bf,labelsep=period,skip=5pt}",
        r"\setlength{\parskip}{2pt plus 1pt minus .5pt}\setlength{\parindent}{1.35em}",
        r"\setlength{\emergencystretch}{3em}\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}",
        r"\raggedbottom\urlstyle{same}\renewcommand{\floatpagefraction}{.72}\setcounter{totalnumber}{4}",
        r"\newsavebox{\tablesizebox}\newsavebox{\measureeq}\newcommand{\fitmath}[1]{\sbox{\measureeq}{$\displaystyle #1$}\ifdim\wd\measureeq>.91\linewidth\resizebox{.91\linewidth}{!}{\usebox{\measureeq}}\else\usebox{\measureeq}\fi}",
        r"\begin{document}\begin{center}{\Large\bfseries " + inline(blocks[0][2:]) + r"\par}\vspace{7pt}",
        inline(blocks[1]) + r"\par\vspace{4pt}\small",
    ]
    setup.extend(inline(x) + r"\par" for x in blocks[2:first])
    setup += [r"\end{center}",r"\subsection*{" + ("摘要" if zh else "Abstract") + "}",
              inline(blocks[first+1]) + r"\par",r"\medskip\noindent " + inline(blocks[first+2]) + r"\par"]
    parts = iter(blocks[first+3:])
    refs = False
    for b in parts:
        if b.startswith("#"):
            level, title = b.split(" ",1)
            refs = title in ("参考文献","References")
            setup += [r"\FloatBarrier" if level == "##" else "", ("\\" + ("section" if level == "##" else "subsection") + "*{" + inline(title) + "}")]
            if refs:
                setup += [r"\small\setlength{\parindent}{0pt}\setlength{\parskip}{3pt}\raggedright"]
            continue
        if b.startswith('<a id="'):
            continue
        if b.startswith("$$"):
            n = re.search(r"\\tag\{(\d+)\}",b).group(1)
            eq = re.sub(r"\\tag\{\d+\}", "",b.strip("$\n ")).strip()
            if n == "23":
                eq = eq.replace(r",\quad \mathcal L", r",\\ \mathcal L")
            setup += [r"\begin{equation*}",r"\fitmath{"+eq+r"}\tag{"+n+r"}",r"\end{equation*}"]
            continue
        if b.startswith("!["):
            name = Path(re.search(r"\]\(([^)]+)\)", b).group(1)).with_suffix(".pdf").as_posix()
            caption = re.sub(r"^\*\*(?:图|Fig\.) \d+\.\*\*\s+", "",next(parts))
            setup += [r"\begin{figure}[htbp]\centering",
                      r"\includegraphics[width=\linewidth,height=.47\textheight,keepaspectratio]{"+name+"}",
                      r"\caption{"+inline(caption)+"}",r"\end{figure}"]
            continue
        if re.match(r"^\*\*(?:表|Table) \d+\.", b):
            match=re.fullmatch(r"\*\*(?:表|Table) (\d+)\. (.+)\*\*", b)
            setup.extend(tex_table(int(match[1]),match[2],next(parts)))
            continue
        setup.append((r"\noindent\hangindent=1.8em\hangafter=1 " if refs else "") + inline(b) + r"\par")
    return "\n".join(setup+[r"\end{document}"])+"\n"


def render(zh):
    path=ROOT / ("ReCoVP_Hybrid_精简稿_v15_" + ("中文版" if zh else "英文版") + ".md")
    tex=document(path.read_text(encoding="utf8"), zh)
    suffix="zh" if zh else "en"
    with tempfile.TemporaryDirectory(prefix="recovp-v15-"+suffix+"-") as td:
        d=Path(td)
        (d/"figures").mkdir()
        for f in (ROOT/"figures").glob("*.pdf"):
            shutil.copyfile(f,d/"figures"/f.name)
        (d/"main.tex").write_text(tex,encoding="utf8")
        for _ in range(2):
            p=subprocess.run(["xelatex","-halt-on-error","-interaction=nonstopmode","main.tex"],cwd=d,
                             capture_output=True,timeout=160)
            if p.returncode:
                raise RuntimeError(p.stdout.decode("utf8",errors="replace")[-2200:])
        log=(d/"main.log").read_text(encoding="utf8",errors="replace")
        warnings=[s for s in log.splitlines() if re.search(r"Overfull|Missing character|undefined references|multiply defined",s)]
        shutil.copyfile(d/"main.pdf",path.with_suffix(".pdf"))
        return {"engine":"XeLaTeX","passes":2,"layout_warnings":warnings}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("language",choices=("zh","en"))
    language=p.parse_args().language
    result=render(language=="zh")
    (ROOT/"quality").mkdir(exist_ok=True)
    (ROOT/"quality"/f"proof_{language}.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8",newline="\n")
    print(language,result)
