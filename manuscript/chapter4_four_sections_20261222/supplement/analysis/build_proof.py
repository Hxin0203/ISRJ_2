"""Render the chapter Markdown as a standalone Chinese XeLaTeX proof."""
import argparse
from pathlib import Path
import re


def inline(text):
    delimiters = re.compile(r"(\$[^$\n]+\$|\*\*[^*]+\*\*|\[[^]]+\]\([^)]+\))")
    esc = str.maketrans({"%":r"\%","&":r"\&","#":r"\#","_":r"\_","{":r"\{","}":r"\}",
                        "−":r"\ensuremath{-}","~":r"\textasciitilde{}","°":r"\ensuremath{{}^\circ}"})
    parts=[]
    for token in delimiters.split(text):
        if token.startswith("$") and token.endswith("$"):
            parts.append(token)
        elif token.startswith("**") and token.endswith("**"):
            parts.append(r"\textbf{"+inline(token[2:-2])+"}")
        elif token.startswith("[") and "](" in token:
            parts.append(inline(token.split("](",1)[0][1:]))
        else:
            parts.append(token.translate(esc))
    return "".join(parts)


def process(chapter):
    preamble=r"""
\RequirePackage{fix-cm}
\documentclass[10pt,a4paper]{article}
\usepackage[a4paper,left=19mm,right=19mm,top=18mm,bottom=18mm,headheight=13pt,headsep=7pt,footskip=21pt]{geometry}
\usepackage{fontspec,xeCJK,amsmath,graphicx,booktabs,fancyhdr,xcolor,array,placeins,caption}
\setmainfont{Times New Roman}
\setCJKmainfont{SimSun}[BoldFont=SimHei]
\setCJKsansfont{Microsoft YaHei}[BoldFont=Microsoft YaHei Bold]
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small ReCoVP-Hybrid}
\fancyhead[R]{\small 第四章\enspace 仿真实验与结果分析}
\fancyfoot[C]{\small\thepage}
\renewcommand{\headrulewidth}{.35pt}
\setlength{\parindent}{2em}
\setlength{\parskip}{3pt}
\setlength{\tabcolsep}{5.1pt}
\renewcommand{\arraystretch}{1.23}
\setlength{\textfloatsep}{10pt plus 2pt minus 2pt}
\setlength{\intextsep}{9pt plus 2pt minus 2pt}
\setlength{\floatsep}{8pt plus 2pt minus 2pt}
\renewcommand{\topfraction}{.82}
\renewcommand{\bottomfraction}{.78}
\renewcommand{\textfraction}{.13}
\renewcommand{\floatpagefraction}{.55}
\emergencystretch=1.5em
\clubpenalty=10000
\widowpenalty=10000
\XeTeXlinebreaklocale "zh"
\XeTeXlinebreakskip=0pt plus .5pt
\newcommand{\Chap}[1]{\par\vspace{5pt}\noindent\sffamily\bfseries\fontsize{18}{23}\selectfont #1\par}
\newcommand{\Sec}[1]{\par\vspace{7pt}\noindent\sffamily\bfseries\fontsize{13.3}{17}\selectfont #1\par}
\newcommand{\Sub}[1]{\par\vspace{2pt}\noindent\sffamily\bfseries\fontsize{10.8}{14}\selectfont #1\par}
\newcommand{\CaptionLine}[1]{{\noindent\raggedright\fontsize{9.2}{13.4}\selectfont #1\par}}
\begin{document}
\fontsize{10.4}{14.5}\selectfont
"""
    blocks=re.split(r"\n\s*\n",chapter.strip())
    out=[preamble]
    page_starts=("图 4 ", "### 4.3 ", "#### 4.3.2 ", "### 4.4 ", "#### 4.4.3 ")
    i=0
    while i<len(blocks):
        block=blocks[i]
        if block.startswith(page_starts):
            out.append(r"\newpage")
        heading=re.fullmatch(r"(#{2,4}) (.*)",block)
        image=re.fullmatch(r"!\[[^]]+\]\(([^)]+)\)",block)
        if heading:
            marker={2:"Chap",3:"Sec",4:"Sub"}[len(heading[1])]
            out.append(r"\par\begingroup"+f"\\{marker}{{{inline(heading[2])}}}"+r"\endgroup\nopagebreak[4]")
        elif image:
            i+=1
            caption=blocks[i]
            assert caption.startswith("**图 ")
            img=Path(image[1]).with_suffix(".pdf").as_posix()
            heights={"Fig3":".40","Fig4":".35","Fig5":".34","Fig6":".23","Fig7":".21","Fig8":".26"}
            h=heights.get(Path(img).name[:4],".32")
            out.extend([r"\par\smallskip\noindent\begin{minipage}{\linewidth}",r"\centering",
                        rf"\includegraphics[width=\linewidth,height={h}\textheight,keepaspectratio]{{{img}}}",
                        r"\par\vspace{3pt}",r"\CaptionLine{"+inline(caption)+"}",r"\end{minipage}\par\smallskip"])
        elif block.startswith("**表 "):
            i+=1
            lines=blocks[i].splitlines()
            assert all(l.startswith("|") for l in lines)
            table=[list(map(inline,(s.strip() for s in row.strip("|").split("|"))))
                   for row in lines if not re.fullmatch(r"\|[-| :]+\|",row)]
            width=len(table[0])
            assert all(len(row)==width for row in table)
            out.extend([r"\par\smallskip\noindent\begin{minipage}{\linewidth}",r"\CaptionLine{"+inline(block)+r"}\vspace{4pt}",
                        r"\centering\fontsize{9.0}{13.2}\selectfont",
                        rf"\begin{{tabular}}{{@{{}}l{'r'*(width-1)}@{{}}}}\toprule",
                        " & ".join(table[0])+r" \\ \midrule",
                        *[" & ".join(row)+r" \\" for row in table[1:]],
                        r"\bottomrule\end{tabular}",r"\end{minipage}\par\smallskip"])
        else:
            assert "[[" not in block, block
            out.append(inline(block)+"\n")
        i+=1
    out.append(r"\end{document}")
    return "\n".join(out)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("chapter",type=Path)
    p.add_argument("tex",type=Path)
    a=p.parse_args()
    a.tex.write_text(process(a.chapter.read_text(encoding="utf-8-sig")),encoding="utf-8",newline="\n")
