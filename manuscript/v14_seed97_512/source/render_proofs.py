"""Typeset the short papers for reading; package the English Springer source separately."""
from pathlib import Path
import re,shutil,subprocess,tempfile,zipfile,json
D=Path(__file__).resolve().parent.parent;R=D.parents[1]
def esc(s):
 s=s.replace('\\*','*').replace('　',' ').replace('**','');s=s.replace('−',r'\ensuremath{-}').replace('±',r'\ensuremath{\pm}').replace('°',r'\ensuremath{^\circ}').replace('×',r'\ensuremath{\times}').replace('Δ',r'\ensuremath{\Delta}').replace('μ',r'\ensuremath{\mu}').replace('↑',r'\ensuremath{\uparrow}').replace('↓',r'\ensuremath{\downarrow}').replace('≤',r'\ensuremath{\leq}').replace('≥',r'\ensuremath{\geq}').replace('·',r'\ensuremath{\cdot}').replace('’',"'");return s.replace('&',r'\&').replace('%',r'\%').replace('#',r'\#').replace('_',r'\_')
def inline(t):
 t=' '.join(t.strip().splitlines());pieces=re.split(r'(\$[^$\n]+\$|<https?://[^> ]+>|https?://\S+)',t);return ''.join(x if x.startswith('$') else (r'\url{'+x.strip('<>')+'}' if x.startswith(('<http','http')) else esc(x)) for x in pieces)
def wrapeq(eq):
 eq=eq.strip();
 # Preserve equation content and numbering, with line breaks at equality boundaries for printed width.
 if '\\begin{aligned}' not in eq and '\n' in eq:
  a=eq.splitlines();eq=r'\begin{gathered}'+'\n'+('\\\\\n'.join(x.rstrip().removesuffix(r'\qquad').rstrip() for x in a))+'\n'+r'\end{gathered}'
 return eq

def render(zh):
 f=D/('ReCoVP_Hybrid_投稿精简稿_中文版.md' if zh else 'ReCoVP_Hybrid_投稿精简稿_英文版.md');t=f.read_text(encoding='utf8');paragraph=t.strip().split('\n\n');ti=paragraph[0][2:];ii=paragraph.index('## 摘要' if zh else '## Abstract');ab=paragraph[ii+1];kw=paragraph[ii+2].split('**')[-1].strip();foot=next(x.split(':',1)[1].strip().replace('*','') for x in paragraph if x.startswith('[^rsdr]:'));preamble=(r'\documentclass[UTF8,11pt,a4paper,fontset=windows]{ctexart}' if zh else r'\documentclass[pdflatex,sn-basic,Numbered]{sn-jnl}');body=[preamble,r'\usepackage{amsmath,amssymb,graphicx,booktabs,array,tabularx,placeins}',r'\usepackage{url}',r'\newsavebox{\eqsizebox}',r'\newcommand{\fitmath}[1]{\sbox{\eqsizebox}{$\displaystyle #1$}\ifdim\wd\eqsizebox>.90\linewidth\resizebox{.90\linewidth}{!}{\usebox{\eqsizebox}}\else\usebox{\eqsizebox}\fi}'];
 if zh:body += [r'\usepackage[margin=23mm]{geometry}',r'\usepackage[hidelinks]{hyperref}',r'\setlength{\parindent}{2em}',r'\setlength{\parskip}{.2em}',r'\date{}',r'\title{'+inline(ti)+'}',r'\author{Xin Huang$^{1}$，Houhong Xiang$^{1,*}$，Bilei Zhou$^{2}$，Xiaolu Zeng$^{3}$}',r'\begin{document}\maketitle',r'\begin{center}\small 1. 合肥工业大学计算机与信息学院\quad 2. 空军预警学院\\3. 北京理工大学信息与电子学院\\通信作者：Houhong Xiang（hhxiang@hfut.edu.cn）\end{center}',r'\begin{abstract}'+inline(ab)+r'\end{abstract}',r'\noindent\textbf{关键词：}'+inline(kw)+r'\par']
 else:body += [r'\usepackage[T1]{fontenc}',r'\raggedbottom',r'\begin{document}',r'\title{'+inline(ti)+'}',r'\author[1]{\fnm{Xin} \sur{Huang}}',r'\author*[1]{\fnm{Houhong} \sur{Xiang}}\email{hhxiang@hfut.edu.cn}',r'\author[2]{\fnm{Bilei} \sur{Zhou}}',r'\author[3]{\fnm{Xiaolu} \sur{Zeng}}',r'\affil[1]{School of Computer Science and Information Engineering, Hefei University of Technology, Hefei 230601, China}',r'\affil[2]{Air Force Early Warning Academy, Wuhan 430019, China}',r'\affil[3]{School of Information and Electronics, Beijing Institute of Technology, Beijing 100081, China}',r'\abstract{'+inline(ab)+'}',r'\keywords{'+inline(kw)+'}',r'\maketitle'];
 # Permit line breaks in long bibliography URLs and grouped numeric citations.
 body[body.index(r'\usepackage{url}')]=r'\usepackage{xurl}'
 pre=body.index(r'\begin{document}\maketitle' if zh else r'\begin{document}')
 body[pre:pre]=[r'\setlength{\emergencystretch}{3em}',r'\setlength{\textfloatsep}{11pt plus 2pt minus 3pt}']
 tab=None;ref=False;figs=[]
 for b in paragraph[ii+3:]:
  if not b or b.strip()=='---' or b.startswith(('<a id=','[^rsdr]:')):continue
  if b.startswith('## 公式索引') or b.startswith('## Equation index'):
   body += [r'\FloatBarrier\section*{'+('公式索引' if zh else 'Equation index')+'}',', '.join(r'\hyperref[E'+str(i)+']{('+str(i)+')}' for i in range(1,25))+r'\par'];break
  if b.startswith('#'):
   lvl=len(b)-len(b.lstrip('#'));title=b[lvl:].strip();num=bool(re.match(r'^\d+(?:\.\d+)* ',title));title=re.sub(r'^\d+(?:\.\d+)*\s+','',title);ref=title in ('参考文献','References');body+=['\\FloatBarrier' if lvl==2 else '',chr(92)+('subsection' if lvl==3 else 'section')+('' if num else '*')+'{'+inline(title)+'}'];continue
  if ref:
   body += [r'\noindent '+inline(b)+r'\par\smallskip'];continue
  if b.startswith('$$'):
   k=re.search(r'\\tag\{(\d+)\}',b);assert k,b;eq=re.sub(r'\\tag\{\d+\}', '',b.strip('$\n '));body += [r'\begin{equation}\label{E'+k[1]+'}',r'\fitmath{'+wrapeq(eq)+'}',r'\end{equation}'];continue
  if b.startswith('!['):
   m=re.fullmatch(r'!\[(?:Fig\.|图)\s+(\d+)\s+(.*?)\]\(figures/Fig(\d+)\.png\)',b,flags=re.S);assert m,b;fn='Fig'+m[3]+'.pdf';figs.append(fn);body += [r'\begin{figure}[htbp]\centering',r'\includegraphics[width=\linewidth,height=.53\textheight,keepaspectratio]{'+fn+'}',r'\caption{'+inline(m[2])+'}',r'\end{figure}'];continue
  if re.match(r'^(?:Fig\. |图 )\d+\. ',b):continue
  if re.match(r'^\*\*(?:Table|表) \d+',b):tab=re.sub(r'^\*\*(?:Table|表) \d+[. ]*|\*\*$','',b);continue
  if b.startswith('|'):
   assert tab;rr=[[v.strip() for v in line.strip('| ').split('|')] for line in b.splitlines()];n=len(rr[0]);assert all(len(x)==n for x in rr);cols= 'l c X' if n==3 else (r'Xrrrrrr' if n==7 else ('Xrrrr' if n==5 else 'XXXX'));body += [r'\begin{table}[htbp]\caption{'+inline(tab)+'}',r'\centering\footnotesize\setlength{\tabcolsep}{2pt}\begin{tabularx}{\linewidth}{@{}'+cols+r'@{}}\toprule',' & '.join(inline(c) for c in rr[0])+r'\\\midrule'];body+=[' & '.join(inline(c) for c in row)+r'\\' for row in rr[2:]];body+= [r'\bottomrule\end{tabularx}\end{table}'];tab=None;continue
  b=re.sub(r'\[([^\]]+)\]\(Online_Resource_1.md\)',r'\1',b);body.append(inline(b).replace('[^rsdr]',r'\footnote{'+inline(foot)+'}')+r'\par')
 body+= [r'\end{document}'];text='\n'.join(body)+'\n'
 if zh:text=re.sub(r'\[(\d+(?:,\d+)+)\]',lambda m:'['+m[1].replace(',',r',\allowbreak{}')+']',text).replace(r'\setlength{\parskip}{.2em}',r'\setlength{\parskip}{.1em}')
 else:text=text.replace(r'\section{Introduction}',r'\section{Introduction}\enlargethispage{4pt}')
 engine='xelatex' if zh else 'pdflatex';dirn=D/('typeset_zh' if zh else 'submission_en');dirn.mkdir(exist_ok=True);(dirn/'main.tex').write_text(text,encoding='utf8');
 with tempfile.TemporaryDirectory(prefix='v14proof-') as td:
  d=Path(td);shutil.copy2(dirn/'main.tex',d/'main.tex');
  for n in figs:shutil.copy2(D/'figures'/n,d/n)
  if not zh:shutil.copy2(R/'manuscript/final_delivery_20261203/submission_en/sn-jnl.cls',d/'sn-jnl.cls')
  for turn in range(2):
   res=subprocess.run([engine,'-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=d,capture_output=True,timeout=170);log=res.stdout.decode('utf8','replace');
   if res.returncode:raise RuntimeError(engine+'\n'+log[-1800:])
  dest=f.with_suffix('.pdf');shutil.copy2(d/'main.pdf',dest);log=(d/'main.log').read_text(encoding='utf8',errors='replace');warn=[l for l in log.splitlines() if 'Overfull' in l or 'Missing character' in l or 'undefined references' in l];print(engine,dest.name,warn[:12]);(dirn/'compile_check.json').write_text(json.dumps({'engine':engine,'passes':2,'warnings':warn},ensure_ascii=False,indent=2)+'\n',encoding='utf8');
  if not zh:
   with zipfile.ZipFile(D/'ReCoVP_submission_EN.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n in ['main.tex','sn-jnl.cls',*figs,'main.pdf']:z.write(d/n,n)
if __name__=='__main__':
 import sys
 render(not sys.argv[1:] or sys.argv[1]=='zh')
