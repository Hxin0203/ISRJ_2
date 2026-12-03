"""Create a flat Springer LaTeX package from the final English short manuscript."""
from pathlib import Path
import re,shutil,subprocess,tempfile,zipfile,json
H=Path(__file__).resolve().parent;D=H.parent;out=D/'submission_en';out.mkdir(exist_ok=True)
s=(D/'ReCoVP_Hybrid_投稿精简稿_英文版.md').read_text(encoding='utf8');para=s.strip().split('\n\n');title=para[0][2:];i=para.index('## Abstract');abstract=para[i+1];keywords=para[i+2].split('**Keywords**')[1].strip()
def txt(s):
    s=s.strip().replace('\n',' ').replace('　',' ').replace('−',r'\ensuremath{-}').replace('μ',r'\ensuremath{\mu}').replace('Δ',r'\ensuremath{\Delta}').replace('°',r'\ensuremath{^\circ}').replace('±',r'\ensuremath{\pm}').replace('×',r'\ensuremath{\times}').replace('·',r'\ensuremath{\cdot}').replace('%',r'\%').replace('’',"'")
    return re.sub(r'\*\*(.*?)\*\*',r'\\textbf{\1}',s)
body=[r'\documentclass[pdflatex,sn-basic,Numbered]{sn-jnl}',r'\usepackage{amsmath,amssymb,graphicx,booktabs,array,tabularx,placeins}',r'\usepackage[T1]{fontenc}',r'\raggedbottom',r'\newsavebox{\eqsizebox}',r'\newcommand{\fitmath}[1]{\sbox{\eqsizebox}{$\displaystyle #1$}\ifdim\wd\eqsizebox>.91\linewidth\resizebox{.91\linewidth}{!}{\usebox{\eqsizebox}}\else\usebox{\eqsizebox}\fi}',r'\newsavebox{\tabsizebox}',r'\begin{document}',r'\title{'+txt(title)+'}',r'\author[1]{\fnm{Xin} \sur{Huang}}',r'\author*[1]{\fnm{Houhong} \sur{Xiang}}\email{hhxiang@hfut.edu.cn}',r'\author[2]{\fnm{Bilei} \sur{Zhou}}',r'\author[3]{\fnm{Xiaolu} \sur{Zeng}}',r'\affil[1]{School of Computer Science and Information Engineering, Hefei University of Technology, Hefei 230601, China}',r'\affil[2]{Air Force Early Warning Academy, Wuhan 430019, China}',r'\affil[3]{School of Information and Electronics, Beijing Institute of Technology, Beijing 100081, China}',r'\abstract{'+txt(abstract)+'}',r'\keywords{'+txt(keywords)+'}',r'\maketitle',r'\noindent\emph{Provisional byline, subject to confirmation by the authors of this paper.}\par'];ref=False;tab=None
for b in para[i+3:]:
    b=b.strip();flat=' '.join(b.splitlines())
    if not b or b.startswith('<a id='):continue
    if b.startswith('#'):
        lvl=len(b)-len(b.lstrip('#'));name=b[lvl:].strip();numbered=bool(re.match(r'^\d+\s|^\d+\.',name));name=re.sub(r'^\d+(?:\.\d+)*\s+','',name);ref=name=='References';body.append(('\\FloatBarrier\n' if lvl==2 else '')+'\\'+('section' if lvl==2 else 'subsection')+('' if numbered else '*')+'{'+txt(name)+'}');continue
    if ref:
        m=re.fullmatch(r'\[(\d+)\]\s+(.+?)\s+(https://\S+)',flat);assert m,flat;body.append(r'\noindent['+m[1]+'] '+txt(m[2])+' '+r'\url{'+m[3]+r'}\par\smallskip');continue
    if b.startswith('$$'):
        eq=re.search(r'\\tag\{(\d+)\}',b);assert eq;eqn=re.sub(r'\\tag\{\d+\}', '',b.strip('$\n '));body+= [r'\begin{equation}\label{E'+eq[1]+'}',r'\fitmath{'+eqn.strip()+'}',r'\end{equation}'];continue
    if b.startswith('!['):
        m=re.match(r'!\[Fig\. (\d+)\s+(.+)\]\(figures/(Fig\d+)\.png\)',flat);assert m,flat[:65];fn=m[3]+'.pdf';shutil.copy2(D/'figures'/fn,out/fn);body.extend([r'\begin{figure}[htbp]\centering',r'\includegraphics[width=\linewidth]{'+fn+'}',r'\caption{'+txt(m[2])+'}',r'\end{figure}']);continue
    if b.startswith('**Table '):tab=re.sub(r'^\*\*Table \d+\s+|\*\*$','',flat);continue
    if b.startswith('|'):
        assert tab;rs=[[c.strip() for c in l.strip('| ').split('|')] for l in b.splitlines()];n=len(rs[0]);body.extend([r'\begin{table}[htbp]\centering\caption{'+txt(tab)+'}',r'\small\setlength{\tabcolsep}{2pt}\begin{tabularx}{\linewidth}{@{}'+('l c X' if n==3 else 'l'+'X'*(n-1))+r'@{}}\toprule',' & '.join(txt(c) for c in rs[0])+r'\\\midrule']);body+=[' & '.join(txt(c) for c in r)+r'\\' for r in rs[2:]];body+= [r'\bottomrule\end{tabularx}',r'\end{table}'];tab=None;continue
    if re.match(r'^1\. ',b):
        body.append(r'\begin{enumerate}');body.extend(r'\item '+txt(re.sub(r'^\d+\. ','',v)) for v in b.splitlines());body.append(r'\end{enumerate}');continue
    s=re.sub(r'\[Online Resource 1\]\([^)]+\)','Online Resource 1',flat);body.append(txt(s)+r'\par')
body.append(r'\end{document}');(out/'main.tex').write_text('\n'.join(body)+'\n',encoding='utf8');
with tempfile.TemporaryDirectory(prefix='isrj2_final_tex_') as td:
    w=Path(td)
    for f in out.iterdir():
        if f.name!='main.pdf' and f.is_file():shutil.copy2(f,w/f.name)
    for _ in range(2):
        res=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=w,capture_output=True);assert res.returncode==0,res.stdout.decode('utf8','replace')[-2500:]
    log=(w/'main.log').read_text(encoding='utf8',errors='replace');warn=[l for l in log.splitlines() if 'Overfull' in l or 'undefined references' in l or 'multiply defined' in l];print('Warnings:',warn);shutil.copy2(w/'main.pdf',out/'main.pdf')
with zipfile.ZipFile(D/'ReCoVP_Hybrid_submission_EN.zip','w',zipfile.ZIP_DEFLATED) as f:
    for src in sorted(out.iterdir()): f.write(src,src.name)
print('Compiled and packaged',out/'main.pdf')
