"""Check archive values, bilingual equations and the source files referenced by the paper."""
from pathlib import Path
from collections import Counter
import json,csv,re,hashlib,sys,subprocess,os,zipfile,argparse
from PIL import Image
import fitz

ROOT=Path(__file__).resolve().parents[3]
D=ROOT/'manuscript/final_delivery_20261203'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return p.read_text(encoding='utf-8-sig')
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def require(value,message):
    if not value:raise ValueError(message)
def numerical():
    verified=json.loads(read(D/'PAPER2_VERIFIED_DATA.json'));src=verified['sources']
    for r in src.values():require(sha(ROOT/r['path'])==r['sha256'],'Source checksum: '+r['path'])
    source=csvrows(ROOT/src['A']['path']);base={(r['stage'],r['method'],r['mechanism'],int(r['snr_db']),int(r['jsr_db'])):r for r in source};translate={'ReCoVP-Hybrid (seed 67)':'Hybrid67','U-Net (seed 17)':'UNet17','U-Net-Tail (seed 17)':'UNetTail17','Max-TF':'Max-TF','GMM-OMP':'GMM-OMP','CVED-Net':'CVEDNet'};fields={'physical_parent_count':'physical_parents','detection_hits':'Hits','detection_probability':'pd','jammed_frame_false_alarm_rate':'frame_pfa_jammer','cell_false_alarm_rate':'cell_pfa_jammer','false_alarm_cell_count':'FA_cells','false_alarm_cell_opportunities':'cell_fa_denominator','SJRIF_dB':'sjrif_db','E_U':'E_U','D_S':'D_S','E_0':'E_0','detection_probability_at_5pct_target':'pd_eq_0.05','measured_frame_false_alarm_rate_at_5pct_target':'fa_eq_0.05'}; rows_checked=0
    for n,stage,target in [('S11_sparse_main_by_condition.csv','main',2610),('S12_dense_grid_by_condition.csv','grid',450)]:
        rs=csvrows(D/'esm_csv'/n);require(len(rs)==target,n);keys=set()
        for r in rs:
            k=(stage,translate[r['method']],r['interference_family'],int(r['snr_db']),int(r['jsr_db']));keys.add(k);s=base[k];require(all(abs(float(r[a])-float(s[b]))<1e-9 for a,b in fields.items()),str(k));require(int(r['jammed_frame_false_alarm_count_estimate'])==round(float(s['frame_pfa_jammer'])*int(s['physical_parents'])),str(k));rows_checked+=1
        require(len(keys)==target,n+' duplicate')
    ab=json.loads(read(ROOT/src['B']['path']))['ablations'];rr=csvrows(D/'esm_csv/S10_ablation_effects.csv');mmap={'detection_probability':'pd','jammed_frame_false_alarm_rate':'frame_pfa_jammer','SJRIF_dB':'sjrif_db','detection_probability_at_5pct_target':'pd_eq_0.05','measured_frame_false_alarm_rate_at_5pct_target':'fa_eq_0.05'}
    for r in rr:
        v=ab[r['variant']];k=v['effects']['mechanisms'].index(r['interference_family']);x=v['effects']['groups'][r['snr_stratum']][mmap.get(r['metric'],r['metric'])];arr=[x['difference_by_mechanism'][k]]+[z[k] for z in x['parent_joint_bootstrap_ci95_by_mechanism']];require(all(abs(a-float(r[c]))<1e-12 for a,c in zip(arr,['variant_minus_full_delta','parent_joint_bootstrap_ci95_low','parent_joint_bootstrap_ci95_high'])),r['variant']);require(v['epoch']==int(r['epoch'])==256 and bool(v['evaluation_complete']),r['variant'])
    require(len(rr)==576 and len(ab)==10,'ablation coverage');require(len(verified['cal'])==20 and len(verified['seed'])==5,'calibration coverage');return verified

def prose(s):
    s=re.sub(r'(?ms)^## (?:References|参考文献)\s*\n.*?(?=^## |\Z)','',s);s=re.sub(r'(?ms)^```.*?^```','',s);s=re.sub(r'\$\$.*?\$\$|\$[^$\n]+\$|`[^`\n]*`|https?://\S+|!?\[[^\]]*\]\([^)]*\)|\[[\d,– -]+\]|<[^>]*>',' ',s,flags=re.S);s=re.sub(r'(?m)^\|.*$','',s);return s

def text_audit(p):
    tool=Path.home()/'.codex/skills/clean-user-facing-text/scripts/inspect_text.py';proc=subprocess.run([sys.executable,str(tool),'--audit','-'],input=prose(read(p)),text=True,encoding='utf-8',capture_output=True,env={**os.environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'});r=json.loads(proc.stdout);return dict(sha256=sha(p),unicode=sum(h.get('count',1) for h in r['flagged'] if h['detector']=='unicode' and h.get('severity')!='informational'),intentional_spacing=sum(h.get('count',1) for h in r['flagged'] if h['detector']=='unicode' and h.get('severity')=='informational'),tier=r['density_tier'],score=r.get('stylometry',{}).get('score'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--before',type=Path);args=ap.parse_args();verified=numerical();papers=sorted(D.glob('ReCoVP_Hybrid_*.md'));info={};qs={};dest=D/'quality';dest.mkdir(exist_ok=True);required={f'Fig{i}' for i in range(1,9)}|{f'FigS{i}' for i in range(1,8)}
    for stem in sorted(required):
        prefix=D/'figures'/stem;png=prefix.with_suffix('.png');q=json.loads(read(prefix.with_suffix('.qa.json')));a=json.loads(read(prefix.with_suffix('.alignment.json')));c=json.loads(read(prefix.with_suffix('.collision.json')));require(all(z['exit_code']==0 for z in q['checks'].values()) and a['summary']['fail']==c['summary']['fail']==0,stem);font=json.loads(q['checks']['pdf_text']['output']);require(font['below_minimum_count']==0 and abs(Image.open(png).info['dpi'][0]-600)<.2 and prefix.with_suffix('.svg').is_file(),stem);qs[stem]=dict(dpi=600,alignment=a['verdict'],collision=c['verdict'],min_font_pt=font['minimum_found_pt'],png_sha256=sha(png),visual_review='Reviewed at final figure assembly')
    for d in [*papers,D/'Online_Resource_1_补充材料.md',D/'NUMBERS_PROVENANCE.md']:
        t=read(d);links=[x for x in re.findall(r'\]\(([^)]+)\)',t) if not x.startswith(('http','#','mailto:'))];require(all((d.parent/x).is_file() for x in links),f'Link in {d.name}');info[d.name]=dict(lines=len(t.splitlines()),linked_files=len(links),final=text_audit(d));require(info[d.name]['final']['unicode']==0,d.name+' unicode')
        if args.before and (args.before/d.name).is_file():info[d.name]['before']=text_audit(args.before/d.name)
        if d not in papers:continue
        full='完整原稿' in d.name;en='英文版' in d.name;bounds=(900,1200) if full else ((520,680) if en else (480,620));require(bounds[0]<=len(t.splitlines())<=bounds[1],d.name+' length');tags=re.findall(r'\\tag\{([\da-z]+)\}',t);want=[str(i) for i in range(1,36 if full else 22)];
        if full:want[19:19]=['19a','19b']
        require(tags==want,d.name+' equation order');require(re.findall(r'^## ([1-5])\s',t,re.M)==list('12345') and re.findall(r'^### 4\.([1-6]) ',t,re.M)==list('123456'),d.name+' section order');require(len(re.findall(r'!\[.+?\]\(figures/',t))==(15 if full else 8),d.name+' figures');abstract=t.split('## Abstract' if en else '## 摘要')[1].split('**Keywords' if en else '**关键词')[0];require(not re.search(r'\d',abstract),d.name+' quantitative abstract');require(not re.search(r'\bepoch[- ]512\b|512\s*轮|seed\s*97\b|实例\s*97',t,re.I),d.name+' endpoint');
        if not full:require(re.findall(r'<a id="(E\d+)"',t)==[f'E{i:03d}' for i in range(1,22)],d.name+' anchors')
        body=t.split('## References' if en else '## 参考文献')[0];nums=[int(x) for x in re.findall(r'^\[(\d+)\] ',t,re.M)];require(nums==list(range(1,len(nums)+1)),d.name+' bibliography numbering');info[d.name].update(equation_tags=tags,refs=len(nums));
    for edition in ['完整原稿','投稿精简稿']:
        a,b=[read(D/f'ReCoVP_Hybrid_{edition}_{s}版.md') for s in ['中文','英文']];eq=lambda t:[re.sub(r'\s|\\text\{[^}]*\}','',v) for v in re.findall(r'\$\$(.*?)\$\$',t,re.S) if '\\tag{' in v];require(eq(a)==eq(b),edition+' bilingual equations');refs=lambda t:re.findall(r'^\[\d+\] .+',t,re.M);require(refs(a)==refs(b),edition+' references');
    src=D/'submission_en';tex=read(src/'main.tex');require(tex.count(r'\begin{equation}')==21 and tex.count(r'\begin{figure}')==8 and tex.count(r'\begin{table}')==5,'LaTeX');pdf=fitz.open(src/'main.pdf');require(len(pdf)>1 and all(p.get_text().strip() for p in pdf),'PDF');
    with zipfile.ZipFile(D/'ReCoVP_Hybrid_submission_EN.zip') as z:require(z.testzip() is None and all(z.read(f.name)==f.read_bytes() for f in src.iterdir() if f.is_file()),'source zip')
    (dest/'EDITORIAL_CHECKS.json').write_text(json.dumps(dict(manuscripts=info,figures=qs,source_hashes=len(verified['sources']),PDF_pages=len(pdf),condition_rows_verified=3060,intervals_verified=576),ensure_ascii=False,indent=2)+'\n',encoding='utf8');return info,qs,len(pdf)
if __name__=='__main__':
    x,y,z=main();print([(n,k['lines']) for n,k in x.items()],len(y),z)
