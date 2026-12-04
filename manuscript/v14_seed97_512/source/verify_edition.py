"""Run the numeric, manuscript and portable-file checks. Inputs are summary tables only."""
from pathlib import Path
import csv, hashlib, json, math, os, re, statistics, subprocess, sys, zipfile
import fitz
from support import D, R, S, O, H, js, sha, rows, write

Q=js(O/'EDITORIAL_AGGREGATES.json'); T=js(S/'FINAL_512_TABLES.json'); A=js(S/'CLOSEOUT_AUDIT.json')
primary='Hybrid seed97 epoch512'; record={}; figures={}
def same(a,b):assert math.isclose(float(a),float(b),rel_tol=2e-10,abs_tol=1e-12),(a,b)
def localqa():
    out=[]
    for path in D.glob('*.md'):
        t=path.read_text('utf8')
        for link in re.findall(r'\]\(([^)]+)\)',t):
            if link.startswith('#'):assert f'id="{link[1:]}"' in t,(path,link)
            elif not link.startswith(('http','mailto:')):assert (D/link).is_file(),(path,link)
        out.append(path.name)
    return out
def tables(t):
    return {int(m[1]):[x.strip('|').split('|') for x in m[2].strip().splitlines()[2:]] for m in re.finditer(r'^\*\*(?:表|Table) (\d+)[^\n]*\*\*\n\n((?:\|[^\n]+\n)+)',t,re.M)}
def clean_cells(rr):return [[v.strip() for v in row] for row in rr]
def paper(f):
    t=f.read_text('utf8');full='完整' in f.name;zh='中文' in f.name
    bibtitle='## 参考文献' if zh else '## References'
    b,refs=t.split(bibtitle,1); refs=re.split(r'\n## ',refs)[0]; bibliography=re.findall(r'^\[(\d+)\] (.*)$',refs,re.M)
    assert [int(n) for n,_ in bibliography]==list(range(1,(49 if full else 25)+1))
    text=re.sub(r'\$\$.*?\$\$|\$[^$\n]*\$','',b,flags=re.S)
    cites={int(x) for v in re.findall(r'\[([\d,]+)\](?!\()',text) for x in v.split(',')};assert cites==set(range(1,len(bibliography)+1))
    abstract=re.split(r'\n## (?:摘要|Abstract)\n\n',t)[1].split('\n\n')[0];assert not re.search(r'[\d%]',abstract)
    tags=re.findall(r'\\tag\{([^}]+)\}',t);ids=re.findall(r'<a id="([^"]+)"></a>',t);anchors=re.findall(r'\]\(#(E\d+[ab]?)\)',t)
    assert ids==anchors and len(ids)==len(set(tags))==(34 if full else 24)
    assert [int(i) for i in re.findall(r'^## (\d+) ',t,re.M)]==list(range(1,(7 if full else 5)+1))
    assert len(re.findall(r'^### '+('5' if full else '4')+r'\.\d+ ',t,re.M))==6
    fs=re.findall(r'^!\[.*?\]\((figures/[\w]+\.png)\)',t,re.M)
    assert len(set(fs))==len(fs)==(11 if full else 9)
    tb=tables(t);assert list(tb)==list(range(1,(10 if full else 5)+1))
    if full:
        assert b.count('[^rsdr]:')==1 and b.count('[^rsdr]')==2
    else:
        assert '[^rsdr]' not in t
        first_use = list(dict.fromkeys(int(n) for group in re.findall(r'\[([\d,]+)\](?!\()',text) for n in group.split(',')))
        assert first_use==list(range(1,26))
        titles=[v.casefold().split(' <http')[0] for _,v in bibliography]
        locator = [u for _,v in bibliography for u in re.findall(r'<(https?://[^>]+)>',v)]
        assert len(set(titles))==25 and len(set(locator))==24
        assert sum('Author manuscript.' in v for _,v in bibliography)==1
    assert not any(w in t for w in ('RTX 4060','65.5%','E_PLACEHOLDER','TBD','干扰在脉间非相参','A target-free reference'))
    mp={'ReCoVP-Hybrid':primary,'U-Net':'UNet17','U-Net-Tail':'UNetTail17','GMM-OMP':'GMM-OMP','Max-TF':'Max-TF','CVED-Net':'CVEDNet'}
    n1=5 if full else 2
    for name,nom,cal,sj,eu,ds,e0 in clean_cells(tb[n1]):
        g=T['grid_summary']['main'][mp[name]]['all']
        assert [nom,cal,sj,eu,ds,e0]==[f"{100*g['pd']:.2f} / {100*g['frame_pfa_jammer']:.2f}",f"{100*g['pd_eq_0.05']:.2f} / {100*g['fa_eq_0.05']:.2f}",f"{g['sjrif_db']:.2f}",*(f'{g[k]:.5f}' for k in ['E_U','D_S','E_0'])]
    for m,*vals in clean_cells(tb[n1+1]):
        mk={'第一阶段':'Stage1','First stage':'Stage1','U-Net':'U-Net seed17','U-Net-Tail':'U-Net-Tail seed17'}.get(m,m);cc=T['independent2048'][mk]
        assert vals==[f"{100*r['eval_pd']:.2f} / {100*r['eval_frame_pfa_jammer']:.2f}" for r in cc]
    ma=rows(O/'HISTORICAL_ABLATION_CI.csv')
    for v,fa,a,d in clean_cells(tb[8 if full else 4]):
        for val,metric,scale,dec in [(a,'jammed_frame_false_alarm_rate',100,2),(d,'D_S',1,4)]:
            r=next(r for r in ma if (r['variant'],r['interference_family'],r['snr_stratum'],r['metric'])==(v.replace(' ','_'),fa,'ordinary',metric));e,lo,hi=(float(r[k])*scale for k in ['variant_minus_full_delta','parent_joint_bootstrap_ci95_low','parent_joint_bootstrap_ci95_high'])
            assert val==f'{e:+.{dec}f} [{lo:+.{dec}f}, {hi:+.{dec}f}]'
    for m,_,val in clean_cells(tb[10 if full else 5]):
        m={'U-Net-Tail':'UNet-Tail','CVED-Net':'CVEDNet'}.get(m,m)
        rr=next(r for r in T['same_device_latency'] if r['model']==m and r['pulses']==8);assert val==f"{rr['median_ms']:.2f}"
    if full:
        for cond,read,phase,hz,power in clean_cells(tb[4]):
            sn,jsr=(int(i.strip()) for i in cond.split('/')); rr=next(r for r in Q['topic'] if (r['snr'],r['jsr'],r['readout'])==(sn,jsr,read))
            assert [phase,hz,power]==[f'{rr[k]:.2f}' for k in ['phase_rmse_deg','peak_error_hz','coherent_power_db']]
        for row,group in zip(clean_cells(tb[7]),['extreme','ordinary','positive']):
            g=T['grid_summary']['main'][primary][group];e0=(r'$2.23\times 10^{-6}$' if group=='extreme' else f"{g['E_0']:.5f}")
            assert row[1:]==[f"{100*g['pd']:.2f} / {100*g['frame_pfa_jammer']:.2f}",f"{g['sjrif_db']:.3f}",f"{g['E_U']:.5f}",f"{g['D_S']:.5f}",e0]
        for seed,eu,ds,pd,fa,sjr in clean_cells(tb[9]):
            rr=next(r for r in rows(O/'DEV_ENDPOINTS.csv') if r['seed']==seed and r['epoch']=='512')
            assert [eu,ds,pd,fa,sjr]==[f"{float(rr['u_nmse']):.5f}",f"{float(rr['damage']):.5f}",f"{100*float(rr['pd']):.2f}",f"{100*float(rr['frame_pfa_jammer']):.2f}",f"{float(rr['sjrif_db']):.3f}"]
    eq=[re.sub(r'\s+','',re.sub(r'\\text\{[^{}]+\}','TEXT',x)) for x in re.findall(r'\$\$\n(.*?\\tag\{[^}]+\})\n\$\$',t,re.S)]
    assert len(eq)==len(tags);record[f.name]=dict(equations=len(eq),references=len(cites),tables=len(tb),figures=len(fs),sha256=sha(f))
    return eq,bibliography,fs
def data():
    P=js(R/'manuscript/PRIMARY_ENDPOINT.json');assert T['primary']['sha256']==A['checkpoint_sha256']==P['checkpoint_sha256']
    assert T['primary']['epoch']==512 and T['primary']['seed']==97
    assert T['repeatability']['rows']==57648 and not any(T['repeatability']['nonidentical_rows_by_metric'].values())
    new=rows(O/'MAIN_SIX_METHODS.csv'); fresh=rows(O/'FRESH_CONDITIONS_512.csv');width=rows(O/'WIDTH_SUPPORT.csv')
    assert len(new)==2610 and len(fresh)==885 and len(width)==1450 and set(r['physical_parents'] for r in new)=={'256'}
    keys=['pd','frame_pfa_jammer','pd_eq_0.05','fa_eq_0.05','E_U','D_S','E_0','sjrif_db']
    for m in {r['method'] for r in new}:
        rr=[r for r in new if r['method']==m];assert len(rr)==435
        for k in keys:same(statistics.mean(float(r[k]) for r in rr),T['grid_summary']['main'][m]['all'][k])
    for inputs,grp in [(width,'comparison_widths'),(rows(O/'WIDTH_ENERGY.csv'),'reference_widths')]:
        for k in ['pd','frame_pfa_jammer','sjrif_db']:same(statistics.mean(float(r[k]) for r in inputs),T['grid_summary'][grp][primary]['all'][k])
    for r in T['topic_coherence']['rows']:
        q=next(v for v in Q['topic'] if (v['readout'],v['snr'],v['jsr'])==(r['readout'],r['snr'],r['jsr']))
        for k in ['phase_rmse_deg','peak_error_hz','coherent_power_db']:same(q[k],r[k])
    for r,src in zip(rows(O/'INDEPENDENT_PAIRED_CI.csv'),A['contrasts']):
        for k in ['primary_pct','comparator_pct','difference_pp','ci95_low_pp','ci95_high_pp']:same(r[k],src[k])
    ep=rows(O/'DEV_ENDPOINTS.csv');assert len(ep)==24
    for r in rows(O/'DEV_AGGREGATES.csv'):
        v=[float(i[r['metric']]) for i in ep if i['epoch']==r['epoch']];assert len(v)==8;same(statistics.mean(v),r['seed_mean']);same(statistics.stdev(v),r['seed_sample_sd'])
    ab=rows(O/'HISTORICAL_ABLATION_CI.csv');assert len(ab)==576 and {(r['training_seed'],r['epoch']) for r in ab}=={('17','256')}
def hygiene(f):
    t=f.read_text('utf-8-sig');t=re.split(r'^## (?:参考文献|References)',t,flags=re.M)[0]
    t=re.sub(r'```.*?```|\$\$.*?\$\$|`[^`]*`|\$[^$\n]*\$',' ',t,flags=re.S)
    t=re.sub(r'^\s*(?:\||!\[|<a |#|\[\^rsdr\]:).*$', '',t,flags=re.M)
    t=re.sub(r'https?://\S+|\[[\d,– -]+\]|\[\^rsdr\]|“[^”\n]*”|[+\-−]?\d+(?:[.,]\d+)*(?:%|°)?',' ',t)
    exe=Path.home()/'.codex/skills/clean-user-facing-text/scripts/inspect_text.py'
    r=subprocess.run([sys.executable,'-B',str(exe),'--audit','-'],input=t.encode('utf8'),env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8'),capture_output=True)
    assert r.returncode in (0,1);j=json.loads(r.stdout);s=j.get('stylometry',{})
    markers=[v for v in j['flagged'] if v.get('detector')=='unicode']
    return {'sha256':sha(f),'density_tier':j['density_tier'],'diagnostic_score':s.get('score'),'unicode_findings':[{k:v.get(k) for k in ('kind','label','count')} for v in markers]}
def check():
    data()
    qual=D/'quality';qual.mkdir(exist_ok=True);hier={}
    for zh in sorted(D.glob('ReCoVP*中文版.md')):
        en=zh.with_name(zh.name.replace('中文','英文'));assert paper(zh)==paper(en)
        for f in (zh,en):
            orig=(Path('G:/Files/Markdown/ISRJ_2/草稿/论文终稿_v13_20261203') if '中文' in f.name else R/'manuscript/final_delivery_20261203')/f.name
            hier[f.name]={'archived_source':hygiene(orig),'revised':hygiene(f)}
    for f in D.glob('*.pdf'):
        which='typeset_zh' if '中文' in f.name else 'submission_en'
        assert js(D/which/'compile_check.json')['warnings']==[]
        with fitz.open(f) as doc:
            texts=[pg.get_text() for pg in doc];assert min(map(len,texts))>215
            assert not any('�' in txt or '[^rsdr]' in txt or '??' in txt for txt in texts)
            for pg in doc:
                assert all(b[0]>=-.5 and b[1]>=-.5 and b[2]<=pg.rect.width+.5 and b[3]<=pg.rect.height+.5 for b in pg.get_text('blocks'))
            text=re.sub(r'\s+','','\n'.join(texts));assert all(x in text for x in ('88.13','7.48','14.53','28.47','0.04874'))
            ref_heading='参考文献' if '中文' in f.name else 'References'
            eq_heading='公式索引' if '中文' in f.name else 'Equationindex'
            section=text.split(ref_heading,1)[1].split(eq_heading,1)[0]
            assert re.findall(r'\[(\d+)\]',section)==list(map(str,range(1,26)))
            record[f.name]=dict(pages=len(doc),minimum_page_text_characters=min(map(len,texts)),text_inside_media_box=True,sha256=sha(f))
    for f in (D/'figures').glob('*.pdf'):
        with fitz.open(f) as doc:assert len(doc)==1 and len(doc[0].get_text())>28
        figures[f.stem]={'pdf_sha256':sha(f)}
        for ext in ['svg','png']:assert f.with_suffix('.'+ext).is_file()
    z=D/'ReCoVP_submission_EN.zip'
    with zipfile.ZipFile(z) as pack:
        assert pack.testzip() is None and len(pack.namelist())==12
        assert pack.read('main.pdf')==next(D.glob('*英文*.pdf')).read_bytes() and pack.read('main.tex')==(D/'submission_en/main.tex').read_bytes()
        for i in range(1,10):assert pack.read(f'Fig{i}.pdf')==(D/f'figures/Fig{i}.pdf').read_bytes()
    for stem,src in [('Fig2',R/'manuscript/final_delivery_20261203/figures/Fig2'),('Fig6',R/'manuscript/mainline97_512/figures/ISRRJ_detection'),('Fig7',R/'manuscript/mainline97_512/figures/ISRRJ_restoration'),('Fig9',R/'manuscript/mainline97_512/figures/independent_paired')]:
        assert sha(src.with_suffix('.pdf'))==figures[stem]['pdf_sha256'];figures[stem]['upstream_qa_sha256']=sha(src.with_suffix('.qa.json'))
    for stem in ('Fig3','Fig4','Fig5','Fig8','FigS1','FigS2'):
        assert js(D/f'figures/{stem}.collision.json')['verdict']=='PASS'
        assert js(D/f'figures/{stem}.alignment.json')['verdict'] in ('PASS','NOT_APPLICABLE')
    audit={'manuscripts_and_proofs':record,'figures':figures,'public_csv_rows':{p.name:len(rows(p)) for p in sorted(O.glob('*.csv'))},'links_checked_in':localqa(),'offline_style_diagnostic':hier,'scope':'Paper and summary consistency; no training, new test set, or external bibliographic audit.'}
    write(qual/'EDITION_CHECK.json',json.dumps(audit,ensure_ascii=False,indent=2));print('PASS:',len(record),'manuscripts/proofs;',len(figures),'figures;',len(audit['public_csv_rows']),'summary tables')
if __name__=='__main__':check()
