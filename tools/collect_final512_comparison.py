"""Read the completed server archive; output JSON summaries only. No model is executed."""
import csv, datetime, hashlib, json, statistics as st, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

root=Path('D:/code/Xin/ISRJ_222'); outputs=root/'outputs'; suite=outputs/'hybrid512_selected_suite_20261201'
load=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
seeds=[17,29,41,53,67,79,97,109]; epochs=[256,384,512]; ks=['pd','frame_pfa_jammer','sjrif_db','damage','u_nmse','no_jammer_pooled_nmse']; gridkeys=['pd','frame_pfa_jammer','sjrif_db','D_S','E_U','E_0','pd_eq_0.05','fa_eq_0.05','cell_pfa_jammer']; time=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat();mainlabel='Hybrid seed97 epoch512'; start=time()
complete=load(suite/'COMPLETE.json');selection=load(suite/'SELECTION.json');queue=load(suite/'QUEUE_STATUS.json');cal=load(suite/'calibration/ROW.json');assert sha(suite/'SELECTION.json')==complete['selection_sha256'] and sha(suite/'CORE_METRICS.csv')==complete['metrics_csv_sha256'] and sha(suite/'calibration/ROW.json')==load(suite/'calibration/DONE.json')['row_sha256'];assert selection['selected_seed']==complete['seed']==cal['seed']==97 and queue['state']=='COMPLETE' and all(v['state']=='COMPLETED_VERIFIED' for v in queue['tasks'].values());assert all(sha(Path(v['binding_path']))==v['binding_sha256'] for v in load(suite/'REUSED_BASELINES.json')['references']);assert selection['protocol_sha256']==sha(suite/'PROTOCOL.json');store={};dev={};ids=None;train={};claims={}
for s in seeds:
    folder=outputs/f'recovp_hybrid_512_seed{s}'/f'seed_{s}';t=load(root/f'evidence/outputs/recovp_hybrid_512_seed{s}/TRAINING_COMPLETE.json');assert t['epochs']==512 and t['seed']==s;rr=folder/'recovery';assert all((rr/f'epoch_{e}.pt').is_file() and (rr/f'epoch_{e}.json').is_file() for e in range(256,513));assert all(sha(folder/f'epoch_{e}.pt')==t['milestones'][str(e)] for e in range(288,513,32));train[s]={'completed_utc':t['completed_utc'],'epochs':t['epochs'],'updates':t['updates'],'recovery_file_pairs':257,'final_checkpoint_sha256':t['milestones']['512']};selreceipt=next(v for v in selection['input_receipts'] if v['seed']==s);assert train[s]['final_checkpoint_sha256']==selreceipt['checkpoint_sha256'];dev[s]={}
    for e in [384,512]:
        base=outputs/f'hybrid_endpoint_dev{e}_20261202';fp=base/f'seed_{s}'; receipt=load(fp/'DONE.json');res=load(fp/'RESULT.json');assert receipt['state']=='COMPLETED_VERIFIED' and receipt['result_sha256']==sha(fp/'RESULT.json') and sha(base/'PROTOCOL.json')==receipt['protocol_sha256'] and res['raw_sha256']==sha(fp/'PAIRED_PARENT_METRICS.npz');assert res['physical_parents']==256 and res['epochs']==[256,e];assert load(base/'QUEUE_STATUS.json')['state']=='COMPLETE';assert (e!=512) or sha(fp/'DONE.json')==selreceipt['done_sha256'];
        with np.load(fp/'PAIRED_PARENT_METRICS.npz',allow_pickle=False) as z:
            if ids is None:ids=z['parent_id'].copy(); snr=z['snr_db'].mean(axis=1); assert len(set(ids))==256
            assert np.array_equal(ids,z['parent_id']) and np.array_equal(snr,z['snr_db'].mean(axis=1))
            for ep in [256,e]:
                a=np.stack([z[f'e{ep}__{k}'] for k in ks],axis=-1);assert a.shape==(256,3,len(ks));assert (s,ep) not in store or np.array_equal(store[s,ep],a);store[s,ep]=a
                m=a.mean(axis=(0,1));assert all(abs(res['metrics']['all'][f'epoch{ep}'][k]['mean']-v)<1e-8 for k,v in zip(ks,m));dev[s][ep]=dict(zip(ks,m.tolist()))
assert cal['physical_parents']==1024 and cal['checkpoint_sha256']==train[97]['final_checkpoint_sha256'];devci={};draws=np.random.default_rng(20261203).integers(0,256,(4000,256));
for a,b in [(256,384),(256,512),(384,512)]:
    per=np.mean([store[s,b]-store[s,a] for s in seeds],axis=(0,2));bs=per[draws].mean(axis=1);ss=np.array([np.mean(store[s,b]-store[s,a],axis=(0,1)) for s in seeds]);devci[f'{b}-{a}']={k:dict(mean=float(ss[:,i].mean()),seed_sd=float(ss[:,i].std(ddof=1)),parent_ci95=np.quantile(bs[:,i],[.025,.975]).tolist()) for i,k in enumerate(ks)}
# Group each archive entry by its registered experimental unit. Do not weight repetitions as independent parents.
acc=defaultdict(list);cells=defaultdict(dict);conds=defaultdict(set);figqa={}; keys=gridkeys+['pd_eq_0.01','pd_eq_0.1','pd_no_jammer','frame_pfa_noise','noise_nmse','amplitude']
with (suite/'CORE_METRICS.csv').open(encoding='utf-8-sig',newline='') as f:
    for row in csv.DictReader(f):
        stage,method,k,fam=row['stage'],row['method'],row['metric'],row['mechanism'];sn,js=int(row['snr_db']),int(row['jsr_db']);g=row['snr_group'];n=int(row['physical_parents']);cell=row['cell'];conds[stage,method].add(cell)
        if k not in keys: continue
        val=float(row['mean']);
        if stage in ['main','grid']:
            assert n==(256 if stage=='main' else 512)
            for grouping in ['all',g,'family_'+fam,'JSR_'+str(js)]:acc[stage,method,grouping,k].append(val)
            if method==mainlabel:cells[stage,sn,js,fam][k]=val
        elif stage in ['reference_widths','comparison_widths']:
            for grouping in ['all',f"M{row['M']}_w{row['width_samples']}"]:acc[stage,method,grouping,k].append(val)
        elif stage=='topics':acc[stage,method,cell,k].append(val)
for stage,c in [('main',145),('grid',150),('topics',4),('comparison_widths',1450),('reference_widths',55)]:assert len(conds[stage,mainlabel])==c
means={}
for (stage,method,g,k),values in acc.items():means.setdefault(stage,{}).setdefault(method,{}).setdefault(g,{})[k]=st.mean(values)
for p in (suite/'figures').rglob('*.qa.json'):
    q=load(p);figqa[str(p.relative_to(suite/'figures')).replace('\\','/')]=[v['exit_code'] for v in q['checks'].values()]
assert len(figqa)==len(list((suite/'figures').rglob('*.png')));gr=load(suite/'SNR_GROUP_SUMMARY.json');
for g in ['extreme','ordinary','positive']:
    for k,v in gr[g]['metrics'].items():assert abs(st.mean(v['mean_by_mechanism'])-means['main'][mainlabel][g][k])<1e-8
result=dict(checked_utc=time(),start_utc=start,completion=complete,training=train,task_states={k:v['state'] for k,v in queue['tasks'].items()},selection={'rows':[{k:r[k] for k in ('seed','eligible','mean_normalized_rank','bootstrap_q95_worst_group_rank')} for r in selection['rows']],'created_utc':selection['created_utc'],'metrics':selection['metrics'],'late_training':selection['late_training_diagnostics']},calibration={'physical_parents':cal['physical_parents'],'targets':[v['target_frame_pfa'] for v in cal['curve']]},dev=dev,devci=devci,dev_snr={k:int(v.sum()) for k,v in {'extreme':(snr>=-30)&(snr< -20),'ordinary':(snr>=-20)&(snr<=0),'positive':snr>0}.items()},means=means,figures={'png':len(figqa),'passed_both_automated_checks':sum(v==[0,0] for v in figqa.values()),'server_manifest_state':load(suite/'figures/MANIFEST.json')['state']},conditions=[dict(stage=k[0],snr_db=k[1],jsr_db=k[2],family=k[3],**v) for k,v in sorted(cells.items())]);print(json.dumps(result,allow_nan=False))
