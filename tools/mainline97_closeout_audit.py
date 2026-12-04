"""Read completed benchmark artifacts on server B for the paper's statistical closeout.
Only previously measured scores are used. Output contains no raw signals or per-parent arrays.
"""
import argparse
from collections import Counter, defaultdict
import csv, datetime, hashlib, io, json, sys
from pathlib import Path
import numpy as np

ROOT = Path('D:/code/Xin/ISRJ_222')
SUITE = ROOT/'outputs/mainline_seed97_epoch512_20261203'
ARCHIVE = SUITE/'archive'
CORE = SUITE/'core'
HIST = ROOT/'outputs/paper2_baseline_suite_20261126'
PRIMARY = 'Hybrid seed97 epoch512'
WEIGHT = '432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def condition_rows():
    p=CORE/'CORE_METRICS.csv';assert sha(p)==read(CORE/'COMPLETE.json')['metrics_csv_sha256'];fields=['pd','frame_pfa_jammer','sjrif_db','D_S','E_U','E_0','pd_eq_0.05','fa_eq_0.05'];groups={}
    with p.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['stage'] not in ('main','grid') or row['method']!=PRIMARY or row['metric'] not in fields:continue
            key=(row['stage'],int(row['snr_db']),int(row['jsr_db']),row['mechanism']);a=groups.setdefault(key,{'snr_stratum':row['snr_group'],'parents':int(row['physical_parents'])});assert row['metric'] not in a and int(row['physical_parents'])==a['parents'];a[row['metric']]=float(row['mean'])
    assert Counter(k[0] for k in groups)=={'main':435,'grid':450};out=[]
    for (stage,snr,jsr,fam),v in sorted(groups.items()):
        assert v['parents']==(256 if stage=='main' else 512) and all(np.isfinite(v[m]) for m in fields);out.append(dict(stage=stage,seed=97,epoch=512,snr_db=snr,jsr_db=jsr,mechanism=fam,**v))
    return out

def audit():
    receipts=read(ARCHIVE/'COMPLETE.json');assert receipts['checkpoint_sha256']==WEIGHT
    for task,h in receipts['archive_receipts'].items():assert sha(ARCHIVE/f'receipts/{task}.json')==h
    rep=read(CORE/'REPLAY_VERIFICATION.json');assert sha(CORE/'REPLAY_VERIFICATION.json')==receipts['core_reconciliation_sha256'] and rep['checkpoint_sha256']==WEIGHT
    repair=read(ARCHIVE/'repairs/wp12_nullable_v1/AUDIT.json');assert repair['after_sha256']==sha(ARCHIVE/'WP12/seed_97/SUMMARY.json') and repair['before_sha256']==sha(ARCHIVE/'repairs/wp12_nullable_v1/SUMMARY.original.json')
    primary_row=ARCHIVE/'E3/ReCoVP-Hybrid/seed_97/ROW.json';primary=read(primary_row);sc=primary_row.with_name('SCORES.npz');assert primary['scores_sha256']==sha(sc) and primary['checkpoint_sha256']==WEIGHT
    with np.load(sc,allow_pickle=False) as z:ids=z['eval_parent_id'];cal_ids=z['cal_parent_id']
    assert len(set(ids))==2048 and len(set(cal_ids))==1024 and not np.intersect1d(ids,cal_ids).size
    locations={'Hybrid97_512':primary_row,'Hybrid67_256':HIST/'E3/ReCoVP-Hybrid/seed_67/ROW.json','RSDR-Net':HIST/'E7/equal_pfa/rsdr_net/ROW.json','U-Net':HIST/'E3/UNet/seed_17/ROW.json','U-Net-Tail':HIST/'E3/UNet-Tail/seed_17/ROW.json'}; data={};digests={}
    for name,path in locations.items():
        row=read(path);assert (row['calibration_sha256'],row['evaluation_sha256'])==(primary['calibration_sha256'],primary['evaluation_sha256']);scores=path.with_name('SCORES.npz');digests[name]=dict(row_sha256=sha(path),scores_sha256=sha(scores));data[name]={}
        with np.load(scores,allow_pickle=False) as z:
            assert np.array_equal(z['eval_parent_id'],ids) and np.array_equal(z['cal_parent_id'],cal_ids)
            target,h0=z['eval_target'],z['eval_h0'];assert target.shape==h0.shape==(2048,3) and np.isfinite(target).all() and np.isfinite(h0).all()
            for v in row['curve']:
                rate=v['target_frame_pfa']
                if rate not in (.01,.02,.05,.1):continue
                th=v['threshold_ratio'];vec=np.stack([(target>th).mean(axis=1),(h0>th).mean(axis=1)],axis=-1);assert np.allclose(vec.mean(axis=0),[v['eval_pd'],v['eval_frame_pfa_jammer']],rtol=0,atol=1e-12);data[name][rate]=vec
    rng=np.random.default_rng(20261203);B=4000;w=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=B)/len(ids);rows=[]
    for peer in locations:
        if peer=='Hybrid97_512':continue
        for rate,p in data['Hybrid97_512'].items():
            d=100*(p-data[peer][rate]);interval=np.quantile(w@d,[.025,.975],axis=0)
            for i,metric in enumerate(['detection','jammed_frame_false_alarm']):rows.append(dict(primary='Hybrid97_512',comparator=peer,target=rate,metric=metric,primary_pct=float(100*p[:,i].mean()),comparator_pct=float(100*data[peer][rate][:,i].mean()),difference_pp=float(d[:,i].mean()),ci95_low_pp=float(interval[0,i]),ci95_high_pp=float(interval[1,i])))
    fig=CORE/'figures';qualities=list(fig.rglob('*.qa.json'));counts=Counter()
    for q in qualities:
        name=q.name.removesuffix('.qa.json');folder=q.parent;assert all((folder/(name+suffix)).is_file() for suffix in ['.png','.pdf','.svg','.alignment.json','.collision.json']);d=read(q);a=read(folder/(name+'.alignment.json'));c=read(folder/(name+'.collision.json'));counts['all']+=1;counts['passed']+=int(all(z['exit_code']==0 for z in d['checks'].values()) and a['summary']['fail']==c['summary']['fail']==0)
    return dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=97,epoch=512,checkpoint_sha256=WEIGHT,source_dev_scores=digests,calibration_data_sha256=primary['calibration_sha256'],evaluation_data_sha256=primary['evaluation_sha256'],independent_evaluation={'physical_parents':len(ids),'calibration_parents':len(cal_ids),'mechanisms':3,'repeats':B,'rng':20261203,'method':'Paired percentile bootstrap; average mechanisms within each parent, common parent weights for all models and points. Conditional on the selected checkpoints and fitted thresholds; marginal intervals, no multiplicity adjustment.'},contrasts=rows,archive_receipts=receipts['archive_receipts'],replay=rep,archive_receipt_sha256=sha(ARCHIVE/'COMPLETE.json'),wp12=repair,figures=dict(counts))

def plot_records():
    path=CORE/'CORE_METRICS.csv';assert sha(path)==read(CORE/'COMPLETE.json')['metrics_csv_sha256']
    chosen={PRIMARY,'UNet17','UNetTail17','Max-TF','GMM-OMP','CVEDNet'}; pairs=defaultdict(dict)
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['stage']!='main' or r['method'] not in chosen or r['mechanism']!='ISRRJ' or r['metric'] not in ('pd','E_U'):continue
            key=(r['method'],int(r['snr_db']),int(r['jsr_db']));assert r['metric'] not in pairs[key] and int(r['physical_parents'])==256;pairs[key][r['metric']]=float(r['mean'])
    assert len(pairs)==6*145
    return [dict(method=m,snr_db=s,jsr_db=j,mechanism='ISRRJ',parents=256,pd=v['pd'],E_U=v['E_U']) for (m,s,j),v in sorted(pairs.items())]

if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('--conditions',action='store_true');args.add_argument('--plot-source',action='store_true');opt=args.parse_args()
    if opt.conditions or opt.plot_source:
        vals=condition_rows() if opt.conditions else plot_records();w=csv.DictWriter(sys.stdout,fieldnames=list(vals[0]),lineterminator='\n');w.writeheader();w.writerows(vals)
    else:print(json.dumps(audit(),allow_nan=False))
