"""Read frozen seed-97 archives on server B. Emit aggregates only; no inference or training."""
from pathlib import Path
import hashlib,json,datetime
import numpy as np

ROOT=Path('D:/code/Xin/ISRJ_222/outputs'); EPOCHS=(256,384,512)
KEYS=('pd','frame_pfa_jammer','u_nmse','damage','sjrif_db','no_jammer_pooled_nmse')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def packed(xs):return dict(zip(KEYS,map(float,xs)))
rows={};ids=None;proof={};training={};counts={};values={};diffs={};groups={};family_results={}; grids=('ISDRJ','ISRRJ','ISCRJ')
for e in (384,512):
    run=ROOT/f'hybrid_endpoint_dev{e}_20261202';d=run/'seed_97';receipt=read(d/'DONE.json');res=read(d/'RESULT.json');raw=d/'PAIRED_PARENT_METRICS.npz';assert receipt['state']=='COMPLETED_VERIFIED' and 97==res['seed'] and res['epochs']==[256,e] and res['physical_parents']==256
    assert sha(d/'RESULT.json')==receipt['result_sha256'] and sha(raw)==res['raw_sha256'] and sha(run/'PROTOCOL.json')==receipt['protocol_sha256'];proof[str(e)]={k:receipt[k] for k in ('protocol_sha256','result_sha256')};proof[str(e)]['paired_metrics_sha256']=res['raw_sha256']
    with np.load(raw,allow_pickle=False) as a:
        if ids is None:ids=a['parent_id'].copy();native=a['snr_db'].copy();jsr=a['jsr_db'].copy()
        assert len(np.unique(ids))==256 and np.array_equal(a['parent_id'],ids) and np.array_equal(a['snr_db'],native) and np.array_equal(a['jsr_db'],jsr,equal_nan=True)
        for ep in [256,e]:
            x=np.stack([a[f'e{ep}__{k}'] for k in KEYS],axis=-1); assert x.shape==(256,3,len(KEYS)) and np.isfinite(x).all() and np.isin(x[:,:,:2],[0,1]).all();assert ep not in rows or np.array_equal(x,rows[ep]);rows[ep]=x
            for k,v in packed(x.mean(axis=(0,1))).items():assert abs(res['metrics']['all'][f'epoch{ep}'][k]['mean']-v)<1e-10
            f=ROOT/('recovp_hybrid_seed97' if ep==256 else 'recovp_hybrid_512_seed97')/'seed_97';h=sha(f/f'epoch_{ep}.pt');b=res['binding']['endpoints'][str(ep)];assert h==(b if isinstance(b,str) else b['checkpoint_sha256'])==read(f/f'epoch_{ep}.json')['checkpoint_sha256']; logs=[read(f/f'training_epoch_{n:03d}.json') for n in range(ep-31,ep+1)];assert all(v['seed']==97 and v['epoch']==ep-31+i for i,v in enumerate(logs));assert logs[-1]['checkpoint_sha256']==h;training[ep]={'checkpoint_sha256':h,'last_epoch_total_loss':logs[-1]['total'],'last32_mean_total_loss':float(np.mean([v['total'] for v in logs])),'last32_sd_total_loss':float(np.std([v['total'] for v in logs],ddof=1)),'updates':logs[-1]['global_step']}
for ep,x in sorted(rows.items()):
    counts[ep]={'hits':int(x[:,:,0].sum()),'jammed_false_alarm_frames':int(x[:,:,1].sum()),'logical_frames_per_state':768};values[ep]=packed(x.mean(axis=(0,1)));family_results[ep]={m:packed(x[:,i,:].mean(axis=0)) for i,m in enumerate(grids)}
    p=native.mean(axis=1);groups[ep]={g:{'physical_parents':int(mask.sum()),'means':packed(x[mask].mean(axis=(0,1))) if mask.any() else None} for g,mask in [('extreme',(-30<=p)&(p< -20)),('ordinary',(-20<=p)&(p<=0)),('positive',p>0)]}
rng=np.random.default_rng(20261203);draws=rng.integers(len(ids),size=(4000,len(ids)))
for a,b in [(256,384),(384,512),(256,512)]:
    x,y=rows[a],rows[b];dx=y-x;parent=dx.mean(axis=1);lim=np.quantile(parent[draws].mean(axis=1),[.025,.975],axis=0);flips={k:{'zero_to_one':int(np.sum((x[:,:,i]==0)&(y[:,:,i]==1))),'one_to_zero':int(np.sum((x[:,:,i]==1)&(y[:,:,i]==0)))} for i,k in enumerate(KEYS[:2])};diffs[f'{b}-{a}']={'delta':packed(parent.mean(axis=0)),'ci95_low':packed(lim[0]),'ci95_high':packed(lim[1]),'transitions':flips}
print(json.dumps(dict(seed=97,checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),training=training,dev_means=values,counts=counts,strata=groups,mechanisms=family_results,contrasts=diffs,ci_protocol='4000 paired physical-parent draws, rng 20261203; three variants jointly resampled; conditional on a single training seed and nominal CFAR.',proof=proof),indent=2,allow_nan=False))
