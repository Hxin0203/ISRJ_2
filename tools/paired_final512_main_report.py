"""Post hoc precision estimates on completed grids. Reads scalar metrics; no checkpoint inference."""
from pathlib import Path
import json,numpy as np
r=Path('D:/code/Xin/ISRJ_222/outputs');new=r/'hybrid512_selected_suite_20261201/main/Hybrid512';old=r/'submission_critical_20261128/sparse_v2/main';keys=['pd','frame_pfa_jammer','sjrif_db','E_U','D_S','E_0','pd_eq_0.05','fa_eq_0.05','pd_eq_0.01','fa_eq_0.01','pd_eq_0.1','fa_eq_0.1']; peers=['Hybrid67','UNet17','UNetTail17'];ids0=None;acc={};counts={};operating={};
def cell(folder):
    parts=[];i=[]
    for f in sorted(folder.glob('parents_*.npz')):
        with np.load(f,allow_pickle=False) as z:i.append(z['parent_id']);parts.append(np.stack([z[k] for k in keys],axis=-1))
    return np.concatenate(i),np.concatenate(parts)
for done in sorted(new.glob('*/DONE.json')):
    info=json.loads(done.read_text(encoding='utf-8-sig'));sn=info['cell']['snr'];g='extreme' if sn< -20 else 'ordinary' if sn<=0 else 'positive';ids,x=cell(done.parent);assert x.shape==(256,3,len(keys)) and len(np.unique(ids))==256
    if ids0 is None:ids0=ids
    assert np.array_equal(ids0,ids)
    operating['Hybrid512']=operating.get('Hybrid512',0)+x.mean(axis=(0,1))
    for m in peers:
        i,y=cell(old/m/done.parent.name);assert np.array_equal(ids,i);delta=(x-y).mean(axis=1);operating[m]=operating.get(m,0)+y.mean(axis=(0,1))
        for tag in ['all',g]:
            k=(m,tag);acc[k]=acc.get(k,0)+delta;counts[k]=counts.get(k,0)+1
rng=np.random.default_rng(20261203);w=rng.multinomial(256,[1/256]*256,size=4000)/256;ans={}
for (m,g),d in acc.items():
    assert counts[m,g]=={'all':145,'extreme':25,'ordinary':65,'positive':55}[g];d=d/counts[m,g];ci=np.quantile(w@d,[.025,.975],axis=0);ans.setdefault(m,{})[g]={key:dict(delta=float(d.mean(axis=0)[j]),ci95=ci[:,j].tolist()) for j,key in enumerate(keys)}
print(json.dumps(dict(physical_parents=len(ids0),bootstrap_replicates=4000,rng=20261203,contrast='Hybrid512 seed97 minus comparator; fixed trained instances, fixed thresholds; paired parent bootstrap',comparisons=ans,calibrated_grid_means={m:{k:float((v/145)[i]) for i,k in enumerate(keys) if '_eq_' in k} for m,v in operating.items()}),allow_nan=False))
