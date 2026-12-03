"""Fresh, read-only-checkpoint replay of the original five publication protocols."""
from __future__ import annotations
import argparse, csv, shutil
from pathlib import Path
from paper2.io import ROOT, read, now
from tools.durable_io import atomic_json
from tools.stable_hash import sha
from tools import hybrid512_selected_suite as H
from tools import run_hybrid512_selected_suite as C
from tools.server_gpu_admission import require_server_identity

BASE=ROOT/'outputs/mainline_seed97_epoch512_20261203/core'
PRIOR=ROOT/'outputs/hybrid512_selected_suite_20261201'
MODULE='tools.mainline97_core'
WEIGHT='432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed'
SELECTION='ab1e56f317b6916a1d33ccb7bae0c65291a624630fa62f3d8a52e047563b2020'
PRIOR_PROTOCOL_SHA=lambda:sha(PRIOR/'PROTOCOL.json')

def jobs():
    tasks=[dict(t) for t in H.tasks() if t['id']!='select']
    tasks[0]['deps']=[]
    tasks.append(dict(id='reconcile',gpu=False,deps=['summarize'],receipt='REPLAY_VERIFICATION.json'))
    return tasks

def stable(path,record):
    if path.exists():
        if read(path)!=record:raise RuntimeError(f'Frozen registration differs: {path}')
    else:atomic_json(path,record)

def bind():
    require_server_identity();H.BASE=BASE
    if sha(PRIOR/'SELECTION.json')!=SELECTION or read(PRIOR/'SELECTION.json')['selected_seed']!=97:raise RuntimeError('Selection drift')
    if (not (BASE/'SELECTION.json').is_file()) or sha(BASE/'SELECTION.json')!=SELECTION:raise RuntimeError('Frozen selection not mounted')
    p=H.verify_protocol()
    if p['replay_source_sha256']!=sha(Path(__file__)) or p['prior_protocol_sha256']!=PRIOR_PROTOCOL_SHA():raise RuntimeError('Replay drift')
    return p

def register():
    require_server_identity();BASE.mkdir(exist_ok=True,parents=True);sel=BASE/'SELECTION.json'
    if sha(PRIOR/'SELECTION.json')!=SELECTION or sha(ROOT/'outputs/recovp_hybrid_512_seed97/seed_97/epoch_512.pt')!=WEIGHT:raise RuntimeError('Incorrect primary checkpoint')
    if not sel.exists():shutil.copyfile(PRIOR/'SELECTION.json',sel)
    p=read(PRIOR/'PROTOCOL.json');p.update(authorization='2026-12-03: repeat seed67 epoch256 experiments with fixed seed97 epoch512 as manuscript mainline.',prior_protocol_sha256=PRIOR_PROTOCOL_SHA(),primary_checkpoint_sha256=WEIGHT,replay_source_sha256=sha(Path(__file__)),tasks=jobs(),scope='De novo evaluation into this root; read-only trained controls and original selection; no reselection or training.',registration_date='2026-12-03');p['inherited_protocol_created_utc']=p.pop('created_utc');stable(BASE/'PROTOCOL.json',p);return bind()

def reconcile():
    import numpy as np
    def reduced(base):
        complete=read(base/'COMPLETE.json');path=base/'CORE_METRICS.csv'
        if sha(path)!=complete['metrics_csv_sha256']:raise RuntimeError('Metrics digest mismatch')
        with path.open(encoding='utf-8-sig',newline='') as f:
            output={}
            for r in csv.DictReader(f):
                if r['method']!='Hybrid seed97 epoch512':continue
                key=tuple(r[k] for k in ('stage','cell','mechanism','metric'));assert key not in output
                output[key]=(float(r['mean']),int(r['physical_parents']))
        return complete,output
    a,x=reduced(PRIOR);b,y=reduced(BASE)
    assert x.keys()==y.keys() and a['coverage']==b['coverage'] and a['seed']==b['seed']==97
    differences={}; changed={}
    for k,(v,n) in y.items():
        old,m=x[k];assert m==n and np.isfinite(v) and np.isfinite(old); metric=k[-1];delta=abs(v-old)
        differences[metric]=max(differences.get(metric,0.),delta);changed[metric]=changed.get(metric,0)+int(delta!=0)
    atomic_json(BASE/'REPLAY_VERIFICATION.json',dict(state='COMPLETED_VERIFIED',scope='Coverage, n, hashes and finite values verified, differences retained for author review.',seed=97,epoch=512,checkpoint_sha256=WEIGHT,rows=len(x),prior_csv_sha256=a['metrics_csv_sha256'],fresh_csv_sha256=b['metrics_csv_sha256'],coverage=b['coverage'],max_absolute_mean_difference=differences,nonidentical_rows_by_metric=changed,completed_utc=now()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task');p.add_argument('--controller',action='store_true');args=p.parse_args();require_server_identity()
    if args.controller:
        C.BASE=BASE;C.tasks=jobs;C.MODULE=MODULE;C.register=register;C.verify_protocol=bind;C.readiness=lambda:[];C.run()
    else:
        bind()
        if args.task=='reconcile':reconcile()
        else:H.worker(args.task)
