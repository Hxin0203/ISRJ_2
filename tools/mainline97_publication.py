"""Final server-side timing and aggregate paper tables for the frozen primary endpoint."""
from __future__ import annotations
import argparse, collections, csv, random, sys
from pathlib import Path
from paper2.io import ROOT,now,read
from tools.stable_hash import sha
from tools.durable_io import atomic_json
from tools import run_hybrid512_selected_suite as C
from tools.server_gpu_admission import require_server_identity,require_visible_gpu
from tools import mainline97_archive as A
from tools.mainline97_core import BASE as CORE,WEIGHT,stable
BASE=CORE.parent/'publication';MODULE='tools.mainline97_publication'
def jobs():return [dict(id='round_robin',deps=[],gpu=True,receipt='timing/VERIFIED.json'),dict(id='package',deps=['round_robin'],gpu=False,receipt='COMPLETE.json')]
def register():
    require_server_identity();sources={n:sha(ROOT/n) for n in ('tools/mainline97_publication.py','tools/paper2_baseline_suite/wp7_local_timing_rr.py','tools/paper2_baseline_suite/wp7_local_timing.py')};stable(BASE/'PROTOCOL.json',dict(seed=97,epoch=512,checkpoint_sha256=WEIGHT,sources=sources,jobs=jobs(),archive_protocol_sha256=sha(A.BASE/'PROTOCOL.json'),core_protocol_sha256=sha(CORE/'PROTOCOL.json')));return verify()
def verify():
    p=read(BASE/'PROTOCOL.json');assert all(sha(ROOT/n)==s for n,s in p['sources'].items());assert p['core_protocol_sha256']==sha(CORE/'PROTOCOL.json') and p['archive_protocol_sha256']==sha(A.BASE/'PROTOCOL.json');return p
def predecessor():return [str(p) for p in [A.BASE/'COMPLETE.json',CORE/'REPLAY_VERIFICATION.json'] if not p.exists()]
def measure():
    import torch,numpy as np
    from tools.paper2_baseline_suite import wp7_local_timing_rr as W,wp7_local_timing as T, external_suite as X
    a=require_visible_gpu();assert a['gpu_uuid']==read(BASE/'QUEUE_STATUS.json')['tasks']['round_robin']['gpu']['gpu_uuid'];A.eid_data(A.TIM)
    with np.load(A.TIM,allow_pickle=False) as z:y=(z['s']+z['j']+z['epsilon']).astype(np.complex64).reshape(-1,8,1800)[:8].reshape(64,1800)
    previous=T.load_net;T.load_net=lambda name:A.model() if name==A.F else previous(name);T.CVED=(str(X.CKPT),X.CKPT_SHA);torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    runs,keep=W.callables(y);torch.use_deterministic_algorithms(False);rng=random.Random(20261127);raw={k:[] for k in runs};snapshots=[T.gpu_snapshot()]
    with torch.inference_mode():
        for i in range(W.ROUNDS):
            order=list(runs);rng.shuffle(order)
            for k in order:raw[k].append(T.timed(runs[k],warmup=W.WARM,repeats=W.REP)['median_ms'])
            snapshots.append(T.gpu_snapshot())
    rows=[dict(model=k[0],pulses=k[1],kind=k[2],median_ms=float(np.median(v)),round_medians_ms=v) for k,v in raw.items()];path=BASE/'timing/ROUND_ROBIN.json';atomic_json(path,dict(seed=97,epoch=512,primary_sha256=WEIGHT,frozen_comparators=True,device=a['gpu_name'],same_gpu_uuid=a['gpu_uuid'],rounds=W.ROUNDS,warmups=W.WARM,repeats=W.REP,rows=rows,device_snapshots=snapshots));atomic_json(BASE/'timing/VERIFIED.json',dict(state='COMPLETED_VERIFIED',timing_sha256=sha(path),completed_utc=now()))
def package():
    import numpy as np
    j=read(A.BASE/'MAINLINE_RESULTS.json');assert sha(A.BASE/'MAINLINE_RESULTS.json')==read(A.BASE/'COMPLETE.json')['summary_sha256'];assert j['primary']['sha256']==WEIGHT
    cp=read(CORE/'COMPLETE.json');assert cp['metrics_csv_sha256']==sha(CORE/'CORE_METRICS.csv');assert sha(BASE/'timing/ROUND_ROBIN.json')==read(BASE/'timing/VERIFIED.json')['timing_sha256'];acc=collections.defaultdict(list)
    with (CORE/'CORE_METRICS.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['metric'] not in ['pd','frame_pfa_jammer','E_U','D_S','E_0','sjrif_db','pd_eq_0.05','fa_eq_0.05']:continue
            groups=['all',r['snr_group']] if r['stage'] in ('grid','main') else ['all']
            for g in groups:acc[r['stage'],r['method'],g,r['metric']].append(float(r['mean']))
    grid={}
    for (stage,m,g,k),v in acc.items():grid.setdefault(stage,{}).setdefault(m,{}).setdefault(g,{})[k]=float(np.mean(v))
    er=read(A.eqrow());rates=[.01,.02,.05,.1];curves={};baselines={A.F:A.eqrow(),'Stage1':A.eqrow(A.ST),'RSDR-Net':A.OLD/'E7/equal_pfa/rsdr_net/ROW.json','CVED-Net':A.OLD/'E7/equal_pfa/cvednet/ROW.json','U-Net seed17':A.OLD/'E3/UNet/seed_17/ROW.json','U-Net-Tail seed17':A.OLD/'E3/UNet-Tail/seed_17/ROW.json'}
    for lab,p in baselines.items():
        v=read(p);assert (v['calibration_sha256'],v['evaluation_sha256'])==(er['calibration_sha256'],er['evaluation_sha256']);curves[lab]=[{k:z[k] for k in ['target_frame_pfa','eval_pd','eval_frame_pfa_jammer']} for z in v['curve'] if z['target_frame_pfa'] in rates];assert len(curves[lab])==4
    output=dict(primary=j['primary'],registered_epoch=512,seed=97,created_utc=now(),note='Existing simulations for characterization, not new independent confirmation. The 256-seed17 retraining ablations retain their own identity.',coverage=cp['coverage'],grid_summary=grid,independent2048=curves,dev=j['dev'],stage1_diagnostics=j['stage1_diagnostics'],final_stage_diagnostics=j['final_stage_diagnostics'],topic_coherence=j['topic_coherence'],same_device_latency=[x for x in read(BASE/'timing/ROUND_ROBIN.json')['rows'] if x['kind']=='end_to_end'],repeatability=read(CORE/'REPLAY_VERIFICATION.json'),core_receipt_sha256=sha(CORE/'REPLAY_VERIFICATION.json'),diagnostics_receipt_sha256=sha(A.BASE/'COMPLETE.json'))
    p=BASE/'PAPER_TABLES.json';atomic_json(p,output);atomic_json(BASE/'COMPLETE.json',dict(state='COMPLETED_VERIFIED',checkpoint_sha256=WEIGHT,public_tables_sha256=sha(p),completed_utc=now()))
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--task');arg.add_argument('--controller',action='store_true');a=arg.parse_args();require_server_identity()
    if a.controller:
        C.BASE=BASE;C.tasks=jobs;C.register=register;C.MODULE=MODULE;C.verify_protocol=verify;C.readiness=predecessor;C.run()
    else:
        verify();assert not predecessor()
        if a.task=='round_robin':measure()
        elif a.task=='package':package()
        else:raise ValueError(a.task)
