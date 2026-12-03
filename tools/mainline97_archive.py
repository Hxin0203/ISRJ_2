"""Fresh seed-97/512 endpoint measurements using archived evaluation components and frozen scorers."""
from __future__ import annotations
import argparse,csv,json,sys,random,time
from pathlib import Path
import numpy as np
from paper2.io import ROOT,read,now
from tools.stable_hash import sha
from tools.durable_io import atomic_json,atomic_write
from tools.server_gpu_admission import require_server_identity,require_visible_gpu
from tools import run_hybrid512_selected_suite as C
from tools import hybrid512_selected_suite as H
from tools.mainline97_core import BASE as CORE,WEIGHT,SELECTION,stable
BASE=CORE.parent/'archive'; OLD=ROOT/'outputs/paper2_baseline_suite_20261126'; MODULE='tools.mainline97_archive'; F='ReCoVP-Hybrid'; ST='ReCoVP-Stage1'; SEED=97; EPOCH=512
DEV=ROOT/'data/paper2_1103/dev.npz'; CAL=ROOT/'data/unet_ablation_3seed_256_20261115/equal_pfa/calibration/test.npz'; EV=CAL.parent.parent/'evaluation/test.npz'; MSTR=ROOT/'data/hybrid_condition_master_20261127';TIM=BASE.parent/'inputs/engineering_-10_20.npz';
SRCS=['tools/mainline97_archive.py','tools/mainline97_core.py','tools/hybrid_five_seed_review_inference.py','tools/hybrid_condition_benchmark.py','tools/paper2_baseline_suite/equal_pfa_suite.py','tools/paper2_baseline_suite/sweep_suite.py','tools/paper2_baseline_suite/wp5b_suite.py','tools/paper2_baseline_suite/zero_train_ablation.py','tools/hybrid_wp11_wp12.py','tools/hybrid_wp11b.py','tools/hybrid_wp12b.py','tools/paper2_baseline_suite/wp12b_run3_local.py','tools/paper2_baseline_suite/wp7_local_timing.py','tools/original_replication_suite.py','tools/vp_1103_recovp_hybrid_evaluate.py','paper2/evaluation_1103_v4.py','paper2/radar_eval.py','tools/rsdr_adapter.py']
def jobs():
    specs=[('equal2048',[]),('dev_stages',[]),('conditions48',['equal2048']),('sweep32',[]),('wp5b7',['equal2048']),('r3_35',[]),('fixed_examples',[]),('inference_controls',[]),('noise2048',[]),('four_state_gate',[]),('stage_distribution',['dev_stages']),('residual_tails',['equal2048']),('tail_attribution',['equal2048']),('equivariance',[]),('timing',[])];result=[dict(id=k,deps=d,gpu=k!='stage_distribution',receipt=f'receipts/{k}.json') for k,d in specs];result.append(dict(id='assemble',deps=[k for k,_ in specs],gpu=False,receipt='COMPLETE.json'));return result

def sources():return {n:sha(ROOT/n) for n in SRCS}
def register():
    require_server_identity();prior=read(H.PRIOR/'PROTOCOL.json') if hasattr(H,'PRIOR') else read(H.BASE/'PROTOCOL.json');oldrow=read(OLD/'E3/ReCoVP-Hybrid/seed_67/ROW.json');data={str(p.relative_to(ROOT)).replace('\\','/'):v for p,v in [(DEV,'0e71bf9ddb43a0a89f62ce3e09e741d9ea20c19596ab75aebc787cd1e7796dc1'),(CAL,oldrow['calibration_sha256']),(EV,oldrow['evaluation_sha256']),(TIM,'9885a204df0b73349d05234209764a2d87f6129510cf1485b4b69334ddfcba28'),(MSTR/'components/test_0_0.npz',read(MSTR/'DATA_MANIFEST.json')['component_sha256'])]};
    for rel,digest in data.items():
        if sha(ROOT/rel)!=digest:raise RuntimeError('Data identity: '+rel)
    prot=dict(seed=SEED,epoch=EPOCH,checkpoint_sha256=WEIGHT,selection_sha256=SELECTION,tasks=jobs(),sources=sources(),data=data,prior_core_protocol_sha256=sha(H.BASE/'PROTOCOL.json'),archive_manifests={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [ROOT/'data/paper2_baseline_suite_20261126/sweep/DATA_MANIFEST.json',ROOT/'data/paper2_baseline_suite_20261126/wp5b/DATA_MANIFEST.json',ROOT/'data/original_paper_replication_256_v1/R3_main/DATA_MANIFEST.json',MSTR/'DATA_MANIFEST.json']});stable(BASE/'PROTOCOL.json',prot);return verify()
def verify():
    p=read(BASE/'PROTOCOL.json');assert p['sources']==sources() and p['selection_sha256']==sha(H.BASE/'SELECTION.json') and read(H.BASE/'SELECTION.json')['selected_seed']==97;return p
def model():
    m,b=H.selected_model();assert b['checkpoint_sha256']==WEIGHT and b['seed']==SEED and b['epoch']==EPOCH;return m,b
def bound_loader(family,seed):
    if (family,seed)!=(F,SEED):raise ValueError((family,seed))
    return model()
def eid_data(path):
    rel=str(path.relative_to(ROOT)).replace('\\','/');assert sha(path)==read(BASE/'PROTOCOL.json')['data'][rel]
def eqrow(lab=F):return BASE/'E3'/lab/'seed_97/ROW.json'
def pack(path,**values):atomic_write(path,lambda f:np.savez_compressed(f,**values))
def gpu():
    a=require_visible_gpu();t=read(BASE/'QUEUE_STATUS.json')['tasks'][sys.argv[-1]];assert a['gpu_uuid']==t['gpu']['gpu_uuid'];return a

def equal():
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    from paper2.evaluation_1103_v4 import states_from_components
    from paper2.radar_eval import target_peak_range
    net,binding=model();allsets={};idsets={};stage_labels={'main':F,'stage1':ST}
    for role,path,n in [('cal',CAL,1024),('eval',EV,2048)]:
        eid_data(path)
        with np.load(path,allow_pickle=False) as z:s,j,e,fd,ids=(z[k].copy() for k in ('s','j','epsilon','doppler_hz','parent_id'))
        assert len(ids)==len(set(ids))==n;idsets[role]=ids;parts={name:[] for name in stage_labels};target=target_peak_range(s[:,0]);
        for lo in range(0,n,E.CHUNK):
            hi=min(lo+E.CHUNK,n);dest=BASE/'E3/chunks'/role/f'{lo:04d}.npz';side=dest.with_suffix('.json')
            if not side.exists():
                restored=E.restore(net,'hybrid',states_from_components(s[lo:hi],j[lo:hi],e[lo:hi]));data={}
                for label,u in restored.items():
                    scores=E.frame_scores(u,s[lo:hi],e[lo:hi],fd[lo:hi],target[lo:hi],role=='eval');data.update({label+'__'+k:v for k,v in scores.items()})
                pack(dest,parent_id=ids[lo:hi],**data);atomic_json(side,dict(sha256=sha(dest),protocol_sha256=sha(BASE/'PROTOCOL.json')))
            d=read(side);assert d['sha256']==sha(dest) and d['protocol_sha256']==sha(BASE/'PROTOCOL.json')
            with np.load(dest,allow_pickle=False) as z:
                assert np.array_equal(z['parent_id'],ids[lo:hi]);
                for lab in parts:parts[lab].append({k.split('__',1)[1]:z[k].copy() for k in z.files if k.startswith(lab+'__')})
            atomic_json(BASE/'E3/PROGRESS.json',dict(role=role,parents_done=hi,parents_total=n,utc=now()))
        allsets[role]={lab:{k:np.concatenate([a[k] for a in p]) for k in p[0]} for lab,p in parts.items()};del s,j,e
    assert not np.intersect1d(idsets['cal'],idsets['eval']).size
    paths=[]
    for lab,name in stage_labels.items():
        row=eqrow(name);sc=row.with_name('SCORES.npz');ev=allsets['eval'][lab];h0=allsets['cal'][lab]['h0'];assert all(np.isfinite(x).all() for x in ev.values());pack(sc,cal_parent_id=idsets['cal'],eval_parent_id=idsets['eval'],cal_h0=h0,**{'eval_'+k:v for k,v in ev.items()});atomic_json(row,dict(family=name,seed=SEED,epoch=EPOCH,checkpoint_sha256=WEIGHT,calibration_sha256=sha(CAL),evaluation_sha256=sha(EV),physical_parents_cal=1024,physical_parents_eval=2048,curve=E.curve(h0,ev),diagnostics_mean={k:float(v.mean()) for k,v in ev.items() if k not in ('h0','target','target_nojam','h0_noise')},scores_sha256=sha(sc),completed_utc=now()));paths.extend([row,sc])
    return paths

def dev():
    from tools import hybrid_five_seed_review_inference as D
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    D.OUT=BASE/'dev';D.SEEDS=(SEED,);E.load=bound_loader;wrapper=D.write
    def write(p,o):
        if p.name=='SUMMARY.json':o.update(epoch=EPOCH,seed=SEED);assert o['binding']['checkpoint_sha256']==WEIGHT
        wrapper(p,o)
    D.write=write;assert D.worker('97')==0;d=D.OUT/'97';return [d/'SUMMARY.json',d/'PARENT_VARIANT_VALUES.npz']

def sweeps(task):
    from tools.paper2_baseline_suite import equal_pfa_suite as E,sweep_suite as S,wp5b_suite as W
    E.load=bound_loader; spec=read(BASE/'PROTOCOL.json');assert all(sha(ROOT/p)==digest for p,digest in spec['archive_manifests'].items())
    if task=='conditions48':
        from tools import hybrid_condition_benchmark as B
        B.OUT=BASE/'conditions48';W.row_folder=lambda label,seed:eqrow(label).parent
        B.run(F,SEED);folder=B.OUT/F/'seed_97';assert len(list(folder.glob('snr_*.npz')))==48;return [folder/'DONE.json',folder/'BINDING.json',*sorted(folder.glob('snr_*.npz'))]
    if task=='wp5b7':
        W.OUT=BASE/'WP5b';W.SUITE=BASE;W.evaluate(F,SEED);ds=[W.OUT/'results'/label/'seed_97' for label in (F,ST)];assert all(len(list(d.glob('cell_*.npz')))==7 for d in ds);return [p for d in ds for p in [d/'DONE.json',*sorted(d.glob('cell_*.npz'))]]
    if task=='r3_35':
        from tools import original_replication_suite as O
        S=O._suite()
    S.OUT=BASE/task;S.evaluate(F,SEED);d=S.folder_for(F,SEED);files=sorted(d.glob('cell_*.npz'));assert len(files)==(35 if task=='r3_35' else 32);return [d/'DONE.json',*files]

def stagedist():
    d=BASE/'dev/97';p=BASE/'stage_distribution/PAIRED.npz';s=p.with_suffix('.json')
    with np.load(d/'PARENT_VARIANT_VALUES.npz',allow_pickle=False) as z:
        ids=z['parent_id'];v={k:(z['main__'+k]-z['stage1__'+k]).mean(axis=1) for k in ['u_nmse','damage','amplitude','phase_deg','noise_nmse','frame_pfa_jammer','pd']};assert len(set(ids))==256
        pack(p,parent_id=ids,**v);atomic_json(s,dict(contrast='final minus stage1, average interference variants within parent',n=256,metrics={k:dict(mean=float(x.mean()),median=float(np.median(x)),fraction_negative=float((x<0).mean())) for k,x in v.items()}))
    return [p,s]

def examples():
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    from paper2.evaluation_1103_v4 import states_from_components
    from paper2.radar_eval import pulse_compress,doppler_process
    model_,binding=model();iid=[100,145,77];eid_data(DEV)
    with np.load(DEV,allow_pickle=False) as z:s,j,e,ids=(z[k][iid] for k in ('s','j','epsilon','parent_id'))
    x=states_from_components(s,j,e);out=E.restore(model_,'hybrid',x);pulse=np.argmax(np.any(j!=0,axis=-1),axis=-1);arrays={'parent_id':ids,'pulse':pulse,'target':s[np.arange(3)[:,None],np.arange(3)[None],pulse],'noise':e[np.arange(3)[:,None],np.arange(3)[None],pulse]}
    for label,w in [('Observation',x[:,3]),('Reference',x[:,1]),('Stage1',out['stage1'][:,3]),('Final',out['main'][:,3])]:
        pc=pulse_compress(w)[0];rd=doppler_process(pc)[0];arrays[label+'_wave']=w[np.arange(3)[:,None],np.arange(3)[None],pulse];arrays[label+'_pc_db']=20*np.log10(abs(pc[np.arange(3)[:,None],np.arange(3)[None],pulse])+1e-12);arrays[label+'_rd_db']=10*np.log10(abs(rd)**2+1e-24)
    p=BASE/'WP6/EXAMPLES.npz';pack(p,**arrays);d=p.with_suffix('.json');atomic_json(d,dict(seed=97,epoch=512,checkpoint_sha256=WEIGHT,indices=iid,selection='Same historical example IDs, not new quantiles for seed97.'));return [p,d]

def controls():
    from tools.paper2_baseline_suite import zero_train_ablation as Z,equal_pfa_suite as E
    E.load=bound_loader;Z.OUT=BASE/'WP8';Z.run_seed(SEED);d=Z.OUT/'seed_97';j=read(d/'SUMMARY.json');assert j['checkpoint_sha256']==WEIGHT and j['parents']==256;j.update(epoch=512,cross_check_vs_stored_dev=None,cross_check_note='Historical epoch256 cross-check omitted; compare with fresh 512 DEV.');atomic_json(d/'SUMMARY.json',j);return [d/'SUMMARY.json',d/'PARENT_VALUES.npz']

def diagnostics(task):
    from tools import hybrid_wp11_wp12 as N, hybrid_wp11b as G
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    eid_data(EV);N.OUT=BASE;N.load=lambda seed,epoch:model();N.setup=lambda:(require_visible_gpu(),E,sha(BASE/'PROTOCOL.json'))
    if task=='noise2048':
        N.noise(SEED,EPOCH);d=BASE/'WP11/seed_97_epoch_512';return [d/'SUMMARY.json',d/'RAW.npz']
    if task=='four_state_gate':
        G.load_model=lambda seed,epoch,eq:model();v=G.evaluate(SEED,EPOCH);assert v['parent_count']==2048;p=BASE/'WP11b/GATE.json';atomic_json(p,v);return [p]
    N.tails(SEED);p=BASE/'WP12/seed_97/SUMMARY.json';v=read(p);v.update(epoch=EPOCH);atomic_json(p,v);return [p]

def attribution():
    from tools.paper2_baseline_suite import wp12b_run3_local as L,equal_pfa_suite as E
    eid_data(EV);eid_data(CAL);net,_=model();thr=next(v['threshold_ratio'] for v in read(eqrow())['curve'] if v['target_frame_pfa']==.01);out={};picked=None
    for role,path in [('evaluation',EV),('calibration',CAL)]:
        if role=='evaluation':
            with np.load(eqrow().with_name('SCORES.npz'),allow_pickle=False) as z:scores=z['eval_resid_peak_noise_units'];ids=z['eval_parent_id']
        else:
            ev,ids=E.run_set(net,'hybrid',CAL,full=True);scores=ev['main']['resid_peak_noise_units']
        ix=np.argsort(-scores.ravel(),kind='stable')[:int(np.ceil(.01*scores.size))];pi,vi=np.unravel_index(ix,scores.shape);records=L.diagnose(SEED,role,path,list(zip(pi.tolist(),vi.tolist())),ids,net,thr);out[role]={'summary':L.summarize(records),'records':records}
        if role=='evaluation':picked=set(zip(ids[pi].tolist(),vi.tolist()))
    overlap={}
    for name,files in [('RSDR-Net',[OLD/'E7/equal_pfa/rsdr_net/SCORES.npz']),('UNet-Tail',[OLD/f'E3/UNet-Tail/seed_{s}/SCORES.npz' for s in (17,29,41)])]:
        other=set()
        for file in files:
            with np.load(file,allow_pickle=False) as z:other |= L.extremes(z['eval_resid_peak_noise_units'],z['eval_parent_id'])
        overlap[name]={'intersection':len(picked&other),'union':len(picked|other)}
    p=BASE/'WP12b/ATTRIBUTION.json';atomic_json(p,dict(seed=97,epoch=512,checkpoint_sha256=WEIGHT,overlap=overlap,**out));return [p]

def equivariance():
    from tools import vp_1103_recovp_hybrid_evaluate as V
    eid_data(DEV);m,_=model();parts={};rng=np.random.default_rng(V.COMPLEX_SCALE_SEED)
    with np.load(DEV,allow_pickle=False) as z:s,j,e,fd,ids=(z[k] for k in ('s','j','epsilon','doppler_hz','parent_id'))
    cr=(rng.uniform(*V.COMPLEX_SCALE_RANGE,size=(256,3))*np.exp(1j*rng.uniform(-np.pi,np.pi,size=(256,3)))).astype(np.complex64)
    for lo in range(0,256,2):
        sl=slice(lo,lo+2);a,b,h=s[sl],j[sl],e[sl];base,one,alpha=V._factor_batch(m,a,b,h);den=np.linalg.norm(base.reshape(2,-1),axis=1).clip(1e-24);parts.setdefault('gate',[]).append(alpha)
        for label,fac in [('real01',.1),('real10',10.),('complex',cr[sl])]:
            out,o,_=V._factor_batch(m,a,b,h,fac);ff=fac if np.isscalar(fac) else fac[:,:,None,None,None];parts.setdefault(label,[]).append(np.linalg.norm((out-base*ff).reshape(2,-1),axis=1)/den)
    p=BASE/'equivariance/VALUES.npz';v={k:np.concatenate(x) for k,x in parts.items()};pack(p,parent_id=ids,**v);jpath=p.with_suffix('.json');atomic_json(jpath,dict(seed=97,epoch=512,random_scale_seed=V.COMPLEX_SCALE_SEED,relative_to='unscaled output norm, as in archived scorer',metrics={k:dict(mean=float(x.mean()),p95=float(np.quantile(x,.95))) for k,x in v.items()}));return [p,jpath]

def timing():
    import torch
    from tools.paper2_baseline_suite import wp7_local_timing as T
    from tools.vp_1103_recovp_hybrid import _complex_input
    eid_data(TIM);model_,b=model()
    with np.load(TIM,allow_pickle=False) as z:y=(z['s']+z['j']+z['epsilon']).astype(np.complex64).reshape(-1,8,1800)[:8].reshape(64,1800)
    jobs_={};rng=random.Random(20261127)
    with torch.inference_mode():
        for n in T.PULSES:
            dev=T.to_iq(y[:n]);yc=_complex_input(dev);one=model_.stage1(dev);jobs_['end_to_end',n]=lambda n=n:model_.factor(T.to_iq(y[:n]))['restored'].cpu().numpy();jobs_['network_only',n]=lambda dev=dev:model_(dev);jobs_['stage1_only',n]=lambda dev=dev:model_.stage1(dev);jobs_['stage2_only',n]=lambda one=one,yc=yc:model_.stage2(one['residual'],one['correction'],yc,one['scale'],model_.stage1.matched_spectrum)
        values={k:[] for k in jobs_};
        for _ in range(5):
            order=list(jobs_);rng.shuffle(order)
            for k in order:values[k].append(T.timed(jobs_[k],warmup=5,repeats=40)['median_ms'])
    p=BASE/'timing/TIMING.json';atomic_json(p,dict(seed=97,epoch=512,gpu=torch.cuda.get_device_name(0),parameters=model_.parameter_report(),rows=[dict(mode=k[0],pulses=k[1],median_ms=float(np.median(v)),round_medians_ms=v) for k,v in values.items()],interpretation='Server B shared-device timing; not interchangeable with historical workstation RTX 4060 timings.'));return [p]

def topic_readouts():
    """Convert freshly computed topics into the same 16-parent coherence and upper-median example tables."""
    from paper2.evaluation_1103_v4 import coherent_metrics
    out=[]
    for path in sorted((CORE/'topics/Hybrid512').glob('snr_*/parents_0000_0016.npz')):
        _,snr,_,jsr=path.parent.name.split('_');assert read(path.parent/'DONE.json')['parents']==16
        with np.load(path,allow_pickle=False) as z:
            s=z['s'][:,1];o=z['restored'];ids=z['parent_id'];v=z['sjrif_db'][:,1];i=int(np.argsort(v,kind='stable')[8]);assert len(set(ids))==16
            for tag,x in [('output',o[:,3,1]),('increment',o[:,3,1]-o[:,2,1])]:out.append(dict(snr=int(snr),jsr=int(jsr),parents=16,example_parent=int(ids[i]),readout=tag,**{k:float(np.mean(a)) for k,a in coherent_metrics(s,x).items()}))
    assert len(out)==8;p=BASE/'topic_coherence/READOUTS.json';atomic_json(p,{'seed':97,'epoch':512,'rows':out});return [p]

def publish():
    # CPU join across the two independent persistent lanes, no GPU reservation.
    core=CORE/'REPLAY_VERIFICATION.json'
    while not core.exists():
        atomic_json(BASE/'JOIN_STATUS.json',dict(state='WAIT_CORE_RECONCILIATION',checked_utc=now()));time.sleep(60)
    assert read(core)['checkpoint_sha256']==WEIGHT
    all_receipts={}
    for t in jobs():
        if t['id']=='assemble':continue
        path=BASE/t['receipt'];record=read(path);assert record['checkpoint_sha256']==WEIGHT
        for n,h in record['files'].items():assert sha(BASE/n)==h,(t['id'],n)
        all_receipts[t['id']]=sha(path)
    topo=topic_readouts();row=read(eqrow());stage1=read(eqrow(ST));dev=read(BASE/'dev/97/SUMMARY.json');rows=[]
    for r in row['curve']:
        rows.append(dict(dataset='independent2048',family=F,threshold_target=r['target_frame_pfa'],pd=r['eval_pd'],achieved_frame_pfa=r['eval_frame_pfa_jammer']))
    for fn,method in [(OLD/'E7/equal_pfa/rsdr_net/ROW.json','RSDR-Net'),(OLD/'E6/equal_pfa/cvednet/ROW.json','CVED-Net')]:
        if fn.is_file():
            baseline=read(fn)
            if baseline.get('evaluation_sha256')==row['evaluation_sha256'] and baseline.get('calibration_sha256')==row['calibration_sha256']:
                for r in baseline['curve']:rows.append(dict(dataset='independent2048',family=method,threshold_target=r['target_frame_pfa'],pd=r['eval_pd'],achieved_frame_pfa=r['eval_frame_pfa_jammer']))
    receipt=read(core);p=BASE/'MAINLINE_RESULTS.json';atomic_json(p,dict(primary=dict(seed=97,epoch=512,sha256=WEIGHT),data_role='Existing characterization data; not new independent confirmation',dev=dev['means'],independent2048=rows,final_stage_diagnostics=row['diagnostics_mean'],stage1_diagnostics=stage1['diagnostics_mean'],topic_coherence=read(topo[0]),corrected_main_csv_sha256=receipt['fresh_csv_sha256'],replicate_max_abs_difference=receipt['max_absolute_mean_difference'],historical_seed17_ablations='256 epoch supporting study only',source_receipts=all_receipts))
    atomic_json(BASE/'COMPLETE.json',dict(state='COMPLETED_VERIFIED',seed=97,epoch=512,checkpoint_sha256=WEIGHT,summary_sha256=sha(p),core_reconciliation_sha256=sha(core),archive_receipts=all_receipts,completed_utc=now()))

def worker(task):
    require_server_identity();spec=verify();t=next(t for t in jobs() if t['id']==task);admission=gpu() if t['gpu'] else None
    if task=='assemble':publish();return
    if t['gpu']:
        from tools.paper2_baseline_suite import equal_pfa_suite as E
        import torch
        E.configure_precision();torch.set_num_threads(4)
    if task in ('conditions48','sweep32','r3_35','wp5b7'):files=sweeps(task)
    elif task in ('noise2048','four_state_gate','residual_tails'):files=diagnostics(task)
    else:files={'equal2048':equal,'dev_stages':dev,'stage_distribution':stagedist,'fixed_examples':examples,'inference_controls':controls,'tail_attribution':attribution,'equivariance':equivariance,'timing':timing}[task]()
    assert files and all(p.is_file() and p.resolve().is_relative_to(BASE.resolve()) for p in files);atomic_json(BASE/t['receipt'],dict(state='COMPLETED_VERIFIED',seed=97,epoch=512,checkpoint_sha256=WEIGHT,protocol_sha256=sha(BASE/'PROTOCOL.json'),gpu=admission,files={str(p.relative_to(BASE)).replace('\\','/'):sha(p) for p in files},completed_utc=now()))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task');p.add_argument('--controller',action='store_true');args=p.parse_args()
    if args.controller:
        C.BASE=BASE;C.MODULE=MODULE;C.tasks=jobs;C.register=register;C.verify_protocol=verify;C.readiness=lambda:[];C.run()
    else:worker(args.task)
