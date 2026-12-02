"""Isolated, registered 512 endpoint selection and original-protocol evaluation."""
from __future__ import annotations
import argparse
import csv
import io
import os
from pathlib import Path
import numpy as np
from paper2.io import ROOT, now, read
from tools.durable_io import atomic_json, atomic_write
from tools.stable_hash import sha
from tools.hybrid512_selection_rule import METRICS, select

BASE = ROOT/'outputs/hybrid512_selected_suite_20261201'
DEV_BASE = ROOT/'outputs/hybrid_endpoint_dev512_20261202'
OLD = ROOT/'outputs/submission_critical_20261128/sparse_v2'
SEEDS = (17,29,41,53,67,79,97,109)
METHOD = 'Hybrid512'
STAGES = ('topics','main','grid','reference_widths','comparison_widths')


def sources():
    from tools.hybrid_endpoint_dev512 import sources as prior_sources
    names = ('tools/hybrid512_selection_rule.py','tools/hybrid512_selected_suite.py',
             'tools/run_hybrid512_selected_suite.py','tools/hybrid512_selected_figures.py',
             'tools/submission_critical_eval.py','tools/submission_critical_summary.py',
             'tools/submission_critical_analysis.py','tools/submission_figure_export.py',
             'tools/paper2_baseline_suite/equal_pfa_suite.py',
             'tools/run_recovp_hybrid_continue512_after_submission.py','tools/submission_critical_pipeline.py')
    return {**prior_sources(), **{name:sha(ROOT/name) for name in names}}


def tasks():
    jobs = [dict(id='select', gpu=False, deps=[], receipt='SELECTION.json'),
            dict(id='calibrate', gpu=True, deps=['select'], receipt='calibration/DONE.json')]
    for stage in STAGES:
        shards = 4 if stage in ('grid','comparison_widths') else 1
        for shard in range(shards):
            jobs.append(dict(id=f'{stage}_{shard}', stage=stage, shard=shard, shards=shards,
                             gpu=True, deps=['calibrate'], receipt=f'{stage}/{METHOD}/VERIFIED_{shard}.json'))
    jobs.append(dict(id='summarize',gpu=False,deps=[j['id'] for j in jobs[2:]],receipt='COMPLETE.json'))
    return jobs


def register():
    from tools import submission_critical_eval as S
    from tools.paper2_baseline_suite.equal_pfa_suite import CAL
    width_names={f"M{c['M']}_w{c['width']}_{c['definition']}_jsr{c['jsr']}" for stage in
                 ('reference_widths','comparison_widths') for c in S.cells(stage)}
    width_files={}
    for name in sorted(width_names):
        path=S.DATA/'width_components'/f'{name}.npz'
        side=read(path.with_suffix('.json'))
        if sha(path)!=side['sha256']:raise RuntimeError('Existing width component integrity failed')
        width_files[name]={'path':str(path.relative_to(ROOT)).replace('\\','/'),'sha256':sha(path),
                          'sidecar_sha256':sha(path.with_suffix('.json'))}
    record = {'version':1, 'authorization':'User Dec 1: after512 select a stable, relatively strong seed and repeat previous experiments/tests.',
              'seeds':list(SEEDS), 'epoch':512, 'all_eight_required':True,
              'selection':'Six equal-weight metric ranks in six equally weighted mechanism/native-DEV-median-SNR groups; top half by mean rank (ties included), then lowest bootstrap95th-percentile worst-group rank; mean rank then numeric seed break ties. NativeDEV lacks extremeSNR; extreme stability is evaluated only after selection.',
              'selection_metrics':list(METRICS),'selection_bootstrap':1000,
              'dev_protocol_sha256':sha(DEV_BASE/'PROTOCOL.json'),
              'data':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in (
                  ROOT/'data/paper2_1103/dev.npz', CAL, S.MASTER/'components/test_0_0.npz',
                  S.MASTER/'DATA_MANIFEST.json', S.MASTER/'STRUCTURAL_METADATA.json.gz')},
              'cells':{stage:S.cells(stage) for stage in STAGES},'width_components':width_files,
              'tasks':tasks(), 'sources':sources(),
              'scope':'One selected512 endpoint only. Existing comparators reused read-only. No new training, ablation512, held-out confirmation, or other-seed grids.',
              'threshold_policy':'Original nominal CFAR plus checkpoint-specific independent1024-parent calibration at1/5/10% framePfa. Empirical testPfa is always reported.',
              'created_utc':now()}
    path=BASE/'PROTOCOL.json'
    if path.exists():
        old=read(path)
        if {k:v for k,v in old.items() if k!='created_utc'} != {k:v for k,v in record.items() if k!='created_utc'}:
            raise RuntimeError('Selected suite protocol changed')
        return old
    atomic_json(path,record)
    return record


def verify_protocol():
    p=read(BASE/'PROTOCOL.json')
    if p['sources']!=sources() or p['dev_protocol_sha256']!=sha(DEV_BASE/'PROTOCOL.json'):
        raise RuntimeError('Frozen source or DEV protocol changed')
    return p


def readiness():
    missing=[]
    for seed in SEEDS:
        for path in (ROOT/f'outputs/recovp_hybrid_512_seed{seed}/seed_{seed}/TRAINING_COMPLETE.json',
                     DEV_BASE/f'seed_{seed}/DONE.json'):
            if not path.is_file():missing.append(str(path.relative_to(ROOT)))
    return missing


def choose():
    p=verify_protocol()
    if readiness():raise RuntimeError('All eight512 endpoints and paired DEV evaluations are required')
    records=[];arrays=[];reference_ids=None;snr=None;loss_rows=[]
    for seed in SEEDS:
        folder=DEV_BASE/f'seed_{seed}';done=read(folder/'DONE.json');result=read(folder/'RESULT.json')
        if (done['protocol_sha256']!=p['dev_protocol_sha256'] or
                done['result_sha256']!=sha(folder/'RESULT.json') or
                result['raw_sha256']!=sha(folder/'PAIRED_PARENT_METRICS.npz')):
            raise RuntimeError('DEV result integrity failed')
        checkpoint=ROOT/f'outputs/recovp_hybrid_512_seed{seed}/seed_{seed}/epoch_512.pt'
        if sha(checkpoint)!=result['binding']['endpoints']['512']['checkpoint_sha256']:
            raise RuntimeError('512 checkpoint differs from DEV binding')
        with np.load(folder/'PAIRED_PARENT_METRICS.npz',allow_pickle=False) as z:
            ids=z['parent_id'].copy();current_snr=z['snr_db'].mean(axis=1)
            if len(ids)!=256 or len(np.unique(ids))!=256:raise RuntimeError('Expected256 unique DEV parents')
            if reference_ids is not None and (not np.array_equal(ids,reference_ids) or not np.array_equal(current_snr,snr)):
                raise RuntimeError('Seeds do not share the same DEV parents/strata')
            reference_ids=ids;snr=current_snr
            arrays.append(np.stack([z['e512__'+k] for k in METRICS],axis=-1))
        records.append({'seed':seed,'done_sha256':sha(folder/'DONE.json'),
                        'result_sha256':done['result_sha256'],'checkpoint_sha256':sha(checkpoint)})
        logfolder=checkpoint.parent
        losses=np.array([read(logfolder/f'training_epoch_{e:03d}.json')['total'] for e in range(481,513)])
        if not np.isfinite(losses).all():raise RuntimeError('Nonfinite late training losses')
        loss_rows.append({'seed':seed,'epochs':[481,512],'mean':float(losses.mean()),
                          'cv':float(losses.std(ddof=1)/max(abs(losses.mean()),1e-24)),
                          'last8_minus_first8':float(losses[-8:].mean()-losses[:8].mean())})
    values=np.stack(arrays)
    ranking=select(values,snr,SEEDS)
    ranking.update(state='COMPLETED_VERIFIED',epoch=512,protocol_sha256=sha(BASE/'PROTOCOL.json'),
                   input_receipts=records,late_training_diagnostics=loss_rows,
                   all_seed_metric_mean=values.mean(axis=(1,2)).tolist(),
                   across_seed_mean=values.mean(axis=(1,2)).mean(axis=0).tolist(),
                   across_seed_std=values.mean(axis=(1,2)).std(axis=0,ddof=1).tolist(),created_utc=now())
    path=BASE/'SELECTION.json'
    if path.exists():
        old=read(path)
        if {k:v for k,v in old.items() if k!='created_utc'}!={k:v for k,v in ranking.items() if k!='created_utc'}:
            raise RuntimeError('Frozen selection differs; do not reselect from test results')
    else:atomic_json(path,ranking)


def selected_model():
    import torch
    from tools.hybrid_endpoint_dev512 import endpoint
    from tools.vp_1103_recovp_hybrid import ReCoVPHybrid
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    seed=read(BASE/'SELECTION.json')['selected_seed']
    payload,binding=endpoint(seed,512)
    E.configure_precision();torch.set_num_threads(2)
    model=ReCoVPHybrid().cuda().eval();model.load_state_dict(payload['model'],strict=True)
    return model,dict(binding,seed=seed,epoch=512,selection_sha256=sha(BASE/'SELECTION.json'))


def calibrate():
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    from paper2.evaluation_1103_v4 import states_from_components
    from paper2.radar_eval import target_peak_range
    model,binding=selected_model();folder=BASE/'calibration'
    p=verify_protocol()
    if sha(E.CAL)!=p['data'][str(E.CAL.relative_to(ROOT)).replace('\\','/')]:raise RuntimeError('Calibration drift')
    with np.load(E.CAL,allow_pickle=False) as z: data={k:z[k].copy() for k in ('s','j','epsilon','parent_id','doppler_hz')}
    with np.load(ROOT/'data/paper2_1103/dev.npz',allow_pickle=False) as z: dev_ids=z['parent_id'].copy()
    from tools.submission_critical_eval import MASTER
    with np.load(MASTER/'components/test_0_0.npz',allow_pickle=False) as z:test_ids=z['parent_id'].copy()
    ids=data['parent_id']
    if len(ids)!=1024 or len(np.unique(ids))!=1024 or np.intersect1d(ids,dev_ids).size or np.intersect1d(ids,test_ids).size:
        raise RuntimeError('Calibration physical-parent isolation failed')
    parts=[]
    for lo in range(0,len(ids),8):
        hi=min(lo+8,len(ids));path=folder/'chunks'/f'parents_{lo:04d}_{hi:04d}.npz'
        side=path.with_suffix('.json')
        if path.exists() and side.exists():
            identity=read(side)
            if identity['binding']!=binding or identity['sha256']!=sha(path):raise RuntimeError('Calibration recovery drift')
            with np.load(path,allow_pickle=False) as z:
                if not np.array_equal(z['parent_id'],ids[lo:hi]):raise RuntimeError('Calibration IDs drift')
                scores=z['h0'].copy()
        else:
            s,j,e=(data[k][lo:hi] for k in ('s','j','epsilon'))
            output=E.restore(model,'hybrid',states_from_components(s,j,e))['main']
            scores=E.frame_scores(output,s,e,data['doppler_hz'][lo:hi],target_peak_range(s[:,0]),False)['h0']
            if not np.isfinite(scores).all():raise RuntimeError('Nonfinite calibration scores')
            atomic_write(path,lambda f:np.savez_compressed(f,parent_id=ids[lo:hi],h0=scores))
            atomic_json(side,{'sha256':sha(path),'binding':binding})
        parts.append(scores)
        atomic_json(folder/'STATUS.json',{'state':'CALIBRATING','parents_done':hi,'total':1024,'updated_utc':now()})
    h0=np.concatenate(parts)
    curve=[{'target_frame_pfa':pfa,'threshold_ratio':float(np.quantile(h0,1-pfa,method='higher'))} for pfa in (.01,.05,.1)]
    row={'seed':binding['seed'],'epoch':512,'checkpoint_sha256':binding['checkpoint_sha256'],
         'calibration_sha256':sha(E.CAL),'physical_parents':1024,'curve':curve,'binding':binding}
    atomic_json(folder/'ROW.json',row)
    atomic_json(folder/'DONE.json',{'state':'COMPLETED_VERIFIED','row_sha256':sha(folder/'ROW.json'),'created_utc':now()})


def evaluate(task):
    from tools import submission_critical_eval as S
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    p=verify_protocol()
    if sha(S.MASTER/'components/test_0_0.npz')!=p['data']['data/hybrid_condition_master_20261127/components/test_0_0.npz']:
        raise RuntimeError('Master components differ')
    # Reuse frozen code in this separate process; no edits to original runner or outputs.
    def loader(method):
        if method!=METHOD:raise RuntimeError('Only the selected endpoint is authorized here')
        model,binding=selected_model()
        return lambda states,jammer:E.restore(model,'hybrid',states)['main'],binding,BASE/'calibration/ROW.json'
    original_width=S.width_components;checked=set()
    def registered_width(base,width,repeats,jsr,definition):
        name=f'M{repeats}_w{width}_{definition}_jsr{jsr}'
        item=p['width_components'][name];path=ROOT/item['path']
        if name not in checked:
            if sha(path)!=item['sha256'] or sha(path.with_suffix('.json'))!=item['sidecar_sha256']:
                raise RuntimeError('Width components changed')
            checked.add(name)
        return original_width(base,width,repeats,jsr,definition)
    S.BASE=BASE;S.restorer=loader;S.width_components=registered_width
    S.evaluate(task['stage'],METHOD,task['shard'],task['shards'])
    expected=S.cells(task['stage'])[task['shard']::task['shards']]
    folder=BASE/task['stage']/METHOD
    binding_sha=sha(folder/'BINDING.json');manifest={}
    for cell in expected:
        destination=folder/cell['name'];done=read(destination/'DONE.json')
        if done['binding_sha256']!=binding_sha:raise RuntimeError('Cell binding mismatch')
        ids=[]
        for path in sorted(destination.glob('parents_*.npz')):
            with np.load(path,allow_pickle=False) as z:
                if str(z['binding_sha256'])!=binding_sha:raise RuntimeError('Chunk binding mismatch')
                ids.extend(z['parent_id'].tolist())
            manifest[str(path.relative_to(BASE)).replace('\\','/')]=sha(path)
        if len(ids)!=done['parents'] or len(set(ids))!=len(ids):raise RuntimeError('Incomplete/duplicate parent chunks')
        manifest[str((destination/'DONE.json').relative_to(BASE)).replace('\\','/')]=sha(destination/'DONE.json')
    atomic_json(BASE/task['receipt'],{'state':'COMPLETED_VERIFIED','cells':len(expected),
                'binding_sha256':binding_sha,'files':manifest,'created_utc':now()})


def summarize():
    from tools import submission_critical_summary as S
    from tools import submission_critical_analysis as A
    from tools.hybrid512_selected_figures import draw
    selected=read(BASE/'SELECTION.json')['selected_seed']
    legacy=S.sources()
    old=[x for x in legacy if x[0] in ('main','comparison_widths','reference_widths','topics','grid')]
    new=[(stage,METHOD,BASE/stage/METHOD) for stage in STAGES]
    S.sources=lambda:new+old
    rows,coverage=S.collect()
    if S._LAST_WARNINGS:raise RuntimeError('Invalid completed chunks in comparison sources')
    for row in rows:
        if row['method']==METHOD:row['method']=f'Hybrid seed{selected} epoch512'
        elif row['method'].startswith('Hybrid'):row['method']+=' epoch256'
    stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
    writer.writeheader();writer.writerows(rows)
    atomic_write(BASE/'CORE_METRICS.csv',lambda f:f.write(stream.getvalue().encode('utf-8')))
    # Preserve source identities for every reused comparator, separately from512.
    references=[]
    for stage,method,folder in old:
        binding=folder/'BINDING.json'
        if binding.exists():references.append({'stage':stage,'method':method,'binding_path':str(binding),
                                               'binding_sha256':sha(binding),'binding':read(binding)})
    atomic_json(BASE/'REUSED_BASELINES.json',{'references':references,'read_only':True})
    # Pool repeated conditions per physical parent before resampling. Mechanisms
    # and SNR/JSR repetitions do not inflate the independent sample count.
    keys=('pd','frame_pfa_jammer','E_U','D_S','E_0','sjrif_db','pd_eq_0.05','fa_eq_0.05')
    grouped={'extreme':[],'ordinary':[],'positive':[]};ids=None
    for cell in sorted((BASE/'main'/METHOD).glob('*/DONE.json')):
        data=A.values(cell.parent,keys)
        if ids is not None and not np.array_equal(data['parent_id'],ids):raise RuntimeError('Cross-condition parent mismatch')
        ids=data['parent_id'];snr=read(cell)['cell']['snr']
        group='extreme' if -30<=snr<-20 else ('ordinary' if -20<=snr<=0 else 'positive')
        grouped[group].append(data)
    draws=np.random.default_rng(20261201).integers(len(ids),size=(2000,len(ids)))
    results={}
    for group,parts in grouped.items():
        results[group]={'physical_parents':len(ids),'conditions_per_parent':len(parts),'metrics':{}}
        for key in keys:
            per_parent=np.mean([part[key] for part in parts],axis=0)
            results[group]['metrics'][key]={'mean_by_mechanism':per_parent.mean(axis=0).tolist(),
                'parent_bootstrap_ci95':np.quantile(per_parent[draws].mean(axis=1),(.025,.975),axis=0).tolist()}
    atomic_json(BASE/'SNR_GROUP_SUMMARY.json',results)
    A.BASE=BASE;A.background_diagnostics()
    draw(rows,selected,BASE)
    atomic_json(BASE/'COMPLETE.json',{'state':'COMPLETED_COMPUTATION_AWAITING_VISUAL_REVIEW',
                 'seed':selected,'epoch':512,'selection_sha256':sha(BASE/'SELECTION.json'),
                 'metrics_csv_sha256':sha(BASE/'CORE_METRICS.csv'),'coverage':coverage,'created_utc':now(),
                 'limitation':'Historical256 ablations remain a separate matched-seed study. Selected512 comparisons are not a controlled training-budget ablation. Existing condition data are characterization, not fresh independent confirmation.'})


def worker(task_id):
    from tools.server_gpu_admission import require_server_identity, require_visible_gpu
    require_server_identity();verify_protocol()
    task=next(t for t in tasks() if t['id']==task_id)
    if task['gpu']:
        admission=require_visible_gpu()
        queued=read(BASE/'QUEUE_STATUS.json')['tasks'][task_id]['gpu']
        if admission['gpu_uuid']!=queued['gpu_uuid']:raise RuntimeError('Frozen task GPU identity changed')
    if task_id=='select':choose()
    elif task_id=='calibrate':calibrate()
    elif task_id=='summarize':summarize()
    else:evaluate(task)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--task',required=True)
    args=parser.parse_args()
    try:worker(args.task)
    except Exception:
        import traceback
        error=traceback.format_exc()
        atomic_json(BASE/'errors'/f'{args.task}_{os.getpid()}.json',{'error':error,'created_utc':now()})
        raise
