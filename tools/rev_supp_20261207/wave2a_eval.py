from __future__ import annotations

import time

import numpy as np
import torch

from common import CODE, DEV, GPU_LABEL, ROOT, csv_rows, now, paths_sha, read, resources, sha, write
from frozen_import import checkpoint as frozen_checkpoint
from frozen_scores import POINTS, npz_write
from noise_cfar import DETECTORS, nominal_thresholds, scores
from paper2.evaluation_1103_v4 import states_from_components
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, restore, variant
from registered_main_grid import FIELDS, MASTER_PATH
from tools.submission_critical_eval import cells, metric_values
from wave2a_models import build, counts
from wave2a_plan import FOLDER
from wp00_protocol_audit import CAL, EVAL
from wp01_roc_and_contrast import EmpiricalRoc

CLASSICAL=('max_tf','gmm_omp','bcs_oracle')
SOURCE_FILES=(CODE/'wave2a_eval.py', CODE/'wave2a_models.py', CODE/'receiver.py', CODE/'noise_cfar.py',
              ROOT/'tools/submission_critical_eval.py', ROOT/'paper2/radar_eval.py')


def predict_binding(job,batch):
    if job['model'] in CLASSICAL:
        from wave2a_classical import SELECTION, restorer

        apply,settings,digest=restorer(job['model'])
        return apply,digest,'DEV256-selected CPU receiver',None,{SELECTION.relative_to(ROOT).as_posix():digest},settings
    solver='B0'
    if 'frozen' in job and job['model'] in ('hybrid','stage1_of_full'):
        model,path,digest=load_model('hybrid',job['seed'],job['epoch'])
        solver=evaluation_backend()
        variant(model,solver)
        origin='Frozen historical Hybrid endpoint'
    else:
        model=build(job['model'],job.get('steps')).cuda().eval()
        if 'frozen' in job:
            path,digest=frozen_checkpoint(job['frozen'],job['seed'],job['epoch'])
            origin='Frozen historical Plain U-Net endpoint'
        else:
            directory=FOLDER/'jobs'/job['train_job']/'recovery'/f'epoch_{job["epoch"]:03d}'
            sidecar=read(directory/'CHECKPOINT.json')
            path=directory/'checkpoint.pt'
            digest=sidecar['sha256']
            registered=sidecar['identity']['job']
            if (sidecar['epoch']!=job['epoch'] or registered['id']!=job['train_job'] or
                    registered['seed']!=job['seed'] or registered['model']!=job['model'] or
                    registered['reference']!=job['reference']):
                raise ValueError(f'Checkpoint assignment mismatch for {job["id"]}')
            origin='New Wave 2A checkpoint'
        if sha(path)!=digest:
            raise ValueError(f'Checkpoint SHA mismatch: {path}')
        payload=torch.load(path,map_location='cpu',weights_only=False)
        model.load_state_dict(payload.get('model',payload.get('state')),strict=True)
        if job['model']=='hybrid':
            solver=evaluation_backend()
            variant(model,solver)
    if job['model'] in ('hybrid','stage1_of_full'):
        label='main' if job['model']=='hybrid' else 'stage1'

        def predict(y,unused=None):
            return restore(model,'hybrid',y,min(batch,96))[label]
    else:
        def predict(y,unused=None):
            original=y.shape
            flat=np.ascontiguousarray(y.reshape(-1,original[-1]).astype(np.complex64,copy=False))
            restored=np.empty_like(flat)
            with torch.inference_mode():
                for lo in range(0,len(flat),min(batch,96)):
                    block=flat[lo:lo+min(batch,96)]
                    iq=torch.from_numpy(np.stack((block.real,block.imag),axis=1)).cuda()
                    correction=model(iq).cpu().numpy()
                    restored[lo:lo+len(block)]=block-(correction[:,0]+1j*correction[:,1])
            return restored.reshape(original)
    return predict,digest,origin,counts(model.stage1) if job['model']=='stage1_of_full' else counts(model),{
            path.relative_to(ROOT).as_posix():digest},dict(inference_solver=solver)


def paired_target(s,wave):
    residual=(wave[:,3]-wave[:,2]).astype(np.complex128)
    ref=s.astype(np.complex128)
    energy=np.sum(abs(ref)**2,axis=(-2,-1)).clip(1e-24)
    gain=np.sum(ref.conj()*residual,axis=(-2,-1))/energy
    remaining=residual-gain[...,None,None]*ref
    return dict(damage_amp=(np.abs(gain)-1)**2,damage_phase=2*np.abs(gain)*(1-np.cos(np.angle(gain))),
                damage_shape=np.sum(abs(remaining)**2,axis=(-2,-1))/energy)


def load_shard(path,binding):
    sidecar=path.with_suffix('.json')
    if not path.is_file() or not sidecar.is_file():
        return None
    record=read(sidecar)
    if binding!=record['binding'] or sha(path)!=record['sha256']:
        raise ValueError(f'Incompatible saved evaluation shard: {path}')
    with np.load(path,allow_pickle=False) as arrays:
        return {k:arrays[k] for k in arrays.files}


def score_role(job,folder,predict,role,path,digest,src,inputs,micro):
    inputs.update(frozen_data(path))
    data=load_data(path)
    n=len(data['parent_id'])
    expected={'cal':1024,'eval':2048}[role]
    if n!=expected or len(np.unique(data['parent_id']))!=expected:
        raise ValueError(f'Wrong number of parents in {role}')
    directory=folder/role
    directory.mkdir(parents=True,exist_ok=True)
    all_scores=[]
    for start in range(0,n,16):
        stop=min(start+16,n)
        sl=slice(start,stop)
        shard=directory/f'{start:04d}.npz'
        key=dict(input_sha256=inputs[path.relative_to(ROOT).as_posix()],endpoint_sha256=digest,source=src,first=start,last=stop)
        result=load_shard(shard,key)
        if result is None:
            s,j,e=(data[k][sl] for k in ('s','j','epsilon'))
            received=states_from_components(s,j,e)
            wave=predict(received,j)
            result={'.'.join(k):v for k,v in scores(wave,s,data['doppler_hz'][sl],max(1,min(4,micro))).items()}
            if role=='eval':
                result.update(paired_target(s,wave))
            result['parent_id']=data['parent_id'][sl]
            if not all(np.isfinite(v).all() for v in result.values()):
                raise ValueError(f'Nonfinite {role} receiver scores at {start}')
            npz_write(shard,**result)
            write(shard.with_suffix('.json'),dict(binding=key,sha256=sha(shard)))
        all_scores.append(result)
        if stop%256==0:
            print(f'{job["id"]} {role} {stop}/{n}',flush=True)
    merged={k:np.concatenate([block[k] for block in all_scores]) for k in all_scores[0]}
    if not np.array_equal(merged['parent_id'],data['parent_id']):
        raise ValueError('Saved shard parent order changed')
    return merged,tuple(str(mode) for mode in data['jam_types'])


def independent(cal,ev,mechanisms):
    if np.intersect1d(cal['parent_id'],ev['parent_id']).size:
        raise ValueError('Calibration and evaluation parents overlap')
    points,roc,thresholds=[],[],{}
    for detector in DETECTORS:
        h0,y=ev[detector+'.h0'],ev[detector+'.target']
        base=cal[detector+'.h0']
        cuts={str(target):float(np.quantile(base,1-target,method='higher')) for target in POINTS}
        thresholds[detector]=cuts
        for select,label in [(slice(None),'equal_weight'),*((i,label) for i,label in enumerate(mechanisms))]:
            for target,threshold in [('nominal_cell_1e-6',nominal_thresholds()[detector]),*cuts.items()]:
                points.append(dict(cfar=detector,mechanism=label,target_fa=target,threshold=threshold,
                                   calibration_actual_fa=float((base[:,select]>threshold).mean()),
                                   actual_fa=float((h0[:,select]>threshold).mean()),pd=float((y[:,select]>threshold).mean())))
        x,z=EmpiricalRoc(h0,y).curve(np.ones(len(h0),dtype=int))
        roc.extend(dict(cfar=detector,realized_frame_fa=float(a),pd=float(b)) for a,b in zip(x,z,strict=True))
    return points,roc,thresholds


def main_grid(job,folder,predict,digest,src,inputs,thresholds):
    inputs.update(frozen_data(MASTER_PATH))
    data=load_data(MASTER_PATH)
    required=cells('main')
    if len(required)!=145 or len(np.unique(data['parent_id'][:256]))!=256:
        raise ValueError('Registered main-grid dimensions changed')
    result=[]
    for i,cell in enumerate(required,1):
        file=folder/'main145'/(cell['name']+'.json')
        key=dict(master_sha256=inputs[MASTER_PATH.relative_to(ROOT).as_posix()],endpoint_sha256=digest,
                 sources=src,cell=cell,thresholds=thresholds,parents=256)
        if file.is_file():
            entry=read(file)
            if entry['binding']!=key:
                raise ValueError(f'Incompatible saved main-grid cell {file}')
            rows=entry['rows']
        else:
            chunks={}
            for lo in range(0,256,8):
                sl=slice(lo,lo+8)
                s=data['s'][sl]
                # Registered scalar power levels on frozen receiver inputs.
                j=data['j'][sl]*np.float32(10**(cell['jsr']/20))
                e=data['epsilon'][sl]*np.float32(10**(-cell['snr']/20))
                wave=predict(states_from_components(s,j,e),j)
                measured=metric_values(s,j,e,wave,data['doppler_hz'][sl],thresholds)
                fields=(*FIELDS,'damage_amp','damage_phase','damage_shape')
                measured.update(paired_target(s,wave))
                for k in fields:
                    chunks.setdefault(k,[]).append(measured[k])
            arrays={k:np.concatenate(v) for k,v in chunks.items()}
            regime='extreme' if cell['snr'] < -20 else 'ordinary' if cell['snr']<=0 else 'positive'
            modes=[('equal_weight',slice(None)),*((str(mode),i) for i,mode in enumerate(data['jam_types']))]
            rows=[dict(snr_db=cell['snr'],jsr_db=cell['jsr'],snr_regime=regime,mechanism=mode,physical_parents=256,
                       **{key:float(value[:,col].mean()) for key,value in arrays.items()}) for mode,col in modes]
            write(file,dict(binding=key,rows=rows))
        result.extend(rows)
        if i%5==0 or i==len(required):
            print(f'{job["id"]} main145 {i}/{len(required)}',flush=True)
    return result


def latency(job,predict):
    fixture=load_data(DEV,('s','epsilon'))
    signal=(fixture['s'][0,0]+fixture['epsilon'][0,0]).astype(np.complex64)
    classical=job['model'] in CLASSICAL
    samples=[]
    for count in (1,8,64):
        pulses=np.tile(signal,(count,1))
        repeats=12 if classical else 40
        rounds=1 if classical else 5
        for cycle in range(1,rounds+1):
            admission=resources()
            for _ in range(5):
                predict(pulses)
            if not classical:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            collected=[]
            for _ in range(repeats):
                tick=time.perf_counter()
                predict(pulses)
                if not classical:
                    torch.cuda.synchronize()
                collected.append(1000*(time.perf_counter()-tick))
            samples.append(dict(pulses=count,round=cycle,median_ms=float(np.median(collected)),
                                p95_ms=float(np.quantile(collected,.95)),device='Local CPU' if classical else GPU_LABEL,
                                gpu_percent_at_start=admission['gpu_percent'],
                                peak_process_cuda_bytes=None if classical else int(torch.cuda.max_memory_allocated()),
                                concurrent_workload_allowed=True,includes_host_transfer=not classical))
    return samples


def evaluate(job,folder,micro):
    configure()
    eval_batch=max(8,min(96,16*micro))
    predict,digest,origin,parameters,inputs,details=predict_binding(job,eval_batch)
    src=paths_sha(SOURCE_FILES)
    cal,modes=score_role(job,folder,predict,'cal',CAL,digest,src,inputs,micro)
    ev,other=score_role(job,folder,predict,'eval',EVAL,digest,src,inputs,micro)
    if modes!=other:
        raise ValueError('Calibration and evaluation mechanism order differs')
    points,roc,cuts=independent(cal,ev,modes)
    csv_rows(folder/'INDEPENDENT_OPERATING_POINTS.csv',points)
    csv_rows(folder/'INDEPENDENT_ROC.csv',roc)
    damage=[dict(mechanism=mode,physical_parents=len(ev['parent_id']),
                 **{k:float(ev[k][:,col].mean()) for k in ('damage_amp','damage_phase','damage_shape')})
            for mode,col in [('equal_weight',slice(None)),*((mode,i) for i,mode in enumerate(modes))]]
    csv_rows(folder/'INDEPENDENT_TARGET_DAMAGE.csv',damage)
    grid=main_grid(job,folder,predict,digest,src,inputs,cuts['CA'])
    csv_rows(folder/'MAIN145.csv',grid)
    inputs.update(frozen_data(DEV))
    timing=latency(job,predict)
    csv_rows(folder/'LATENCY.csv',timing)
    by_path={}
    for n in ('INDEPENDENT_OPERATING_POINTS.csv','INDEPENDENT_ROC.csv','INDEPENDENT_TARGET_DAMAGE.csv','MAIN145.csv','LATENCY.csv'):
        path=folder/n
        by_path[path.relative_to(ROOT).as_posix()]=sha(path)
    write(folder/'EVAL_DONE.json',dict(state='COMPLETED_VERIFIED',job=job,completed_utc=now(),checkpoint_origin=origin,
              checkpoint_sha256=digest,physical_model_parameters=parameters,model_details=details,input_sha256=inputs,
              source_sha256=src,output_sha256=by_path,main_conditions=len(grid)//4,main_physical_parents=256,
              calibration_physical_parents=len(cal['parent_id']),evaluation_physical_parents=len(ev['parent_id']),
              detectors=list(DETECTORS),operating_points=points,median_ms_for_8_pulses=float(np.median([r['median_ms']
              for r in timing if r['pulses']==8])),timing_device=timing[0]['device']))
