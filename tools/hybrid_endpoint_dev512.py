"""Paired epoch256/512 evaluation on the existing DEV256, never TEST/CONFIRM."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from paper2.io import ROOT, now, read
from paper2.evaluation_1103_v4 import group_metrics, radar_metrics, states_from_components, summarize
from tools.durable_io import atomic_json, atomic_write
from tools.stable_hash import sha
from tools.server_gpu_admission import require_server_identity, require_visible_gpu
from tools.vp_1103_recovp_hybrid import ReCoVPHybrid
from tools.vp_1103_recovp_hybrid_train import configure_precision
from tools.vp_1103_recovp_hybrid_evaluate import _factor_batch

BASE = ROOT/'outputs/hybrid_endpoint_dev512_20261202'
SEEDS = (17,29,41,53,67,79,97,109)
LEGACY_ADMISSION = 'c4bfa33a4440cc15f8f47c89c801875ec7616f8193d991ed888352c39318d563'


def sources():
    files = ('tools/hybrid_endpoint_dev512.py','tools/run_hybrid_endpoint_dev512.py',
             'tools/continuation_priority_policy.py','tools/stable_hash.py',
             'tools/durable_io.py','tools/server_gpu_admission.py',
             'tools/vp_1103_recovp_hybrid.py','tools/vp_1103_recovp_hybrid_train.py',
             'tools/vp_1103_recovp_hybrid_evaluate.py','paper2/evaluation_1103_v4.py',
             'paper2/radar_eval.py','paper2/io.py')
    return {p:sha(ROOT/p) for p in files}


def endpoint(seed, epoch):
    run = f'recovp_hybrid_{"512_" if epoch == 512 else ""}seed{seed}'
    base = ROOT/'outputs'/run
    folder = base/f'seed_{seed}'
    config_path = base/'CONFIG.json'
    config = read(config_path)
    complete = read(folder/'TRAINING_COMPLETE.json')
    checkpoint = folder/f'epoch_{epoch:03d}.pt'
    side = read(checkpoint.with_suffix('.json'))
    h = sha(checkpoint)
    identity = complete['identity']
    assert complete['stage']=='TRAINING_COMPLETE' and complete['seed']==seed and complete['epochs']==epoch
    assert side['epoch']==epoch and side['identity']==identity and side['checkpoint_sha256']==h
    assert complete['recovery_sha256'][str(epoch)]==h==complete['milestones'][str(epoch)]
    assert sha(config_path)==identity['config_sha256']
    assert config['source_sha256']==identity['source_sha256'] and config['seed']==seed
    exceptions = {}
    for relative, expected in identity['source_sha256'].items():
        actual = sha(ROOT/relative)
        if actual != expected:
            assert relative=='tools/server_gpu_admission.py' and expected==LEGACY_ADMISSION
            bridge = read(ROOT/f'evidence/outputs/{run}/ADMISSION_SOURCE_BRIDGE.json')
            assert bridge['current_admission_sha256']==actual and bridge['historical_admission_sha256']==expected
            exceptions[relative] = bridge
    pf = ROOT/f'evidence/outputs/recovp_hybrid_seed{seed}/PREFLIGHT.json'
    observed = sha(pf)
    if observed != config['preflight_sha256']:
        assert seed==109 and (config['preflight_sha256'],observed)==(
            'ff5dda96ca4278eaa4f6e8465d99f50cc69351348441c9745c632153849fbaa1',
            '9e124798345223d591d2401670d98a4090e77c77229af27d15baca5d40be1346')
        exceptions['preflight']={'recorded':config['preflight_sha256'],'available':observed,
                                 'limitation':'Original seed109 preflight bytes unavailable; historical bridge retained.'}
    preflight=read(pf)
    assert preflight['stage']=='PREFLIGHT_PASSED' and preflight['status']=='PASS' and preflight['seed']==seed
    frozen_data=preflight.get('data_sha256',preflight.get('dataset_sha256',{}))
    for name, expected in config['data_sha256'].items():
        assert sha(ROOT/'data/paper2_1103'/name)==expected==frozen_data[name]
    assert identity['train_sha256']==config['data_sha256']['train.npz']
    payload = torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert payload['identity']==identity and payload['epoch']==epoch and payload['seed']==seed
    return payload, {'checkpoint':str(checkpoint),'checkpoint_sha256':h,'config_sha256':sha(config_path),
                     'data_sha256':config['data_sha256'],'exceptions':exceptions}


def summary(values, mask, seed):
    return {k:summarize(v[mask].mean(axis=1),seed=seed) for k,v in values.items()}


def evaluate(seed):
    require_server_identity()
    protocol=read(BASE/'PROTOCOL.json')
    assert protocol['sources']==sources(), 'Evaluation source drift'
    admission=require_visible_gpu()
    precision=configure_precision()
    torch.set_num_threads(2)
    folder=BASE/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'DONE.json').exists():
        done=read(folder/'DONE.json')
        assert done['protocol_sha256']==sha(BASE/'PROTOCOL.json')
        assert sha(folder/'RESULT.json')==done['result_sha256']
        return
    payloads={};bindings={}
    for epoch in (256,512):payloads[epoch],bindings[str(epoch)]=endpoint(seed,epoch)
    assert bindings['256']['data_sha256']==bindings['512']['data_sha256']
    binding={'seed':seed,'protocol_sha256':sha(BASE/'PROTOCOL.json'),'endpoints':bindings,
             'precision':precision}
    binding_path=folder/'BINDING.json'
    if binding_path.exists():assert read(binding_path)==binding
    else:atomic_json(binding_path,binding)
    binding_sha=sha(binding_path)
    with np.load(ROOT/'data/paper2_1103/dev.npz',allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in ('s','j','epsilon','parent_id','doppler_hz','snr_db','jsr_db')}
    assert len(arrays['s'])==256 and arrays['s'].shape[1:]==(3,8,1800)
    models={}
    for epoch in (256,512):
        models[epoch]=ReCoVPHybrid().cuda().eval()
        models[epoch].load_state_dict(payloads[epoch]['model'],strict=True)
    del payloads
    parts=[]
    for i in range(256):
        path=folder/'chunks'/f'parent_{i:03d}.npz'
        side=path.with_suffix('.json')
        if path.exists() and side.exists():
            r=read(side);assert r['binding_sha256']==binding_sha and r['sha256']==sha(path)
            with np.load(path,allow_pickle=False) as z:row={k:z[k].copy() for k in z.files}
            assert np.array_equal(row['parent_id'],arrays['parent_id'][i:i+1])
        else:
            row={'parent_id':arrays['parent_id'][i:i+1]}
            s,j,e=(arrays[k][i:i+1] for k in ('s','j','epsilon'))
            s3,j3,e3=(x.reshape(3,8,1800) for x in (s,j,e))
            observed=states_from_components(s3,j3,e3)
            for epoch,model in models.items():
                restored,_,_=_factor_batch(model,s,j,e)
                u=restored.reshape(3,4,8,1800)
                metrics=group_metrics(s3,j3,e3,u)
                metrics.update(radar_metrics(s3,observed,u,np.repeat(arrays['doppler_hz'][i],3)))
                row.update({f'e{epoch}__{k}':v.reshape(1,3) for k,v in metrics.items()})
            atomic_write(path,lambda f:np.savez_compressed(f,**row))
            atomic_json(side,{'sha256':sha(path),'binding_sha256':binding_sha})
        parts.append(row)
        atomic_json(folder/'STATUS.json',{'state':'EVALUATING','parents':i+1,'total_parents':256,
                                         'seed':seed,'pid':os.getpid(),'updated_utc':now(),'admission':admission})
    values={k:np.concatenate([x[k] for x in parts]) for k in parts[0] if k!='parent_id'}
    keys=[k.split('__',1)[1] for k in values if k.startswith('e256__')]
    before={k:values['e256__'+k] for k in keys};after={k:values['e512__'+k] for k in keys}
    diff={k:after[k]-before[k] for k in keys}
    snr=arrays['snr_db'].mean(axis=1)
    groups={'all':np.ones(256,dtype=bool),'extreme_snr':(snr>=-30)&(snr<-20),
            'ordinary_snr':(snr>=-20)&(snr<=0)}
    stratified={}
    for label,mask in groups.items():
        if mask.any():stratified[label]={'physical_parents':int(mask.sum()),'epoch256':summary(before,mask,seed),
            'epoch512':summary(after,mask,seed),'paired_512_minus_256':summary(diff,mask,seed)}
    mechanisms={str(v):{k:summarize(x[:,v],seed=seed) for k,x in diff.items()} for v in range(3)}
    raw=folder/'PAIRED_PARENT_METRICS.npz'
    atomic_write(raw,lambda f:np.savez_compressed(f,parent_id=arrays['parent_id'],snr_db=arrays['snr_db'],
                 jsr_db=arrays['jsr_db'],**values))
    result={'stage':'PAIRED_DEV256_ONLY','seed':seed,'epochs':[256,512],'physical_parents':256,
            'jammer_variants_per_parent':3,'metrics':stratified,'per_mechanism_paired_differences':mechanisms,
            'binding':binding,'binding_sha256':binding_sha,'raw_sha256':sha(raw),'created_utc':now(),
            'threshold_policy':'Existing radar_eval.ca_cfar unchanged for both endpoints; nominal CFAR and empirical cell/frame Pfa. This is not equal-empirical-Pfa calibration.',
            'stratum_policy':'Native DEV parent-mean pulse SNR; -20 dB belongs to ordinary. Not a fixed-condition SNR/JSR grid. Raw pulse metadata retained.',
            'inference':'Paired bootstrap resamples physical parents jointly across jammer variants; single-seed DEV characterization, not independent confirmation.'}
    atomic_json(folder/'RESULT.json',result)
    atomic_json(folder/'DONE.json',{'state':'COMPLETED_VERIFIED','seed':seed,'physical_parents':256,
                'protocol_sha256':binding['protocol_sha256'],'result_sha256':sha(folder/'RESULT.json'),
                'completed_utc':now()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    evaluate(p.parse_args().seed)
