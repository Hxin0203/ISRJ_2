"""Independent calibration and common paired evaluation for Hybrid study endpoints."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from paper2.evaluation_1103_v4 import states_from_components
from paper2.radar_eval import target_peak_range
from tools.durable_io import atomic_json, atomic_write
from tools.server_gpu_admission import require_visible_gpu
from tools.stable_hash import sha
from tools.submission_critical_eval import master, metric_values, cells
from tools.submission_hybrid_models import StudyHybrid, VARIANTS, allowed_mechanisms
from tools.vp_1103_recovp_hybrid_train import configure_precision

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/submission_critical_20261128/sparse_v2'


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def restore(model,states):
    shape=states.shape;flat=states.reshape(-1,1800);out=np.empty_like(flat,dtype=np.complex64)
    with torch.inference_mode():
        for lo in range(0,len(flat),64):
            values=flat[lo:lo+64]
            iq=torch.from_numpy(np.stack((values.real,values.imag),1).astype(np.float32)).cuda()
            out[lo:lo+64]=model.factor(iq)['restored'].cpu().numpy()
    return out.reshape(shape)


def evaluate(variant):
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    admission=require_visible_gpu();configure_precision();torch.set_num_threads(2)
    training=BASE.parent/'training'/variant/'seed_17'
    checkpoint=training/'epoch_256.pt';done=read(training/'TRAINING_COMPLETE.json')
    if sha(checkpoint)!=done['checkpoint_sha256']:raise RuntimeError('study endpoint SHA mismatch')
    payload=torch.load(checkpoint,map_location='cpu',weights_only=False)
    config=read(training.parent/'CONFIG.json')
    for name,digest in config['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise RuntimeError('study frozen source mismatch')
    model=StudyHybrid(variant).cuda().eval();model.load_state_dict(payload['model'],strict=True)
    folder=BASE/'ablations'/variant
    binding={'checkpoint_sha256':sha(checkpoint),'config_sha256':sha(training.parent/'CONFIG.json'),
             'calibration_sha256':sha(E.CAL),'evaluation_master_sha256':read(ROOT/'data/hybrid_condition_master_20261127/DATA_MANIFEST.json')['component_sha256'],
             'variant':variant,'seed':17,'epoch':256,'allowed_calibration_mechanisms':allowed_mechanisms(variant)}
    binding=json.loads(json.dumps(binding));binding_path=folder/'BINDING.json'
    if binding_path.exists() and read(binding_path)!=binding:raise RuntimeError('study evaluation binding differs')
    if not binding_path.exists():atomic_json(binding_path,binding)
    binding_sha=sha(binding_path)
    calibration_path=folder/'CALIBRATION.json'
    if calibration_path.exists():thresholds=read(calibration_path)['thresholds']
    else:
        allowed=allowed_mechanisms(variant);parts=[]
        with np.load(E.CAL,allow_pickle=False) as z:
            s,j,e=(z[key][:,allowed].copy() for key in ('s','j','epsilon'));doppler=z['doppler_hz'].copy();ids=z['parent_id'].copy()
        for lo in range(0,len(ids),16):
            path=folder/'calibration'/f'parents_{lo:04d}_{lo+16:04d}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as z:part=z['h0'].copy()
            else:
                hi=min(lo+16,len(ids));output=restore(model,states_from_components(s[lo:hi],j[lo:hi],e[lo:hi]))
                part=E.frame_scores(output,s[lo:hi],e[lo:hi],doppler[lo:hi],target_peak_range(s[lo:hi,0]),False)['h0']
                atomic_write(path,lambda stream:np.savez_compressed(stream,parent_id=ids[lo:hi],h0=part,binding_sha256=binding_sha))
            parts.append(part)
        scores=np.concatenate(parts)
        thresholds={str(pfa):float(np.quantile(scores,1-pfa,method='higher')) for pfa in (.01,.05,.1)}
        full_scores=E.OUT/'ReCoVP-Hybrid/seed_17/SCORES.npz'
        with np.load(full_scores,allow_pickle=False) as z:
            full_h0=z['cal_h0'][:,allowed]
        baseline_thresholds={str(pfa):float(np.quantile(full_h0,1-pfa,method='higher')) for pfa in (.01,.05,.1)}
        atomic_json(calibration_path,{'thresholds':thresholds,'paired_full_Hybrid17_thresholds':baseline_thresholds,
                                     'full_calibration_scores_sha256':sha(full_scores),
                                     'allowed_mechanisms':allowed,'physical_parents':len(ids),
                                     'binding_sha256':binding_sha,'held_out_excluded':len(allowed)==2})
    base=master()
    evaluation_cells = cells('main')
    for index,cell in enumerate(evaluation_cells):
        destination=folder/cell['name'];s=base['s'][:256];j=base['j'][:256]*np.float32(10**(cell['jsr']/20));e=base['epsilon'][:256]*np.float32(10**(-cell['snr']/20))
        for lo in range(0,256,16):
            hi=lo+16;path=destination/f'parents_{lo:04d}_{hi:04d}.npz'
            if path.exists():continue
            output=restore(model,states_from_components(s[lo:hi],j[lo:hi],e[lo:hi]))
            values=metric_values(s[lo:hi],j[lo:hi],e[lo:hi],output,base['doppler_hz'][lo:hi],thresholds)
            atomic_write(path,lambda stream:np.savez_compressed(stream,parent_id=base['parent_id'][lo:hi],binding_sha256=binding_sha,**values))
        atomic_json(destination/'DONE.json',{'state':'COMPLETED_VERIFIED','cell':cell,'binding_sha256':binding_sha,'parents':256})
        atomic_json(folder/'STATUS.json',{'completed_cells':index+1,'total_cells':len(evaluation_cells),'gpu':admission,'at_unix':time.time()})
    atomic_json(folder/'DONE.json',{'state':'COMPLETED_VERIFIED','cells':len(evaluation_cells),'binding_sha256':binding_sha,'at_unix':time.time()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variant',required=True,choices=VARIANTS);args=parser.parse_args()
    try:evaluate(args.variant)
    except Exception:
        import traceback
        error=traceback.format_exc();atomic_json(BASE/'ablations'/args.variant/'LAST_ERROR.json',{'error':error,'at_unix':time.time()})
        if 'NoGpuAvailable' in error:raise SystemExit(75)
        raise
