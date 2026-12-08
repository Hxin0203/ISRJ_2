from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch

from common import DEV, ROOT, csv_rows, now, read, sha, write
from paper2.baselines_1103 import CHIRP_RATE, FS, run_bcs_oracle
from paper2.vendor.baselines_1103.max_tf import MaxTFConfig
from paper2.vendor.baselines_1103.paper_gmm_omp import PaperGMMOMPConfig
from receiver import frozen_data
from tools.classical_baseline_dev_20261116 import choose, feasible, load_dev, recover_gmm, recover_max_tf, summarize_candidate
from wave2a_plan import FOLDER

ARCHIVE=ROOT/'evidence/outputs/classical_baseline_dev_cal_20261116_v3'
SELECTION=FOLDER/'jobs/13_classical_dev_0/DEV_DONE.json'
DEFAULTS={'max_tf':MaxTFConfig(sample_rate_hz=FS),
          'gmm_omp':PaperGMMOMPConfig(sample_rate_hz=FS,chirp_rate_hz_s=CHIRP_RATE,gmm_max_iterations=100,omp_sparsity=8)}


def select(job,folder):
    inputs=frozen_data(DEV)
    frozen=ARCHIVE/'FROZEN_CONFIG.json'
    old=read(ARCHIVE/'DEV_CALIBRATION_COMPLETE.json')
    if sha(frozen)!=old['freeze_sha256'] or old['dev_sha256']!=next(iter(inputs.values())) or old.get('test_role_read'):
        raise ValueError('Historical DEV-only parameter search SHA or data scope differs')
    torch.set_num_threads(4)
    values,receipt=load_dev()
    selected,table={},[]
    for method,default in DEFAULTS.items():
        variants=[('frozen_comparison_default',default)]
        archived=read(frozen)['selected'][method]
        winner=archived.get('pilot_selected')
        if winner and winner['parameters']!=asdict(default):
            variants.append(('archived_DEV64_candidate',type(default)(**winner['parameters'])))
        measured=[]
        for label,config in variants:
            path=folder/f'{method}_{label}.json'
            binding=dict(method=method,parameters=asdict(config),dev_sha256=receipt['sha256'])
            if path.is_file() and read(path).get('binding')==binding:
                result=read(path)['metrics']
            else:
                result=summarize_candidate(values,np.arange(256),method,config,torch.device('cpu'))
                if not np.isfinite([result[k] for k in ('u_nmse','damage','sjrif_db','pd','frame_pfa_jammer')]).all():
                    raise ValueError(f'Nonfinite classical metrics for {method}/{label}')
                write(path,dict(binding=binding,metrics=result))
            measured.append(result)
            table.append(dict(method=method,candidate=label,parents=256,feasible=feasible(result),
                              **{k:result[k] for k in ('u_nmse','damage','sjrif_db','pd','frame_pfa_jammer')}))
            print(f'{method} {label}: DEV256 verified',flush=True)
        chosen,rule=choose(measured)
        selected[method]=dict(parameters=chosen['parameters'] if chosen else asdict(default),
                              confirmation_rule=rule,dev_constraint_passed=chosen is not None,
                              origin='DEV256 selection' if chosen else 'historical default retained after screening')
    selected['bcs_oracle']=dict(origin='Frozen non-blind support reference',dev_constraint_passed=None,oracle_support=True)
    path=folder/'DEV_HYPERPARAMETER_VERIFICATION.csv'
    csv_rows(path,table)
    inputs[frozen.relative_to(ROOT).as_posix()]=sha(frozen)
    write(folder/'DEV_DONE.json',dict(job=job,state='COMPLETED_VERIFIED',selected=selected,completed_utc=now(),
          input_sha256=inputs,output_sha256={path.relative_to(ROOT).as_posix():sha(path)},
          scope='Existing DEV64 grid and local DEV256 retest; independent splits unavailable to selection.'))


def restorer(method):
    receipt=read(SELECTION)
    if receipt['state']!='COMPLETED_VERIFIED':
        raise ValueError('Missing DEV classical selection')
    settings=receipt['selected'][method]
    if method=='max_tf':
        config=MaxTFConfig(**settings['parameters'])
        adapt=lambda y,j: recover_max_tf(y,config)
    elif method=='gmm_omp':
        config=PaperGMMOMPConfig(**settings['parameters'])
        adapt=lambda y,j: recover_gmm(y,config,torch.device('cpu'))
    else:
        adapt=lambda y,j: run_bcs_oracle(y,j)[0]

    def apply(observations,jammer=None):
        shape=observations.shape
        out=np.empty(shape,dtype=np.complex64)
        if observations.ndim==5:
            clean=np.zeros_like(jammer)
            masks=np.stack((clean,clean,jammer,jammer),axis=1).reshape(-1,shape[-1]) if method=='bcs_oracle' else None
        else:
            masks=np.zeros_like(observations).reshape(-1,shape[-1]) if method=='bcs_oracle' else None
        flat=observations.reshape(-1,shape[-1])
        destinations=out.reshape(flat.shape)
        for lo in range(0,len(flat),32):
            hi=lo+32
            destinations[lo:hi]=adapt(flat[lo:hi],masks[lo:hi] if masks is not None else None)
        return out

    return apply,settings,sha(SELECTION)
