"""Recover an already-computed WP12 diagnostic; preserve undefined values and original evidence.
Server B only. No inference is performed by this repair. The registered worker seals the result.
"""
import argparse
from collections import Counter
import json, math, os, subprocess, sys
from pathlib import Path
import numpy as np
from paper2.io import ROOT, read, now
from tools.durable_io import atomic_copy, atomic_json
from tools.server_gpu_admission import query_resources, require_server_identity
from tools.run_hybrid512_selected_suite import gpu_for_task
from tools.stable_hash import sha
from tools import mainline97_archive as A

TASK = 'residual_tails'
KEY = 'oracle_jammer_residual'
STATUS = 'undefined_zero_pulse_energy'
REPAIR = A.BASE/'repairs/wp12_nullable_v1'
SRC = A.BASE/'WP12/seed_97/SUMMARY.json'
ORIGINAL = REPAIR/'SUMMARY.original.json'
AUDIT = REPAIR/'AUDIT.json'
RECEIPT = A.BASE/'receipts/residual_tails.json'


def checked(original):
    obj = read(original)
    protocol_sha = sha(A.BASE/'PROTOCOL.json')
    weights = Path(obj['binding']['checkpoint'])
    assert sha(weights) == A.WEIGHT == obj['binding']['checkpoint_sha256']
    assert obj['seed'] == 97 and obj['binding']['epoch'] == 512
    assert obj['preregistration_sha256'] == protocol_sha
    assert obj['eval_sha256'] == sha(A.EV)
    sc = A.eqrow().with_name('SCORES.npz')
    assert sha(sc) == obj['score_sha256'] == read(A.eqrow())['scores_sha256']
    with np.load(sc, allow_pickle=False) as z:
        ids, scores = z['eval_parent_id'], z['eval_resid_peak_noise_units']
    assert scores.shape == (2048,3) and np.isfinite(scores).all()
    take = np.argsort(-scores.ravel(),kind='stable')[:math.ceil(.01*scores.size)]
    pi, vi = np.unravel_index(take,scores.shape)
    with np.load(A.EV,allow_pickle=False) as z:
        assert np.array_equal(z['parent_id'],ids)
        windows = z['j'][pi,vi]
    assert np.isfinite(windows).all()
    is_zero = ~np.any(windows!=0,axis=-1)
    assert not is_zero.all(axis=1).any()
    rows = obj['frames']; assert len(rows)==obj['selected_frames']==len(pi)
    assert obj['unique_parents']==len(np.unique(ids[pi]))
    assert dict(Counter(r['label'] for r in rows)) == {k:v for k,v in obj['category_counts'].items() if v}
    changes=0; rel=[]
    for i,r in enumerate(rows):
        assert (r['parent_index'],r['variant'],r['parent_id'])==(pi[i],vi[i],ids[pi[i]])
        assert r['stored_peak']==scores[pi[i],vi[i]]
        rel.append(abs(r['final_peak']-r['stored_peak'])/max(r['stored_peak'],1e-24))
        missing=bool(is_zero[i].any()); assert math.isnan(r[KEY])==missing
        if missing:
            # The recorded frame-level average includes *all* pulses: do not change its denominator.
            assert r['label']=='other' and not any(r['flags'].values())
            r.update({KEY:None,'label':STATUS});r['flags']['candidate_coverage_limited']=None;r['flags']['shrinkage_limited']=None;changes+=1
    assert abs(max(rel)-obj['peak_reproduction_max_relative_error'])<1e-12 and max(rel)<=1e-3
    assert 0 < changes < len(rows)
    obj['category_counts'] = {k:sum(row['label']==k for row in rows) for k in (*obj['category_counts'],STATUS)}
    obj['overlapping_flags']={k:sum(r['flags'][k] is True for r in rows) for k in rows[0]['flags']}
    obj['defined_flag_denominators']={k:sum(r['flags'][k] is not None for r in rows) for k in rows[0]['flags']}
    obj['epoch']=512
    obj['missing_data']={'field':KEY,'frames':len(rows),'defined':len(rows)-changes,'undefined':changes,'treatment':'JSON null for an undefined per-pulse ratio. All original frames and all finite ratios retained. Undefined-dependent labels are not counted as other. No imputation or changed averaging rule.', 'raw_original_sha256':sha(original)}
    json.dumps(obj,allow_nan=False)
    return obj


def main(apply):
    require_server_identity();A.verify();src=ORIGINAL if ORIGINAL.exists() else SRC
    new=checked(src)
    if not apply: print(json.dumps(new['missing_data']));return
    state=read(A.BASE/'QUEUE_STATUS.json')['tasks'][TASK]
    if RECEIPT.exists():
        assert read(RECEIPT)['files'][SRC.relative_to(A.BASE).as_posix()]==sha(SRC) and AUDIT.exists()
        print('Already sealed');return
    assert state['state']=='NEEDS_ATTENTION'
    if ORIGINAL.exists():
        assert sha(SRC)==sha(ORIGINAL) or read(SRC)==new
    else:
        atomic_copy(SRC,ORIGINAL);assert sha(ORIGINAL)==new['missing_data']['raw_original_sha256']
    atomic_json(SRC,new);assert read(SRC)==new
    atomic_json(AUDIT,{'protocol_sha256':sha(A.BASE/'PROTOCOL.json'),'seed':97,'epoch':512,'checkpoint_sha256':A.WEIGHT,'before_sha256':sha(ORIGINAL),'after_sha256':sha(SRC),'repair_script_sha256':sha(Path(__file__)),'peak_reproduction_max_relative_error':new['peak_reproduction_max_relative_error'],'checked_utc':now(),**new['missing_data']})
    resource=query_resources();gpu=gpu_for_task(resource,state)
    env={**os.environ,'PYTHONUTF8':'1','CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':str(gpu['physical_gpu_index'])}
    subprocess.run([sys.executable,'-B','-m',A.MODULE,'--task',TASK],cwd=ROOT,env=env,check=True)
    receipt=read(RECEIPT);assert sha(SRC)==read(AUDIT)['after_sha256']==receipt['files'][SRC.relative_to(A.BASE).as_posix()]
    print(json.dumps({'sealed':True,'receipt_sha256':sha(RECEIPT),'audit':read(AUDIT)},allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');main(p.parse_args().apply)
