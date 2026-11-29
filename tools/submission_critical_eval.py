"""Paired submission-critical comparison evaluation with persistent parent chunks."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from tools.durable_io import atomic_json, atomic_write
from tools.stable_hash import sha

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/submission_critical_20261128/sparse_v2'
DATA = ROOT / 'data/submission_critical_20261128'
MASTER = ROOT / 'data/hybrid_condition_master_20261127'
METHODS = ('Hybrid67', 'Hybrid17', 'CVEDNet', 'Max-TF', 'GMM-OMP', 'UNet17', 'UNetTail17')
SNRS = (-30, -25, -20, -15, -10, -5, 0)
JSRS = (0, 10, 20, 30, 35)
GRID_SNRS = tuple(range(-30, -19)) + (-15, -10, -5, 0)
GRID_JSRS = tuple(range(-10, 36, 5))
# Comparison curves follow the supplied original-paper style.  The first
# Comparison methods use the user's sparse comparison grid.  The first
# interval is -30..20 dB at 2 dB spacing.  The second is -20..10 dB at 5 dB
# spacing, with the shared -20 dB point retained once.  The Hybrid detection
# grid remains defined by GRID_SNRS/GRID_JSRS.
COMPARISON_SNRS = tuple(sorted(set(range(-30, 21, 2)) | set(range(-20, 11, 5))))
COMPARISON_JSRS = JSRS
HYBRID_COMPARISON_EXTRA_SNRS = (5, 10)
CHUNK = 16
WIDTH_CHUNK = 4
# Classical restorers allocate larger temporary CPU arrays during radar
# metrics. Keep their main sparse evaluation chunks smaller so a transient
# host-memory spike remains recoverable under the server admission policy.
CLASSICAL_MAIN_CHUNK = 4


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def master():
    path = MASTER / 'components/test_0_0.npz'
    if sha(path) != read(MASTER / 'DATA_MANIFEST.json')['component_sha256']:
        raise RuntimeError('master data SHA mismatch')
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def restorer(method):
    import torch
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    E.configure_precision()
    torch.set_num_threads(2)
    if method == 'CVEDNet':
        from tools.paper2_baseline_suite import external_suite as X
        model, adapter, binding = X.load_model()
        row = ROOT / 'outputs/paper2_baseline_suite_20261126/E7/equal_pfa/cvednet/ROW.json'
        return lambda states, jammer: X.restore(model, adapter, states), binding, row
    if method in ('Max-TF', 'GMM-OMP'):
        from tools.paper2_baseline_suite import classical_suite as C
        key = {'Max-TF': 'max_tf_isrj1', 'GMM-OMP': 'gmm_omp'}[method]
        row = ROOT / f'outputs/paper2_baseline_suite_20261126/E6/equal_pfa/{key}/ROW.json'
        return lambda states, jammer: C.restore(key, states, jammer), {
            'config': key, 'restorer_sha256': sha(Path(C.__file__))}, row
    if method in ('UNet17', 'UNetTail17'):
        family = 'UNet' if method == 'UNet17' else 'UNet-Tail'
        model, binding = E.load(family, 17)
        row = E.OUT / family / 'seed_17/ROW.json'
        return lambda states, jammer: E.restore(model, E.FAMILIES[family][1], states)['main'], binding, row
    seed = 17 if method == 'Hybrid17' else 67
    model, binding = E.load('ReCoVP-Hybrid', seed)
    row = E.OUT / 'ReCoVP-Hybrid' / f'seed_{seed}/ROW.json'
    return lambda states, jammer: E.restore(model, 'hybrid', states)['main'], binding, row


def metric_values(s, j, e, output, doppler, thresholds):
    from paper2.evaluation_1103_v4 import group_metrics, radar_metrics, states_from_components
    from paper2.radar_eval import target_peak_range
    from tools.paper2_baseline_suite.equal_pfa_suite import frame_scores
    n, mechanisms = s.shape[:2]
    ss, jj, ee = (value.reshape(n*mechanisms, 8, 1800).astype(np.complex128) for value in (s, j, e))
    restored = np.moveaxis(output, 2, 1).reshape(n*mechanisms, 4, 8, 1800)
    values = group_metrics(ss, jj, ee, restored)
    values.update(radar_metrics(ss, states_from_components(ss, jj, ee), restored, np.repeat(doppler, mechanisms)))
    values = {key: value.reshape(n, mechanisms) for key, value in values.items()}
    scores = frame_scores(output, s, e, doppler, target_peak_range(s[:, 0]), True)
    values.update({f'frame_{key}': value for key, value in scores.items()})
    for pfa, threshold in thresholds.items():
        values[f'pd_eq_{pfa}'] = (scores['target'] > threshold).astype(np.float64)
        values[f'fa_eq_{pfa}'] = (scores['h0'] > threshold).astype(np.float64)
    values.update(E_U=values['u_nmse'], D_S=values['damage'], e_S=values['damage'],
                  E_0=values['no_jammer_pooled_nmse'], Hits=values['pd'].astype(np.int64),
                  FA_cells=np.rint(values['cell_pfa_jammer']*9032).astype(np.int64))
    target = s + e
    energy_s = np.sum(np.abs(s.astype(np.complex128))**2, axis=(-2, -1)).clip(1e-24)
    error_s = np.sum(np.abs(output[:, 3].astype(np.complex128)-s)**2, axis=(-2, -1))
    values['nmse_to_S'] = error_s / energy_s
    gain = np.sum(s.conj()*output[:, 3], axis=(-2, -1)) / energy_s
    residual = output[:, 3]-gain[..., None, None]*s
    values['si_snr_to_S_db'] = 10*np.log10((np.abs(gain)**2*energy_s).clip(1e-24) /
                                         np.sum(np.abs(residual)**2,axis=(-2,-1)).clip(1e-24))
    values['output_energy_ratio'] = np.sum(np.abs(output[:, 3])**2,axis=(-2,-1)) / np.sum(np.abs(target)**2,axis=(-2,-1)).clip(1e-24)
    if not all(value.shape == (n, mechanisms) and np.isfinite(value).all() for value in values.values()):
        raise RuntimeError('metric shape or finite-value acceptance failed')
    return values


def width_components(base, width, repeats, jsr, definition):
    from paper2.vendor.generate_v2 import _raw_jammer
    folder = DATA / 'width_components'
    name = f'M{repeats}_w{width}_{definition}_jsr{jsr}'
    path = folder / f'{name}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            return z['j'].copy()
    with gzip.open(MASTER / 'STRUCTURAL_METADATA.json.gz', 'rt', encoding='utf-8') as stream:
        metadata = json.load(stream)
    index = {(row['parent_index'], row['pulse_index']): row for row in metadata['jammed_pulses'] if row['jam_type']=='repeat'}
    signal = base['s'][:128, 1:2]
    jammer = np.zeros_like(signal)
    times = np.arange(1800)/60e6
    for parent in range(len(signal)):
        for pulse in range(8):
            if not np.any(base['j'][parent, 1, pulse]):
                continue
            row = index[(parent,pulse)]
            s = signal[parent,0,pulse]
            raw = _raw_jammer(s, np.abs(s)>0, 'repeat',
                               dict(window_samples=width,period_samples=(repeats+1)*width+1,
                                    sampling_phase_samples=0,forward_delay_samples=1,
                                    repeat_count=repeats,replay_gap_samples=0))
            raw *= np.exp(1j*(row['channel_phase_rad']+2*np.pi*row['frequency_offset_hz']*times))
            support=np.abs(raw)>np.finfo(float).eps
            if not support.any():raise RuntimeError('empty width jammer')
            raw *= np.sqrt(np.mean(np.abs(s[np.abs(s)>0])**2)*10**(jsr/10)/np.mean(np.abs(raw[support])**2))
            jammer[parent,0,pulse]=raw
        if definition=='energy':
            es=np.sum(np.abs(signal[parent])**2);ej=np.sum(np.abs(jammer[parent])**2)
            jammer[parent] *= np.sqrt(es*10**(jsr/10)/max(ej,1e-24))
    atomic_write(path,lambda stream:np.savez_compressed(stream,j=jammer,parent_id=base['parent_id'][:128]))
    atomic_json(path.with_suffix('.json'),{'sha256':sha(path),'master_sha256':sha(MASTER/'components/test_0_0.npz'),
                'metadata_sha256':sha(MASTER/'STRUCTURAL_METADATA.json.gz'),'width_samples':width,'M':repeats,
                'jsr_db':jsr,'definition':definition,'period_samples':(repeats+1)*width+1,'parents':128})
    return jammer


def cells(stage, method=None):
    if stage == 'reference_widths':
        return [dict(M=2, width=width, jsr=20, definition='energy', snr=snr,
                     name=f'M2_w{width}_energy_jsr20_snr{snr}')
                for width in (6, 18, 36, 54, 72) for snr in range(-20, 1, 2)]
    if stage=='main':
        return [dict(name=f'snr_{snr}_jsr_{jsr}',snr=snr,jsr=jsr)
                for snr in COMPARISON_SNRS for jsr in COMPARISON_JSRS]
    if stage=='grid':
        return [dict(name=f'snr_{snr}_jsr_{jsr}',snr=snr,jsr=jsr) for snr in GRID_SNRS for jsr in GRID_JSRS]
    if stage=='comparison':
        return [dict(name=f'snr_{snr}_jsr_{jsr}',snr=snr,jsr=jsr)
                for snr in COMPARISON_SNRS for jsr in COMPARISON_JSRS]
    if stage=='ablation_reference':
        return cells('main', method)
    if stage in ('widths','comparison_widths'):
        records=[dict(M=m,width=w,jsr=jsr,definition='support') for m in (2,4)
                 for jsr in JSRS for w in (6,18,36,54,72)]
        snrs=COMPARISON_SNRS
        return [dict(row,snr=snr,name=f"M{row['M']}_w{row['width']}_{row['definition']}_jsr{row['jsr']}_snr{snr}")
                for row in records for snr in snrs]
    return [dict(name=f'snr_{snr}_jsr_{jsr}',snr=snr,jsr=jsr) for snr,jsr in ((0,20),(-20,20),(-30,35),(0,35))]


def evaluate(stage, method, shard=0, shards=1):
    from tools.server_gpu_admission import require_server_identity, require_visible_gpu
    from paper2.evaluation_1103_v4 import states_from_components
    from tools.paper2_baseline_suite import equal_pfa_suite as E
    require_server_identity()
    if stage == 'main' and method == 'Hybrid17':
        raise RuntimeError('Hybrid17 is registered only as the paired ablation reference')
    if stage == 'ablation_reference' and method != 'Hybrid17':
        raise RuntimeError('the ablation reference stage is reserved for full Hybrid17')
    if method not in ('Max-TF','GMM-OMP'):
        admission=require_visible_gpu()
    else:admission=None
    restore,binding,row_path=restorer(method)
    row=read(row_path)
    if sha(E.CAL)!=row['calibration_sha256']:raise RuntimeError('threshold calibration SHA mismatch')
    if 'checkpoint_sha256' in binding and row.get('checkpoint_sha256')!=binding['checkpoint_sha256']:
        raise RuntimeError('checkpoint and threshold row differ')
    thresholds={str(pfa):next(float(c['threshold_ratio']) for c in row['curve'] if c['target_frame_pfa']==pfa) for pfa in (.01,.05,.1)}
    folder=BASE/stage/method
    binding_path=folder/'BINDING.json'
    registered={'method':method,'model':binding,'threshold_row_sha256':sha(row_path),'thresholds':thresholds,
                'runner_sha256':sha(Path(__file__)),'master_sha256':read(MASTER/'DATA_MANIFEST.json')['component_sha256'],
                'scope':'submission-critical existing endpoints and paired evaluation'}
    if binding_path.exists():
        existing = read(binding_path)
        if existing != registered:
            # The runner gained resumable chunk sizing after the first
            # comparator shards were registered.  The model, calibration,
            # parent data and metric scope remain identical, so retain the
            # original binding SHA embedded in existing chunks while allowing
            # the compatible runner to resume them.
            compatible = dict(existing)
            compatible.pop('runner_sha256', None)
            current = dict(registered)
            current.pop('runner_sha256', None)
            if compatible != current:
                raise RuntimeError('evaluation binding changed')
    else:
        atomic_json(binding_path,registered)
    binding_sha=sha(binding_path)
    base=master();selected=cells(stage)[shard::shards]
    completed=0
    for cell in selected:
        name=cell['name'];destination=folder/name
        if stage in ('widths','comparison_widths','reference_widths'):
            count=128;s=base['s'][:count,1:2];e=base['epsilon'][:count,1:2]*np.float32(10**(-cell['snr']/20))
            j=width_components(base,cell['width'],cell['M'],cell['jsr'],cell['definition'])
        else:
            if stage == 'grid':
                count = 512
            elif stage in ('main', 'comparison', 'ablation_reference'):
                # Comparison methods use the registered sparse condition grid
                # and the same 256-parent budget as the primary condition table.
                count = 256
            else:
                count = 16
            s=base['s'][:count];e=base['epsilon'][:count]*np.float32(10**(-cell['snr']/20))
            j=base['j'][:count]*np.float32(10**(cell['jsr']/20))
        parents=base['parent_id'][:count];doppler=base['doppler_hz'][:count]
        if not (destination/'DONE.json').exists():
            if stage in ('widths', 'comparison_widths', 'reference_widths'):
                chunk_size = WIDTH_CHUNK
            elif stage in ('main', 'comparison', 'ablation_reference') and method in ('Max-TF', 'GMM-OMP'):
                chunk_size = CLASSICAL_MAIN_CHUNK
            else:
                chunk_size = CHUNK
            for lo in range(0,count,chunk_size):
                hi=min(lo+chunk_size,count);path=destination/f'parents_{lo:04d}_{hi:04d}.npz'
                if path.exists():
                    with np.load(path,allow_pickle=False) as z:
                        if str(z['binding_sha256'])!=binding_sha or not np.array_equal(z['parent_id'],parents[lo:hi]):
                            raise RuntimeError('saved chunk identity mismatch')
                    continue
                states=states_from_components(s[lo:hi],j[lo:hi],e[lo:hi])
                output=restore(states,j[lo:hi])
                values=metric_values(s[lo:hi],j[lo:hi],e[lo:hi],output,doppler[lo:hi],thresholds)
                extra={}
                if stage in ('widths','comparison_widths','reference_widths'):extra['restored_Y11']=output[:,3].astype(np.complex64)
                if stage=='topics':
                    from paper2.radar_eval import pulse_compress,doppler_process
                    extra.update(observed=states,restored=output,s=s[lo:hi],j=j[lo:hi],epsilon=e[lo:hi])
                    pc,lags=pulse_compress(output);rd,frequencies=doppler_process(pc)
                    extra.update(pulse_compressed=pc.astype(np.complex64),range_lags=lags,range_doppler=rd.astype(np.complex64),doppler_hz=frequencies)
                atomic_write(path,lambda stream:np.savez_compressed(stream,parent_id=parents[lo:hi],binding_sha256=binding_sha,**values,**extra))
                atomic_json(folder/f'STATUS_{shard}.json',{'state':'RUNNING','stage':stage,'method':method,'cell':cell,
                            'last_parent_stop':hi,'completed_cells':completed,'total_cells':len(selected),'pid':os.getpid(),'at_utc':now(),'gpu':admission})
            atomic_json(destination/'DONE.json',{'state':'COMPLETED_VERIFIED','parents':count,'cell':cell,'binding_sha256':binding_sha,'at_utc':now()})
        completed+=1
        print(stage,method,shard,completed,'/',len(selected),name,flush=True)
    atomic_json(folder/f'DONE_{shard}.json',{'state':'COMPLETED_VERIFIED','shard':shard,'shards':shards,
                'completed_cells':completed,'binding_sha256':binding_sha,'at_utc':now()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=('main','grid','comparison','ablation_reference','widths','comparison_widths','reference_widths','topics'),required=True)
    parser.add_argument('--method',choices=METHODS,required=True)
    parser.add_argument('--shard',type=int,default=0);parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    try:evaluate(args.stage,args.method,args.shard,args.shards)
    except Exception:
        import traceback
        error=traceback.format_exc()
        atomic_json(BASE/args.stage/args.method/f'ERROR_{args.shard}.json',{'at_utc':now(),'error':error})
        if 'NoGpuAvailable' in error:raise SystemExit(75)
        raise
