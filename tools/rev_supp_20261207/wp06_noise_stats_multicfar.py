from __future__ import annotations

import numpy as np
from scipy import stats

from common import CODE, ROOT, csv_rows, write
from frozen_scores import POINTS, npz_write
from noise_cfar import DETECTORS, nominal_thresholds, rd_power, scores
from paper2.evaluation_1103_v4 import states_from_components
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, restore, source_paths, variant
from wp00_protocol_audit import CAL, EVAL


def noise_summaries(wave, e, support, rng):
    packed = {}
    # Choose one receiver RD cell per parent and mechanism. Avoid treating correlated cells as replicates.
    for name, value, mask in [('pure_noise', wave[:,0], np.ones(support.shape,dtype=bool)),
                              ('perturbed_background', wave[:,2], support),
                              ('unperturbed_region', wave[:,2], ~support)]:
        measured = value * mask
        packed[f'{name}.acf'] = np.stack([np.abs(np.sum(measured[...,d:]*measured[...,:-d].conj(),axis=(-2,-1)))
            /np.sum(np.abs(measured)**2,axis=(-2,-1)).clip(1e-24) for d in range(1,17)],axis=-1)
        power = rd_power(measured)[...,36:1165].reshape(*value.shape[:2], -1)
        packed[f'{name}.iid_power'] = np.take_along_axis(power, rng.integers(power.shape[-1],size=(*value.shape[:2],1)),axis=-1)[...,0]
        weights = mask.sum((-2,-1)).clip(1)
        iq = np.sum(measured.real**2,axis=(-2,-1))/weights
        qq = np.sum(measured.imag**2,axis=(-2,-1))/weights
        packed[f'{name}.variance_ratio'] = iq/qq.clip(1e-24)
        packed[f'{name}.iq_corr'] = np.sum(measured.real*measured.imag,axis=(-2,-1))/weights/np.sqrt((iq*qq).clip(1e-24))
    return packed


def run(folder, pulse_batch):
    configure()
    inputs, rows, dist, acf, qq, skipped = {}, [], [], [], [], {}
    for method, seed, epoch in [('raw', None, None), ('hybrid', 97, 512), ('unet', 17, 256), ('tail', 17, 256), ('cvednet', None, 320)]:
        if method != 'raw':
            try:
                model, path, digest = load_model(method, seed, epoch)
            except (FileNotFoundError, ValueError, ImportError) as error:
                skipped[method] = str(error)
                continue
            inputs[path.relative_to(ROOT).as_posix()] = digest
            if method == 'hybrid':
                variant(model, evaluation_backend())
        roles = {}
        for split, data_path in [('cal', CAL), ('eval', EVAL)]:
            inputs.update(frozen_data(data_path))
            data = load_data(data_path)
            collection = {}
            rng = np.random.default_rng(20261207)
            for lo in range(0, len(data['parent_id']), 8):
                sl = slice(lo,lo+8)
                s,j,e = [data[k][sl] for k in ('s','j','epsilon')]
                obs = states_from_components(s,j,e)
                prediction = {'main':obs} if method == 'raw' else restore(model,method,obs,pulse_batch)
                for stage, out in prediction.items():
                    frame = {'.'.join(key):value for key,value in scores(out,s,data['doppler_hz'][sl],max(1,min(4,pulse_batch//8))).items()}
                    if split == 'eval':
                        frame.update(noise_summaries(out,e,j!=0,rng))
                    for k,v in frame.items():
                        collection.setdefault(stage+'.'+k,[]).append(v)
                if (lo+8) % 256 == 0:
                    print(f'WP-06 {method} {split} {lo+8}/{len(data["parent_id"])}',flush=True)
            roles[split] = {k:np.concatenate(v) for k,v in collection.items()}
            npz_write(folder/f'{method}_{split}_SCORES.npz', **roles[split], parent_id=data['parent_id'])
        for stage in ('main','stage1') if method == 'hybrid' else ('main',):
            for detector, nominal in nominal_thresholds().items():
                null = roles['eval'][f'{stage}.{detector}.h0']
                target = roles['eval'][f'{stage}.{detector}.target']
                cal = roles['cal'][f'{stage}.{detector}.h0']
                for point in (None,*POINTS):
                    threshold = nominal if point is None else float(np.quantile(cal,1-point,method='higher'))
                    rows.append(dict(method=method,stage=stage,detector=detector,target_frame_fa=point,
                                     pd=float((target>threshold).mean()),realized_fa=float((null>threshold).mean()),
                                     threshold=threshold,calibration_parents=len(cal),evaluation_parents=len(null)))
            for area in ('pure_noise','unperturbed_region','perturbed_background'):
                for i, mechanism in enumerate(data['jam_types']):
                    label = f'{stage}.{area}.'
                    part = roles['eval'][label+'iid_power'][:,i]
                    normalized = part/max(float(part.mean()),1e-30)
                    quantiles = (.001,.01,.05,.25,.5,.75,.95,.99,.999)
                    fit = stats.kstest(normalized,'expon')
                    ordered = np.sort(normalized)
                    cumulative = np.clip(-np.expm1(-ordered),1e-15,1-1e-15)
                    ad = -len(ordered) - np.sum((2*np.arange(1,len(ordered)+1)-1)*
                          (np.log(cumulative)+np.log1p(-cumulative[::-1])))/len(ordered)
                    dist.append(dict(method=method,stage=stage,area=area,mechanism=str(mechanism),
                        ks=float(fit.statistic),ad=float(ad),skew=float(stats.skew(normalized)),
                        excess_kurtosis=float(stats.kurtosis(normalized)),
                        iq_variance_ratio=float(roles['eval'][label+'variance_ratio'][:,i].mean()),
                        iq_correlation=float(roles['eval'][label+'iq_corr'][:,i].mean()),physical_parents=len(part)))
                    for lag,v in enumerate(roles['eval'][label+'acf'][:,i].mean(0),1):
                        acf.append(dict(method=method,stage=stage,area=area,mechanism=str(mechanism),lag=lag,mean_acf=float(v)))
                    for q, expected, actual in zip(quantiles,stats.expon.ppf(quantiles),np.quantile(normalized,quantiles),strict=True):
                        qq.append(dict(method=method,stage=stage,area=area,mechanism=str(mechanism),quantile=q,
                                       exponential=float(expected),measured=float(actual)))
        csv_rows(folder/'MULTI_CFAR_2048.csv',rows)
        csv_rows(folder/'NOISE_DIST_STATS.csv',dist)
        csv_rows(folder/'NOISE_ACF.csv',acf)
        csv_rows(folder/'NOISE_QQ.csv',qq)
    summary = dict(detectors=DETECTORS, nominal_thresholds=nominal_thresholds(), rows=len(rows),
                   noise_unit='one RD cell per physical parent per mechanism',
                   os_rank=327, go_so_geometry='two reflected halves of 218 reference cells')
    write(folder/'NOISE_SUMMARY.json',summary)
    return dict(files=[folder/name for name in ('MULTI_CFAR_2048.csv','NOISE_DIST_STATS.csv','NOISE_ACF.csv','NOISE_QQ.csv','NOISE_SUMMARY.json')],
                inputs=inputs,sources=[*source_paths(),CODE/'noise_cfar.py'],metrics=summary,
                checks={'all_four_detectors':bool(rows)},skipped={'tail_and_p_values':
                'Descriptive K-S and A-D with fit-on-sample normalization; calibrated composite-null p-values, 1e-5 empirical tail and final figure pending.',**skipped})
