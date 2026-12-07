from __future__ import annotations

import itertools

import numpy as np
from scipy.signal import lfilter

from common import DEV, ROOT, csv_rows
from noise_cfar import nominal_thresholds, rd_power, scores
from paper2.evaluation_1103_v4 import states_from_components
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, restore, source_paths, variant


def backdrops(e, kind, parameter, level, rng):
    innovations = (rng.standard_normal((len(e),1,*e.shape[2:])) +
                   1j*rng.standard_normal((len(e),1,*e.shape[2:])))/np.sqrt(2)
    rms = np.sqrt(np.mean(np.abs(e[:, :1])**2, axis=(-2,-1), keepdims=True))
    if kind == 'ar1':
        shaped = lfilter([np.sqrt(1-parameter**2)], [1, -parameter], innovations, axis=-1)
        replaced = shaped*rms
    elif kind == 'k':
        texture = rng.gamma(parameter, 1/parameter, size=(len(e),1,e.shape[-2],1))
        replaced = e[:,:1] + rms*10**(level/20)*np.sqrt(texture)*innovations
    elif kind == 'weibull':
        from scipy.special import gamma

        amplitude = rng.weibull(parameter, size=innovations.shape)/np.sqrt(gamma(1+2/parameter))
        clutter = amplitude*np.exp(1j*np.angle(innovations))
        replaced = e[:,:1] + rms*10**(level/20)*clutter
    else:
        return e
    return np.broadcast_to(replaced.astype(np.complex64), e.shape)


def run(folder, pulse_batch):
    configure()
    inputs = frozen_data(DEV)
    data = load_data(DEV)
    model, path, digest = load_model()
    inputs[path.relative_to(ROOT).as_posix()] = digest
    variant(model, evaluation_backend(), capture=True)
    ids = np.sort(np.random.default_rng(20261207).choice(len(data['parent_id']), 64, replace=False))
    cases = [('native', 0, 0)]
    cases.extend(('k', shape, cnr) for shape,cnr in itertools.product([.5,1,2,5],[0,10,20]))
    cases.extend(('weibull', shape, cnr) for shape,cnr in itertools.product([1, 1.5, 2],[0,10,20]))
    cases.extend(('ar1',rho,0) for rho in [0,.3,.6,.85])
    thresholds = nominal_thresholds()
    rows = []
    for kind, parameter, level in cases:
        rng = np.random.default_rng(20261207)
        values = {}
        for lo in range(0,len(ids),8):
            sel=ids[lo:lo+8]
            s,j,e=[data[k][sel] for k in ('s','j','epsilon')]
            background=backdrops(e,kind,parameter,level,rng)
            states=states_from_components(s,j,background)
            out=restore(model,'hybrid',states,pulse_batch)['main']
            for label,waveforms in [('raw',states),('hybrid',out)]:
                paired=scores(waveforms,s,data['doppler_hz'][sel],max(1,min(4,pulse_batch//8)),methods=('CA','OS'))
                expected=np.mean(np.abs(background)**2,axis=(-2,-1)).clip(1e-24)
                rd=rd_power(waveforms[:,0])[...,36:1165]
                # Nominal FFT and matched-filter gain normalizes the robust RD background estimate.
                nd=8*600
                estimate=np.median(rd,axis=(-2,-1))/(np.log(2)*nd)
                paired['noise_floor_bias_db']=10*np.log10((estimate/expected).clip(1e-24))
                for metric, vector in paired.items():
                    values.setdefault((label,metric),[]).append(vector)
        for label in ('raw','hybrid'):
            for mechanism, column in [('equal_weight',slice(None)),*[(str(m),i) for i,m in enumerate(data['jam_types'])]]:
                floor=float(np.concatenate(values[label,'noise_floor_bias_db'])[:,column].mean())
                for detector in ('CA','OS'):
                    detected=np.concatenate(values[label,(detector,'target')])[:,column]>thresholds[detector]
                    false=np.concatenate(values[label,(detector,'h0')])[:,column]>thresholds[detector]
                    rows.append(dict(model=label,background=kind,shape_or_rho=parameter,cnr_db=level,mechanism=mechanism,
                                     detector=detector,physical_parents=len(ids),pd=float(detected.mean()),
                                     frame_fa=float(false.mean()),noise_floor_bias_db=floor))
        csv_rows(folder/'BACKGROUND_MISMATCH.csv',rows)
    return dict(files=[folder/'BACKGROUND_MISMATCH.csv'],inputs=inputs,sources=[*source_paths(),ROOT/'tools/rev_supp_20261207/noise_cfar.py'],
                metrics={'physical_parents':len(ids),'background_cases':len(cases)},checks={'all_background_cases':True},
                skipped={})
