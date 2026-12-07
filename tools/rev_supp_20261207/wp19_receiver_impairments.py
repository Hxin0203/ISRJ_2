from __future__ import annotations

import itertools

import numpy as np
import torch

from common import DEV, ROOT, csv_rows
from paper2.evaluation_1103_v4 import states_from_components
from paper2.radar_eval import lfm_reference
from receiver import (configure, evaluation_backend, frozen_data, load_data, load_model, measurements, restore,
                      source_paths, variant)


def receiver_template(base, kind, amount, reference_noise):
    t = np.linspace(-1, 1, len(base), endpoint=False)
    if kind == 'ripple_db':
        return base * 10**(amount*np.cos(3*np.pi*t)/20)
    if kind == 'slope_pct':
        return base * np.exp(1j * np.unwrap(np.angle(base)) * (amount/100))
    if kind in ('phase_deg_order2', 'phase_deg_order3'):
        phase = t**int(kind[-1])
        phase = (phase-phase.mean())/phase.std() * np.deg2rad(amount)
        return base * np.exp(1j*phase)
    if kind == 'template_noise_db':
        return base + reference_noise * 10**(-amount/20)
    return base


def set_reference(model, vector):
    stage = model.stage1
    replacement = torch.from_numpy(vector).to(stage.unit_spectrum.device)
    nfft = len(stage.unit_spectrum)
    ideal = torch.fft.fft(replacement, n=nfft)
    unit = ideal / torch.linalg.vector_norm(replacement)
    for attr, value in [('pulse_spectrum', ideal), ('unit_spectrum', unit), ('matched_spectrum', unit), ('anchor_spectrum', ideal)]:
        getattr(stage, attr).copy_(value)


def alter_front_end(observation, kind, value, second):
    if kind == 'iq_imbalance':
        gain, phase = 10**(value/20), np.deg2rad(second)
        return (observation.real + 1j*gain*(observation.imag*np.cos(phase)+observation.real*np.sin(phase))).astype(np.complex64)
    if kind == 'adc':
        # One calibration range estimated from the operational observation, shared across paired counterfactuals.
        signal = observation[:, 3]
        maximum = second*np.sqrt(np.mean(np.abs(signal)**2, axis=-1, keepdims=True)/2)
        step = 2 * maximum / (2**int(value)-1)
        limit, step = maximum[:, None].clip(1e-24), step[:, None].clip(1e-24)
        def quantize(x):
            return np.round((np.clip(x, -limit, limit)+limit)/step)*step-limit

        return (quantize(observation.real) + 1j*quantize(observation.imag)).astype(np.complex64)
    return observation


def run(folder, pulse_batch):
    configure()
    inputs = frozen_data(DEV)
    data = load_data(DEV)
    rng = np.random.default_rng(20261207)
    indices = np.sort(rng.choice(len(data['parent_id']), 64, replace=False))
    cases = [('nominal', 0, 0)]
    cases += [(name, value, 0) for name, values in [('ripple_db', [1, 2, 3]), ('slope_pct', [.2, .5, 1, 2, 5]),
                   ('phase_deg_order2', [5, 10, 20, 30]), ('phase_deg_order3', [5, 10, 20, 30]),
                   ('template_noise_db', [15, 20, 30])] for value in values]
    cases += [('iq_imbalance', a, p) for a, p in itertools.product([.5, 1, 2], [2, 5, 10])]
    cases += [('adc', bits, clip) for bits, clip in itertools.product([4, 6, 8, 10, 12], [3, 5])]
    base = lfm_reference()
    template_noise = (rng.standard_normal(len(base)) + 1j*rng.standard_normal(len(base)))/np.sqrt(2)
    rows = []
    for family, seed, epoch in [('hybrid', 97, 512), ('tail', 17, 256)]:
        model, path, digest = load_model(family, seed, epoch)
        inputs[path.relative_to(ROOT).as_posix()] = digest
        if family == 'hybrid':
            variant(model, evaluation_backend())
        for kind, amount, second in cases:
            if family == 'tail' and kind not in ('nominal', 'iq_imbalance', 'adc'):
                continue  # Template-free network with the same fixed downstream detector as Hybrid.
            if family == 'hybrid':
                set_reference(model, receiver_template(base, kind, amount, template_noise))
            buffers = {}
            for lo in range(0, len(indices), 8):
                block = indices[lo:lo+8]
                s, j, e = [data[k][block] for k in ('s', 'j', 'epsilon')]
                obs = alter_front_end(states_from_components(s, j, e), kind, amount, second)
                prediction = restore(model, family, obs, pulse_batch)['main']
                values = measurements(s, j, e, prediction, data['doppler_hz'][block])
                for metric in ('pd', 'frame_pfa_jammer', 'u_nmse', 'damage', 'h0_nmse'):
                    buffers.setdefault(metric, []).append(values[metric])
            for mechanism, index in [('equal_weight', slice(None)), *[(str(m), i) for i, m in enumerate(data['jam_types'])]]:
                rows.append(dict(method=family, impairment=kind, level=amount, secondary_level=second,
                                 physical_parents=len(indices), mechanism=mechanism,
                                 **{k: float(np.concatenate(v)[:, index].mean()) for k, v in buffers.items()}))
        csv_rows(folder / 'RECEIVER_ONLY_IMPAIRMENTS.csv', rows)
    return dict(files=[folder / 'RECEIVER_ONLY_IMPAIRMENTS.csv'], inputs=inputs, sources=source_paths(),
                metrics={'physical_parents': len(indices), 'receiver_impairment_cases': len(cases)},
                checks={'paired_frozen_cases': True}, skipped={
                'interference_frequency_variants': 'Radar deception signal frequency changes deferred',
                'interference_mixtures': 'Multi-component radar deception mixtures deferred'})
