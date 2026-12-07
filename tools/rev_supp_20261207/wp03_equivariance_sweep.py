from __future__ import annotations

import numpy as np

from common import DEV, ROOT, csv_rows
from paper2.evaluation_1103_v4 import states_from_components
from paper2.radar_eval import ca_cfar, target_peak_range
from receiver import configure, frozen_data, load_data, load_model, restore, source_paths
from tools.paper2_baseline_suite.equal_pfa_suite import frame_scores


def run(folder, pulse_batch):
    configure()
    inputs = frozen_data(DEV)
    data = load_data(DEV)
    target_index = target_peak_range(data['s'][:, 0])
    phases = np.exp(1j * np.random.default_rng(20261207).uniform(0, 2*np.pi, len(target_index))).astype(np.complex64)
    threshold = ca_cfar(np.ones((8, 1201)))[-1]
    rows, skipped, checks = [], {}, {}
    for family, seed, epoch in (('hybrid', 97, 512), ('unet', 17, 256), ('tail', 17, 256), ('cvednet', None, 320)):
        try:
            model, path, digest = load_model(family, seed, epoch)
        except (FileNotFoundError, ValueError, ImportError) as error:
            skipped[family] = str(error)
            continue
        inputs[path.relative_to(ROOT).as_posix()] = digest
        levels = range(-4, 5)
        collected = {level: ([], [], []) for level in levels}
        for lo in range(0, len(target_index), 8):
            hi = min(lo + 8, len(target_index))
            s, j, e = [data[key][lo:hi] for key in ('s', 'j', 'epsilon')]
            y = states_from_components(s, j, e)
            fd = data['doppler_hz'][lo:hi]
            baseline = restore(model, family, y, pulse_batch)['main']
            base_scores = frame_scores(baseline, s, e, fd, target_index[lo:hi], True)
            for level in levels:
                gain = ((10.0**level) * phases[lo:hi])[:, None, None, None, None]
                output = restore(model, family, y * gain, pulse_batch)['main'] / gain
                errors = (np.linalg.norm(output - baseline, axis=-1) /
                          np.linalg.norm(baseline, axis=-1).clip(1e-24))
                scores = frame_scores(output, s, e, fd, target_index[lo:hi], True)
                arrays = collected[level]
                for buffer, value in zip(arrays, (errors, (scores['target'] > threshold) != (base_scores['target'] > threshold),
                                                   (scores['h0'] > threshold) != (base_scores['h0'] > threshold)), strict=True):
                    buffer.append(value)
        for level, arrays in collected.items():
            error, hit, false = [np.concatenate(a) for a in arrays]
            rows.append(dict(method=family, seed=seed, epoch=epoch, log10_amplitude=level, parents=len(target_index),
                             mean=float(error.mean()), p95=float(np.quantile(error, .95)), max=float(error.max()),
                             detection_flip=float(hit.mean()), false_alarm_flip=float(false.mean())))
        csv_rows(folder / 'COMPLEX_SCALE_EQUIVARIANCE.csv', rows)
        print(f'WP-03 {family} finished', flush=True)
    maximum = max((row['max'] for row in rows if row['method'] == 'hybrid'), default=None)
    checks['hybrid_error_approximately_1e_6'] = maximum is not None and maximum <= 2e-6
    return dict(files=[folder / 'COMPLEX_SCALE_EQUIVARIANCE.csv'] if rows else [], inputs=inputs,
                sources=source_paths(), metrics=dict(hybrid_max_relative_error=maximum), checks=checks, skipped=skipped)
