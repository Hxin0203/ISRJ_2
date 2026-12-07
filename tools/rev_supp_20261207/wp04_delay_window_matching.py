from __future__ import annotations

import numpy as np
import torch
from scipy.signal import find_peaks
from scipy.stats import rankdata

from common import DEV, ROOT, csv_rows
from paper2.radar_eval import pulse_compress
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, source_paths, variant


def summarize(value):
    values = np.asarray(value)
    return dict(n=int(len(values)), mean=float(values.mean()), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)))


def support_values(score, truth):
    region = score >= .5
    both = (region & truth).sum()
    predicted = region.sum()
    positive = int(truth.sum())
    negative = truth.size - positive
    auc = ((rankdata(score)[truth].sum() - positive*(positive+1)/2) / (positive*negative)
           if negative else 1.0)
    return dict(iou=both / (region | truth).sum(), dice=2*both/(predicted+positive),
                precision=both/max(predicted, 1), recall=both/positive, auc=auc)


def run(folder, pulse_batch):
    configure()
    inputs = frozen_data(DEV)
    data = load_data(DEV)
    model, path, digest = load_model()
    inputs[path.relative_to(ROOT).as_posix()] = digest
    variant(model, evaluation_backend(), capture=True)
    delay_rows, support_rows = [], []
    with torch.inference_mode():
        for mechanism, name in enumerate(data['jam_types']):
            s, j, e = [data[k][:, mechanism].reshape(-1, 1800) for k in ('s', 'j', 'epsilon')]
            touched = np.flatnonzero(np.any(j != 0, axis=-1))
            by_delay, by_support = {}, {}
            for lo in range(0, len(touched), pulse_batch):
                idx = touched[lo:lo+pulse_batch]
                y = torch.from_numpy((s+j+e)[idx]).cuda()
                factor = model.factor(y)
                anchors, delays, masks, coefficients, precision = (factor[k].cpu().numpy() for k in
                                                                  ('anchors', 'delay', 'mask', 'coeff', 'precision'))
                mf = np.abs(pulse_compress(j[idx])[0])
                ratios = 10*np.log10(np.sum(abs(j[idx])**2, axis=-1)/np.sum(abs(e[idx])**2, axis=-1))
                for i, pulse in enumerate(idx):
                    peaks = find_peaks(mf[i], height=.5*mf[i].max())[0]
                    if not peaks.size:
                        peaks = np.array([mf[i].argmax()])
                    truth = j[pulse] != 0
                    energy = np.abs(coefficients[i, :, 0])**2
                    order = np.argsort(-energy)
                    limit = np.searchsorted(np.cumsum(energy[order]), .9 * energy.sum()) + 1
                    active = {'top4': order[:4], 'energy90': order[:limit], 'ridge_below_1': np.flatnonzero(precision[i] < 1)}
                    jnr = float(ratios[i])
                    stratum = '<0' if jnr < 0 else ('0_to_20' if jnr <= 20 else '>20')
                    for label, subset in active.items():
                        if not len(subset):
                            continue
                        for stage, loc in [('anchor', anchors), ('refined', delays)]:
                            error = np.abs(loc[i, subset, None] - peaks).min(axis=-1)
                            by_delay.setdefault((label, stage, stratum), []).extend(error.tolist())
                    weighted = (energy[:, None]*masks[i]).sum(0)/max(float(energy.sum()), 1e-30)
                    for label, prediction in [('max', masks[i].max(0)), ('energy_weighted', weighted)]:
                        for metric, value in support_values(prediction, truth).items():
                            by_support.setdefault((label, metric, stratum), []).append(value)
            for (subset, stage, group), samples in by_delay.items():
                delay_rows.append(dict(mechanism=str(name), active_subset=subset, stage=stage, jnr_group=group, **summarize(samples)))
            for (kind, metric, group), samples in by_support.items():
                support_rows.append(dict(mechanism=str(name), aggregation=kind, metric=metric, jnr_group=group, **summarize(samples)))
    csv_rows(folder / 'DELAY_MATCH_STATS.csv', delay_rows)
    csv_rows(folder / 'WINDOW_IOU_STATS.csv', support_rows)
    return dict(files=[folder / 'DELAY_MATCH_STATS.csv', folder / 'WINDOW_IOU_STATS.csv'], inputs=inputs,
                sources=source_paths(), metrics={'delay_strata': len(delay_rows), 'support_strata': len(support_rows)},
                checks={'frozen_dev_only': True}, skipped={'nominal_delay_and_plot': 'Matched-filter truth only, no nominal delay replication; figure pending'})
