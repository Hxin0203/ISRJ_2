"""Rebuild the new tables from anonymized scene metrics and archived CSV files."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPLICATES = 4000
RANDOM_SEED = 20261224
LABELS = ['ReCoVP-Hybrid', 'PlainUNet', 'MREDNet-1D', 'CV-Attn-UNet', 'CV-FISTA (8)',
          'ReCoVP-Hybrid', 'PlainUNet', 'U-Net-Tail', 'PlainUNet-Template', 'TC-EqCUNet']


def weights(n):
    # One row of multiplicities per bootstrap replicate, shared by every paired arm.
    rng = np.random.default_rng(RANDOM_SEED)
    return rng.multinomial(n, np.full(n, 1/n), size=REPLICATES).astype(float)/n


def intervals(x, w):
    """Last axis is always the physical scene, after reducing repeated observations."""
    assert x.shape[-1] == w.shape[1]
    means = x.mean(axis=-1)
    boot = x.reshape(-1, w.shape[1]) @ w.T
    lo, hi = np.quantile(boot, [.025, .975], axis=1)
    return np.stack([means, lo.reshape(means.shape), hi.reshape(means.shape)], axis=-1)


def peak_tables(d, w, save):
    errors = d['error']
    summaries = dict(exact_pct=(errors == 0)*100., within1_pct=(np.abs(errors) <= 1)*100.,
                     bias_bins=errors, mae_bins=np.abs(errors), new_peak_pct=d['new_peak']*100.,
                     silent_to_alarm_pct=d['silent_to_alarm']*100., alarm_pct=d['out_alarm']*100.)
    rows, paired, individual = [], [], []
    for field, raw in summaries.items():
        by_seed = raw.mean(axis=-1)
        by_scene = by_seed.mean(axis=1)
        estimates = intervals(by_scene, w)
        for index, ref in enumerate(d['references']):
            for cell, (snr, jsr) in enumerate(d['grid']):
                info = dict(reference=ref, snr_db=snr, jsr_db=jsr, metric=field)
                value, low, high = estimates[index, cell]
                seed_means = by_seed[index, :, cell].mean(axis=1)
                rows.append(dict(**info, mean=value, low=low, high=high, seed_sd=seed_means.std(ddof=1)))
                for seed, result in zip(d['seeds'], seed_means, strict=True):
                    individual.append(dict(**info, seed=seed, mean=result))
        for index, comparator in enumerate(d['references'][:2]):
            # Absolute differences of probability columns are percentage points.
            delta = by_scene[2]-by_scene[index]
            for (snr, jsr), (value, low, high) in zip(d['grid'], intervals(delta, w), strict=True):
                paired.append(dict(comparator=comparator, snr_db=snr, jsr_db=jsr, metric=field,
                                   same_minus_comparator=value, low=low, high=high))
    raw_error = d['raw_error']
    baseline = [dict(snr_db=snr, jsr_db=jsr, exact_pct=100*np.mean(e == 0),
                     within1_pct=100*np.mean(abs(e) <= 1), bias_bins=e.mean(), mae_bins=abs(e).mean(),
                     alarm_pct=100*alarm.mean()) for (snr, jsr), e, alarm in
                zip(d['grid'], raw_error, d['raw_alarm'], strict=True)]
    save('peak_raw', baseline)
    save('peak_means', rows)
    save('peak_paired', paired)
    save('peak_by_seed', individual)


def range_error_tails(d, save):
    """Probability of missing the reference range by more than each integer tolerance."""
    max_error = 1164 - 36
    tables = []
    for cell, (snr, jsr) in enumerate(d['grid']):
        columns = dict(snr_db=snr, jsr_db=jsr, tolerance_bins=np.arange(max_error + 1))
        data = [('input', d['raw_error'][cell])]
        data.extend((ref, d['error'][index, :, cell]) for index, ref in enumerate(d['references']))
        for ref, errors in data:
            absolute = np.abs(errors.ravel()).astype(int)
            assert np.all(absolute <= max_error)
            counts = np.bincount(absolute, minlength=max_error + 1)
            tail = (absolute.size - counts.cumsum()) / absolute.size
            np.testing.assert_allclose(tail.sum(), absolute.mean(), atol=1e-12)
            columns[f'{ref}_pct'] = 100 * tail
        tables.append(pd.DataFrame(columns))
    save('peak_tail', pd.concat(tables, ignore_index=True))


def grid_tables(d, w, save):
    rows = []
    for index, mode in enumerate(('ISDRJ', 'ISRRJ', 'ISCRJ', 'pooled')):
        values = d['main'].mean(axis=2) if index == 3 else d['main'][:, :, index]
        values = values.transpose(0, 2, 1)
        levels, delta = intervals(values, w), intervals(values-values[:1], w)
        for model, name in enumerate(d['methods']):
            for j, metric in enumerate(('E_U', 'D_S', 'SJRIF')):
                mean, low, high = levels[model, j]
                diff, lo, hi = delta[model, j]
                rows.append(dict(model=name, mechanism=mode, metric=metric, mean=mean,
                                 low=low, high=high, minus_hybrid=diff, delta_low=lo, delta_high=hi))
    save('grid_parent_intervals', rows)
    independent = d['independent']
    assert independent.shape == (10, 3, 2048)
    centers = independent.mean(axis=1)
    boot = weights(2048)
    rows = []
    for start in (0, 5):
        group = centers[start:start+5]
        estimates = intervals(group, boot)
        contrasts = intervals(group-group[:1], boot)
        for index in range(5):
            mean, low, high = estimates[index]
            delta, lo, hi = contrasts[index]
            seeds = independent[start+index].mean(axis=1)
            rows.append(dict(model=LABELS[start+index], epoch=256 if start == 0 else 512,
                             seed17=seeds[0], seed41=seeds[1], seed97=seeds[2],
                             sd=seeds.std(ddof=1), D_S=mean, low=low, high=high,
                             minus_hybrid=delta, delta_low=lo, delta_high=hi))
    save('independent_matched_intervals', rows)


def dev_tables(d, w, src, save):
    history = pd.read_csv(src/'archive/HISTORICAL_ABLATION_CI.csv')
    history = history[history.snr_stratum == 'ordinary'].set_index(
        ['variant', 'interference_family', 'metric'])
    ablation = d['ablations']
    baseline = ablation[list(d['variants']).index('Hybrid17')]
    rows = []
    for name, values in zip(d['variants'], ablation, strict=True):
        if name == 'Hybrid17':
            continue
        mode = name.removeprefix('leave_') if name.startswith('leave_') else 'ISRRJ'
        idx = ('ISDRJ', 'ISRRJ', 'ISCRJ').index(mode)
        diff = intervals((values-baseline)[:, idx].T, w)
        for k, (metric, (delta, lo, hi)) in enumerate(zip(d['terms'], diff, strict=True)):
            original = 'SJRIF_dB' if metric == 'SJRIF' else metric
            if original in ('D_S', 'E_U', 'E_0', 'SJRIF_dB'):
                other = history.loc[(name, mode, original), 'variant_minus_full_delta']
                np.testing.assert_allclose(delta, other, atol=1e-10)
            rows.append(dict(variant=name, mechanism=mode, metric=metric,
                             full=baseline[:, idx, k].mean(), value=values[:, idx, k].mean(),
                             delta=delta, low=lo, high=hi))
    save('ablation_costs', rows)
    for filename, data_key, labels, fields in [
            ('development_loss', 'dev_loss', [dict(variant=k) for k in d['dev_names']], d['dev_fields']),
            ('regularizer', 'regularizer', [dict(lambda0=x, rho0=y) for x, y in d['reg_settings']],
             d['reg_fields'])]:
        values = d[data_key].mean(axis=2).transpose(0, 2, 1)
        contrast = intervals(values-values[:1], w)
        rows = []
        for j, label in enumerate(labels):
            for k, metric in enumerate(fields):
                diff, lo, hi = contrast[j, k]
                rows.append(dict(**label, metric=metric, mean=values[j, k].mean(),
                                 delta=diff, low=lo, high=hi))
        save(filename, rows)


def timing_tables(meta, save):
    records = []
    for label, measurements in meta['batch_timing'].items():
        samples = pd.DataFrame(measurements, columns=['pulses', 'cycle', 'median_ms', 'p95_ms', 'bytes'])
        assert set(samples.pulses) == {1, 8, 64}
        for pulses, group in samples.groupby('pulses'):
            cpu = group.bytes.max() == 0
            assert len(group) == (1 if cpu else 3)
            records.append(dict(model=label, pulses=int(pulses), median_ms=group.median_ms.median(),
                                mib=np.nan if cpu else group.bytes.max()/2**20, rounds=len(group),
                                repeats=5 if cpu else 20, device='CPU' if cpu else 'RTX 5060 Ti'))
    save('latency_memory', records)
    epoch = np.array(meta['archive']['training'])
    assert len(epoch) == 512
    save('training_time', [dict(first=a+1, last=b, seconds=epoch[a:b].sum(), hours=epoch[a:b].sum()/3600)
                           for a, b in [(0, 256), (256, 512), (0, 512)]])


def compute(bundle, output):
    source = bundle/'data/paired'
    meta = json.loads((source/'provenance.json').read_text(encoding='utf8'))
    file = source/'metrics.npz'
    assert hashlib.sha256(file.read_bytes()).hexdigest() == meta['metrics_sha256']
    output.mkdir(parents=True, exist_ok=True)

    def save(name, rows):
        pd.DataFrame(rows).to_csv(output/f'{name}.csv', index=False, float_format='%.13g')

    w = weights(256)
    with np.load(file, allow_pickle=False) as d:
        peak_tables(d, w, save)
        range_error_tails(d, save)
        grid_tables(d, w, save)
        dev_tables(d, w, bundle/'data/source', save)
    timing_tables(meta, save)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    compute(args.bundle, args.output or args.bundle/'data/review')
