from __future__ import annotations

import csv

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from common import OUT, ROOT, csv_rows, read, sha, write

REPLICATES = 4000
LABELS = {'raw': 'Raw', 'hybrid': 'Hybrid', 'unet': 'Plain U-Net', 'tail': 'U-Net-Tail', 'cvednet': 'CVED-Net'}


def fitted_statistics(samples):
    ordered = np.sort(samples / samples.mean(axis=-1, keepdims=True), axis=-1)
    n = ordered.shape[-1]
    count = np.arange(1, n + 1)
    rank = -np.expm1(-ordered)
    ks = np.max(np.maximum(count/n-rank, rank-(count-1)/n), axis=-1)
    rank = rank.clip(1e-15, 1-1e-15)
    ad = -n - np.sum((2*count-1) * (np.log(rank)+np.log1p(-rank[..., ::-1])), axis=-1)/n
    return ks, ad


def fitted_null(n):
    rng = np.random.default_rng(20261207)
    simulated = [fitted_statistics(rng.exponential(size=(min(64, REPLICATES-i), n)))
                 for i in range(0, REPLICATES, 64)]
    return np.concatenate([p[0] for p in simulated]), np.concatenate([p[1] for p in simulated])


def run(folder, pulse_batch):
    base = OUT / 'WP06_noise_cfar'
    receipt = read(base / 'PARTIAL.json')
    inputs = {}
    for filename in ('NOISE_DIST_STATS.csv', 'NOISE_QQ.csv', 'NOISE_ACF.csv', 'MULTI_CFAR_2048.csv'):
        path = base / filename
        key = path.relative_to(ROOT).as_posix()
        inputs[key] = sha(path)
        if inputs[key] != receipt['output_sha256'][key]:
            raise ValueError(f'Existing WP-06 output changed: {key}')
    with (base / 'NOISE_DIST_STATS.csv').open(encoding='utf-8', newline='') as file:
        previous = {(r['method'],r['stage'],r['area'],r['mechanism']):r for r in csv.DictReader(file)}
    modes = sorted({row[3] for row in previous}, key=('direct','repeat','cyclic').index)
    tested, tail = [], []
    cached = {}
    depths = np.geomspace(1, 1e-5, 81)
    for filename in sorted(base.glob('*_eval_SCORES.npz')):
        method = filename.name.removesuffix('_eval_SCORES.npz')
        inputs[filename.relative_to(ROOT).as_posix()] = sha(filename)
        with np.load(filename, allow_pickle=False) as archive:
            n = len(np.unique(archive['parent_id']))
            if n != len(archive['parent_id']):
                raise ValueError('Duplicate parent identifiers in archived scores')
            if n not in cached:
                cached[n] = fitted_null(n)
            ks_null, ad_null = cached[n]
            for key in sorted(k for k in archive.files if k.endswith('.iid_power')):
                stage, area, _ = key.split('.')
                for column, mechanism in enumerate(modes):
                    sample = archive[key][:, column].astype(np.float64)
                    if len(sample) != n or not np.isfinite(sample).all() or np.any(sample < 0):
                        raise ValueError(f'Invalid physical-parent sample {method}/{key}/{mechanism}')
                    ks, ad = fitted_statistics(sample)
                    ref = previous[method,stage,area,mechanism]
                    if not np.allclose([ks,ad], [float(ref['ks']),float(ref['ad'])], rtol=2e-6, atol=1e-7):
                        raise ValueError(f'WP-06 archived score does not reproduce the original tests: {method}/{key}/{mechanism}')
                    identity = dict(method=method,stage=stage,area=area,mechanism=mechanism,physical_parents=n)
                    tested.append(dict(**identity, ks=float(ks), ad=float(ad),
                                       ks_p=float((1+(ks_null>=ks).sum())/(REPLICATES+1)),
                                       ad_p=float((1+(ad_null>=ad).sum())/(REPLICATES+1))))
                    norm = sample/sample.mean()
                    for reference in depths:
                        threshold = -np.log(reference)
                        k = int((norm > threshold).sum())
                        tail.append(dict(**identity, scaled_power=float(threshold), exponential_survival=float(reference),
                                         empirical_survival=k/n, exceedances=k, min_nonzero_rate=1/n,
                                         zero_count_upper_95=float(1-.05**(1/n)) if k==0 else None))
    if len(tested) != len(previous):
        raise ValueError('Noise group coverage changed')
    csv_rows(folder/'NOISE_COMPOSITE_NULL_TESTS.csv',tested)
    csv_rows(folder/'NOISE_CCDF.csv',tail)
    with (base/'NOISE_QQ.csv').open(encoding='utf-8',newline='') as f:
        qq=list(csv.DictReader(f))
    with (base/'NOISE_ACF.csv').open(encoding='utf-8',newline='') as f:
        acf=list(csv.DictReader(f))
    with (base/'MULTI_CFAR_2048.csv').open(encoding='utf-8',newline='') as f:
        cfar=list(csv.DictReader(f))
    fig, axes = plt.subplots(2,2,figsize=(10,7),layout='constrained')
    ax_tail, ax_qq, ax_acf, ax_cfar = axes.ravel()
    for method, name in LABELS.items():
        for stage in ('main','stage1') if method=='hybrid' else ('main',):
            label = 'Hybrid Stage 1' if stage=='stage1' else name
            keep = lambda row: row['method']==method and row['stage']==stage and row['area']=='pure_noise' and row['mechanism']=='direct'
            survival=[r for r in tail if keep(r) and r['exceedances']]
            quantiles=[r for r in qq if keep(r)]
            lag=[r for r in acf if keep(r)]
            ax_tail.semilogy([r['scaled_power'] for r in survival],[r['empirical_survival'] for r in survival],label=label)
            ax_qq.plot([float(r['exponential']) for r in quantiles],[float(r['measured']) for r in quantiles])
            ax_acf.plot([int(r['lag']) for r in lag],[float(r['mean_acf']) for r in lag])
    ax_tail.semilogy(-np.log(depths),depths,'k:',label='Exp(1)')
    ax_tail.set(xlabel='Normalized power',ylabel='Empirical survival probability')
    ax_tail.legend(frameon=False,fontsize=8)
    ax_qq.axline((0,0),slope=1,linestyle=':',color='black')
    ax_qq.set(xlabel='Exp(1) quantile',ylabel='Empirical quantile')
    ax_acf.set(xlabel='Within-pulse lag',ylabel='Mean normalized |ACF|')
    for detector in ('CA','GO','SO','OS'):
        points=[r for r in cfar if r['method']=='hybrid' and r['stage']=='main' and r['detector']==detector and r['target_frame_fa']]
        ax_cfar.plot([float(r['realized_fa']) for r in points],[float(r['pd']) for r in points],marker='o',label=detector)
    ax_cfar.set(xlabel='Realized frame false-alarm rate',ylabel='Detection probability')
    ax_cfar.legend(frameon=False,fontsize=8)
    for axis in axes.ravel():
        axis.grid(alpha=.2)
    for ext in ('pdf','png'):
        fig.savefig(folder/f'Fig_noise_cfar.{ext}',dpi=600)
    plt.close(fig)
    summary=dict(test_groups=len(tested), null_simulations=REPLICATES, physical_parents=min(cached),
                 sampling='One frozen cell per physical parent and mechanism. Null simulations refit mean in each draw.',
                 p_values='Single-group diagnostics from fitted exponential Monte Carlo; no cross-group independence claim.',
                 tail_reference_min=1e-5, minimum_empirical_nonzero=1/min(cached))
    write(folder/'NOISE_TAIL_SUMMARY.json', summary)
    paths=[folder/name for name in ('NOISE_COMPOSITE_NULL_TESTS.csv','NOISE_CCDF.csv','NOISE_TAIL_SUMMARY.json',
                                     'Fig_noise_cfar.pdf','Fig_noise_cfar.png')]
    return dict(files=paths,inputs=inputs,metrics=summary,checks={'archived_statistics_reproduced':True},
                skipped={'empirical_1e-5': 'The exponential reference extends to 1e-5. The frozen physical-parent count cannot resolve empirical 1e-5 tails.'})
