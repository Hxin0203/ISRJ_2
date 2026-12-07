from __future__ import annotations

import numpy as np

from common import CODE, csv_rows, write
from frozen_scores import METHODS, POINTS, score_method, strata
from receiver import configure, evaluation_backend, source_paths


class EmpiricalRoc:
    def __init__(self, null, target):
        distance = null.size
        if null.shape != target.shape or null.ndim != 2:
            raise ValueError('Expected paired [parent, mechanism] scores')
        flat = np.concatenate((null.ravel(), target.ravel()))
        order = np.argsort(-flat, kind='stable')
        scores = flat[order]
        self.ties = np.r_[np.flatnonzero(np.diff(scores)), len(scores) - 1]
        self.parent = (order % distance) // null.shape[1]
        self.null = order < distance
        self.mechanisms = null.shape[1]

    def curve(self, weights):
        points = weights[self.parent]
        denominator = weights.sum() * self.mechanisms
        false = np.r_[0., np.cumsum(points * self.null)[self.ties] / denominator]
        target = np.r_[0., np.cumsum(points * ~self.null)[self.ties] / denominator]
        unique = np.r_[false[1:] != false[:-1], True]
        return false[unique], target[unique]


def roc_points(curve, weights):
    x, y = curve.curve(weights)
    pts = np.interp(POINTS, x, y)
    return pts


def run(folder, pulse_batch):
    configure()
    outputs, inputs, skipped = {}, {}, {}
    backend = evaluation_backend()
    contrasts, roc_rows, point_rows = [], [], []
    for method in METHODS:
        label = method[0]
        try:
            split, binding = score_method(folder, method, pulse_batch, backend,
                                          calibration=False, contrast_metrics=True)
        except (FileNotFoundError, ValueError) as error:
            skipped[label] = str(error)
            continue
        inputs.update(binding)
        data = split['eval']
        for prefix, name in [('main', label), *([('stage1', 'Hybrid Stage 1')] if label == 'Hybrid' else [])]:
            if 'parent_id' in outputs and not np.array_equal(outputs['parent_id'], data['parent_id']):
                raise ValueError('Independent parent order mismatch across methods')
            outputs['parent_id'] = data['parent_id']
            outputs[name] = (data[f'{prefix}.h0'], data[f'{prefix}.target'])
            for regime, reg_mask in strata(data).items():
                for mechanism, col in [('equal_weight', slice(None)), *[(str(j), i) for i, j in enumerate(data['jam_types'])]]:
                    contrasts.append(dict(method=name, mechanism=mechanism, snr_regime=regime,
                                          physical_parents=int(reg_mask.sum()), **{
                        field: float(data[f'{prefix}.{field}'][reg_mask, col].mean()) if reg_mask.any() else None
                        for field in ('sjrif_db', 'false_peak_suppression_db', 'pslr_db', 'islr_db', 'pc_sir_out_db',
                                      'jsr_improvement_db', 'u_nmse', 'damage')}))
    parent_count = len(outputs.pop('parent_id'))
    rng = np.random.default_rng(20261207)
    weights = rng.multinomial(parent_count, np.full(parent_count, 1 / parent_count), size=4000)
    unit = np.ones(parent_count, dtype=int)
    curves = {}
    for name, (null, target) in outputs.items():
        roc = EmpiricalRoc(null, target)
        x, y = roc.curve(unit)
        curves[name] = (x, y)
        integ_x = np.r_[x[x < .10], .10]
        partial_auc = float(np.trapezoid(np.interp(integ_x, x, y), integ_x))
        draws = np.asarray([roc_points(roc, w) for w in weights])
        for q, value, (low, high) in zip(POINTS, roc_points(roc, unit), np.quantile(draws, [.025, .975], axis=0).T, strict=True):
            point_rows.append(dict(method=name, interpolated_frame_fa=q, pd=float(value), ci95_low=float(low),
                                   ci95_high=float(high), physical_parents=parent_count, pAUC_0_0p10=partial_auc))
        roc_rows.extend(dict(method=name, frame_fa=float(a), pd=float(b)) for a, b in zip(x, y, strict=True))
        outputs[name] = draws
    if 'Hybrid' in outputs:
        for name, draws in outputs.items():
            if name == 'Hybrid':
                continue
            band = np.quantile(outputs['Hybrid'] - draws, [.025, .975], axis=0).T
            for q, (low, high) in zip(POINTS, band, strict=True):
                point_rows.append(dict(method=f'Hybrid minus {name}', interpolated_frame_fa=q,
                    pd=float(np.interp(q, *curves['Hybrid']) - np.interp(q, *curves[name])),
                    ci95_low=float(low), ci95_high=float(high), physical_parents=parent_count))
    csv_rows(folder / 'ROC_2048.csv', roc_rows)
    csv_rows(folder / 'EQUAL_FA_INTERP.csv', point_rows)
    csv_rows(folder / 'CONTRAST_METRICS.csv', contrasts)
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.25), layout='constrained')
    for name, (x, y) in curves.items():
        keep = (x >= .001) & (x <= .25)
        ax.semilogx(x[keep], y[keep], label=name)
    ax.set(xlim=(.001, .25), xlabel='Realized frame false-alarm probability', ylabel='Detection probability')
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.2)
    for extension in ('png', 'pdf'):
        fig.savefig(folder / f'Fig_ROC_2048.{extension}', dpi=600)
    plt.close(fig)
    note = dict(physical_parents=parent_count, bootstrap_repeats=len(weights), methods=list(curves),
                pAUC_normalized=False, interval='percentile; common physical-parent weights across methods and mechanisms',
                operating_point='descriptive interpolation on evaluation data')
    write(folder / 'ROC_SUMMARY.json', note)
    return dict(files=[folder / p for p in ('ROC_2048.csv', 'EQUAL_FA_INTERP.csv', 'CONTRAST_METRICS.csv',
                                             'Fig_ROC_2048.png', 'Fig_ROC_2048.pdf', 'ROC_SUMMARY.json')],
                inputs=inputs, sources=[*source_paths(), CODE / 'frozen_scores.py'], metrics=note,
                checks={'physically_independent_2048': parent_count == 2048}, skipped=skipped)
