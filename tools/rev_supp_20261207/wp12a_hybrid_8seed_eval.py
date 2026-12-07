from __future__ import annotations

import numpy as np

from common import CODE, ROOT, SEEDS, csv_rows, write
from frozen_scores import POINTS, score_method, strata
from paper2.radar_eval import ca_cfar
from receiver import configure, evaluation_backend, source_paths
from registered_main_grid import reevaluate


def run(folder, pulse_batch):
    configure()
    inputs, rows, skipped = {}, [], {}
    backend = evaluation_backend()
    nominal = ca_cfar(np.ones((8, 1201)))[-1]
    for seed in SEEDS:
        try:
            scores, binding = score_method(folder, (f'Hybrid-{seed}', 'hybrid', seed, 512), pulse_batch,
                                           backend, calibration=True, contrast_metrics=True)
        except (FileNotFoundError, ValueError) as error:
            skipped[str(seed)] = str(error)
            continue
        inputs.update(binding)
        calibration, evaluation = scores['cal'], scores['eval']
        if np.intersect1d(calibration['parent_id'], evaluation['parent_id']).size:
            raise ValueError('Calibration/evaluation parents overlap')
        thresholds = {target: float(np.quantile(calibration['main.h0'], 1 - target, method='higher'))
                      for target in POINTS}
        for name, mask in strata(evaluation).items():
            if not mask.any():
                continue
            for group, mechanism in [('equal_weight', slice(None)), *[(str(j), i) for i, j in enumerate(evaluation['jam_types'])]]:
                null = evaluation['main.h0'][mask, mechanism]
                signal = evaluation['main.target'][mask, mechanism]
                for point, threshold in [(None, nominal), *thresholds.items()]:
                    rows.append(dict(seed=seed, epoch=512, mechanism=group, snr_regime=name,
                                     physical_parents=int(mask.sum()), target_fa=point, threshold=threshold,
                                     pd=float((signal > threshold).mean()), realized_fa=float((null > threshold).mean()),
                                     **{metric: float(evaluation[f'main.{metric}'][mask, mechanism].mean())
                                        for metric in ('u_nmse', 'damage', 'sjrif_db', 'false_peak_suppression_db')}))
        csv_rows(folder / 'INDEPENDENT_BY_SEED.csv', rows)
        print(f'WP-12A seed {seed} complete', flush=True)
    aggregate = []
    metrics = ('pd', 'realized_fa', 'u_nmse', 'damage', 'sjrif_db', 'false_peak_suppression_db')
    groups = {(r['mechanism'], r['snr_regime'], r['target_fa']) for r in rows}
    for group, regime, point in sorted(groups, key=lambda v: (v[0], v[1], v[2] or 0)):
        selections = [r for r in rows if (r['mechanism'], r['snr_regime'], r['target_fa']) == (group, regime, point)]
        stat = dict(mechanism=group, snr_regime=regime, target_fa=point, seeds=len(selections),
                    physical_parents=selections[0]['physical_parents'])
        for metric in metrics:
            values = np.array([r[metric] for r in selections])
            stat[metric + '_mean'] = float(values.mean())
            stat[metric + '_sd'] = float(values.std(ddof=1)) if len(values) > 1 else None
        if any(r['seed'] == 97 for r in selections):
            anchor = next(r['pd'] for r in selections if r['seed'] == 97)
            pd_values = np.array([r['pd'] for r in selections])
            stat['seed97_pd_rank_pct_midrank'] = float(100 * ((pd_values < anchor).sum() + .5*(pd_values == anchor).sum()) / len(pd_values))
        aggregate.append(stat)
    csv_rows(folder / 'INDEPENDENT_SEED_AGGREGATES.csv', aggregate)
    seen = sorted({r['seed'] for r in rows})
    grid_binding, conditions, grid_parents = reevaluate(folder, seen, backend, pulse_batch)
    inputs.update(grid_binding)
    summary = dict(seeds=seen, calibration_physical_parents=1024, evaluation_physical_parents=2048,
                   main_conditions=conditions,main_physical_parents=grid_parents,
                   solver=backend, thresholds='Independent calibration; pooled mechanisms, strict exceedance')
    write(folder / 'MULTISEED_SUMMARY.json', summary)
    return dict(files=[folder / name for name in ('INDEPENDENT_BY_SEED.csv','INDEPENDENT_SEED_AGGREGATES.csv',
                'MAIN145_BY_SEED.csv','MAIN145_SEED_AGGREGATES.csv','MULTISEED_SUMMARY.json')],
                inputs=inputs,sources=[*source_paths(),CODE/'frozen_scores.py',CODE/'registered_main_grid.py',
                                      ROOT/'tools/submission_critical_eval.py'],metrics=summary,
                checks={'all_registered_seeds': seen == list(SEEDS), 'registered_main_conditions':conditions==145},skipped=skipped)
