"""Validate the server exports and prepare metric-only inputs for the offline supplement."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_scores import digest, verified_scores


SEEDS = (17, 41, 97)
REFS = ('clean', 'indep', 'same')
MAIN = ('Hybrid512', 'MREDNet', 'CVEDNet', 'GMM-OMP', 'Max-TF')
CONTROLS = ('10_hybrid_same_eval_e256', '10_plain_unet_same_eval_e256', '13_mred_same_eval_e256',
            '13_cv_attn_unet_eval_e256', '13_cv_fista_L8_eval_e256', 'hybrid_e512',
            '12B_plain_unet_eval_e512', '12B_plain_unet_tail_eval_e512',
            '12B_plain_unet_template_eval_e512', '12B_tc_eqcunet_eval_e512')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def prepare(exports, bundle, score_dir):
    destination = bundle/'data/paired'
    destination.mkdir(exist_ok=True)
    records = {}

    def checked(job):
        folder = exports/job
        meta = read(folder/'DONE.json')
        plan = read(folder/'plan.json')
        admission = read(folder/'admission_1.json')
        assert digest(folder/'plan.json') == meta['binding']
        assert digest(folder/'result.npz') == meta['sha256']
        assert plan['device'] == admission['selected']['gpu_uuid']
        assert admission['selected']['gpu_percent'] < 85 and admission['observed']['ram_percent'] < 90
        assert len(admission['observed']['gpus']) == 2
        records[job] = dict(weights=plan.get('weights', meta.get('weights')), code=plan['code'], data=plan['data'],
                            result=meta['sha256'], registration=meta['binding'], utc=meta['utc'],
                            selected_gpu_percent=admission['selected']['gpu_percent'],
                            ram_percent=admission['observed']['ram_percent'])
        with np.load(folder/'result.npz', allow_pickle=False) as f:
            if job != 'timing':
                np.testing.assert_array_equal(plan['parent_ids'], f['parent_id'])
            return dict(f)

    archive = read(exports/'archive/DONE.json')
    scores = {}
    for name, meta in archive['files'].items():
        file = exports/'archive'/f'{name}.npz'
        assert digest(file) == meta['sha256']
        with np.load(file, allow_pickle=False) as data:
            scores[name] = dict(data)
    ids = scores['Hybrid512']['parent_id']
    grid = scores['Hybrid512']['grid']
    terms = scores['Hybrid17']['fields']
    for idx, data in scores.items():
        np.testing.assert_array_equal(data['parent_id'], ids)
        if idx not in MAIN:
            np.testing.assert_array_equal(data['fields'], terms)
            np.testing.assert_array_equal(data['grid'], grid[(grid[:, 0] >= -20) & (grid[:, 0] <= 0)])
    target = pd.read_csv(bundle/'data/derived/S4_grid.csv')
    mred = checked('mred_grid')
    contrast = checked('mred_contrast')
    np.testing.assert_array_equal(mred['grid'], contrast['grid'])
    np.testing.assert_array_equal(contrast['parent_id'], ids)
    np.testing.assert_array_equal(mred['parent_id'], ids)
    assert records['mred_grid']['weights'] == records['mred_contrast']['weights']
    order = np.lexsort((mred['grid'][:, 1], mred['grid'][:, 0]))
    values = np.stack([mred['E_U'], mred['D_S'], contrast['SJRIF']], axis=-1)[order]
    scores['MREDNet'] = dict(grid=mred['grid'][order], parent_mean=values.mean(axis=0),
                             cell_mean=values.mean(axis=1))
    differences = {}
    for name in MAIN:
        np.testing.assert_array_equal(scores[name]['grid'], grid)
        label = {'Hybrid512': 'ReCoVP-Hybrid', 'CVEDNet': 'CVED-Net'}.get(name, name)
        ref = target[target.method == label].sort_values(['snr_db', 'jsr_db'])
        np.testing.assert_array_equal(ref[['snr_db', 'jsr_db']].values, grid)
        delta = scores[name]['cell_mean'].mean(axis=1) - ref[['E_U', 'D_S', 'sjrif_db']].to_numpy()
        differences[name] = np.max(np.abs(delta), axis=0).tolist()
        assert np.all(np.abs(delta) < np.array([2e-5, 2e-5, 5e-4])), differences
        np.testing.assert_allclose(delta.mean(axis=0), 0, atol=5e-6)
    arrays = dict(main=np.stack([scores[m]['parent_mean'] for m in MAIN]), methods=MAIN)
    variants = [name for name in scores if name not in MAIN]
    arrays.update(variants=variants, terms=terms,
                  ablations=np.stack([scores[m]['parent_mean'] for m in variants]))
    base = pd.read_csv(bundle/'data/source/controls10/WAVE2A_MAIN145_BY_SEED.csv')
    peak_rows = []
    errors = []
    for ref in REFS:
        seed_rows = []
        for seed in SEEDS:
            data = checked(f'peak_{ref}_{seed}')
            np.testing.assert_array_equal(data['parent_id'], ids)
            if ref == 'clean' and seed == 17:
                first = data
            for key in ('grid', 'raw_error', 'raw_alarm'):
                np.testing.assert_array_equal(first[key], data[key])
            job = f'10_hybrid_{ref}_eval_e256_{seed}'
            cells = base[(base.job == job) & (base.mechanism == 'equal_weight')]
            expected = cells.set_index(['snr_db', 'jsr_db']).loc[list(map(tuple, data['grid']))]
            for k in ('E_U', 'D_S'):
                errors.append(float(np.max(np.abs(expected[k].values-data[k].mean(axis=(1, 2))))))
            assert not np.any(data['silent_to_alarm'] & ~data['new_peak'])
            assert not np.any(data['new_peak'] & ~data['out_alarm'])
            seed_rows.append(data)
        peak_rows.append(seed_rows)
    assert max(errors) < 1e-6
    arrays.update(seeds=SEEDS, references=REFS, grid=first['grid'], raw_error=first['raw_error'],
                  raw_alarm=first['raw_alarm'])
    for k in ('error', 'new_peak', 'silent_to_alarm', 'out_alarm'):
        arrays[k] = np.asarray([[seed[k] for seed in group] for group in peak_rows])
    dev, loss = checked('regularizer'), checked('dev_loss')
    np.testing.assert_array_equal(dev['parent_id'], loss['parent_id'])
    assert len(np.intersect1d(dev['parent_id'], ids)) == 0
    loss_plan = read(exports/'dev_loss/plan.json')
    arrays.update(reg_settings=dev['grid'], reg_fields=['E_U', 'D_S', 'E_0', 'E_epsilon'],
                  regularizer=np.stack([dev[k] for k in ('E_U', 'D_S', 'E_0', 'E_epsilon')], axis=-1),
                  dev_names=loss_plan['method_order'], dev_fields=loss_plan['fields'], dev_loss=loss['values'])
    meta = read(exports/'controls.json')
    assert digest(exports/'controls.npz') == meta['sha256']
    controls = []
    with np.load(exports/'controls.npz', allow_pickle=False) as independent:
        assert len(np.intersect1d(independent['parent_id'], ids)) == 0
        for prefix in CONTROLS:
            runs = []
            for seed in SEEDS:
                if prefix == 'hybrid_e512':
                    parents, _, _, metrics, binding, _ = verified_scores(score_dir/'scores'/f'Hybrid-{seed}')
                    np.testing.assert_array_equal(independent['parent_id'], parents)
                    assert meta['data'] in binding['inputs'].values()
                    runs.append(metrics[3].mean(axis=1))
                else:
                    runs.append(independent[f'{prefix}_{seed}'])
            controls.append(runs)
    arrays.update(independent=controls, control_names=CONTROLS)
    for values in arrays.values():
        a = np.asarray(values)
        if np.issubdtype(a.dtype, np.number):
            assert np.isfinite(a).all()
    np.savez_compressed(destination/'metrics.npz', **arrays)
    memory = exports/'dev_loss/memory.json'
    assert read(exports/'dev_loss/DONE.json')['memory'] == digest(memory)
    batch_timing = checked('timing')
    assert len(batch_timing) == 12
    summary = dict(measurements=records, independent=meta, archive=archive, timing=read(memory),
                   batch_timing={k: a.tolist() for k, a in batch_timing.items()},
                   peak_max_abs_difference=max(errors), grid_max_abs_difference=differences,
                   metrics_sha256=digest(destination/'metrics.npz'))
    (destination/'provenance.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print('Max grid discrepancies', differences)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exports', type=Path)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('score_dir', type=Path)
    args = parser.parse_args()
    prepare(args.exports, args.bundle, args.score_dir)
