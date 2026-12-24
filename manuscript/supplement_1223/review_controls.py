"""Recover scene-wise damage on the independent set from verified stored scores."""
from pathlib import Path

import numpy as np

from common import OUT, read, sha, write


TEST = '3da7c3b28afb35bedbd9eea4ad1d4bb792089a216472d0930e999128914f15f2'
JOBS = ('10_hybrid_same_eval_e256', '10_plain_unet_same_eval_e256', '13_mred_same_eval_e256',
        '13_cv_attn_unet_eval_e256', '13_cv_fista_L8_eval_e256', '12B_plain_unet_eval_e512',
        '12B_plain_unet_tail_eval_e512', '12B_plain_unet_template_eval_e512', '12B_tc_eqcunet_eval_e512')


def collect(job):
    folder = OUT/'wave2a/jobs'/job
    receipt = read(folder/'EVAL_DONE.json')
    assert receipt['state'] == 'COMPLETED_VERIFIED' and receipt['job']['id'] == job
    assert TEST in receipt['input_sha256'].values() and receipt['evaluation_physical_parents'] == 2048
    parents, damage = [], []
    for start in range(0, 2048, 16):
        file = folder/f'eval/{start:04d}.npz'
        record = read(file.with_suffix('.json'))
        meta = record['binding']
        assert record['sha256'] == sha(file) and meta['input_sha256'] == TEST
        assert meta['first'] == start and meta['last'] == start+16
        assert meta['endpoint_sha256'] == receipt['checkpoint_sha256']
        assert meta['source'] == receipt['source_sha256']
        with np.load(file, allow_pickle=False) as part:
            parents.append(part['parent_id'])
            loss = part['damage_amp'] + part['damage_phase'] + part['damage_shape']
            assert loss.shape == (16, 3) and np.isfinite(loss).all()
            damage.append(loss.mean(axis=1))
    return np.concatenate(parents), np.concatenate(damage), receipt['checkpoint_sha256']


def main():
    output = Path(__file__).resolve().parent/'controls.npz'
    fields, weights = {}, {}
    for prefix in JOBS:
        for seed in (17, 41, 97):
            job = f'{prefix}_{seed}'
            ids, fields[job], weights[job] = collect(job)
            assert len(np.unique(ids)) == 2048
            np.testing.assert_array_equal(fields.setdefault('parent_id', ids), ids)
    np.savez_compressed(output, **fields)
    write(output.with_suffix('.json'), dict(sha256=sha(output), data=TEST, weights=weights,
                                            source=sha(Path(__file__))))


if __name__ == '__main__':
    main()
