"""Validate archived evaluation scores and export summary statistics only."""
from pathlib import Path
import argparse
import hashlib
import json
import csv
import numpy as np


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


FIELDS = ('e0_modification', 'gain_error', 'orth_error', 'damage', 'u_nmse', 'resid_energy_ratio')


def verified_scores(folder):
    combined = folder / 'EVAL_SCORES.npz'
    receipt = json.loads(combined.with_suffix('.json').read_text(encoding='utf-8-sig'))
    assert receipt['file_sha256'] == digest(combined) and receipt['method'] == folder.name
    assert receipt['physical_parents'] == 2048
    with np.load(combined, allow_pickle=False) as data:
        parents = data['parent_id']
        snr = data['snr_db'].mean(axis=-1)
        mechanisms = data['jam_types'].tolist()
        values = np.stack([data['main.' + name] for name in FIELDS])
    assert mechanisms == ['direct', 'repeat', 'cyclic']
    assert len(np.unique(parents)) == len(parents) == len(snr) == 2048
    assert values.shape == (len(FIELDS), 2048, 3) and np.isfinite(values).all()
    hashes = []
    for first in range(0, 2048, 16):
        path = folder / f'eval_{first:04d}.npz'
        part = json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
        assert part['first'] == first and part['last'] == first + 16
        assert part['method'] == folder.name and part['file_sha256'] == digest(path)
        assert part['input_sha256'] == receipt['inputs'] and part['solver'] == receipt['backend']
        hashes.append(part['file_sha256'])
        with np.load(path, allow_pickle=False) as data:
            block = np.stack([data['main.' + name] for name in FIELDS])
        np.testing.assert_array_equal(values[:, first:first + 16], block)
    ordered = hashlib.sha256(''.join(hashes).encode('ascii')).hexdigest()
    np.testing.assert_allclose(values[1] + values[2], values[3], rtol=1e-6, atol=1e-12)
    return parents, snr, mechanisms, values, receipt, ordered


def background_summary(method, seed, snr, mechanisms, values, source_sha):
    masks = {
        'all': np.ones(len(snr), dtype=bool),
        'extreme': (snr >= -30) & (snr < -20),
        'ordinary': (snr >= -20) & (snr <= 0),
        'positive': snr > 0,
    }
    for label, mask in masks.items():
        for key, array in [('E_epsilon', values[0]), ('R_01', values[5])]:
            # Collapse mechanisms inside each physical parent before taking quantiles.
            selected = array[mask]
            groups = [('equal_weight', selected.mean(axis=1)), *zip(mechanisms, selected.T)]
            for mechanism, measurements in groups:
                yield [method, seed, label, mechanism, len(measurements), key, measurements.mean(),
                       np.median(measurements), np.quantile(measurements, .9), source_sha]


def write_table(path, columns, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def collect(archive, output, comparators):
    models = [('ReCoVP-Hybrid', seed, archive / 'scores' / f'Hybrid-{seed}')
              for seed in (17, 29, 41, 53, 67, 79, 97, 109)]
    if comparators:
        for name in ('CVED-Net', 'Max-TF', 'GMM-OMP', 'PlainUNet', 'U-Net-Tail'):
            models.append((name, 17 if name in ('PlainUNet', 'U-Net-Tail') else '',
                           comparators / 'scores' / name))
    seed_rows, background = [], []
    reference = None
    for name, seed, folder in models:
        parents, snr, mechanisms, values, receipt, ordered = verified_scores(folder)
        if reference is None:
            reference = parents, snr
        np.testing.assert_array_equal(reference[0], parents)
        np.testing.assert_array_equal(reference[1], snr)
        background.extend(background_summary(name, seed, snr, mechanisms, values, receipt['file_sha256']))
        if name == 'ReCoVP-Hybrid':
            model_id, = [h for f, h in receipt['inputs'].items() if f.endswith('.pt')]
            seed_rows.append([seed, 512, 2048, 128, *values[:5].mean(axis=(1, 2)), model_id, ordered])
    write_table(output, ['seed', 'epoch', 'parents', 'shards', 'E_epsilon', 'G', 'H', 'D_S',
                         'E_U', 'checkpoint_sha256', 'ordered_shard_digest'], seed_rows)
    write_table(output.with_name('S4_background_by_regime.csv'),
                ['method', 'seed', 'snr_regime', 'mechanism', 'physical_parents', 'metric',
                 'mean', 'median', 'p90', 'score_archive_sha256'], background)
    print(f'Checked {len(models)} archives and {128 * len(models)} shards. '
          f'Exported {len(background)} background summaries.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('archive', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--comparison-archive', type=Path)
    args = parser.parse_args()
    collect(args.archive, args.output, args.comparison_archive)
