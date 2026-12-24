"""Extract paired scene summaries from verified evaluation shards, without inference."""
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path('D:/code/Xin/ISRJ_222')
OUT = Path(__file__).resolve().parent / 'archive'
SPARSE = ROOT / 'outputs/submission_critical_20261128/sparse_v2'
MASTER = ROOT / 'data/hybrid_condition_master_20261127/components/test_0_0.npz'
MASTER_SHA = '0c7f029b0d89c2fdaa9503dafd45c63e52874885337e139f63543622cafb6235'
ENDPOINT = '432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed'
FIELDS = {'E_U': 'u_nmse', 'D_S': 'damage', 'SJRIF': 'sjrif_db'}
ABLATION_FIELDS = {**FIELDS, 'E_0': 'no_jammer_pooled_nmse', 'E_epsilon': 'noise_nmse',
                   'R_peak': 'frame_resid_peak_noise_units'}


def read(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))


def sha(file):
    with file.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def epoch_times():
    rows = []
    for stage, start in [('recovp_hybrid_seed97', 1), ('recovp_hybrid_512_seed97', 257)]:
        folder = ROOT / 'outputs' / stage / 'seed_97'
        expected = read(folder/'TRAINING_COMPLETE.json')['recovery_sha256']
        for i in range(start, start+256):
            log = read(folder/f'training_epoch_{i:03}.json')
            assert log['epoch'] == i and log['seed'] == 97 and log['updates_this_epoch'] == 48
            assert log['checkpoint_sha256'] == expected[str(i)]
            rows.append(log['epoch_elapsed_seconds'])
    assert expected['512'] == ENDPOINT and min(rows) > 0
    return rows


def extract(folder, ids, ablation):
    binding = read(folder/'BINDING.json')
    digest = sha(folder/'BINDING.json')
    assert binding.get('master_sha256', binding.get('evaluation_master_sha256')) == MASTER_SHA
    if folder.name == 'Hybrid512':
        assert binding['model']['checkpoint_sha256'] == ENDPOINT
    fields = ABLATION_FIELDS if ablation else FIELDS
    by_cell = {}
    for path in sorted(folder.glob('snr_*_jsr_*')):
        receipt = read(path/'DONE.json')
        cell = receipt['cell']
        assert receipt['state'] == 'COMPLETED_VERIFIED' and receipt['parents'] == 256
        assert receipt['binding_sha256'] == digest and cell['name'] == path.name
        if ablation and not -20 <= cell['snr'] <= 0:
            continue
        chunks = []
        offset = 0
        for part in sorted(path.glob('parents_*.npz')):
            with np.load(part, allow_pickle=False) as data:
                assert str(data['binding_sha256']) == digest
                stop = offset + len(data['parent_id'])
                np.testing.assert_array_equal(data['parent_id'], ids[offset:stop])
                chunk = np.stack([data[key] for key in fields.values()], axis=-1)
                assert chunk.shape == (stop-offset, 3, len(fields)) and np.isfinite(chunk).all()
                chunks.append(chunk)
                offset = stop
        assert offset == 256
        by_cell[cell['snr'], cell['jsr']] = np.concatenate(chunks)
    assert len(by_cell) == (65 if ablation else 145)
    grid = sorted(by_cell)
    values = np.stack([by_cell[x] for x in grid])
    # Preserve the paired units; only reduce the repeated conditions for each scene.
    dest = OUT/(folder.name+'.npz')
    with dest.with_suffix('.tmp').open('wb') as stream:
        np.savez_compressed(stream, parent_id=ids, grid=np.asarray(grid), fields=np.asarray(list(fields)),
                            cell_mean=values.mean(axis=1), parent_mean=values.mean(axis=0))
    dest.with_suffix('.tmp').replace(dest)
    return dict(binding=digest, sha256=sha(dest), conditions=len(grid))


def main():
    OUT.mkdir(exist_ok=True)
    assert sha(MASTER) == MASTER_SHA
    with np.load(MASTER, allow_pickle=False) as data:
        ids = data['parent_id'][:256]
        assert len(np.unique(ids)) == 256 and list(data['jam_types']) == ['direct', 'repeat', 'cyclic']
    targets = [ROOT/'outputs/mainline_seed97_epoch512_20261203/core/main/Hybrid512',
               *[SPARSE/'main'/name for name in ('CVEDNet', 'Max-TF', 'GMM-OMP')],
               SPARSE/'ablation_reference/Hybrid17', *sorted((SPARSE/'ablations').glob('*/'))]
    receipt = dict(source=sha(Path(__file__)), master=MASTER_SHA, training=epoch_times(), files={})
    for index, target in enumerate(targets):
        print(target.name, flush=True)
        receipt['files'][target.name] = extract(target, ids, index >= 4)
    (OUT/'DONE.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
