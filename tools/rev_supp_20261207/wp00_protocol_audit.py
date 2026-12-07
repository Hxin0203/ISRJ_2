from __future__ import annotations

import csv
import inspect
import shutil
import sys

import numpy as np
import torch

from common import DEV, EQUAL, IMPORTS, MASTER, ROOT, TRAIN, TMP, csv_rows, read, resources, sha, write
from frozen_import import RECEIPT, checkpoint, run as import_frozen
from paper2 import evaluation_1103_v4 as evaluation, radar_eval
from receiver import CVE_PATH, CVE_SHA, configure, evaluate_dev, load_data, load_model
from tools import vp_1103_recovp_hybrid as source

CAL = EQUAL / 'calibration/test.npz'
EVAL = EQUAL / 'evaluation/test.npz'
COMPONENTS = MASTER / 'components/test_0_0.npz'
ARCHIVE = ROOT / 'reports/mainline97_replay_20261203/CLOSEOUT_AUDIT.json'
TABLE = ROOT / 'manuscript/v14_seed97_512/tables/DEV_ENDPOINTS.csv'
DEV_METRICS = ('pd', 'frame_pfa_jammer', 'sjrif_db', 'damage', 'u_nmse')


def run(folder, pulse_batch):
    transfer = import_frozen()
    reference = read(ARCHIVE)
    dataset_pins = {
        TRAIN: read(TRAIN.with_suffix('.receipt.json'))['sha256'],
        DEV: read(DEV.with_suffix('.receipt.json'))['sha256'],
        CAL: reference['calibration_data_sha256'], EVAL: reference['evaluation_data_sha256'],
        COMPONENTS: read(MASTER / 'DATA_MANIFEST.json')['component_sha256'],
    }
    hashes = {}
    ids = {}
    for name, path in zip(('train', 'dev', 'cal', 'eval', 'master'), dataset_pins, strict=True):
        digest = sha(path)
        if digest != dataset_pins[path]:
            raise RuntimeError(f'Frozen input SHA mismatch: {path.name}')
        hashes[path.relative_to(ROOT).as_posix()] = digest
        with np.load(path, allow_pickle=False) as archive:
            ids[name] = np.unique(archive['parent_id'])
    if sha(CVE_PATH) != CVE_SHA:
        raise RuntimeError('CVED-Net checkpoint SHA mismatch')
    hashes[CVE_PATH.relative_to(ROOT).as_posix()] = CVE_SHA
    if {name: len(values) for name, values in ids.items()} != dict(train=512, dev=256, cal=1024, eval=2048, master=512):
        raise ValueError('Wrong physical-parent counts')
    if any(np.intersect1d(ids[first], ids[second]).size for i, first in enumerate(ids) for second in list(ids)[i + 1:]):
        raise ValueError('Unexpected overlap among frozen dataset roles')
    registration = read(MASTER / 'REGISTRATION.json')
    primary = slice(*registration['primary_parent_indices'])
    with np.load(COMPONENTS, allow_pickle=False) as archive:
        master_ids = archive['parent_id']
    # Missing archives get blank intersections, never an invented zero.
    ids.update({name: None for name in ('main145', 'dense150', 'width55', 'width1450', 'topic4', 'controlled48')})
    ids['master_primary_registered'] = master_ids[primary]
    ids['master_reserve_registered'] = master_ids[slice(*registration['reserve_parent_indices'])]
    csv_rows(folder / 'PARENT_OVERLAP_MATRIX.csv', [
        {'role': a, 'parents': None if av is None else len(av), **{
            b: None if av is None or bv is None else len(np.intersect1d(av, bv)) for b, bv in ids.items()}}
        for a, av in ids.items()
    ])
    signature = inspect.signature(radar_eval.ca_cfar)
    defaults = {key: arg.default for key, arg in list(signature.parameters.items())[1:]}
    _, _, valid, references, alpha = radar_eval.ca_cfar(np.ones((8, 1201)))
    assert references == 436 and int(valid.sum()) == 9032
    train_receipt = read(TRAIN.with_suffix('.receipt.json'))['config']
    config = {key: train_receipt[key] for key in (
        'signal_length', 'sample_rate_hz', 'pulse_width_s', 'bandwidth_hz', 'target_amplitude_min',
        'target_amplitude_max', 'snr_min_db', 'snr_max_db', 'jsr_min_db', 'jsr_max_db')}
    write(folder / 'PROTOCOL_SPEC.json', dict(
        train_parents=512, dev_parents=256, cal_parents=1024, independent_eval_parents=2048,
        train_receiver_config=config, cfar=defaults, reference_cells=references, alpha=alpha,
        cfar_valid_intervals_inclusive={'doppler': [0, 7], 'range': [36, 1164]},
        cfar_valid_cells=int(valid.sum()), pulses=8, pri_s=radar_eval.PRI_S,
        target_hit_rule='Nearest circular Doppler bin and range truth ±1 bin inclusive',
        target_hit_source=inspect.getsource(evaluation.nearest_doppler_bin),
        target_hit_example={'truth_range_bin': 100, 'valid_hit_bins': [99, 100, 101]},
        snr_regimes={'extreme': '[-30,-20)', 'ordinary': '[-20,0]', 'positive': '(0,+inf)'},
        data_sha256=hashes,
    ))
    write(folder / 'ENV_SNAPSHOT.json', dict(**resources(), python=sys.version.split()[0],
          torch=torch.__version__, cuda=torch.version.cuda, temp=str(TMP),
          drive_free_bytes={drive: shutil.disk_usage(drive + ':/').free for drive in ('C', 'G')},
          frozen_transfer_bytes=transfer['transferred_bytes']))
    source_text = inspect.getsource(source.ReCoVPStage1.__init__)
    refiner = inspect.getsource(source.EquivComplexUNetRefiner.forward)
    assert 'Conv1d(a + 9, 12, 3, padding=1)' in source_text and 'Conv1d(12, 1, 3, padding=1)' in source_text
    assert 'physical1 = torch.log(' in refiner and 'physical2 = torch.log(' in refiner
    (folder / 'SOURCE_VS_MANUSCRIPT_DIFF.md').write_text(
        '# 源码核对\n\n`window_head` 的两层卷积核宽均为 3。脉冲标量门输入的最后两项均取自然对数。\n', encoding='utf-8')
    rows = []
    for label, family, seed, epoch in (('Hybrid', 'hybrid', 97, 512), ('Hybrid historical', 'hybrid', 67, 256),
                                         ('PlainUNet', 'unet', 17, 256), ('U-Net-Tail', 'tail', 17, 256)):
        path, digest = checkpoint(family, seed, epoch)
        hashes[path.relative_to(ROOT).as_posix()] = digest
        rows.append(dict(method=label, seed=seed, epoch=epoch, sha256=digest, path=path.relative_to(ROOT).as_posix()))
    rows.extend([dict(method='CVED-Net', epoch=320, sha256=CVE_SHA, path=CVE_PATH.relative_to(ROOT).as_posix()),
                 dict(method='Max-TF', path='tools/paper2_baseline_suite/classical_suite.py'),
                 dict(method='GMM-OMP', path='tools/paper2_baseline_suite/classical_suite.py')])
    csv_rows(folder / 'MODEL_IDENTITY_TABLE.csv', rows)
    configure()
    model, _, _ = load_model()
    values = evaluate_dev(model, pulse_batch, load_data(DEV))
    with TABLE.open(encoding='utf-8', newline='') as file:
        prior = next(row for row in csv.DictReader(file) if row['seed'] == '97' and row['epoch'] == '512')
    metrics = {key: dict(local=float(values['main.' + key].mean()), historical=float(prior[key]))
               for key in DEV_METRICS}
    for key, pair in metrics.items():
        pair['absolute_delta'] = abs(pair['local'] - pair['historical'])
        pair['within_tolerance'] = pair['absolute_delta'] <= (0 if key in DEV_METRICS[:2] else 5e-6)
    write(folder / 'DEV256_SMOKE.json', dict(parents=256, variants=768, metrics=metrics))
    drift = [key for key, value in metrics.items() if not value['within_tolerance']]
    files = [p for p in folder.iterdir() if p.suffix in ('.json', '.csv', '.md') and p.name not in ('DONE.json', 'PARTIAL.json')]
    return dict(files=files, inputs=hashes, metrics=metrics, checks=dict(cfar_geometry=True,
                independent_roles_nonoverlapping=True, primary_endpoint_sha=True, dev_reproduced=not drift),
                skipped={'parent_overlap_subsets': 'Local parent-ID manifests absent for six historical subsets',
                         'independent_checkpoint_sha': 'Independent pre-transfer SHA absent for ten imported Hybrid endpoints',
                         **({'dev_reproduction': ', '.join(drift)} if drift else {})})
