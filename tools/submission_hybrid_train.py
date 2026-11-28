"""Server-only, fully recoverable single-seed Hybrid study training."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from paper2.train_1103 import load_arrays, make_batch
from paper2.train_256_8seed import rng_snapshot, restore_rng
from tools.durable_io import atomic_copy, atomic_json, atomic_write
from tools.server_gpu_admission import require_visible_gpu
from tools.stable_hash import sha
from tools.submission_hybrid_models import StudyHybrid, VARIANTS, allowed_mechanisms, epoch_records, objective
from tools.vp_1103_recovp_hybrid import effective_real_parameters
from tools.vp_1103_recovp_hybrid_train import configure_precision, learning_rate, seed_rng

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/submission_critical_20261128/training'
DATA = ROOT / 'data/paper2_1103'
SEED = 17
EPOCHS = 256
MICRO = 2
SOURCES = ('tools/submission_hybrid_models.py', 'tools/submission_hybrid_train.py',
           'tools/vp_1103_recovp_hybrid.py', 'tools/vp_1103_recovp_hybrid_train.py',
           'paper2/network.py', 'paper2/train_1103.py', 'paper2/train_256_8seed.py',
           'tools/unet_tail_loss/objective.py')


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def configuration(variant, admission):
    path = BASE / variant / 'CONFIG.json'
    source = {name: sha(ROOT / name) for name in SOURCES}
    data = {name: sha(DATA / name) for name in ('train.npz', 'dev.npz')}
    for name in ('train', 'dev'):
        if read(DATA / f'{name}.receipt.json')['sha256'] != data[f'{name}.npz']:
            raise RuntimeError('training data receipt mismatch')
    config = {'variant': variant, 'seed': SEED, 'epochs': EPOCHS, 'steps_per_epoch': 48,
              'record_batch': 32, 'microbatch_records': MICRO, 'records_per_epoch': 1536,
              'allowed_training_mechanisms': allowed_mechanisms(variant),
              'data_sha256': data, 'source_sha256': source,
              'optimizer': 'Adam lr and clipping identical to the frozen Hybrid256 schedule',
              'held_out_policy': 'held-out mechanism excluded from training and threshold calibration',
              'microbatch_policy': 'gradient accumulation to 32 records with per-pulse normalization',
              'gpu_uuid': admission['gpu_uuid'], 'physical_gpu_index': admission['physical_gpu_index']}
    config = json.loads(json.dumps(config))
    if path.exists():
        if read(path) != config:
            raise RuntimeError('registered training recovery identity differs')
    else:
        atomic_json(path, config)
        for name in SOURCES:
            target = BASE / variant / 'frozen_source' / name
            atomic_copy(ROOT / name, target)
    return config, sha(path)


def save(folder, payload):
    epoch = payload['epoch']
    path = folder / 'recovery' / f'epoch_{epoch:03d}.pt'
    receipt = path.with_suffix('.json')
    if path.exists():
        if not receipt.exists() or read(receipt)['checkpoint_sha256'] != sha(path):
            raise RuntimeError('invalid retained recovery point')
    else:
        atomic_write(path, lambda stream: torch.save(payload, stream))
        atomic_json(receipt, {'epoch': epoch, 'identity': payload['identity'], 'checkpoint_sha256': sha(path)})
    digest = sha(path)
    atomic_json(folder / 'LATEST.json', {'epoch': epoch, 'checkpoint': str(path), 'checkpoint_sha256': digest})
    if epoch % 32 == 0:
        atomic_copy(path, folder / f'epoch_{epoch:03d}.pt')
    return digest


def resume(folder, identity, model, optimizer):
    paths = sorted((folder / 'recovery').glob('epoch_*.pt'), reverse=True)
    for path in paths:
        receipt = path.with_suffix('.json')
        if not receipt.exists() or read(receipt).get('checkpoint_sha256') != sha(path):
            continue
        payload = torch.load(path, map_location='cpu', weights_only=False)
        if payload['identity'] != identity or payload['global_step'] != payload['epoch'] * 48:
            raise RuntimeError('training recovery binding mismatch')
        model.load_state_dict(payload['model'], strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        restore_rng(payload['rng'])
        return payload['epoch']
    if paths:
        raise RuntimeError('preserved recovery points require diagnosis')
    return None


def train(variant):
    admission = require_visible_gpu()
    configure_precision()
    torch.set_num_threads(4)
    config, config_sha = configuration(variant, admission)
    folder = BASE / variant / 'seed_17'
    identity = {'variant': variant, 'seed': SEED, 'config_sha256': config_sha,
                'source_sha256': config['source_sha256'], 'data_sha256': config['data_sha256']}
    if (folder / 'TRAINING_COMPLETE.json').exists():
        done = read(folder / 'TRAINING_COMPLETE.json')
        if done['identity'] != identity or sha(folder / 'epoch_256.pt') != done['checkpoint_sha256']:
            raise RuntimeError('completed training binding mismatch')
        return
    arrays = load_arrays(DATA / 'train.npz')
    with np.load(DATA / 'train.npz', allow_pickle=False) as z:
        train_ids = z['parent_id'].copy()
    with np.load(DATA / 'dev.npz', allow_pickle=False) as z:
        if np.intersect1d(train_ids, z['parent_id']).size:
            raise RuntimeError('TRAIN and DEV physical parent overlap')
    seed_rng(SEED)
    model = StudyHybrid(variant).cuda()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3,
                                 betas=(.9, .999), eps=1e-8, weight_decay=0)
    reference = ROOT / 'outputs/recovp_hybrid_seed17/seed_17/recovery/epoch_000.pt'
    ref_receipt = read(reference.with_suffix('.json'))
    if sha(reference) != ref_receipt['checkpoint_sha256']:
        raise RuntimeError('full-model initial checkpoint SHA mismatch')
    initial = torch.load(reference, map_location='cpu', weights_only=False)['model']
    if any(not torch.equal(value.cpu(), initial[key]) for key, value in model.state_dict().items()):
        raise RuntimeError('ablation initialization differs from the matched full Hybrid')
    atomic_json(folder / 'PREFLIGHT.json', {'initial_state_matches_full_seed17': True,
                  'reference_initial_sha256': sha(reference), 'parameters': effective_real_parameters(model),
                  'train_physical_parents': len(train_ids), 'allowed_mechanisms': allowed_mechanisms(variant),
                  'config_sha256': config_sha, 'gpu': admission, 'at_utc': now()})
    start = resume(folder, identity, model, optimizer)
    if start is None:
        start = 0
        save(folder, {'identity': identity, 'epoch': 0, 'global_step': 0, 'model': model.state_dict(),
                      'optimizer': optimizer.state_dict(), 'rng': rng_snapshot(), 'metrics': None})
    for epoch in range(start + 1, EPOCHS + 1):
        model.train()
        began = time.perf_counter()
        rows = []
        records = epoch_records(len(train_ids), epoch, SEED, variant)
        if len(records) != 48:
            raise RuntimeError('training update budget differs')
        for index, ids in enumerate(records):
            for group in optimizer.param_groups:
                group['lr'] = learning_rate(epoch, index)
            optimizer.zero_grad(set_to_none=True)
            totals = {}
            for lo in range(0, len(ids), MICRO):
                selected = ids[lo:lo+MICRO]
                if not set(selected % 3).issubset(allowed_mechanisms(variant)):
                    raise RuntimeError('held-out mechanism reached an optimizer update')
                batch = make_batch(arrays, selected, 'cuda')
                values = objective(model, batch)
                if not all(torch.isfinite(value) for value in values.values()):
                    raise RuntimeError('nonfinite ablation loss')
                weight = len(selected) / len(ids)
                (values['total'] * weight).backward()
                for key, value in values.items():
                    totals[key] = totals.get(key, 0.) + float(value.detach()) * weight
                del batch, values
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            if epoch == start + 1 and index == 0:
                torch.cuda.synchronize()
                atomic_json(folder / 'CUDA_READY.json', {'pid': os.getpid(), 'at_utc': now(), 'gpu': admission})
            rows.append(totals)
            if index % 12 == 0:
                atomic_json(folder / 'STATUS.json', {'state': 'TRAINING', 'epoch': epoch, 'update': index+1,
                                                      'last_saved_epoch': epoch-1, 'variant': variant,
                                                      'at_utc': now(), 'gradient_norm': float(gradient)})
        torch.cuda.synchronize()
        metrics = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
        payload = {'identity': identity, 'epoch': epoch, 'global_step': epoch * 48,
                   'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_snapshot(),
                   'metrics': metrics, 'epoch_seconds': time.perf_counter()-began}
        digest = save(folder, payload)
        atomic_json(folder / f'training_epoch_{epoch:03d}.json', {'epoch': epoch, 'metrics': metrics,
                   'epoch_seconds': payload['epoch_seconds'], 'checkpoint_sha256': digest, 'at_utc': now()})
        atomic_json(folder / 'STATUS.json', {'state': 'EPOCH_SAVED', 'epoch': epoch, 'checkpoint_sha256': digest,
                                           'variant': variant, 'at_utc': now()})
        print(variant, epoch, metrics['total'], payload['epoch_seconds'], flush=True)
    receipts = {}
    for epoch in range(257):
        path = folder / 'recovery' / f'epoch_{epoch:03d}.pt'
        receipt = read(path.with_suffix('.json'))
        if receipt['identity'] != identity or receipt['checkpoint_sha256'] != sha(path):
            raise RuntimeError('training endpoint recovery audit failed')
        receipts[str(epoch)] = receipt['checkpoint_sha256']
    atomic_json(folder / 'TRAINING_COMPLETE.json', {'identity': identity, 'epoch': 256,
                'checkpoint_sha256': sha(folder / 'epoch_256.pt'), 'recovery_sha256': receipts, 'at_utc': now()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--variant', required=True, choices=VARIANTS)
    args = parser.parse_args()
    try:
        train(args.variant)
    except Exception:
        import traceback
        from tools.server_gpu_admission import NoGpuAvailable
        error = traceback.format_exc()
        atomic_json(BASE / args.variant / 'LAST_ERROR.json', {'at_utc': now(), 'error': error})
        if 'NoGpuAvailable' in error:
            raise SystemExit(75)
        raise
