from __future__ import annotations

import os

from common import HOST, OUT, OVERRIDE, ROOT, SERVER_GPUS, SERVER_MODE, guard, now, read, sha, write
from wave2a_plan import FOLDER, PERMIT, REGISTRY, STATE2A

MIGRATION = FOLDER / 'SERVER_MIGRATION.json'
ORIGIN = FOLDER / 'transfer_origin'
SERVER_PROJECT = ROOT.parents[2]
TRAINER = 'tools/rev_supp_20261207/wave2a_training.py'


def link_frozen(path, digest=None):
    original, target = SERVER_PROJECT / path, ROOT / path
    if digest is not None and sha(original) != digest:
        raise ValueError(f'Server frozen input differs: {path}')
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.link(original, target)
    if sha(target) != (digest or sha(original)):
        raise ValueError(f'Server staged input differs: {path}')
    return target


def prepare():
    guard()
    if not SERVER_MODE:
        raise RuntimeError('Migration requires the registered server B workspace')
    data = read(OUT / 'WP00_protocol/PROTOCOL_SPEC.json')['data_sha256']
    for role in ('train', 'dev'):
        path = link_frozen(f'data/paper2_1103/{role}.receipt.json')
        if read(path)['sha256'] != data[f'data/paper2_1103/{role}.npz']:
            raise ValueError(f'{role} receipt differs from the frozen data contract')
    if MIGRATION.is_file():
        return read(MIGRATION)
    pause = read(ORIGIN / 'USER_PAUSE.json')
    registry = read(REGISTRY)
    if pause['state'] != 'PAUSED_BY_USER' or registry['decision_sha256'] != sha(PERMIT):
        raise ValueError('Origin pause or Gate 1 decision differs')
    registered = {job['id']: job for job in registry['jobs']}
    journal = read(STATE2A)
    if set(journal) != set(registered) or set(pause['resume_checkpoints']) != {
            key for key, entry in journal.items() if entry['status'] == 'PAUSED_BY_USER'}:
        raise ValueError('Transferred queue does not match the checkpoint register')
    validated_data = {}
    for name, digest in data.items():
        if not name.startswith('data/'):
            continue
        link_frozen(name, digest)
        validated_data[name] = digest
    migrations = {}
    for key, prior in pause['resume_checkpoints'].items():
        folder = FOLDER / 'jobs' / key
        identity = read(folder / 'ORIGIN_CONFIG.json')
        if (identity['job'] != registered[key] or identity['host'] != 'DESKTOP-RHKS2SI'
                or identity['permit_sha256'] != sha(OVERRIDE)
                or any(validated_data.get(name) != digest for name, digest in identity['frozen_train'].items())):
            raise ValueError(f'Local training identity differs: {key}')
        for name, digest in identity['source_sha256'].items():
            source = ORIGIN / 'original_wave2a_training.py' if name == TRAINER else ROOT / name
            if sha(source) != digest:
                raise ValueError(f'Migrated training source differs: {name}')
        for epoch in range(prior['saved_epoch'] + 1):
            directory = folder / 'recovery' / f'epoch_{epoch:03d}'
            receipt = read(directory / 'CHECKPOINT.json')
            if (receipt['identity'] != identity or receipt['epoch'] != epoch
                    or receipt['sha256'] != sha(directory / 'checkpoint.pt')):
                raise ValueError(f'Migrated recovery point differs: {key} epoch {epoch}')
        if receipt['sha256'] != prior['checkpoint_sha256']:
            raise ValueError(f'Migrated endpoint differs from the pause receipt: {key}')
        migrations[key] = dict(**prior, identity=identity, recovery_pairs=prior['saved_epoch'] + 1)
    result = dict(state='SERVER_PREFLIGHT_VERIFIED', verified_utc=now(), host=HOST,
                  authorized_scope=['WP-10', 'WP-12B', 'WP-15', 'WP-13'], gpu_uuids=list(SERVER_GPUS),
                  gpu_utilization_strict_lt=85, physical_memory_strict_lt=90,
                  origin_pause_sha256=sha(ORIGIN / 'USER_PAUSE.json'), registry_sha256=sha(REGISTRY),
                  data_sha256=validated_data, server_trainer_sha256=sha(ROOT / TRAINER), jobs=migrations)
    write(MIGRATION, result)
    return result


def migration_origin(folder, identity):
    migration = read(MIGRATION)
    if migration['host'] != HOST or migration['server_trainer_sha256'] != identity['source_sha256'][TRAINER]:
        raise ValueError('Server recovery entry point differs from migration preflight')
    entry = migration['jobs'].get(folder.name)
    if entry:
        expected = entry['identity'].copy()
        expected.update(host=HOST, gpu_uuid=identity['gpu_uuid'],
                        source_sha256={**expected['source_sha256'], TRAINER: migration['server_trainer_sha256']})
        if expected != identity:
            raise ValueError(f'Migrated training protocol differs for {folder.name}')
    return entry


if __name__ == '__main__':
    result = prepare()
    print(f'Server preflight verified {len(result["jobs"])} jobs and {len(result["data_sha256"])} frozen datasets', flush=True)
