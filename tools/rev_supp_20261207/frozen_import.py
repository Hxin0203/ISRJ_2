"""One read-only OpenSSH SFTP session, with a hard cumulative byte budget."""
from __future__ import annotations

import csv
import struct
import subprocess
from contextlib import contextmanager

from common import IMPORTS, PRIMARY_SHA, ROOT, SEEDS, guard, now, read, sha, write

LIMIT = 15_000_000
REMOTE_ROOT = '/D:/code/Xin/ISRJ_222/outputs/'
RECEIPT = IMPORTS / 'IMPORT_SHA256.json'
HISTORY_512 = ROOT / 'evidence/outputs/final512_comparison_20261203/SERVER_SUMMARY.json'
HISTORY_256 = ROOT / 'reports/Original_paper_replication_256/SEED_RANKING.csv'


def checkpoint_name(family, seed, epoch):
    if family == 'hybrid':
        parent = f'recovp_hybrid_{"512_" if epoch == 512 else ""}seed{seed}'
    elif family == 'unet':
        parent = 'unet_ablation_3seed_256_20261115/unet'
    else:
        parent = 'unet_mf_tail_screen_20261117_v2/tail'
    return f'{parent}/seed_{seed}/epoch_{epoch}.pt'


def expected_sha(family, seed, epoch):
    if (family, seed, epoch) == ('hybrid', 97, 512):
        return PRIMARY_SHA
    if family == 'hybrid' and epoch == 512 and HISTORY_512.is_file():
        endpoint = read(HISTORY_512)['training'][str(seed)]
        if endpoint['epochs'] == epoch:
            return endpoint['final_checkpoint_sha256']
    name = checkpoint_name(family, seed, epoch)
    roots = (ROOT / 'outputs', ROOT / 'evidence/outputs')
    for root in roots:
        base = root / name
        for path in (base.with_suffix('.json'), base.with_name('TRAINING_COMPLETE.json'),
                     base.with_name(f'confirmation_epoch_{epoch}.json')):
            if path.is_file():
                record = read(path)
                digest = record.get('checkpoint_sha256') or record.get('milestones', {}).get(str(epoch))
                if digest:
                    return digest
    if family == 'hybrid' and epoch == 256 and HISTORY_256.is_file():
        with HISTORY_256.open(encoding='utf-8-sig', newline='') as ledger:
            row = next((r for r in csv.DictReader(ledger) if int(r['seed']) == seed), None)
        if row:
            return row['checkpoint_sha256']
    return None


def checkpoint(family, seed, epoch):
    name = checkpoint_name(family, seed, epoch)
    path = ROOT / 'outputs' / name
    if not path.is_file():
        path = IMPORTS / name
    if not path.is_file():
        raise FileNotFoundError(name)
    expected = expected_sha(family, seed, epoch)
    actual = sha(path)
    if expected is None and RECEIPT.is_file():
        entry = read(RECEIPT).get('files', {}).get(name, {})
        expected = entry.get('local_sha256') if entry.get('state') == 'TRANSFERRED' else None
    if actual != expected:
        raise ValueError(f'Checkpoint SHA binding unavailable or mismatched: {name}')
    return path, actual


def integer(value):
    return struct.pack('>I', value)


def string(value):
    if isinstance(value, str):
        value = value.encode('utf-8')
    return integer(len(value)) + value


class Sftp:
    def __init__(self, process):
        self.process = process
        self.next_id = 0
        kind, version = self.exchange(1, integer(3))
        if kind != 2 or struct.unpack_from('>I', version)[0] != 3:
            raise OSError('OpenSSH SFTP v3 negotiation failed')

    def exchange(self, kind, payload):
        self.process.stdin.write(integer(len(payload) + 1) + bytes([kind]) + payload)
        self.process.stdin.flush()
        header = self.process.stdout.read(4)
        if len(header) != 4:
            raise ConnectionError('OpenSSH SFTP closed before returning a packet')
        length = struct.unpack('>I', header)[0]
        if not 1 <= length <= 1_048_576:
            raise OSError('Invalid SFTP packet size')
        packet = self.process.stdout.read(length)
        if len(packet) != length:
            raise ConnectionError('Incomplete SFTP packet')
        return packet[0], packet[1:]

    def request(self, kind, payload, expected):
        self.next_id += 1
        reply, body = self.exchange(kind, integer(self.next_id) + payload)
        if len(body) < 4 or struct.unpack_from('>I', body)[0] != self.next_id:
            raise OSError('Mismatched SFTP response ID')
        if reply != expected or (reply == 101 and struct.unpack_from('>I', body, 4)[0] != 0):
            message = body[12:].split(b'\x00', 1)[0].decode('utf-8', errors='replace')
            raise OSError(f'SFTP {kind} returned {reply}: {message}')
        return body[4:]

    def size(self, path):
        fields = self.request(17, string(path), 105)
        if not struct.unpack_from('>I', fields)[0] & 1:
            raise OSError('SFTP stat omitted file size')
        return struct.unpack_from('>Q', fields, 4)[0]

    @contextmanager
    def open_read(self, path):
        handle = self.request(3, string(path) + integer(1) + integer(0), 102)
        try:
            yield handle
        finally:
            self.request(4, handle, 101)

    def read_chunk(self, handle, offset, count):
        value = self.request(5, handle + struct.pack('>QI', offset, count), 103)
        data_count = struct.unpack_from('>I', value)[0]
        if not 0 < data_count <= count or len(value[4:]) != data_count:
            raise OSError('Invalid SFTP data response')
        return value[4:]


def run():
    guard()
    if RECEIPT.is_file():
        return read(RECEIPT)
    IMPORTS.mkdir(parents=True, exist_ok=True)
    pending = [('hybrid', 97, 512)]
    pending += [('unet', seed, 256) for seed in (17, 41, 29)]
    pending += [('hybrid', seed, 512) for seed in SEEDS if seed != 97]
    pending += [('hybrid', seed, 256) for seed in (97, 79, 109)]
    record = dict(state='STARTED', started_utc=now(), byte_limit_exclusive=LIMIT,
                  transferred_bytes=0, files={})
    write(RECEIPT, record)
    with (IMPORTS / 'ssh.stderr.log').open('wb') as errors:
        command = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
                   '-o', 'UpdateHostKeys=no', '-o', 'ConnectTimeout=12', '-o',
                   'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2', '-s', 'rsdr-b', 'sftp']
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=errors, creationflags=subprocess.CREATE_NO_WINDOW) as session:
                protocol = Sftp(session)
                for family, seed, epoch in pending:
                    name = checkpoint_name(family, seed, epoch)
                    remote = REMOTE_ROOT + name
                    row = dict(remote_path='rsdr-b:' + remote, family=family, seed=seed, epoch=epoch,
                               expected_sha256=expected_sha(family, seed, epoch))
                    record['files'][name] = row
                    destination = IMPORTS / name
                    incomplete = destination.with_suffix('.partial')
                    try:
                        size = protocol.size(remote)
                        row['remote_bytes'] = size
                        if size <= 0 or record['transferred_bytes'] + size >= LIMIT:
                            row['state'] = 'DEFERRED_BYTE_BUDGET'
                            continue
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        offset = 0
                        with protocol.open_read(remote) as handle, incomplete.open('wb') as stream:
                            while offset < size:
                                data = protocol.read_chunk(handle, offset, min(65_536, size - offset))
                                record['transferred_bytes'] += len(data)
                                offset += len(data)
                                stream.write(data)
                        row['local_sha256'] = sha(incomplete)
                        row['independent_sha_verified'] = row['expected_sha256'] == row['local_sha256']
                        if row['expected_sha256'] and not row['independent_sha_verified']:
                            row['state'] = 'SHA_MISMATCH'
                        else:
                            incomplete.replace(destination)
                            row['state'] = 'TRANSFERRED'
                    except OSError as error:
                        row.update(state='TRANSFER_ERROR', error=str(error))
                    finally:
                        incomplete.unlink(missing_ok=True)
                        write(RECEIPT, record)
                session.stdin.close()
                session.wait(timeout=15)
                record['state'] = 'SESSION_FINISHED'
        except (OSError, subprocess.SubprocessError) as error:
            record.update(state='SESSION_FAILED', error=str(error))
    record['completed_utc'] = now()
    write(RECEIPT, record)
    return record


def verify_imports():
    guard()
    transfer = read(RECEIPT)
    rows = {}
    for relative, row in transfer['files'].items():
        if row['state'] != 'TRANSFERRED':
            continue
        filename = IMPORTS / relative
        independent_sha = expected_sha(row['family'], row['seed'], row['epoch'])
        digest = sha(filename)
        matched = digest == row['local_sha256'] == independent_sha
        rows[relative] = dict(seed=row['seed'], epoch=row['epoch'], expected_sha256=independent_sha,
                              actual_sha256=digest, verified=matched)
    path = IMPORTS / 'INDEPENDENT_HASH_AUDIT.json'
    write(path, dict(recorded_utc=now(), transfer_receipt_sha256=sha(RECEIPT), files=rows,
                     history_sha256={path.relative_to(ROOT).as_posix():sha(path) for path in (HISTORY_512,HISTORY_256)},
                     verified_count=sum(row['verified'] for row in rows.values()), transferred_count=len(rows)))
    if not all(row['verified'] for row in rows.values()):
        raise ValueError('One or more transferred checkpoints differ from historical records')
    return path


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-only', action='store_true')
    if parser.parse_args().verify_only:
        path = verify_imports()
        record = read(path)
        print(f'Historical SHA matches: {record["verified_count"]}/{record["transferred_count"]}', flush=True)
    else:
        result = run()
        print(result['state'], result['transferred_bytes'], flush=True)
