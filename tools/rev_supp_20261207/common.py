from __future__ import annotations

import csv
import hashlib
import json
import os
import socket
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).resolve().parent
HANDOFF = ROOT / 'handoff/codex_taes_tsp_20261207'
OUT = ROOT / 'outputs/rev_supp_local_20261207'
USER_PAUSE = OUT / 'wave2a/USER_PAUSE.json'
TMP = OUT / '_tmp'
IMPORTS = OUT / '_frozen_imports'
STATE = HANDOFF / 'TASKS_STATE.json'
OVERRIDE = HANDOFF / 'USER_OVERRIDE_LOCAL_EXEC_20261207.json'
DEV = ROOT / 'data/paper2_1103/dev.npz'
TRAIN = DEV.with_name('train.npz')
EQUAL = ROOT / 'data/unet_ablation_3seed_256_20261115/equal_pfa'
MASTER = ROOT / 'data/hybrid_condition_master_20261127'
PRIMARY_SHA = '432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed'
SERVER_ROOT = Path('D:/code/Xin/ISRJ_222/outputs/rev_supp_server_20261208/workspace')
SERVER_MODE = ROOT == SERVER_ROOT and socket.gethostname().casefold() == 'desktop-rfferm3'
HOST = 'DESKTOP-RFFERM3' if SERVER_MODE else 'DESKTOP-RHKS2SI'
SERVER_GPUS = ('GPU-f12e73b1-3bed-5a1e-bcb0-f9726dd1621d', 'GPU-bb60dd3a-738e-2398-908f-7f77ac05549b')
GPU_UUID = os.environ.get('CUDA_VISIBLE_DEVICES') if SERVER_MODE else 'GPU-d23ab9c1-073a-1ae7-92a6-7690b8f578d3'
GPU_LABEL = f'RTX 5060 Ti (server B, {GPU_UUID})' if SERVER_MODE else 'RTX 4060 (local workstation, DESKTOP-RHKS2SI)'
SEEDS = (17, 29, 41, 53, 67, 79, 97, 109)
_timed_out_server_probe = None


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def replace(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode='w',
                                    encoding='utf-8', newline='') as temporary:
        temp = Path(temporary.name)
        try:
            writer(temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        except BaseException:
            temporary.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write(path, data):
    def serialize(file):
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write('\n')

    replace(path, serialize)


def csv_rows(path, rows):
    def serialize(file):
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)

    replace(path, serialize)


def git_head():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def paths_sha(paths):
    return {path.relative_to(ROOT).as_posix(): sha(path) for path in paths}


def guard():
    if not SERVER_MODE and (socket.gethostname().casefold() != 'desktop-rhks2si' or ROOT.drive.upper() != 'G:'):
        raise RuntimeError('This queue requires the registered workstation or server B workspace.')
    for key in ('TMP', 'TEMP', 'TORCH_HOME', 'MPLCONFIGDIR', 'HF_HOME', 'CUDA_CACHE_PATH', 'PYTHONPYCACHEPREFIX'):
        if key not in os.environ or not Path(os.environ[key]).resolve().is_relative_to(TMP):
            raise RuntimeError(f'{key} must resolve under {TMP}')


def resources():
    import psutil

    if SERVER_MODE:
        snapshot = server_resources()
        if GPU_UUID is None:
            return snapshot
        gpu = next(card for card in snapshot['gpus'] if card['gpu_uuid'] == GPU_UUID)
        return {**snapshot, **gpu}
    row = subprocess.check_output([
        'nvidia-smi', f'--id={GPU_UUID}', '--query-gpu=uuid,name,utilization.gpu,memory.used,memory.total',
        '--format=csv,noheader,nounits',
    ], text=True, timeout=12, creationflags=subprocess.CREATE_NO_WINDOW).strip()
    uuid, name, utilization, used, capacity = (part.strip() for part in row.split(','))
    if uuid != GPU_UUID:
        raise RuntimeError(f'Unexpected GPU {uuid}')
    memory = psutil.virtual_memory()
    return dict(observed_utc=now(), gpu_uuid=uuid, gpu_name=name, gpu_percent=float(utilization),
                vram_used_mib=int(used), vram_capacity_mib=int(capacity),
                ram_percent=(memory.total - memory.available) / memory.total * 100,
                ram_total_bytes=memory.total, ram_available_bytes=memory.available)


def server_resources():
    import psutil

    global _timed_out_server_probe
    command = [
        'nvidia-smi', '--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.total',
        '--format=csv,noheader,nounits',
    ]
    if _timed_out_server_probe is not None:
        if _timed_out_server_probe.poll() is None:
            raise subprocess.TimeoutExpired(command, 12)
        _timed_out_server_probe = None
    # A driver reset can keep the child alive after termination is requested.
    # Avoid waiting for a pipe to close or replacing a probe that is still blocked.
    with tempfile.TemporaryFile(dir=TMP) as output:
        probe = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                 stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            exit_code = probe.wait(timeout=12)
        except subprocess.TimeoutExpired:
            _timed_out_server_probe = probe
            raise
        output.seek(0)
        text = output.read().decode('ascii', errors='replace')
    if exit_code:
        raise subprocess.CalledProcessError(exit_code, command, output=text)
    rows = text.splitlines()
    cards = []
    for row in rows:
        index, uuid, name, utilization, used, capacity = (part.strip() for part in row.split(','))
        cards.append(dict(index=int(index), gpu_uuid=uuid, gpu_name=name, gpu_percent=float(utilization),
                          vram_used_mib=int(used), vram_capacity_mib=int(capacity)))
    if tuple(card['gpu_uuid'] for card in sorted(cards, key=lambda card: card['index'])) != SERVER_GPUS:
        raise ValueError('Unexpected server B GPU identities')
    memory = psutil.virtual_memory()
    return dict(observed_utc=now(), gpus=cards, ram_percent=(memory.total-memory.available)/memory.total*100,
                ram_total_bytes=memory.total, ram_available_bytes=memory.available)


def append_line(path, line):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as file:
        file.write(line + '\n')
