"""Durable post-training queue for the registered December 24 receiver checks."""
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
from common import SERVER_MODE, now, read, server_resources, sha, write


CODE = Path(__file__).resolve().parent
BASE = CODE
WORKER = CODE / 'review_diagnostics.py'
TASKS = ['regularizer', 'mred_grid', *[f'peak_{label}_{seed}' for seed in (17, 41, 97)
                                       for label in ('clean', 'same', 'indep')]]
if sys.argv[1:] == ['--dev']:
    BASE = CODE / 'dev_suite'
    WORKER = CODE / 'review_dev.py'
    TASKS = ['dev_loss']
elif sys.argv[1:] == ['--contrast']:
    BASE = CODE / 'contrast_suite'
    WORKER = CODE / 'review_contrast.py'
    TASKS = ['mred_contrast']
elif sys.argv[1:] == ['--timing']:
    BASE = CODE / 'timing_suite'
    WORKER = CODE / 'review_timing.py'
    TASKS = ['timing']


def alive(job):
    try:
        proc = psutil.Process(job['pid'])
        return abs(proc.create_time()-job['created']) < 0.01 and proc.is_running()
    except psutil.NoSuchProcess:
        return False


def main():
    if not SERVER_MODE:
        raise RuntimeError('Use the registered server environment')
    BASE.mkdir(exist_ok=True)
    state = BASE/'queue.json'
    tasks = read(state)['tasks'] if state.exists() else {}
    children = {}
    while True:
        for task in TASKS:
            job = tasks.setdefault(task, dict(status='pending', attempts=0))
            folder = BASE/task
            folder.mkdir(exist_ok=True)
            if job['status'] in ('complete','failed'):
                continue
            if (folder/'DONE.json').exists():
                done = read(folder/'DONE.json')
                assert done['sha256'] == sha(folder/'result.npz')
                assert done['binding'] == sha(folder/'plan.json')
                job.update(status='complete', finished=done['utc'])
                continue
            if job['status']=='running':
                if task in children and children[task].poll() is None:
                    continue
                if alive(job):
                    continue
                job.update(status='failed' if job['attempts'] >= 2 else 'pending')
                if job['status']=='failed':
                    continue
            if (BASE/'PAUSE').exists():
                continue
            snapshot = server_resources()
            cards = [card for card in snapshot['gpus'] if card['gpu_percent'] < 85
                     and card['gpu_uuid'] == job.get('device', card['gpu_uuid'])]
            if snapshot['ram_percent'] >= 90 or not cards:
                continue
            card = min(cards, key=lambda c: c['gpu_percent'])
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=card['gpu_uuid'])
            attempt = job['attempts']+1
            write(folder/f'admission_{attempt}.json', dict(observed=snapshot, selected=card, task=task))
            with (folder/f'log_{attempt}.txt').open('a',encoding='utf8') as log:
                child = subprocess.Popen([sys.executable,'-B','-u',str(WORKER),task,str(folder)],
                                         stdout=log, stderr=subprocess.STDOUT, env=env)
            children[task] = child
            job.update(status='running', attempts=attempt, pid=child.pid, created=psutil.Process(child.pid).create_time(),
                       device=card['gpu_uuid'], started=now())
            write(state, dict(utc=now(), controller=os.getpid(), tasks=tasks))
            time.sleep(6)
        write(state, dict(utc=now(), controller=os.getpid(), tasks=tasks))
        if all(t['status'] in ('complete','failed') for t in tasks.values()):
            return
        time.sleep(8)


if __name__ == '__main__':
    main()
