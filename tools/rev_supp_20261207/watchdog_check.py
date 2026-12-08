from __future__ import annotations

import argparse
import shutil
import time

from common import HANDOFF, OUT, STATE, USER_PAUSE, append_line, guard, now, read, resources
from local_queue_controller import CONTROLLER, TERMINAL, matching_processes, spawn, task_dir
from wave2a_plan import REGISTRY

LOG = HANDOFF / 'WATCHDOG_LOG.md'


def inspect_queue():
    if USER_PAUSE.exists():
        return True
    if REGISTRY.is_file() and 'GATE_2A' in read(STATE)['gates']:
        from wave2a_queue import watchdog

        return watchdog()
    snapshot = resources()
    free = {drive: shutil.disk_usage(drive + ':/').free / (1024**3) for drive in ('C', 'G')}
    state = read(STATE)
    tasks = [t for t in state['tasks'] if t['wave'] <= 1]
    processes = matching_processes('local_queue_controller.py', '--controller')
    workers = {t['id']: [p.pid for p in matching_processes('local_queue_controller.py', '--worker', t['id'])]
               for t in tasks}
    workers = {task: pids for task, pids in workers.items() if pids}
    done = [t['id'] for t in tasks if (task_dir(t) / 'DONE.json').is_file()]
    epochs = {t['id']: sorted(p.name for p in task_dir(t).glob('**/epoch_*.pt'))[-1:]
              for t in tasks if t.get('kind') == 'train'}
    heartbeat = read(CONTROLLER).get('heartbeat_utc') if CONTROLLER.is_file() else None
    finished = all(t['status'] in TERMINAL for t in tasks) and state['gates']['GATE_1']['status'] != 'PENDING'
    restarted = None
    if not processes and not finished:
        restarted = spawn('local_queue_controller.py', ['--controller'], OUT / 'controller.log').pid
    if not LOG.exists():
        append_line(LOG, '# 本机流水线巡检\n')
    append_line(LOG, f'- {now()} GPU {snapshot["gpu_percent"]:.0f}% / RAM {snapshot["ram_percent"]:.1f}%'
                f' / C: {free["C"]:.2f} GiB / G: {free["G"]:.2f} GiB'
                f' / controller={[p.pid for p in processes]} heartbeat={heartbeat} restarted={restarted}'
                f' / workers={workers} DONE={done} saved_epochs={epochs}')
    return finished


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--loop', action='store_true')
    options = parser.parse_args()
    if USER_PAUSE.exists():
        parser.exit(0, f'Local queue paused by user: {USER_PAUSE}\n')
    guard()
    if options.loop and len(matching_processes('watchdog_check.py', '--loop')) != 1:
        raise RuntimeError('Expected one watchdog process')
    while True:
        try:
            finished = inspect_queue()
        except Exception as error:
            log = OUT / 'WATCHDOG_LOG.md' if REGISTRY.is_file() else LOG
            append_line(log, f'- {now()} 巡检失败 {type(error).__name__} {error}')
            if not options.loop:
                raise
            finished = False
        if finished or not options.loop:
            break
        time.sleep(30 * 60)
