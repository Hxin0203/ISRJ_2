"""Persistent two-hour health and task-book audit for the current local queue."""
from __future__ import annotations

import argparse
import os
import shutil
import time
from datetime import datetime, timezone

from common import CODE, HANDOFF, OUT, ROOT, STATE, append_line, guard, now, read, resources, sha, write
from local_queue_controller import CONTROLLER, TERMINAL, matching_processes, recorded_receipt, spawn
from watchdog_check import inspect_queue

INTERVAL = 2 * 60 * 60
REGISTRATION = OUT / 'TWO_HOUR_AUDIT_SCHEDULE.json'
REPORTS = OUT / 'two_hour_audits'
LOG = HANDOFF / 'TWO_HOUR_AUDIT_LOG.md'


def utc(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat(timespec='seconds')


def latest_progress(folder):
    files = (path for path in folder.rglob('*') if path.is_file() and not path.name.endswith('.partial'))
    latest = max(files, key=lambda path: path.stat().st_mtime, default=None)
    if latest is None:
        return None
    info = latest.stat()
    return dict(path=latest.relative_to(OUT).as_posix(), bytes=info.st_size, updated_utc=utc(info.st_mtime))


def audit(previous=None):
    state = read(STATE)
    task_book = HANDOFF / 'CODEX_TASK_BOOK_20261207.md'
    override = HANDOFF / 'USER_OVERRIDE_LOCAL_EXEC_20261207.json'
    task_map = {task['id']: task for task in state['tasks']}
    queue = read(CONTROLLER) if CONTROLLER.is_file() else {}
    gate = state['gates']['GATE_1']['status']
    problems, actions, rows = [], [], {}
    running = {task['id'] for task in state['tasks'] if task['status'] == 'RUNNING'}
    controllers = matching_processes('local_queue_controller.py', '--controller')
    watchdogs = matching_processes('watchdog_check.py', '--loop')
    if len(controllers) > 1 or len(watchdogs) > 1:
        problems.append('Multiple controller or watchdog processes')
    if gate == 'PENDING':
        if not watchdogs:
            repair = spawn('watchdog_check.py', ['--loop'], OUT / 'watchdog_recovery.log')
            actions.append(f'Started missing watchdog PID {repair.pid}')
        elif not controllers:
            inspect_queue()
            actions.append('Ran the existing watchdog to recover the missing controller')
        if controllers and queue.get('heartbeat_utc'):
            last_beat = datetime.fromisoformat(queue['heartbeat_utc']).timestamp()
            if time.time() - last_beat > 300:
                problems.append('Live controller heartbeat has not updated for five minutes')
    if running - {key for key, task in task_map.items() if task['wave'] <= 1}:
        problems.append('A task outside Wave 0–1 is marked RUNNING')

    for wp, task in task_map.items():
        if task['wave'] > 1:
            continue
        folder = (ROOT / task['output_dir']).resolve()
        if not folder.is_relative_to(OUT):
            problems.append(f'{wp} output is outside the authorized root')
            continue
        live = matching_processes('local_queue_controller.py', '--worker', wp)
        pids = [process.pid for process in live]
        if len(pids) > 1:
            problems.append(f'{wp} has duplicate worker processes: {pids}')
        record = dict(status=task['status'], worker_pids=pids)
        if wp in running:
            record['last_progress'] = latest_progress(folder)
            elapsed = None
            if record['last_progress']:
                elapsed = time.time() - datetime.fromisoformat(record['last_progress']['updated_utc']).timestamp()
            if not pids:
                problems.append(f'{wp} marked RUNNING without a live worker; queue reconciliation required')
            elif elapsed is not None and elapsed > INTERVAL:
                problems.append(f'{wp} has no recently modified output; inspect worker logs and resource pressure')
            admission = task.get('admission') or {}
            if admission and (admission['ram_percent'] >= 85 or admission['gpu_percent'] >= 90):
                problems.append(f'{wp} dispatch did not meet the local admission thresholds')
            for dependency in task['depends_on']:
                if task_map[dependency]['status'] not in TERMINAL:
                    problems.append(f'{wp} started before {dependency} reached a terminal condition')
        elif task['status'] in TERMINAL and task['status'] != 'FAILED_NEEDS_REVIEW':
            try:
                receipt = recorded_receipt(folder)
                if receipt is None or receipt[1]['state'] != task['status']:
                    problems.append(f'{wp} ledger and verified receipt disagree')
                else:
                    record['receipt_sha256'] = sha(receipt[0])
            except (OSError, ValueError, KeyError) as error:
                problems.append(f'{wp} receipt verification failed: {error}')
        elif task['status'] == 'FAILED_NEEDS_REVIEW':
            problems.append(f'{wp} requires review: {task.get("error_receipt") or task.get("verification_error")}')
        elif not (ROOT / task['script']).is_file():
            problems.append(f'{wp} has no executable entry point')
        rows[wp] = record

    snapshot = resources()
    changes = [wp for wp, row in rows.items() if row != (previous or {}).get('work_packages', {}).get(wp)]
    result = dict(checked_utc=now(), gate_status=gate, controller_pids=[p.pid for p in controllers],
                  watchdog_pids=[p.pid for p in watchdogs], controller_heartbeat=queue.get('heartbeat_utc'),
                  resources=snapshot, disk_free_bytes={drive: shutil.disk_usage(drive+':/').free for drive in ('C','G')},
                  admission_open=snapshot['ram_percent'] < 85 and snapshot['gpu_percent'] < 90,
                  task_book_sha256=sha(task_book), override_sha256=sha(override), work_packages=rows,
                  changed_work_packages=changes, problems=problems, recovery_actions=actions)
    if gate != 'PENDING':
        report = OUT / 'GATE_1_REPORT.md'
        if report.is_file():
            result['gate_report_sha256'] = sha(report)
        else:
            problems.append('Gate 1 report is missing')
        sync = OUT / 'GATE_1_GITHUB_SYNC.json'
        if sync.is_file():
            result['gate_sync'] = read(sync)
    return result


def check_and_record():
    previous_path = REPORTS / 'LATEST.json'
    previous = read(previous_path) if previous_path.exists() else None
    result = audit(previous)
    report = REPORTS / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + 'Z.json')
    write(report, result)
    write(previous_path, result)
    if not LOG.exists():
        append_line(LOG, '# 本机实验两小时核验\n')
    statuses = ', '.join(f'{wp}={entry["status"]}' for wp, entry in result['work_packages'].items())
    append_line(LOG, f'- {result["checked_utc"]} {statuses}。'
                f' GPU {result["resources"]["gpu_percent"]:.0f}%，RAM {result["resources"]["ram_percent"]:.1f}%。'
                f' 问题 {len(result["problems"])} 项，恢复操作 {len(result["recovery_actions"])} 项。'
                f' 回执 `{report.relative_to(OUT).as_posix()}`')
    return report, result


def loop():
    if len(matching_processes('two_hour_audit.py', '--loop')) != 1:
        raise RuntimeError('Expected a single two-hour audit process')
    registration = read(REGISTRATION) if REGISTRATION.is_file() else {}
    next_check = registration.get('next_due_epoch_seconds') or time.time()
    if registration.get('state') in {'GATE_1_REACHED', 'MIGRATED_TO_CODEX'}:
        return
    while True:
        gate = read(STATE)['gates']['GATE_1']['status']
        controller_status = read(CONTROLLER).get('state') if CONTROLLER.is_file() else None
        gate_closed = gate != 'PENDING' and controller_status == 'WAITING_GATE_1'
        if time.time() >= next_check or gate_closed:
            try:
                path, result = check_and_record()
            except (OSError, ValueError, KeyError) as error:
                append_line(LOG, f'- {now()} 巡检异常，60 秒后重试。{type(error).__name__} {error}')
                time.sleep(60)
                continue
            if not gate_closed:
                next_check += max(1, int((time.time()-next_check)//INTERVAL)+1)*INTERVAL
            write(REGISTRATION, dict(state='GATE_1_REACHED' if gate_closed else 'ACTIVE', pid=os.getpid(),
                  interval_seconds=INTERVAL, last_checked_utc=result['checked_utc'],
                  last_report=path.relative_to(ROOT).as_posix(), last_report_sha256=sha(path),
                  next_due_utc=None if gate_closed else utc(next_check),
                  next_due_epoch_seconds=None if gate_closed else next_check))
            if gate_closed:
                return
        time.sleep(min(60, max(1, next_check-time.time())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--loop', action='store_true')
    args = parser.parse_args()
    guard()
    if args.loop:
        loop()
    else:
        path, result = check_and_record()
        print(path, len(result['problems']), flush=True)
