from __future__ import annotations

import argparse
import importlib
import os
import platform
import subprocess
import sys
import time
import traceback

import psutil

from common import (CODE, GPU_LABEL, GPU_UUID, HANDOFF, OUT, ROOT, STATE, USER_PAUSE, append_line,
                    git_head, guard, now, paths_sha, read, replace, resources, sha, write)

CONTROLLER = OUT / 'QUEUE_STATUS.json'
TERMINAL = {'COMPLETED_VERIFIED', 'PARTIAL_VERIFIED', 'DEFERRED_FOR_USER', 'FAILED_NEEDS_REVIEW'}


def task_dir(task):
    path = (ROOT / task['output_dir']).resolve()
    if not path.is_relative_to(OUT) or path == OUT:
        raise ValueError('Invalid task output directory')
    path.mkdir(parents=True, exist_ok=True)
    return path


def matching_processes(filename, *arguments):
    found = []
    for process in psutil.process_iter(['cmdline', 'create_time', 'ppid']):
        try:
            command = process.info['cmdline'] or []
            if any(os.path.normcase(value) == os.path.normcase(str(CODE / filename)) for value in command):
                if all(argument in command for argument in arguments):
                    found.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    launchers = {process.info['ppid'] for process in found}
    return [process for process in found if process.pid not in launchers]


def spawn(filename, arguments, logfile, env=None):
    with logfile.open('ab') as log:
        return subprocess.Popen([sys.executable, '-B', str(CODE / filename), *arguments], cwd=ROOT,
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                                creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)


def recorded_receipt(folder):
    for name in ('DONE.json', 'PARTIAL.json', 'DEFERRED.json'):
        path = folder / name
        if path.is_file():
            report = read(path)
            if any(sha(ROOT / file) != digest for file, digest in report['output_sha256'].items()):
                raise ValueError(f'Output SHA mismatch in {path}')
            return path, report
    return None


def worker(wp, pulse_batch, attempt):
    guard()
    task = next(t for t in read(STATE)['tasks'] if t['id'] == wp)
    folder = task_dir(task)
    started_utc, start = now(), time.perf_counter()
    try:
        module_name = (ROOT / task['script']).stem
        result = importlib.import_module(module_name).run(folder, pulse_batch)
        skipped = result.get('skipped', {})
        if not result['files']:
            state, filename = 'DEFERRED_FOR_USER', 'DEFERRED.json'
        elif skipped or not all(result['checks'].values()):
            state, filename = 'PARTIAL_VERIFIED', 'PARTIAL.json'
        else:
            state, filename = 'COMPLETED_VERIFIED', 'DONE.json'
        report = dict(wp_id=wp, state=state, host=platform.node(), gpu_name=GPU_LABEL, gpu_uuid=GPU_UUID,
                      started_utc=started_utc, completed_utc=now(), elapsed_seconds=time.perf_counter() - start,
                      git_head=git_head(), source_sha256=paths_sha([CODE / (module_name + '.py'), CODE / 'common.py',
                                                                   *result.get('sources', [])]),
                      input_sha256=result['inputs'], output_sha256=paths_sha(result['files']),
                      key_metrics=result['metrics'], acceptance_checks=result['checks'], deferred_subitems=skipped)
        write(folder / filename, report)
        print(wp, state, flush=True)
    except Exception as error:
        oom = isinstance(error, MemoryError) or 'out of memory' in str(error).casefold()
        try:
            snapshot = resources()
        except (OSError, ValueError, subprocess.SubprocessError):
            snapshot = None
        write(folder / f'ERROR_{attempt}.json', dict(wp_id=wp, recorded_utc=now(), attempted_pulse_batch=pulse_batch,
              oom=oom, resources=snapshot, traceback=traceback.format_exc()))
        raise


def transition(state, task, status, **details):
    task.update(status=status, **details)
    state['updated_utc'] = now()
    write(STATE, state)
    append_line(HANDOFF / 'PROGRESS_LOG.md', f'- {now()} `{task["id"]}` `{status}`')


def gate_report(state, tasks):
    lines = ['# Gate 1 | 本机补充实验', '',
             '本批评测使用本机 RTX 4060。后续训练等待用户确认。', '',
             '| 工作包 | 状态 | 回执 |', '|---|---|---|']
    for task in tasks:
        receipt = task.get('result_receipt', '')
        if receipt:
            receipt = f'`{receipt.removeprefix("outputs/rev_supp_local_20261207/")}`'
        lines.append(f'| {task["id"]} | {task["status"]} | {receipt} |')
    for wp, artifact in (('WP-23', 'SOLVER_SUMMARY.json'), ('WP-08', 'K_SUMMARY.json'), ('WP-09', 'E10_SUMMARY.json')):
        task = next(t for t in tasks if t['id'] == wp)
        path = task_dir(task) / artifact
        if path.is_file():
            metrics = read(path).get('gate_summary_zh', [])
            lines.extend(['', f'## {wp}', '', *metrics])
    lines.extend(['', '## WP-17', '', '欺骗干扰变体的复现子项已延期，本轮无对应实测读数。', ''])
    replace(OUT / 'GATE_1_REPORT.md', lambda file: file.write('\n'.join(lines)))
    state['gates']['GATE_1'].update(status='WAITING_USER_CONFIRMATION', report='outputs/rev_supp_local_20261207/GATE_1_REPORT.md')
    write(STATE, state)
    append_line(HANDOFF / 'PROGRESS_LOG.md', f'- {now()} `GATE_1` `WAITING_USER_CONFIRMATION`')


def controller():
    guard()
    if len(matching_processes('local_queue_controller.py', '--controller')) != 1:
        raise RuntimeError('Expected one controller process')
    while True:
        state = read(STATE)
        tasks = [task for task in state['tasks'] if task['wave'] <= 1]
        for task in tasks:
            if task['status'] in TERMINAL and task['status'] != 'PARTIAL_VERIFIED':
                continue
            folder = task_dir(task)
            if task['status'] == 'PARTIAL_VERIFIED' and not (folder / 'DONE.json').is_file():
                continue
            active = matching_processes('local_queue_controller.py', '--worker', task['id'])
            if active:
                alive = active[0]
                if task['status'] != 'RUNNING' or task.get('pid') != alive.pid:
                    command = alive.cmdline()
                    offset = command.index('--worker')
                    transition(state, task, 'RUNNING', pid=alive.pid, pulse_batch=int(command[offset+2]),
                               attempt=int(command[offset+3]), recovered_utc=now())
                continue
            try:
                result = recorded_receipt(folder)
            except (OSError, KeyError, ValueError) as error:
                transition(state, task, 'FAILED_NEEDS_REVIEW', completed_utc=now(), verification_error=str(error))
                continue
            if result:
                path, report = result
                transition(state, task, report['state'], result_receipt=path.relative_to(ROOT).as_posix(),
                           completed_utc=report['completed_utc'], key_metrics=report['key_metrics'],
                           deferred_subitems={name: {'status': 'DEFERRED_FOR_USER', 'reason': reason}
                                              for name, reason in report['deferred_subitems'].items()})
            elif task['status'] == 'RUNNING':
                attempt = task['attempt']
                error_file = folder / f'ERROR_{attempt}.json'
                error = read(error_file) if error_file.is_file() else {}
                if attempt < 3 and (not error or error['oom']):
                    transition(state, task, 'RETRY_PENDING', retry_after=time.time() + 30 * attempt,
                               pulse_batch=max(4, task['pulse_batch'] // 2))
                else:
                    transition(state, task, 'FAILED_NEEDS_REVIEW', completed_utc=now(),
                               error_receipt=error_file.relative_to(ROOT).as_posix() if error else None)
        if all(task['status'] in TERMINAL for task in tasks):
            if state['gates']['GATE_1']['status'] == 'PENDING':
                gate_report(state, tasks)
            from gate_delivery import deliver

            deliver()
            write(CONTROLLER, dict(state='WAITING_GATE_1', pid=os.getpid(), heartbeat_utc=now()))
            return
        try:
            snapshot = resources()
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            write(CONTROLLER, dict(state='RESOURCE_PROBE_RETRY', pid=os.getpid(), heartbeat_utc=now(), error=str(error)))
            time.sleep(20)
            continue
        write(CONTROLLER, dict(state='ACTIVE', pid=os.getpid(), heartbeat_utc=now(), resources=snapshot,
                              active=[t['id'] for t in tasks if t['status'] == 'RUNNING']))
        if snapshot['ram_percent'] < 85 and snapshot['gpu_percent'] < 90:
            status = {task['id']: task['status'] for task in tasks}
            early = [task for task in tasks if task['id'] in ('WP-00', 'WP-23') and task['status'] not in TERMINAL]
            candidates = early[:1] if early else tasks
            for task in sorted(candidates, key=lambda value: value['priority']):
                if task['status'] not in ('PENDING', 'RETRY_PENDING') or time.time() < task.get('retry_after', 0):
                    continue
                if any(status.get(dep) not in TERMINAL for dep in task['depends_on']):
                    continue
                if not (ROOT / task['script']).is_file() or matching_processes('local_queue_controller.py', '--worker', task['id']):
                    continue
                folder = task_dir(task)
                attempt = task.get('attempt', 0) + 1
                batch = task.get('pulse_batch', 48)
                child = spawn('local_queue_controller.py', ['--worker', task['id'], str(batch), str(attempt)],
                              folder / f'worker_{attempt}.log')
                transition(state, task, 'RUNNING', attempt=attempt, pid=child.pid, pulse_batch=batch,
                           started_utc=now(), admission=snapshot)
                break
        time.sleep(20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--controller', action='store_true')
    parser.add_argument('--worker', nargs=3, metavar=('WP', 'PULSES', 'ATTEMPT'))
    parser.add_argument('--register-wave2a', action='store_true')
    parser.add_argument('--wave2a', action='store_true')
    parser.add_argument('--wave2a-worker', nargs=3, metavar=('JOB', 'MICRO', 'ATTEMPT'))
    arguments = parser.parse_args()
    if USER_PAUSE.exists():
        parser.exit(1, f'Local queue paused by user: {USER_PAUSE}\n')
    if arguments.register_wave2a:
        from wave2a_plan import register

        guard()
        result=register()
        print(f'Wave 2A registered: {len(result["jobs"])} jobs',flush=True)
    elif arguments.wave2a:
        from wave2a_queue import controller as controller_2a

        controller_2a()
    elif arguments.wave2a_worker:
        from wave2a_queue import run_worker

        job,micro,attempt=arguments.wave2a_worker
        run_worker(job,int(micro),int(attempt))
    elif arguments.worker:
        name, batch, attempt = arguments.worker
        worker(name, int(batch), int(attempt))
    elif arguments.controller:
        controller()
