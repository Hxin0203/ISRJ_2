"""Persistent successor: wait for all512/DEV, freeze one seed, repeat registered tests."""
from __future__ import annotations
import os
import subprocess
import sys
import time
import psutil
from paper2.io import now, read
from tools.durable_io import atomic_json
from tools.stable_hash import sha
from tools.continuation_priority_policy import process_roots
from tools.server_gpu_admission import require_server_identity, query_resources, select_gpu, NoGpuAvailable
from tools.hybrid512_selected_suite import BASE, ROOT, tasks, register, verify_protocol, readiness

MODULE='tools.hybrid512_selected_suite'


def active(task_id):
    rows=[]
    for process in psutil.process_iter(['pid','ppid','name','cmdline','create_time']):
        info=process.info;args=info['cmdline'] or []
        if (info['name'] or '').lower() not in ('python.exe','pythonw.exe'):continue
        if MODULE not in args or '--task' not in args:continue
        index=args.index('--task')
        if args[index+1:index+2]==[task_id]:rows.append({k:info[k] for k in ('pid','ppid','create_time')})
    return process_roots(rows)


def gpu_for_task(resources, record):
    if not record.get('gpu'):return select_gpu(resources['gpus'],resources['memory'])
    if resources['memory']['utilization_percent']>=90:raise NoGpuAvailable('RAM at or above90%')
    gpu=next((g for g in resources['gpus'] if g['gpu_uuid']==record['gpu']['gpu_uuid']),None)
    if gpu is None:raise RuntimeError('Frozen device missing')
    if gpu['utilization_percent']>=85:raise NoGpuAvailable('Frozen GPU at or above85%')
    return gpu


def receipt_valid(task, record):
    path=BASE/task['receipt']
    if not path.exists():return False
    data=read(path)
    if data.get('state') not in ('COMPLETED_VERIFIED','COMPLETED_COMPUTATION_AWAITING_VISUAL_REVIEW'):
        raise RuntimeError('Unrecognized completion receipt')
    if task['id']=='calibrate' and data['row_sha256']!=sha(BASE/'calibration/ROW.json'):
        raise RuntimeError('Calibration result changed')
    if task['id']=='select' and data['protocol_sha256']!=sha(BASE/'PROTOCOL.json'):
        raise RuntimeError('Selection belongs to another protocol')
    digest=sha(path)
    if record.get('receipt_sha256') and record['receipt_sha256']!=digest:
        raise RuntimeError('Completed task receipt changed')
    record.update(state='COMPLETED_VERIFIED',receipt_sha256=digest)
    return True


def run():
    require_server_identity();register()
    path=BASE/'QUEUE_STATUS.json'
    state=read(path) if path.exists() else {'tasks':{t['id']:{'state':'WAIT_DEPENDENCY','attempts':0,'failures':0} for t in tasks()}}
    while True:
        try:
            verify_protocol()
            missing=readiness();state['missing_predecessors']=missing
            if missing:
                state['state']='WAIT_ALL_EIGHT_512_AND_DEV'
            else:
                from tools.run_recovp_hybrid_continue512_after_submission import primary_gpu_barrier
                priority=primary_gpu_barrier();state['primary_priority']=priority
                for task in tasks():
                    key=task['id'];record=state['tasks'][key]
                    if receipt_valid(task,record):continue
                    live=active(key)
                    if live:
                        record.update(state='RUNNING' if len(live)==1 else 'NEEDS_ATTENTION',processes=live)
                        continue
                    if record['state'] in ('RUNNING','STARTING'):
                        log=open(record['log'],encoding='utf-8',errors='replace').read()[-5000:]
                        resource='NoGpuAvailable' in log
                        if not resource:record['failures']+=1
                        record.update(state='RETRY_WAIT',retry_after=time.time()+120,resource_wait=resource)
                    if record['failures']>=5:record['state']='NEEDS_ATTENTION';continue
                    if any(state['tasks'][dep]['state']!='COMPLETED_VERIFIED' for dep in task['deps']):
                        record['state']='WAIT_DEPENDENCY';continue
                    if time.time()<record.get('retry_after',0):continue
                    if task['gpu'] and not priority['ready']:
                        record['state']='WAIT_SUBMISSION_PRIORITY';continue
                    resources=query_resources();record['resources']=resources
                    if resources['memory']['utilization_percent']>=90:
                        record['state']='WAIT_RESOURCES';continue
                    if task['gpu']:
                        try:record['gpu']=gpu_for_task(resources,record)
                        except NoGpuAvailable:record['state']='WAIT_RESOURCES';continue
                    log=BASE/'logs'/f'{key}_attempt{record["attempts"]+1}.log';log.parent.mkdir(parents=True,exist_ok=True)
                    record.update(state='STARTING',attempts=record['attempts']+1,log=str(log),started_utc=now())
                    # Worker reads this persisted device identity before inference.
                    atomic_json(path,state)
                    env={**os.environ,'PYTHONUTF8':'1','CUDA_DEVICE_ORDER':'PCI_BUS_ID',
                         'CUDA_VISIBLE_DEVICES':str(record['gpu']['physical_gpu_index']) if task['gpu'] else ''}
                    with log.open('ab',buffering=0) as stream:
                        proc=subprocess.Popen([sys.executable,'-u','-m',MODULE,'--task',key],cwd=ROOT,env=env,
                             stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    record.update(state='RUNNING',pid=proc.pid,create_time=psutil.Process(proc.pid).create_time())
                    break  # next pass rechecks all resources; no concurrency cap
                state['state']='COMPLETE' if all(r['state']=='COMPLETED_VERIFIED' for r in state['tasks'].values()) else 'MONITORING'
            if state.get('last_error'):state.setdefault('recovered_errors',[]).append(state.pop('last_error'))
        except Exception as exc:
            state.update(state='VALIDATION_ERROR',last_error={'type':type(exc).__name__,'message':str(exc),'utc':now()})
        state.update(controller_pid=os.getpid(),updated_utc=now())
        atomic_json(path,state)
        if state['state']=='COMPLETE':return
        time.sleep(60)


if __name__=='__main__':run()
