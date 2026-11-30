"""Persistent priority controller for the user's near-term submission experiments."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import psutil

from tools.durable_io import atomic_json
from tools.server_gpu_admission import NoGpuAvailable, query_resources, require_server_identity, select_gpu

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/submission_critical_20261128'
EVAL_BASE=BASE/'sparse_v2'
OLD=ROOT/'outputs/original_paper_replication_256_v1'
MODULE='tools.submission_critical_pipeline'
VARIANTS=('stage1_only','refiner_only','alpha_one','no_damage','no_pc','no_tail','no_aux',
          'leave_ISDRJ','leave_ISRRJ','leave_ISCRJ')


def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def jobs():
    tasks=[{'id':'prepare_widths','command':['tools.submission_critical_prepare'],'gpu':False,'deps':[],
            'receipt':'data/submission_critical_20261128/PREPARED.json'}]
    tasks.append({'id':'sparse_postprocessing','command':['tools.submission_critical_summary','--watch'],
                  'gpu':False,'deps':[],'daemon':True,
                  'receipt':'outputs/submission_critical_20261128/sparse_v2/FINAL_REVIEW_COMPLETE.json'})

    # Topic examples are small, fixed-condition evidence panels.
    for method, command, gpu in (
        ('Hybrid67','tools.submission_critical_eval',True),
        ('CVEDNet','tools.submission_cved_eval',True),
        ('Max-TF','tools.submission_critical_eval',False),
        ('GMM-OMP','tools.submission_critical_eval',False),
    ):
        tasks.append({'id':f'sparse_topics_{method}',
                      'command':[command,'--stage','topics','--method',method],
                      'gpu':gpu,'deps':[],
                      'receipt':f'outputs/submission_critical_20261128/sparse_v2/topics/{method}/DONE_0.json'})

    # All comparison models use the registered sparse SNR/JSR condition set.
    # Hybrid67's dense original-paper detection grid is supervised separately.
    for method in ('Hybrid67','CVEDNet','Max-TF','GMM-OMP','UNet17','UNetTail17'):
        command='tools.submission_cved_eval' if method=='CVEDNet' else 'tools.submission_critical_eval'
        gpu=method not in ('Max-TF','GMM-OMP')
        task_id=f'sparse_main_{method}'
        tasks.append({'id':task_id,
                      'command':[command,'--stage','main','--method',method],
                      'gpu':gpu,'deps':[],
                      'receipt':f'outputs/submission_critical_20261128/sparse_v2/main/{method}/DONE_0.json'})

    # Keep the full seed-17 model only as the matched reference for Hybrid
    # ablation effects. It has its own registration and is excluded from the
    # cross-model comparison table.
    tasks.append({'id':'ablation_reference_Hybrid17',
                  'command':['tools.submission_critical_eval','--stage','ablation_reference',
                             '--method','Hybrid17'],
                  'gpu':True,'deps':[],
                  'receipt':'outputs/submission_critical_20261128/sparse_v2/ablation_reference/Hybrid17/DONE_0.json'})

    tasks.append({'id':'reference_widths_Hybrid67',
                  'command':['tools.submission_critical_eval','--stage','reference_widths','--method','Hybrid67'],
                  'gpu':True,'deps':['prepare_widths'],
                  'receipt':'outputs/submission_critical_20261128/sparse_v2/reference_widths/Hybrid67/DONE_0.json'})

    # Comparison width/JSR metrics use the sparse SNR set.  They are separate
    # from Hybrid's original-paper-style width figure and remain resumable.
    for method in ('Hybrid67','CVEDNet','Max-TF','GMM-OMP','UNet17','UNetTail17'):
        command='tools.submission_cved_eval' if method=='CVEDNet' else 'tools.submission_critical_eval'
        gpu=method not in ('Max-TF','GMM-OMP')
        for shard in range(4):
            tasks.append({'id':f'sparse_widths_{method}_{shard}',
                          'command':[command,'--stage','comparison_widths','--method',method,
                                     '--shard',str(shard),'--shards','4'],
                          'gpu':gpu,'deps':['prepare_widths'],
                          'receipt':f'outputs/submission_critical_20261128/sparse_v2/comparison_widths/{method}/DONE_{shard}.json'})

    for variant in VARIANTS:
        tasks.append({'id':f'train_{variant}','command':['tools.submission_hybrid_train','--variant',variant],
                      'gpu':True,'deps':[],
                      'receipt':f'outputs/submission_critical_20261128/training/{variant}/seed_17/TRAINING_COMPLETE.json'})
        tasks.append({'id':f'eval_{variant}','command':['tools.submission_hybrid_evaluate','--variant',variant],
                      'gpu':True,'deps':[f'train_{variant}','ablation_reference_Hybrid17'],
                      'receipt':f'outputs/submission_critical_20261128/sparse_v2/ablations/{variant}/DONE.json'})

    def priority(task):
        name=task['id']
        if not task['gpu']: return (0,name)
        if name=='sparse_main_Hybrid67': return (1,0)
        if name.startswith('sparse_topics_'): return (2,tasks.index(task))
        if name.startswith('sparse_main_'): return (3,tasks.index(task))
        if name=='ablation_reference_Hybrid17': return (4,0)
        if name=='reference_widths_Hybrid67': return (4,0)
        if name=='train_stage1_only': return (4,0)
        if name=='train_refiner_only': return (4,1)
        if name.startswith('sparse_widths_'): return (6,tasks.index(task))
        if name.startswith('eval_'): return (7,tasks.index(task))
        if name.startswith('train_'): return (8,tasks.index(task))
        return (9,tasks.index(task))
    return sorted(tasks,key=priority)

def matches(command):
    found=[]
    for proc in psutil.process_iter(['pid','cmdline','create_time','name']):
        args=proc.info['cmdline'] or []
        if (proc.info['name'] or '').lower() not in ('python.exe','pythonw.exe'):continue
        if '-m' not in args:continue
        index=args.index('-m')
        if args[index+1:]==command:found.append({'pid':proc.pid,'create_time':proc.info['create_time']})
    return found


def keep_single_detection(state):
    command=['tools.original_replication_detection','worker','--seed','67']
    folder=ROOT/'outputs/original_paper_replication_256_v1/R5_detection/seed_67'
    status=read(folder/'WORKER_STATUS.json') if (folder/'WORKER_STATUS.json').exists() else {}
    live=matches(command)
    record=state.setdefault('detection_seed67',{})
    task_record=state.setdefault('tasks',{}).setdefault('grid_Hybrid67',{})
    record.update(status)
    record.update(processes=live,priority_target_cells=150)
    if status.get('completed_cells',0)>=150:
        for row in live:
            try:psutil.Process(row['pid']).terminate()
            except psutil.NoSuchProcess:pass
        state['detection_seed67']['state']='DENSE_GRID_COMPLETE'
        task_record.update(state='COMPLETED_VERIFIED', completed_cells=status.get('completed_cells',0),
                           completed_parent_chunks=status.get('completed_parent_chunks',0))
        return
    if live:
        record.update(state='RUNNING', processes=live, last_worker_observed_utc=now())
        task_record.update(state='RUNNING', processes=live, pid=live[0]['pid'],
                           last_worker_observed_utc=now())
        return
    resources=query_resources()
    if resources['memory']['utilization_percent']>=90:
        record.update(state='WAITING_MEMORY',resource_snapshot=resources)
        task_record.update(state='WAITING_MEMORY', resource_snapshot=resources)
        return
    previous=state.get('tasks',{}).get('grid_Hybrid67',{}).get('gpu')
    if previous:
        candidate=next((row for row in resources['gpus'] if row['gpu_uuid']==previous['gpu_uuid']),None)
        if candidate is None or candidate['utilization_percent']>=85:
            record.update(state='WAITING_FROZEN_GPU',resource_snapshot=resources,gpu=previous)
            task_record.update(state='WAITING_FROZEN_GPU', resource_snapshot=resources, gpu=previous)
            return
        gpu={**candidate,'host_memory':resources['memory']}
    else:
        try:
            gpu=select_gpu(resources['gpus'],resources['memory'])
        except NoGpuAvailable:
            record.update(state='WAITING_RESOURCES',resource_snapshot=resources)
            task_record.update(state='WAITING_RESOURCES', resource_snapshot=resources)
            return
        record['gpu']=gpu
    task_record['gpu']=gpu
    launch({'id':'grid_Hybrid67','command':command,'gpu':True},gpu,state)


def launch(task,gpu,state):
    env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1','CUDA_DEVICE_ORDER':'PCI_BUS_ID',
         'CUDA_VISIBLE_DEVICES':str(gpu['physical_gpu_index']) if gpu else ''}
    log=BASE/'logs'/f"{task['id']}.log";log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('a',encoding='utf-8') as handle:
        proc=subprocess.Popen([sys.executable,'-u','-m',*task['command']],cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
    record=state['tasks'].setdefault(task['id'],{})
    record.update(state='STARTING',pid=proc.pid,create_time=psutil.Process(proc.pid).create_time(),
                  attempts=record.get('attempts',0)+1,started_utc=now(),gpu=gpu)
    state.update(heartbeat_utc=now(),state='DISPATCHING')
    atomic_json(BASE/'QUEUE_STATUS.json',state)
    return proc


def resource_wait_record(task):
    command=task['command']
    if command[0]=='tools.submission_hybrid_train':
        path=BASE/'training'/command[-1]/'LAST_ERROR.json'
    elif command[0]=='tools.submission_hybrid_evaluate':
        path=EVAL_BASE/'ablations'/command[-1]/'LAST_ERROR.json'
    elif '--method' in command:
        stage=command[command.index('--stage')+1]
        method=command[command.index('--method')+1]
        shard=command[command.index('--shard')+1] if '--shard' in command else '0'
        path=EVAL_BASE/stage/method/f'ERROR_{shard}.json'
    else:return None
    if path.exists():
        error = read(path).get('error','')
        recoverable_memory = any(message in error for message in (
            'ArrayMemoryError', 'Unable to allocate', 'DefaultCPUAllocator: not enough memory'))
        if 'NoGpuAvailable' not in error and not recoverable_memory:
            return None
        target=BASE/'history'/f"{task['id']}_resource_wait_{time.time_ns()}.json"
        target.parent.mkdir(parents=True,exist_ok=True)
        path.rename(target)
        return str(target)
    return None


def main():
    require_server_identity();BASE.mkdir(parents=True,exist_ok=True)
    queue_path=BASE/'QUEUE_STATUS.json'
    state=read(queue_path) if queue_path.exists() else {'tasks':{},'created_utc':now()}
    state.update(controller_pid=os.getpid(),scope='single-seed submission-critical sparse-v2',
                 deferred={'Hybrid_other_four_seeds':'WAITING_USER_MESSAGE','CVEDNet_training':'WAITING_USER_MESSAGE',
                           'epoch512':'PAUSED','out_of_scope_comparator_grids_and_metrics':'WAITING_USER_MESSAGE',
                           'additional_Hybrid_grid_points_beyond_150':'WAITING_USER_MESSAGE',
                           'comparison_dense_grid':'ARCHIVED_PER_USER_SCOPE_UPDATE',
                           'legacy_comparator_and_width_runs':'ARCHIVED_PER_USER_SCOPE_UPDATE'})
    state.update(heartbeat_utc=now(),state='RECOVERING_REGISTERED_TASKS')
    atomic_json(queue_path,state)
    tasks=jobs();children={}
    # The dense Hybrid67 grid is supervised by keep_single_detection rather
    # than the ordinary task list, so retain its registration across restarts.
    active_ids={task['id'] for task in tasks} | {'grid_Hybrid67'}
    # The queue file survives scope revisions. Mark registrations from the
    # superseded dense-comparator plan as archived so they can never be
    # relaunched after a controller restart. Completed receipts remain on disk.
    for key, record in state.get('tasks', {}).items():
        if key not in active_ids and record.get('state') not in ('COMPLETED_VERIFIED','ARCHIVED_USER_SCOPE'):
            record.update(state='ARCHIVED_USER_SCOPE', archived_utc=now(),
                          archive_reason='superseded by user scope update: comparator metrics use sparse SNR/JSR set; only Hybrid67 keeps dense detection grid')
    while True:
        try:
            for key,proc in list(children.items()):
                code=proc.poll()
                if code is None:continue
                children.pop(key);record=state['tasks'][key]
                record.update(state='RETRY_PENDING',exit_code=code,retry_after_unix=time.time()+60)
                if code==75:record['attempts']=max(0,record.get('attempts',1)-1)
            keep_single_detection(state)
            for task in tasks:
                key=task['id'];record=state['tasks'].setdefault(key,{'state':'PENDING','attempts':0})
                receipt=ROOT/task['receipt']
                if receipt.exists():
                    record.update(state='COMPLETED_VERIFIED',receipt=str(receipt));continue
                live=matches(task['command'])
                if live:record.update(state='RUNNING',processes=live);continue
                wait=resource_wait_record(task)
                if wait:
                    record.update(state='WAITING_RESOURCES',last_resource_wait=wait,
                                  attempts=max(0,record.get('attempts',1)-1),retry_after_unix=time.time()+30)
                    continue
                if any(state['tasks'].get(dep,{}).get('state')!='COMPLETED_VERIFIED' for dep in task['deps']):
                    record['state']='WAITING_DEPENDENCIES';continue
                if record.get('attempts',0)>=3:record['state']='FAILED_RECOVERY_EXHAUSTED';continue
                if time.time()<record.get('retry_after_unix',0):continue
                resources=query_resources()
                if resources['memory']['utilization_percent']>=90:record['state']='WAITING_MEMORY';continue
                gpu=None
                if task['gpu']:
                    try:gpu=select_gpu(resources['gpus'],resources['memory'])
                    except NoGpuAvailable:record['state']='WAITING_RESOURCES';continue
                    preserve_gpu=bool(record.get('gpu'))
                    if (preserve_gpu and task['command'][0]=='tools.submission_critical_eval'
                            and record.get('exit_code')==75):
                        command=task['command']
                        stage=command[command.index('--stage')+1]
                        method=command[command.index('--method')+1]
                        shard=command[command.index('--shard')+1] if '--shard' in command else '0'
                        progress=EVAL_BASE/stage/method/f'STATUS_{shard}.json'
                        preserve_gpu=progress.exists()
                        if not preserve_gpu:
                            record['unadmitted_gpu_retry']={'previous_gpu':record['gpu'],
                                                           'at_utc':now(),'progress_path':str(progress)}
                    if preserve_gpu:
                        prior=record['gpu'];candidate=next(row for row in resources['gpus'] if row['gpu_uuid']==prior['gpu_uuid'])
                        if candidate['utilization_percent']>=85:record['state']='WAITING_FROZEN_GPU';continue
                        gpu={**candidate,'host_memory':resources['memory']}
                record['dispatch_resources']=resources
                proc=launch(task,gpu,state);children[key]=proc
                if task['gpu']:
                    began=time.monotonic()
                    while proc.poll() is None and time.monotonic()-began<60:
                        if task['command'][0]=='tools.submission_hybrid_train':
                            variant=task['command'][-1];ready=BASE/'training'/variant/'seed_17/CUDA_READY.json'
                            if ready.exists() and read(ready).get('pid') in [row['pid'] for row in matches(task['command'])]:break
                        elif '--stage' in task['command']:
                            stage=task['command'][task['command'].index('--stage')+1]
                            method=task['command'][task['command'].index('--method')+1]
                            if any((EVAL_BASE/stage/method).glob('STATUS_*.json')):break
                        elif task['command'][0]=='tools.submission_hybrid_evaluate':
                            ready=EVAL_BASE/'ablations'/task['command'][-1]/'STATUS.json'
                            if ready.exists():break
                        time.sleep(2)
            state.update(heartbeat_utc=now(),state='RUNNING')
            if (all(state['tasks'][task['id']]['state']=='COMPLETED_VERIFIED' for task in tasks if not task.get('daemon'))
                    and state['detection_seed67'].get('completed_cells',0)>=150):
                state['state']='CORE_COMPUTE_COMPLETE_FIGURE_REVIEW_PENDING'
            atomic_json(queue_path,state)
            error_path=BASE/'CONTROLLER_LAST_ERROR.json'
            if error_path.exists():
                target=BASE/'history'/f'controller_recovered_{time.time_ns()}.json'
                target.parent.mkdir(parents=True,exist_ok=True)
                error_path.rename(target)
        except Exception:
            atomic_json(BASE/'CONTROLLER_LAST_ERROR.json',{'at_utc':now(),'error':traceback.format_exc()})
        time.sleep(15)


if __name__=='__main__':main()
