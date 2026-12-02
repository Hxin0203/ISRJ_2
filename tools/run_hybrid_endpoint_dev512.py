"""Persistent bounded successor queue for the eight authorized 512 endpoints."""
from __future__ import annotations
import os
import subprocess
import sys
import time
from pathlib import Path
import psutil
from paper2.io import ROOT, now, read
from tools.stable_hash import sha
from tools.durable_io import atomic_json
from tools.continuation_priority_policy import process_roots
from tools.server_gpu_admission import require_server_identity, query_resources, select_gpu, NoGpuAvailable
from tools.hybrid_endpoint_dev512 import BASE, SEEDS, sources
from tools.run_recovp_hybrid_continue512_after_submission import primary_gpu_barrier

MODULE='tools.hybrid_endpoint_dev512'


def live(seed):
    rows=[]
    for p in psutil.process_iter(['pid','ppid','name','cmdline','create_time']):
        args=p.info['cmdline'] or []
        if (p.info['name'] or '').lower() not in ('python.exe','pythonw.exe'):continue
        if MODULE not in args or '--seed' not in args:continue
        idx=args.index('--seed')
        if args[idx+1:idx+2]==[str(seed)]:rows.append({k:p.info[k] for k in ('pid','ppid','create_time')})
    return process_roots(rows)


def register():
    record={'scope':'Eight existing seeds; paired256/512 fixed DEV256 only', 'seeds':list(SEEDS),
            'epochs':[256,512], 'parents':256,'no_training':True,'data':'data/paper2_1103/dev.npz',
            'data_sha256':sha(ROOT/'data/paper2_1103/dev.npz'),'sources':sources(),
            'priority':'Ready submission GPU jobs first; existing training preserved; GPU<85%, RAM<90% before each dispatch.',
            'threshold_policy':'Unchanged radar_eval.ca_cfar nominal CFAR; report actual Pfa. No threshold fitting.',
            'statistics':'Paired physical-parent resampling, 3 mechanisms grouped; DEV only.',
            'created_utc':now()}
    path=BASE/'PROTOCOL.json'
    if path.exists():
        old=read(path)
        assert {k:v for k,v in old.items() if k!='created_utc'}=={k:v for k,v in record.items() if k!='created_utc'}
        return old
    atomic_json(path,record);return record


def run():
    require_server_identity();BASE.mkdir(parents=True,exist_ok=True)
    protocol=register()
    path=BASE/'QUEUE_STATUS.json'
    state=read(path) if path.exists() else {'tasks':{str(s):{'state':'WAIT_DEPENDENCY','attempts':0,'failures':0} for s in SEEDS}}
    while True:
        try:
            assert protocol['sources']==sources(), 'Frozen evaluation source changed'
            priority=primary_gpu_barrier();state['priority']=priority
            for seed in SEEDS:
                task=state['tasks'][str(seed)];folder=BASE/f'seed_{seed}'
                done_path=folder/'DONE.json'
                if done_path.exists():
                    done=read(done_path)
                    assert done['protocol_sha256']==sha(BASE/'PROTOCOL.json')
                    assert done['seed']==seed and done['physical_parents']==256
                    assert done['result_sha256']==sha(folder/'RESULT.json')
                    task['state']='COMPLETED_VERIFIED';continue
                active=live(seed)
                if active:
                    task.update(state='RUNNING' if len(active)==1 else 'NEEDS_ATTENTION',processes=active)
                    continue
                if task['state']=='RUNNING':
                    log=Path(task['log']).read_text(encoding='utf-8',errors='replace')[-6000:]
                    resource=('at or above 85 percent' in log or 'at or above 90 percent' in log)
                    if not resource:task['failures']+=1
                    task.update(state='RETRY_WAIT',retry_after=time.time()+120,resource_wait=resource)
                if task['failures']>=5:
                    task['state']='NEEDS_ATTENTION';continue
                complete=ROOT/f'outputs/recovp_hybrid_512_seed{seed}/seed_{seed}/TRAINING_COMPLETE.json'
                if not complete.exists():task['state']='WAIT_DEPENDENCY';continue
                if time.time()<task.get('retry_after',0):continue
                if not priority['ready']:task['state']='WAIT_SUBMISSION_PRIORITY';continue
                # No single-job cap or device reservation. Requery every dispatch.
                resources=query_resources()
                try:gpu=select_gpu(resources['gpus'],resources['memory'])
                except NoGpuAvailable:
                    task.update(state='WAIT_RESOURCES',resources=resources);continue
                folder.mkdir(parents=True,exist_ok=True)
                log=folder/f'attempt_{task["attempts"]+1}.log'
                command=[sys.executable,'-u','-m',MODULE,'--seed',str(seed)]
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu['physical_gpu_index']),
                     'CUDA_DEVICE_ORDER':'PCI_BUS_ID','PYTHONUTF8':'1'}
                with log.open('ab',buffering=0) as f:
                    p=subprocess.Popen(command,cwd=str(ROOT),env=env,stdin=subprocess.DEVNULL,stdout=f,
                                       stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                task.update(state='RUNNING',attempts=task['attempts']+1,pid=p.pid,
                            create_time=psutil.Process(p.pid).create_time(),gpu=gpu['physical_gpu_index'],
                            resources=resources,log=str(log),started_utc=now())
                # Persist before another pass can dispatch.
                break
            state['state']='COMPLETE' if all(t['state']=='COMPLETED_VERIFIED' for t in state['tasks'].values()) else 'MONITORING'
            if state.get('last_error'):
                state.setdefault('recovered_errors',[]).append(state.pop('last_error'))
        except Exception as exc:
            state.update(state='VALIDATION_ERROR',last_error={'utc':now(),'type':type(exc).__name__,'message':str(exc)})
        state.update(updated_utc=now(),controller_pid=os.getpid())
        atomic_json(path,state)
        if state['state']=='COMPLETE':return
        time.sleep(30)


if __name__=='__main__':run()
