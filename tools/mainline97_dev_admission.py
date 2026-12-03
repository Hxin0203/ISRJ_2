"""Recover legacy DEV helper admission returns without changing frozen workers or unrelated jobs."""
import argparse,os,subprocess,sys,time
from pathlib import Path
from paper2.io import read,now,ROOT
from tools.durable_io import atomic_json
from tools.server_gpu_admission import require_server_identity,query_resources,NoGpuAvailable
from tools.run_hybrid512_selected_suite import gpu_for_task
from tools import mainline97_archive as A
D=A.BASE/'dev_admission_recovery';TASK='dev_stages';finish=A.BASE/'receipts/dev_stages.json';MODULE='tools.mainline97_dev_admission'
def supervise():
    require_server_identity();D.mkdir(exist_ok=True);attempt=0
    while not finish.exists():
        rec=read(A.BASE/'QUEUE_STATUS.json')['tasks'][TASK]
        if rec.get('failures',0)<5 or rec['state']=='RUNNING':time.sleep(45);continue
        # Handoff only for the known helper: code 75 was turned into AssertionError by its caller.
        logs=list((A.BASE/'logs').glob('dev_stages_attempt*.log'));texts=[p.read_text(encoding='utf-8',errors='replace') for p in logs];other=[t for t in texts if 'Traceback' in t and 'NoGpuAvailable' not in t and ('assert D.worker' not in t or not t.strip().endswith('AssertionError'))];
        if other:atomic_json(D/'STATUS.json',dict(state='NEEDS_ATTENTION',reason='non-admission failure; no override',utc=now()));return
        if not rec.get('gpu'):raise RuntimeError('Missing frozen placement')
        resource=query_resources()
        try:gpu=gpu_for_task(resource,rec)
        except NoGpuAvailable:time.sleep(45);continue
        attempt+=1;env={**os.environ,'PYTHONUTF8':'1','CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':str(gpu['physical_gpu_index'])};path=D/f'attempt{attempt}_{time.time_ns()}.log';atomic_json(D/'STATUS.json',dict(state='DISPATCHED',task=TASK,device=gpu,resources=resource,utc=now()))
        with path.open('wb') as f:rc=subprocess.call([sys.executable,'-u','-m',MODULE,'--identity',A.MODULE,'--task',TASK],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if rc not in (0,75):atomic_json(D/'STATUS.json',dict(state='NEEDS_ATTENTION',exit_code=rc,utc=now()));return
        if not finish.exists():time.sleep(45)
    atomic_json(D/'STATUS.json',dict(state='COMPLETED_VERIFIED',actual_recovery_attempts=attempt,utc=now()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--controller',action='store_true');p.add_argument('--identity');p.add_argument('--task');args=p.parse_args()
    if args.controller:supervise()
    else:
        assert args.task==TASK and args.identity==A.MODULE
        from tools import hybrid_five_seed_review_inference as V
        original=V.worker
        def admitted(label):
            rc=original(label)
            if rc==75:raise NoGpuAvailable('DEV helper returned resource wait 75')
            return rc
        V.worker=admitted
        try:A.worker(TASK)
        except NoGpuAvailable:sys.exit(75)
