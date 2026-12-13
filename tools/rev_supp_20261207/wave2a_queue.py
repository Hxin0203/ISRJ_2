from __future__ import annotations

import os
import shutil
import subprocess
import time
import traceback

from common import (CODE, GPU_UUID, HANDOFF, OUT, ROOT, SERVER_GPUS, SERVER_MODE, STATE, USER_PAUSE,
                    append_line, guard, now, read, resources, sha, write)
from wave2a_plan import FOLDER, PACKAGES, PERMIT, QUEUE, REGISTRY, STATE2A

FINISHED={'COMPLETED_VERIFIED','FAILED_NEEDS_REVIEW','DEPENDENCY_FAILED'}
BRANCH='codex/hybrid-seed17-pipeline-20261125'
GATE_SYNC=FOLDER/'GATE_2A_PAPER2_SYNC.json'
WATCHDOG_LOG=OUT/'WATCHDOG_LOG.md'
WP10_HOLD=FOLDER/'WP10_TRAINING_HOLD.json'
OTHER_PACKAGES=frozenset(PACKAGES)-{'WP-10'}


def synced(path):
    accepted={'REMOTE_VERIFIED', 'SERVER_READY_FOR_PAPER2'} if SERVER_MODE else {'REMOTE_VERIFIED'}
    return path.is_file() and read(path).get('state') in accepted


def job_dir(job):
    path=FOLDER/'jobs'/job['id']
    path.mkdir(parents=True,exist_ok=True)
    return path


def job_done(job):
    folder=job_dir(job)
    filename={'train':'TRAINING_DONE.json','eval':'EVAL_DONE.json','select':'DEV_DONE.json'}[job['kind']]
    path=folder/filename
    if not path.is_file():
        return None
    result=read(path)
    if result['state']!='COMPLETED_VERIFIED' or result['job']!=job:
        raise ValueError(f'{job["id"]} finished receipt identity differs')
    for name,digest in result.get('output_sha256',{}).items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f'{job["id"]} final artifact differs: {name}')
    return path,result


def run_worker(job_id,micro,attempt):
    guard()
    if SERVER_MODE and (GPU_UUID not in SERVER_GPUS or read(STATE2A)[job_id].get('gpu_uuid')!=GPU_UUID):
        raise RuntimeError('Worker GPU does not match the recorded server binding')
    registry=read(REGISTRY)
    if sha(PERMIT)!=registry['decision_sha256']:
        raise ValueError('Wave 2A decision changed')
    if read(STATE)['gates']['GATE_2A']['status']!='PENDING':
        raise RuntimeError('The Wave 2A dispatch gate is closed')
    job=next(j for j in registry['jobs'] if j['id']==job_id)
    if job['wp'] in held_packages(read(WP10_HOLD) if SERVER_MODE and WP10_HOLD.is_file() else None):
        return
    folder=job_dir(job)
    try:
        if job['kind']=='train':
            from wave2a_training import learn

            learn(job,folder,micro)
        elif job['kind']=='eval':
            from wave2a_eval import evaluate

            evaluate(job,folder,micro)
        else:
            from wave2a_classical import select

            select(job,folder)
    except Exception as error:
        message=str(error).lower()
        oom=isinstance(error,MemoryError) or 'out of memory' in message
        cuda_busy='cuda error: cuda-capable device(s) is/are busy or unavailable' in message
        try:
            sample=resources()
        except Exception:
            sample=None
        recovery=sorted((folder/'recovery').glob('epoch_*'))
        record=dict(id=job_id,attempt=attempt,oom=oom,
                    retryable=oom or cuda_busy or isinstance(error,(OSError,subprocess.SubprocessError)),
                    recorded_utc=now(),traceback=traceback.format_exc(),resources=sample,
                    saved_epoch=recovery[-1].name if recovery else None,
                    recovery_receipt_sha256=sha(recovery[-1]/'CHECKPOINT.json') if recovery else None)
        write(folder/f'ERROR_{attempt}.json',record)
        raise


def live_jobs():
    from local_queue_controller import matching_processes

    found={}
    for process in matching_processes('local_queue_controller.py','--wave2a-worker'):
        try:
            command=process.cmdline()
        except Exception:
            continue
        i=command.index('--wave2a-worker')
        job,micro,attempt=command[i+1:i+4]
        if job in found:
            raise RuntimeError(f'Duplicate worker for {job}')
        found[job]=dict(pid=process.pid,micro=int(micro),attempt=int(attempt))
    return found


def persist(journal,entry,state,**fields):
    entry.update(status=state,updated_utc=now(),**fields)
    write(STATE2A,journal)


def reconcile(jobs,journal,live,held=frozenset()):
    for key,job in jobs.items():
        item=journal[key]
        if key in live:
            if item['status']!='RUNNING' or item.get('pid')!=live[key]['pid']:
                persist(journal,item,'RUNNING',**live[key],recovered_utc=now())
            continue
        if item['status'] in FINISHED:
            continue
        try:
            result=job_done(job)
        except (OSError,ValueError,KeyError) as error:
            persist(journal,item,'FAILED_NEEDS_REVIEW',reason=str(error))
            continue
        if result:
            path,record=result
            persist(journal,item,'COMPLETED_VERIFIED',receipt=path.relative_to(ROOT).as_posix(),
                    receipt_sha256=sha(path),completed_utc=record['completed_utc'])
        elif item['status']=='PAUSED_BY_USER' and job['wp'] not in held:
            persist(journal,item,'RETRY_PENDING',retry_after=0)
        elif item['status']=='RUNNING' and job['wp'] not in held:
            attempt=item['attempt']
            failure=job_dir(job)/f'ERROR_{attempt}.json'
            data=read(failure) if failure.is_file() else {}
            if attempt<5 and (not data or data['retryable']):
                batch=max(1,item['micro']//2) if data.get('oom') else item['micro']
                persist(journal,item,'RETRY_PENDING',micro=batch,retry_after=time.time()+min(300,30*attempt),
                        error_receipt=failure.relative_to(ROOT).as_posix() if data else None)
            else:
                persist(journal,item,'FAILED_NEEDS_REVIEW',error_receipt=failure.relative_to(ROOT).as_posix() if data else None)


def held_packages(order):
    return OTHER_PACKAGES if order and order['state'] in {'PAUSING','PAUSED_BY_USER'} else frozenset()


def verified_recovery(job, epoch=None):
    recovery=job_dir(job)/'recovery'
    paths=sorted(recovery.glob('epoch_*/CHECKPOINT.json')) if epoch is None else [recovery/f'epoch_{epoch:03d}'/'CHECKPOINT.json']
    if not paths:
        return None
    path=paths[-1]
    receipt=read(path)
    if (receipt['state']!='CHECKPOINT_VERIFIED' or receipt['identity']['job']!=job
            or path.parent.name!=f'epoch_{receipt["epoch"]:03d}'
            or receipt['sha256']!=sha(path.with_name('checkpoint.pt'))):
        raise ValueError(f'Recovery identity differs for {job["id"]}: {path}')
    return dict(epoch=receipt['epoch'],checkpoint_sha256=receipt['sha256'],receipt=path.relative_to(ROOT).as_posix())


def apply_wp10_hold(order,jobs,journal,active,tasks):
    from local_queue_controller import matching_processes
    import psutil

    if order['state']=='ARMED':
        training=[j for j in jobs.values() if j['wp']=='WP-10' and j['kind']=='train']
        if not training or not all(journal[j['id']]['status']=='COMPLETED_VERIFIED' for j in training):
            return active
        trigger={}
        for job in training:
            path,done=job_done(job)
            recovery=verified_recovery(job,job['epochs'])
            if done['checkpoint_sha256']!=recovery['checkpoint_sha256']:
                raise ValueError(f'Final training receipt differs for {job["id"]}')
            trigger[job['id']]=dict(**recovery,training_done_sha256=sha(path))
        order.update(state='PAUSING',trigger_verified_utc=now(),training_verified=trigger,stopping={})
        write(WP10_HOLD,order)

    held=held_packages(order)
    if not held:
        return active
    targets={key:row for key,row in active.items() if jobs[key]['wp'] in held}
    if targets:
        order['stopping'].update({key:row['pid'] for key,row in targets.items()})
        order['state']='PAUSING'
        write(WP10_HOLD,order)
        for worker in matching_processes('local_queue_controller.py','--wave2a-worker'):
            try:
                args=worker.cmdline()
                key=args[args.index('--wave2a-worker')+1]
                if key in targets and targets[key]['pid']==worker.pid:
                    worker.terminate()
            except psutil.NoSuchProcess:
                continue
        active=live_jobs()
        reconcile(jobs,journal,active,held)

    changed=False
    saved=order.setdefault('paused_workers',{})
    for key,job in jobs.items():
        item=journal[key]
        if job['wp'] not in held or key in active or item['status'] in FINISHED|{'PAUSED_BY_USER'}:
            continue
        if item['status']=='RUNNING':
            point=verified_recovery(job) if job['kind']=='train' else None
            saved[key]=dict(last_pid=item.get('pid'),gpu_uuid=item.get('gpu_uuid'),recovery=point)
        item.update(status='PAUSED_BY_USER',paused_utc=now(),paused_from=item['status'],pid=None,
                    pause_receipt=WP10_HOLD.relative_to(ROOT).as_posix())
        changed=True
    if changed:
        write(WP10_HOLD,order)
        write(STATE2A,journal)
    if order['state']=='PAUSING' and not any(jobs[key]['wp'] in held for key in active):
        for task in tasks['tasks']:
            if task['id'] in held and task['status'] not in FINISHED|{'PARTIAL_VERIFIED'}:
                task.update(status='PAUSED_BY_USER',paused_utc=now(),pause_receipt=WP10_HOLD.relative_to(ROOT).as_posix())
        write(STATE,tasks)
        order.update(state='PAUSED_BY_USER',applied_utc=now(),
                     paused_job_count=sum(item['status']=='PAUSED_BY_USER' for key,item in journal.items() if jobs[key]['wp'] in held))
        write(WP10_HOLD,order)
        append_line(HANDOFF/'PROGRESS_LOG.md',f'- {now()} WP-10 training verified. WP-12B, WP-15 and WP-13 paused by user.')
    return active


def dependencies(job,jobs,journal):
    waiting=False
    for token in job['depends_on']:
        dep,mark,*_=token.split('@')+['']
        status=journal[dep]['status']
        if mark:
            preview=job_dir(jobs[dep])/'recovery'/f'epoch_{int(mark):03d}'/'CHECKPOINT.json'
            if preview.is_file():
                continue
        elif status=='COMPLETED_VERIFIED':
            continue
        if status in FINISHED:
            return 'FAILED'
        waiting=True
    return 'WAITING' if waiting else 'READY'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True,encoding='utf-8',errors='replace',
                                   stderr=subprocess.STDOUT,timeout=60).strip()


def publish(paths,message,receipt):
    if synced(receipt):
        return read(receipt)
    if SERVER_MODE:
        if any(p.suffix not in ('.md','.json','.csv') for p in paths):
            raise RuntimeError('The publication allowlist accepts only reviewable text summaries')
        bundle=FOLDER/'publication'/receipt.parent.name
        for path in paths:
            snapshot=bundle/path.relative_to(ROOT)
            snapshot.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,snapshot)
        result=dict(state='SERVER_READY_FOR_PAPER2', message=message, prepared_utc=now(),
                    bundle=bundle.relative_to(ROOT).as_posix(),
                    path_sha256={p.relative_to(ROOT).as_posix():sha(bundle/p.relative_to(ROOT)) for p in paths})
        write(receipt,result)
        return result
    if (git('branch','--show-current')!=BRANCH or git('remote','get-url','--push','paper2')!='https://github.com/Hxin0203/ISRJ_2.git'
            or git('diff','--cached','--name-only')):
        raise RuntimeError('Unexpected local Git or remote identity')
    head=git('rev-parse','HEAD')
    remote=git('ls-remote','--exit-code','paper2',f'refs/heads/{BRANCH}').split()[0]
    relatives=[p.relative_to(ROOT).as_posix() for p in paths]
    if any(p.suffix not in ('.md','.json','.csv') for p in paths):
        raise RuntimeError('The publication allowlist accepts only reviewable text summaries')
    if head!=remote:
        allow_pending=(receipt.is_file() and read(receipt).get('commit')==head and read(receipt).get('parent')==remote)
        if not allow_pending:
            raise RuntimeError('paper2 is at a different commit. Preserve both histories.')
        commit=head
    elif not git('status','--porcelain','--',*relatives) and all(
            git('ls-files','--',name) for name in relatives):
        commit=head
    else:
        git('add','-f','--',*relatives)
        git('diff','--cached','--check')
        git('commit','--only','-m',message,'--',*relatives)
        commit=git('rev-parse','HEAD')
        write(receipt,dict(state='PUSH_PENDING',parent=head,commit=commit,paths=relatives))
    git('push','paper2',f'{commit}:refs/heads/{BRANCH}')
    if git('ls-remote','--exit-code','paper2',f'refs/heads/{BRANCH}').split()[0]!=commit:
        raise RuntimeError('paper2 did not confirm the published SHA')
    result=dict(state='REMOTE_VERIFIED',commit=commit,paths=relatives,verified_utc=now())
    write(receipt,result)
    return result


def close_packages(tasks,jobs,journal,held=frozenset()):
    from wave2a_report import package_results

    for wp in PACKAGES:
        task=next(t for t in tasks['tasks'] if t['id']==wp)
        selected=[job for job in jobs.values() if job['wp']==wp]
        group=[journal[j['id']] for j in selected]
        if wp=='WP-15':
            extra=[j for j in jobs.values() if j['wp']=='WP-12B' and j.get('model')=='tc_eqcunet' and j['kind']=='eval']
            group.extend(journal[j['id']] for j in extra)
        if not all(j['status'] in FINISHED for j in group):
            resumable={'PENDING','PAUSED_BY_USER','PARTIAL_VERIFIED'}
            if (wp not in held and task['status'] in resumable
                    and any(j['status']!='PENDING' for j in group)):
                task.pop('completed_utc',None)
                task.pop('result_receipt',None)
                task['status']='RUNNING'
                task.setdefault('started_utc',now())
                write(STATE,tasks)
                append_line(HANDOFF/'PROGRESS_LOG.md',f'- {now()} `{wp}` `RUNNING` Wave 2A')
            continue
        folder=ROOT/task['output_dir']
        folder.mkdir(parents=True,exist_ok=True)
        done=all(j['status']=='COMPLETED_VERIFIED' for j in group)
        name='DONE.json' if done else 'PARTIAL.json'
        path=folder/name
        if not path.is_file():
            outputs=package_results(wp,folder,selected,jobs,journal)
            write(path,dict(wp_id=wp,state='COMPLETED_VERIFIED' if done else 'PARTIAL_VERIFIED',completed_utc=now(),
                           jobs={j['id']:journal[j['id']] for j in selected},failed=[j.get('id') for j in group if j['status']!='COMPLETED_VERIFIED'],
                           output_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in outputs}))
        receipt=read(path)
        if task['status']!=receipt['state']:
            task.update(status=receipt['state'],completed_utc=receipt['completed_utc'],result_receipt=path.relative_to(ROOT).as_posix())
            write(STATE,tasks)
            append_line(HANDOFF/'PROGRESS_LOG.md',f'- {now()} `{wp}` `{receipt["state"]}` Wave 2A')
        if not done:
            continue
        sync=folder/'PAPER2_SYNC.json'
        try:
            publish([path,*[ROOT/k for k in receipt['output_sha256']],STATE,HANDOFF/'PROGRESS_LOG.md'],f'Publish Wave 2A {wp} summaries',sync)
        except (OSError,RuntimeError,subprocess.SubprocessError) as error:
            write(folder/'PAPER2_SYNC_ERROR.json',dict(recorded_utc=now(),error=str(error)))


def finalize(tasks):
    from wave2a_report import gate_report

    gate=tasks['gates']['GATE_2A']
    if gate['status']=='PENDING':
        report=gate_report(tasks)
        complete=all(t['status']=='COMPLETED_VERIFIED' for t in tasks['tasks'] if t['id'] in PACKAGES)
        gate.update(status='WAITING_USER_CONFIRMATION' if complete else 'NEEDS_REVIEW',
                    report=report.relative_to(ROOT).as_posix())
        write(STATE,tasks)
        append_line(HANDOFF/'PROGRESS_LOG.md',f'- {now()} `GATE_2A` `{gate["status"]}`')
    else:
        report=ROOT/gate['report']
    try:
        publish([report,STATE,HANDOFF/'PROGRESS_LOG.md'],'Publish Wave 2A gate report',GATE_SYNC)
    except (OSError,RuntimeError,subprocess.SubprocessError) as error:
        write(FOLDER/'GATE_2A_SYNC_ERROR.json',dict(recorded_utc=now(),error=str(error)))
        write(QUEUE,dict(state='WAVE_2A_SYNC_PENDING',pid=os.getpid(),heartbeat_utc=now()))
        return False
    state='WAITING_GATE_2A' if gate['status']=='WAITING_USER_CONFIRMATION' else 'GATE_2A_NEEDS_REVIEW'
    write(QUEUE,dict(state=state,pid=os.getpid(),heartbeat_utc=now(),report=gate['report']))
    return True


def controller():
    from local_queue_controller import matching_processes, spawn
    from wave2a_probe import PROBE

    guard()
    if SERVER_MODE and not (FOLDER/'SERVER_MIGRATION.json').is_file():
        raise RuntimeError('Server migration preflight receipt required')
    if len(matching_processes('local_queue_controller.py','--wave2a'))!=1:
        raise RuntimeError('Expected one Wave 2A controller')
    registry=read(REGISTRY)
    jobs={job['id']:job for job in registry['jobs']}
    if not STATE2A.is_file():
        write(STATE2A,{key:dict(id=key,status='PENDING',attempt=0) for key in jobs})
    while not USER_PAUSE.exists():
        if sha(PERMIT)!=registry['decision_sha256']:
            raise ValueError('Wave 2A decision changed')
        tasks=read(STATE)
        if tasks['gates']['GATE_2A']['status']!='PENDING':
            if synced(GATE_SYNC):
                gate=tasks['gates']['GATE_2A']
                state='WAITING_GATE_2A' if gate['status']=='WAITING_USER_CONFIRMATION' else 'GATE_2A_NEEDS_REVIEW'
                write(QUEUE,dict(state=state,pid=os.getpid(),heartbeat_utc=now(),report=gate['report']))
                return
            if finalize(tasks):
                return
            time.sleep(60)
            continue
        journal=read(STATE2A)
        active=live_jobs()
        hold=read(WP10_HOLD) if SERVER_MODE and WP10_HOLD.is_file() else None
        reconcile(jobs,journal,active,held_packages(hold))
        if hold:
            active=apply_wp10_hold(hold,jobs,journal,active,tasks)
        held=held_packages(hold)
        for key,job in jobs.items():
            if job['wp'] not in held and journal[key]['status'] not in FINISHED|{'RUNNING'} and dependencies(job,jobs,journal)=='FAILED':
                persist(journal,journal[key],'DEPENDENCY_FAILED')
        close_packages(tasks,jobs,journal,held)
        counts={s:sum(item['status']==s for item in journal.values()) for s in sorted({v['status'] for v in journal.values()})}
        if all(item['status'] in FINISHED for item in journal.values()):
            incomplete=[t['id'] for t in tasks['tasks'] if t['id'] in PACKAGES and t['status']!='COMPLETED_VERIFIED']
            if incomplete:
                write(QUEUE,dict(state='WAVE_2A_NEEDS_REVIEW',pid=os.getpid(),heartbeat_utc=now(),
                                 packages_pending=incomplete,counts=counts))
                time.sleep(60)
                continue
            pending=[t['id'] for t in tasks['tasks'] if t['id'] in PACKAGES and not synced(ROOT/t['output_dir']/'PAPER2_SYNC.json')]
            if not pending and finalize(tasks):
                return
            write(QUEUE,dict(state='WAVE_2A_SYNC_PENDING',pid=os.getpid(),heartbeat_utc=now(),packages_pending=pending))
            time.sleep(60)
            continue
        try:
            sample=resources()
        except (OSError,ValueError,subprocess.SubprocessError) as error:
            write(QUEUE,dict(state='RESOURCE_PROBE_RETRY',wave='2A',pid=os.getpid(),heartbeat_utc=now(),error=str(error),
                             active=active,counts=counts))
            time.sleep(20)
            continue
        write(QUEUE,dict(state='WAVE_2A_ACTIVE',pid=os.getpid(),heartbeat_utc=now(),resources=sample,active=active,
                         wp10_training_hold=hold['state'] if hold else None,held_packages=sorted(held),
                         counts=counts))
        ram_limit=90 if SERVER_MODE else 85
        if not USER_PAUSE.exists() and sample['ram_percent']<ram_limit and PROBE.is_file():
            for job in sorted(jobs.values(),key=lambda j:j['priority']):
                key=job['id']
                entry=journal[key]
                required={'train':'wave2a_training.py','eval':'wave2a_eval.py','select':'wave2a_classical.py'}[job['kind']]
                if job['wp'] in held or not (CODE/required).is_file() or key in active or entry['status'] not in {'PENDING','RETRY_PENDING'}:
                    continue
                if time.time()<entry.get('retry_after',0) or dependencies(job,jobs,journal)!='READY':
                    continue
                worker_env=None
                admission=sample
                if SERVER_MODE:
                    cards=[card for card in sample['gpus'] if card['gpu_percent']<85 and
                           entry.get('gpu_uuid',card['gpu_uuid'])==card['gpu_uuid']]
                    if not cards:
                        continue
                    card=min(cards,key=lambda gpu:(gpu['gpu_percent'],sum(journal[k].get('gpu_uuid')==gpu['gpu_uuid']
                                                                         for k in active),gpu['index']))
                    admission={**sample,'selected_gpu':card}
                    persist(journal,entry,entry['status'],gpu_uuid=card['gpu_uuid'],gpu_index=card['index'])
                    worker_env={**os.environ,'CUDA_VISIBLE_DEVICES':card['gpu_uuid']}
                elif sample['gpu_percent']>=90:
                    break
                micro=entry.get('micro',read(PROBE)['microbatch_records'])
                attempt=entry['attempt']+1
                child=spawn('local_queue_controller.py',['--wave2a-worker',key,str(micro),str(attempt)],
                            job_dir(job)/f'worker_{attempt}.log',env=worker_env)
                persist(journal,entry,'RUNNING',pid=child.pid,micro=micro,attempt=attempt,admission=admission,started_utc=now())
                break
        time.sleep(10 if SERVER_MODE else 20)


def watchdog():
    from local_queue_controller import matching_processes, spawn

    state=read(STATE)
    if state['gates']['GATE_2A']['status']!='PENDING' and synced(GATE_SYNC):
        return True
    active=live_jobs()
    status=read(QUEUE) if QUEUE.is_file() else {}
    live=matching_processes('local_queue_controller.py','--wave2a')
    if len(live)>1:
        raise RuntimeError('Multiple Wave 2A controllers')
    restarted=None
    if not live and not matching_processes('local_queue_controller.py','--wave2a'):
        restarted=spawn('local_queue_controller.py',['--wave2a'],FOLDER/'controller.log').pid
    epochs={}
    for job in read(REGISTRY)['jobs']:
        if job['kind']=='train':
            archives=sorted((job_dir(job)/'recovery').glob('epoch_*'))
            if archives:
                epochs[job['id']]=archives[-1].name
    free_gib=shutil.disk_usage(OUT).free/(1024**3)
    try:
        rss=resources()
        gpu_usage=','.join(f'{card["index"]}={card["gpu_percent"]:.0f}%' for card in rss['gpus']) if SERVER_MODE else f'{rss["gpu_percent"]:.0f}%'
        resource_note=f'GPU {gpu_usage} / RAM {rss["ram_percent"]:.1f}%'
    except (OSError,ValueError,subprocess.SubprocessError) as error:
        resource_note=f'resource probe unavailable ({type(error).__name__})'
    append_line(WATCHDOG_LOG,f'- {now()} Wave 2A {resource_note}'
                f' / {OUT.drive} {free_gib:.2f} GiB / controller={[p.pid for p in live]} restarted={restarted}'
                f' / heartbeat={status.get("heartbeat_utc")} / workers={active} / saved={epochs}')
    return False
