from __future__ import annotations

from common import CODE, HANDOFF, OUT, ROOT, STATE, append_line, guard, now, read, sha, write
from local_queue_controller import CONTROLLER, TERMINAL, matching_processes, recorded_receipt

SPECS = (
    ('WP-02C','WP-02','理论界与能量分解的原生 SNR/JSR 分层','P0','wp02_condition_strata.py','WP02C_condition_strata'),
    ('WP-06C','WP-06','冻结背景得分的复合零假设与尾部检验','P0','wp06_tail_calibration.py','WP06C_tail_calibration'),
    ('WP-23C','WP-23','接收模型分模块 CUDA 与 CPU 耗时基准','P1','wp23_module_profile.py','WP23C_module_profile'),
)
RECEIPT=OUT/'WAVE1_SUPPLEMENT_ENQUEUE.json'


def register():
    guard()
    controllers=matching_processes('local_queue_controller.py','--controller')
    if len(controllers)!=1 or read(CONTROLLER)['pid']!=controllers[0].pid:
        raise RuntimeError('The existing controller identity must be verified before adding work')
    before=sha(STATE)
    manifest=read(STATE)
    if manifest['gates']['GATE_1']['status']!='PENDING':
        raise RuntimeError('Wave 1 already reached the review gate')
    by_id={t['id']:t for t in manifest['tasks']}
    bound={}
    created=[]
    for task, base, label, priority, script, directory in SPECS:
        parent=by_id[base]
        if parent['status'] not in TERMINAL:
            raise RuntimeError(f'{base} is not ready')
        receipt=recorded_receipt(ROOT/parent['output_dir'])
        if receipt is None or receipt[1]['state'] != parent['status']:
            raise RuntimeError(f'{base} receipt does not match its recorded status')
        bound[base]=sha(receipt[0])
        source=CODE/script
        relative=(OUT/directory).relative_to(ROOT).as_posix()
        if not source.is_file():
            raise FileNotFoundError(source)
        if task in by_id:
            entry=by_id[task]
            if entry['script']!=source.relative_to(ROOT).as_posix() or entry['output_dir']!=relative:
                raise RuntimeError(f'{task} is already registered with another identity')
            continue
        created.append(dict(id=task,name=label,module=parent['module'],wave=1,priority=priority,
                            kind='eval_zero_train',status='PENDING',requires_auth=False,depends_on=[base,'WP-00'],
                            script=source.relative_to(ROOT).as_posix(),output_dir=relative,
                            done_receipt=relative+'/DONE.json',supplements=base,registered_utc=now(),
                            notes='Frozen receiver-only Wave 1 follow-up, local authorization 2026-12-07.'))
    if created:
        if sha(STATE)!=before:
            raise RuntimeError('Queue state changed during registration. Re-read the live manifest and retry.')
        manifest['tasks'].extend(created)
        manifest['updated_utc']=now()
        write(STATE,manifest)
        added=[t['id'] for t in created]
        append_line(HANDOFF/'PROGRESS_LOG.md',f'- {now()} Wave 1 补充评测入队 `{"`, `".join(added)}`')
        write(RECEIPT,dict(registered_utc=now(),controller_pid=controllers[0].pid,added=added,parent_receipts=bound,
                           sources={t['script']:sha(ROOT/t['script']) for t in created},training_authorized=False))
        print('Registered: '+', '.join(added),flush=True)
    else:
        print('Supplementary entries already registered',flush=True)


if __name__=='__main__':
    register()
