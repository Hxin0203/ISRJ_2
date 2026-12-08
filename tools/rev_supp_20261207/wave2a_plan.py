from __future__ import annotations

from common import HANDOFF, OUT, ROOT, STATE, now, read, sha, write
from frozen_import import checkpoint as frozen_checkpoint

FOLDER = OUT/'wave2a'
REGISTRY = FOLDER/'REGISTRY.json'
STATE2A = FOLDER/'QUEUE_STATE.json'
QUEUE = OUT/'QUEUE_STATUS.json'
PERMIT = FOLDER/'GATE_1_DECISION.json'
PACKAGES = ('WP-10','WP-12B','WP-15','WP-13')
GATE1_SHA = 'c03553a8849b4892453a0ea5efc9ecdefd95f71a'
SEEDS = (17,41,97)


def jobs():
    entries=[]

    def add(wp,kind,name,seed,priority,**arguments):
        identity=f'{wp[3:]}_{name}_{seed}'
        entries.append(dict(id=identity,wp=wp,kind=kind,seed=seed,priority=priority,**arguments))
        return identity

    def experiment(wp,name,model,seed,priority,ref,recipe,epochs,steps=None,deps=None):
        train=add(wp,'train',name,seed,priority,model=model,reference=ref,recipe=recipe,epochs=epochs,
                  steps=steps,depends_on=deps or [])
        for endpoint in (256,512) if epochs==512 else (256,):
            add(wp,'eval',name+f'_eval_e{endpoint}',seed,priority+40,model=model,epoch=endpoint,steps=steps,
                reference=ref,train_job=train,depends_on=[train])
        return train

    for band,(model,recipe) in enumerate([('hybrid','tail'),('plain_unet','b4')]):
        for seed in SEEDS:
            for ref in ('clean','indep'):
                experiment('WP-10',f'{model}_{ref}',model,seed,band*10,ref,recipe,256)
            try:
                frozen_checkpoint('hybrid' if model=='hybrid' else 'unet',seed,256)
            except FileNotFoundError:
                if model!='plain_unet' or seed!=97:
                    raise
                add('WP-10','eval',f'{model}_same_eval_e256',seed,40,model=model,epoch=256,reference='same',
                    train_job='12B_plain_unet_97',depends_on=['12B_plain_unet_97@256'])
            else:
                add('WP-10','eval',f'{model}_same_eval_e256',seed,40,model=model,epoch=256,reference='same',
                    frozen='hybrid' if model=='hybrid' else 'unet',depends_on=[])
    experiment('WP-10','hybrid_wav_only','hybrid',17,5,'same','wav_only',256)
    for sequence,model in enumerate(('plain_unet','plain_unet_tail','plain_unet_template','tc_eqcunet')):
        for seed in SEEDS:
            recipe='b4' if model=='plain_unet' else 'tail'
            experiment('WP-12B',model,model,seed,100+sequence,'same',recipe,512)
    early=[]
    for seed in (17,97,41):
        for model in ('stage1_only_29k','stage1_only_matched_58k','refiner_only_29k'):
            train=experiment('WP-15',model,model,seed,200 if seed!=41 else 205,'same','tail',512,
                             deps=list(early) if seed==41 else [])
            if seed!=41:
                early.append(train)
        for epoch in (256,512):
            add('WP-15','eval',f'stage1_of_full_eval_e{epoch}',seed,240,model='stage1_of_full',epoch=epoch,
                 reference='same',frozen='hybrid',depends_on=[])
    for seed in SEEDS:
        for length in (4,8,12) if seed==17 else (8,):
            experiment('WP-13',f'cv_fista_L{length}','cv_fista_matched',seed,300,'same','b4',256,steps=length)
        for ref in ('same','clean'):
            experiment('WP-13',f'mred_{ref}','mred_receiver',seed,301,ref,'b4',256)
        experiment('WP-13','cv_attn_unet','cv_attn_unet',seed,302,'same','b4',256)
    selection=add('WP-13','select','classical_dev',0,305,depends_on=[])
    for model in ('max_tf','gmm_omp','bcs_oracle'):
        add('WP-13','eval',model,0,342,model=model,reference='same',depends_on=[selection])
    return entries


def register():
    tasks=read(STATE)
    origin=tasks['gates']['GATE_1']['status']
    before=OUT/'GATE_1_GITHUB_SYNC.json'
    if (read(before)['commit']!=GATE1_SHA or origin not in ('WAITING_USER_CONFIRMATION','APPROVED_WAVE_2A')):
        raise RuntimeError('The expected Gate 1 and paper2 receipt are required')
    if not REGISTRY.is_file():
        write(PERMIT,dict(issued_utc=now(),authorization='User approved Wave 2A Route I in this chat',
             gate1_commit=GATE1_SHA,wp=list(PACKAGES),solver_training='B0',solver_inference='B1 when validated',
             excluded=['WP-14','WP-17','WP-19 deferred subitems','WP-22','WP-24','Wave 2B'],
             gpu_percent_strict_lt=90,physical_memory_percent_strict_lt=85,effective_record_batch=32))
        write(REGISTRY,dict(created_utc=now(),decision_sha256=sha(PERMIT),jobs=jobs()))
    tasks['gates']['GATE_1']['status']='APPROVED_WAVE_2A'
    tasks['gates'].setdefault('GATE_2A',dict(status='PENDING',after=list(PACKAGES),decision=PERMIT.relative_to(ROOT).as_posix()))
    for task in tasks['tasks']:
        if task['id'] in PACKAGES:
            task['execution_stage']='Wave 2A'
            task['execution_registry']=REGISTRY.relative_to(ROOT).as_posix()
            task['controller_entry']='tools/rev_supp_20261207/local_queue_controller.py --wave2a'
    write(STATE,tasks)
    return read(REGISTRY)
