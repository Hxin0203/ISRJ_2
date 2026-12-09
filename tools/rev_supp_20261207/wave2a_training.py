from __future__ import annotations

import os
import random
import time
import uuid

import numpy as np
import torch

from common import CODE, GPU_UUID, HOST, OVERRIDE, ROOT, SERVER_MODE, TRAIN, now, paths_sha, read, sha, write
from paper2.network import matched_filter, training_loss
from paper2.train_1103 import batches, load_arrays, make_batch
from paper2.train_256_8seed import restore_rng, rng_snapshot
from receiver import configure, frozen_data
from tools.durable_io import atomic_copy, atomic_write
from tools.unet_tail_loss.objective import matched_filter_tail_loss
from tools.vp_1103_recovp_hybrid_train import learning_rate as frozen_lr
from wave2a_probe import PROBE, RECORD_BATCH

STEPS = 48
NOISE_SEED = 2026120821
SOURCES = (CODE/'wave2a_training.py', CODE/'wave2a_models.py', ROOT/'paper2/train_1103.py',
           ROOT/'paper2/train_256_8seed.py', ROOT/'paper2/network.py', ROOT/'tools/vp_1103_recovp_hybrid.py',
           ROOT/'tools/vp_1103_recovp_hybrid_train.py', ROOT/'tools/unet_ablation/models.py',
           ROOT/'tools/unet_tail_loss/objective.py')


def seed_rng(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def independent_reference_noise(arrays):
    train_noise = arrays['epsilon'][:,0]
    power = np.mean(np.abs(train_noise)**2, axis=-1, keepdims=True, dtype=np.float64)
    rng = np.random.Generator(np.random.Philox(NOISE_SEED))
    real = rng.standard_normal(train_noise.shape, dtype=np.float32)
    imag = rng.standard_normal(train_noise.shape, dtype=np.float32)
    return ((real + 1j * imag) * np.sqrt(power / 2)).astype(np.complex64)


def make_training_batch(arrays, indices, independent):
    gpu = torch.device('cuda')
    batch = make_batch(arrays, indices, gpu)
    if independent is not None:
        selected = independent[indices//3].reshape(-1, 1800)
        batch['independent'] = torch.from_numpy(np.stack((selected.real,selected.imag),axis=1)).to(gpu)
    return batch


def objective(model, job, b):
    y,s,j,e = (b[k] for k in ('y','s','j','e'))
    result = model(y)
    outputs = result if isinstance(result,tuple) else (result,)
    references = job['reference']
    historic_scale = torch.stack((e,s+e,e,s+e),1)
    zero = torch.zeros_like(e)
    target_noise = {'same':e,'clean':zero}.get(references)
    if references=='indep':
        target_noise=b['independent']
    if target_noise is None:
        raise ValueError(f'Unknown reference {references}')
    noise_delta=e-target_noise
    reference_correction=torch.stack((noise_delta,noise_delta,j+noise_delta,j+noise_delta),1)

    def loss_term(out):
        correction=out.reshape(-1,4,2,1800)
        if job['recipe']=='wav_only':
            return (correction-reference_correction).square().sum(-2).mean()
        if references=='same':
            value=training_loss(correction,s,j,e,'B4')['total']
        else:
            difference=correction-reference_correction
            endpoint=(difference.square().sum((-2,-1))/historic_scale.square().sum((-2,-1)).clamp_min(1e-12)).mean()
            pc=(matched_filter(difference).abs().square().sum(-1)/
                matched_filter(historic_scale).abs().square().sum(-1).clamp_min(1e-12)).mean()
            damage=((correction[:,3]-correction[:,2]).square().sum((-2,-1))/
                    s.square().sum((-2,-1)).clamp_min(1e-12)).mean()
            value=endpoint+.1*pc+damage
        if job['recipe']=='tail':
            penalty,_=matched_filter_tail_loss(correction.reshape(-1,8,4,2,1800),j,e)
            value=value+.05*penalty
        return value

    primary=loss_term(outputs[0])
    if len(outputs)==2 and job['recipe']!='wav_only':
        return primary+.25*loss_term(outputs[1])
    return primary


def checkpoint(path, identity):
    receipt=read(path/'CHECKPOINT.json')
    file=path/'checkpoint.pt'
    if sha(file)!=receipt['sha256'] or receipt['identity']!=identity:
        raise ValueError(f'Bad checkpoint binding: {file}')
    payload=torch.load(file,map_location='cpu',weights_only=False)
    if (payload['identity']!=identity or payload['epoch']!=receipt['epoch'] or
            payload['global_step']!=payload['epoch']*STEPS or not {'model','optimizer','rng'}<=payload.keys()):
        raise ValueError(f'Bad checkpoint payload: {file}')
    return receipt,payload


def save_epoch(folder, epoch, identity, model, optimizer, record):
    parent=folder/'recovery'
    parent.mkdir(parents=True,exist_ok=True)
    path=parent/f'epoch_{epoch:03d}'
    temporary=parent/f'.writing_{epoch:03d}_{uuid.uuid4().hex}'
    temporary.mkdir()
    file=temporary/'checkpoint.pt'
    with file.open('wb') as stream:
        torch.save(dict(identity=identity,epoch=epoch,global_step=epoch*STEPS,model=model.state_dict(),
                        optimizer=optimizer.state_dict(),rng=rng_snapshot(),record=record),stream)
        stream.flush()
        os.fsync(stream.fileno())
    receipt=dict(state='CHECKPOINT_VERIFIED',identity=identity,epoch=epoch,sha256=sha(file),created_utc=now(),metrics=record)
    write(temporary/'CHECKPOINT.json',receipt)
    os.rename(temporary,path)
    return receipt


def publish_milestone(folder, receipt):
    epoch=receipt['epoch']
    if epoch == 0 or epoch%32:
        return
    target=folder/'milestones'/f'epoch_{epoch:03d}.pt'
    source=folder/'recovery'/f'epoch_{epoch:03d}'/'checkpoint.pt'
    if not target.exists():
        atomic_copy(source,target)
    if sha(target)!=receipt['sha256']:
        raise ValueError('Milestone copy digest mismatch')
    write(target.with_suffix('.json'),receipt)


def learn(job, folder, microbatch):
    from wave2a_models import build, counts

    configure()
    torch.set_num_threads(4)
    seed=job['seed']
    frozen=frozen_data(TRAIN)
    probe=read(PROBE)
    if (probe['state']!='COMPLETED_VERIFIED' or probe['solver']!='B0' or probe['effective_record_batch']!=RECORD_BATCH
            or probe['inputs']!=frozen or microbatch<1 or RECORD_BATCH%microbatch):
        raise ValueError('Wave 2A probe or training protocol is invalid')
    identity=dict(job=job,host=HOST,gpu_uuid=GPU_UUID,solver='B0',effective_record_batch=RECORD_BATCH,
                  frozen_train=frozen,source_sha256=paths_sha(SOURCES),permit_sha256=sha(OVERRIDE),
                  precision=dict(tf32=False,cudnn_benchmark=False,cudnn_deterministic=True,matmul='highest'),
                  reference_noise_seed=NOISE_SEED if job['reference']=='indep' else None,
                  lr='Historic 256-epoch warmup and two cosine phases. Constant 2e-6 from 257 through 512.')
    origin = None
    if SERVER_MODE:
        from wave2a_server import migration_origin

        origin = migration_origin(folder, identity)

    def recovery_identity(epoch):
        return origin['identity'] if origin and epoch <= origin['saved_epoch'] else identity

    config=folder/'CONFIG.json'
    if config.exists() and read(config)!=identity:
        raise ValueError('Training identity differs from saved configuration')
    write(config,identity)
    arrays=load_arrays(TRAIN)
    if arrays['s'].shape!=(512,3,8,1800):
        raise ValueError('Unexpected frozen TRAIN dimensions')
    independent=independent_reference_noise(arrays) if job['reference']=='indep' else None
    seed_rng(seed)
    model=build(job['model'],job.get('steps')).cuda().train()
    parameters=counts(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=0)
    recovered=sorted((folder/'recovery').glob('epoch_*'))
    if recovered:
        saved_epoch = int(recovered[-1].name.split('_')[-1])
        receipt,payload=checkpoint(recovered[-1],recovery_identity(saved_epoch))
        model.load_state_dict(payload['model'],strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        restore_rng(payload['rng'])
        del payload
    else:
        receipt=save_epoch(folder,0,identity,model,optimizer,{'initialization_seed':seed})
    publish_milestone(folder,receipt)
    for epoch in range(receipt['epoch']+1,job['epochs']+1):
        started=time.perf_counter()
        loss_history=[]
        write(folder/'STATUS.json',dict(state='TRAINING',epoch=epoch,saved_epoch=epoch-1,step=0,pid=os.getpid(),
              microbatch_records=microbatch,effective_record_batch=RECORD_BATCH,parameters=parameters,updated_utc=now()))
        for num,ids in enumerate(batches(512,epoch,seed)):
            optimizer.param_groups[0]['lr']=frozen_lr(epoch,num) if epoch<=256 else 2e-6
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for lo in range(0,RECORD_BATCH,microbatch):
                subset=ids[lo:lo+microbatch]
                batch=make_training_batch(arrays,subset,independent)
                value=objective(model,job,batch)
                if not torch.isfinite(value):
                    raise ValueError(f'Non-finite {job["id"]} objective at epoch {epoch}, step {num+1}')
                (value*len(subset)/RECORD_BATCH).backward()
                losses.append(float(value.detach()))
                del batch,value
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            loss_history.append(float(np.mean(losses)))
            if (num+1)%8==0:
                write(folder/'STATUS.json',dict(state='TRAINING',epoch=epoch,saved_epoch=epoch-1,step=num+1,
                      pid=os.getpid(),microbatch_records=microbatch,effective_record_batch=RECORD_BATCH,
                      mean_loss=float(np.mean(loss_history)),parameters=parameters,updated_utc=now()))
        record=dict(mean_loss=float(np.mean(loss_history)),seconds=time.perf_counter()-started,
                    microbatch_records=microbatch,steps=STEPS,lr=optimizer.param_groups[0]['lr'])
        receipt=save_epoch(folder,epoch,identity,model,optimizer,record)
        publish_milestone(folder,receipt)
        print(f'{job["id"]} saved epoch {epoch} / {job["epochs"]}',flush=True)
        write(folder/'STATUS.json',dict(state='CHECKPOINT_SAVED',epoch=epoch,saved_epoch=epoch,
              checkpoint_sha256=receipt['sha256'],updated_utc=now()))
    manifest={}
    for epoch in range(job['epochs']+1):
        archive=folder/'recovery'/f'epoch_{epoch:03d}'
        pair=read(archive/'CHECKPOINT.json')
        if (pair['identity']!=recovery_identity(epoch) or pair['epoch']!=epoch or sha(archive/'checkpoint.pt')!=pair['sha256']):
            raise ValueError(f'Training recovery history failed at epoch {epoch}')
        if epoch>0 and epoch%32==0:
            if sha(folder/'milestones'/f'epoch_{epoch:03d}.pt')!=pair['sha256']:
                raise ValueError(f'Milestone failed at epoch {epoch}')
            manifest[str(epoch)]=pair['sha256']
    write(folder/'TRAINING_DONE.json',dict(state='COMPLETED_VERIFIED',job=job,parameters=parameters,
          epochs=job['epochs'], recovery_pairs=job['epochs']+1, updates=STEPS*job['epochs'],milestones=manifest,
          checkpoint_sha256=receipt['sha256'],completed_utc=now()))
