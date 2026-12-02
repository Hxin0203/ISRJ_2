"""Verify recovery archives and capture small server-side progress evidence."""
import argparse
from pathlib import Path
import psutil
from paper2.io import ROOT, read, now
from tools.stable_hash import sha
from tools.durable_io import atomic_json
from tools.server_gpu_admission import require_server_identity, query_resources
from tools.run_recovp_hybrid_continue512_memory_aware import matching_workers


def snapshot(destination):
    require_server_identity()
    out=ROOT/'evidence/outputs'/destination
    out.mkdir(parents=True,exist_ok=True)
    r={'checked_utc':now(),'resources':query_resources(),'seeds':[]}
    for seed in (17,29,41,53,67,79,97,109):
        b=ROOT/f'outputs/recovp_hybrid_512_seed{seed}';f=b/f'seed_{seed}'
        points=sorted((f/'recovery').glob('epoch_*.pt'))
        last=points[-1];side=read(last.with_suffix('.json'))
        assert sha(last)==side['checkpoint_sha256']
        assert [int(p.stem.split('_')[-1]) for p in points]==list(range(256,side['epoch']+1))
        record={'seed':seed,'saved_epoch':side['epoch'],'checkpoint_sha256':side['checkpoint_sha256'],
                'status':read(b/'STATUS.json'),'logical_workers':matching_workers(seed),'recovery_count':len(points)}
        complete=f/'TRAINING_COMPLETE.json'
        if complete.exists():
            d=read(complete)
            assert sha(complete)==sha(ROOT/f'evidence/outputs/recovp_hybrid_512_seed{seed}/TRAINING_COMPLETE.json')
            assert d['epochs']==512 and len(d['recovery_sha256'])==257
            for p in points:assert sha(p)==d['recovery_sha256'][str(int(p.stem.split('_')[-1]))]
            for e,h in d['milestones'].items():assert sha(f/f'epoch_{int(e):03d}.pt')==h
            record['full_512_archive_verified']=True
            old=ROOT/f'outputs/recovp_hybrid_seed{seed}/seed_{seed}'
            metrics={}
            for label,folder,epochs in [('epoch256',old,range(252,257)),('epoch512',f,range(508,513))]:
                rows=[read(folder/f'training_epoch_{e:03d}.json') for e in epochs]
                metrics[label]={k:sum(x[k] for x in rows)/5 for k in ('total','final_total','damage')}
            record['training_last5_means']=metrics
        r['seeds'].append(record)
    q=read(ROOT/'outputs/submission_critical_20261128/QUEUE_STATUS.json')
    r['primary']={'state':q['state'],'heartbeat':q['heartbeat_utc'],'controller_pid':q['controller_pid'],
                  'alive':psutil.pid_exists(q['controller_pid'])}
    for variant in ('no_damage','leave_ISDRJ'):
        f=ROOT/f'outputs/submission_critical_20261128/training/{variant}/seed_17'
        latest=read(f/'LATEST.json');assert sha(Path(latest['checkpoint']))==latest['checkpoint_sha256']
        ev=ROOT/f'outputs/submission_critical_20261128/sparse_v2/ablations/{variant}'
        r['primary'][variant]={'training':latest,'train_complete':(f/'TRAINING_COMPLETE.json').exists(),
            'eval_done':read(ev/'DONE.json') if (ev/'DONE.json').exists() else None,
            'eval_status':read(ev/'STATUS.json') if (ev/'STATUS.json').exists() else None}
    evalbase=ROOT/'outputs/hybrid_endpoint_dev512_20261202'
    r['evaluation_queue']=read(evalbase/'QUEUE_STATUS.json')
    r['evaluation_protocol_sha256']=sha(evalbase/'PROTOCOL.json')
    r['continuation_queue']=read(ROOT/'evidence/outputs/recovp_hybrid_continue512_memory_aware_20261130/STATUS.json')
    atomic_json(out/'PROGRESS.json',r)
    print({'utc':r['checked_utc'],'epochs':{x['seed']:x['saved_epoch'] for x in r['seeds']},
           'verified512':[x['seed'] for x in r['seeds'] if x.get('full_512_archive_verified')],
           'evaluation_tasks':{s:v['state'] for s,v in r['evaluation_queue']['tasks'].items()}})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    snapshot(p.parse_args().out)
