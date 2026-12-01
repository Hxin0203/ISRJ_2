"""Server-only, read-only experiment audit; writes a small evidence receipt."""
from pathlib import Path
import json
import torch
import psutil
from paper2.io import ROOT, now, read
from tools.stable_hash import sha
from tools.durable_io import atomic_json
from tools.server_gpu_admission import require_server_identity, query_resources


def main():
    require_server_identity()
    result = {'checked_utc': now(), 'resources': query_resources(), 'seeds': []}
    hash_cache = {}
    def digest(path):
        path = Path(path)
        if path not in hash_cache:
            hash_cache[path] = sha(path)
        return hash_cache[path]
    for seed in (17, 29, 41, 53, 67, 79, 97, 109):
        parent = ROOT / f'outputs/recovp_hybrid_seed{seed}'
        base = ROOT / f'outputs/recovp_hybrid_512_seed{seed}'
        folder = base / f'seed_{seed}'
        points = sorted((folder / 'recovery').glob('epoch_*.pt'))
        point = points[-1] if points else parent / f'seed_{seed}/recovery/epoch_256.pt'
        side = read(point.with_suffix('.json'))
        config_path = (base if points else parent) / 'CONFIG.json'
        config = read(config_path)
        assert digest(config_path) == side['identity']['config_sha256']
        assert digest(point) == side['checkpoint_sha256']
        mismatch = {p: {'expected': h, 'actual': digest(ROOT/p)}
                    for p, h in config['source_sha256'].items() if digest(ROOT/p) != h}
        assert set(mismatch) <= {'tools/server_gpu_admission.py'}, mismatch
        for name, h in config['data_sha256'].items():
            assert digest(ROOT/'data/paper2_1103'/name) == h
        payload = torch.load(point, map_location='cpu', weights_only=False)
        assert payload['identity'] == side['identity'] and payload['epoch'] == side['epoch']
        assert payload['optimizer']['state']
        assert {'python','numpy','torch_cpu','torch_cuda'} <= payload['rng'].keys()
        epoch = payload['epoch']
        assert [int(p.stem.split('_')[-1]) for p in points] == (list(range(256, epoch+1)) if points else [])
        epochs_to_read = [max(257, epoch-4), epoch] if points else []
        losses = []
        for e in range(epochs_to_read[0], epochs_to_read[-1]+1) if epochs_to_read else []:
            r = torch.load(folder/f'recovery/epoch_{e:03d}.pt', map_location='cpu', weights_only=False)['epoch_record']
            losses.append({k:r.get(k) for k in ['epoch','total','final_total','damage','epoch_elapsed_seconds']})
        preflight = ROOT / f'evidence/outputs/recovp_hybrid_seed{seed}/PREFLIGHT.json'
        row = {'seed':seed, 'saved_epoch':epoch, 'checkpoint_sha256':side['checkpoint_sha256'],
               'config_sha256':digest(config_path), 'gpu':config['execution']['physical_gpu_index'],
               'gpu_uuid':config['execution']['gpu_uuid'], 'source_mismatches':mismatch,
               'source_data_latest_checkpoint_verified':True, 'optimizer_rng_present':True,
               'preflight_recorded_sha256':config['preflight_sha256'],
               'preflight_observed_sha256':digest(preflight),
               'continuation_recovery_count':len(points), 'recent_epoch_training_metrics':losses,
               'complete512':(folder/'TRAINING_COMPLETE.json').exists()}
        result['seeds'].append(row)
        del payload
    q = read(ROOT/'outputs/submission_critical_20261128/QUEUE_STATUS.json')
    result['submission'] = {k:q.get(k) for k in ['state','heartbeat_utc','controller_pid']}
    result['submission']['tasks'] = {k:{p:v.get(p) for p in ['state','pid']} for k,v in q['tasks'].items()}
    result['unfinished_training'] = {}
    for variant in ('no_damage','leave_ISDRJ'):
        latest = read(ROOT/f'outputs/submission_critical_20261128/training/{variant}/seed_17/LATEST.json')
        assert sha(Path(latest['checkpoint'])) == latest['checkpoint_sha256']
        result['unfinished_training'][variant] = latest
    result['processes'] = [p.info for p in psutil.process_iter(['pid','ppid','create_time','name','cmdline'])
                           if (p.info['name'] or '').lower() in ('python.exe','pythonw.exe')
                           and any('continue512' in c or 'submission_' in c for c in p.info['cmdline'] or [])]
    path = ROOT/'evidence/outputs/resume512_20261201/BEFORE_RESUME.json'
    if path.exists():
        raise RuntimeError('Preserve the original audit; do not overwrite it')
    atomic_json(path, result)
    print(json.dumps({'path':str(path), 'epochs':{r['seed']:r['saved_epoch'] for r in result['seeds']},
                      'unfinished':result['unfinished_training']}, indent=2))


if __name__ == '__main__':
    main()
