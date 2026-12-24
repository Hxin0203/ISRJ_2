"""Single registered development-set pass through the frozen loss ablations."""
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import tools

from common import DEV, PRIMARY_SHA, SERVER_MODE, now, read, sha, write
from infer import load_receiver, recover
from paper2.evaluation_1103_v4 import states_from_components
from paper2.network import matched_filter
from receiver import configure, frozen_data, load_data, load_model, restore, variant
from review_diagnostics import complete, energy, save_chunk


ROOT = Path('D:/code/Xin/ISRJ_222')
STUDY = ROOT / 'outputs/submission_critical_20261128'
MODEL_SHA = '8fa2a6625a08fb00ed1e33c472199fd6b1f89c4f80fc5ee71b07e25c62314c30'
NAMES = ('full', 'no_pc', 'no_tail', 'no_aux', 'alpha_one', 'no_damage',
         'stage1_only', 'refiner_only', 'leave_ISDRJ', 'leave_ISRRJ', 'leave_ISCRJ')


def checkpoints():
    paths = {}
    for name in NAMES:
        if name == 'full':
            model = read(STUDY/'sparse_v2/ablation_reference/Hybrid17/BINDING.json')['model']
            path, expected = Path(model['checkpoint']), model['checkpoint_sha256']
        else:
            folder = STUDY/'training'/name/'seed_17'
            receipt = read(folder/'TRAINING_COMPLETE.json')
            identity = receipt['identity']
            assert identity['variant'] == name and identity['seed'] == 17 and receipt['epoch'] == 256
            for file, expected in identity['source_sha256'].items():
                assert sha(ROOT/file) == expected
            assert identity['data_sha256']['dev.npz'] == sha(DEV)
            path, expected = folder/'epoch_256.pt', receipt['checkpoint_sha256']
        assert sha(path) == expected
        paths[name] = path
    return paths


def pc_power(z):
    iq = torch.view_as_real(torch.from_numpy(np.ascontiguousarray(z)).cuda()).transpose(-1, -2)
    return matched_filter(iq).abs().square().sum(-1)


def evaluate(model, data):
    rows = []
    for start in range(0, 256, 8):
        s, j, e = (data[k][start:start+8] for k in ('s', 'j', 'epsilon'))
        y = states_from_components(s, j, e)
        u = restore(model, 'hybrid', y, 96)['main']
        labels = np.stack((0*j, 0*j, j, j), axis=1)
        targets = np.stack((e, s+e, e, s+e), axis=1)
        ratio = pc_power((y-u)-labels) / pc_power(targets).clamp_min(1e-12)
        rows.append(np.stack([
            ratio.mean(dim=(1, 3)).cpu().numpy(),
            energy(u[:, 3]-(s+e))/energy(s+e),
            energy((u[:, 3]-u[:, 2])-s)/energy(s),
            energy(u[:, 0]-e)/energy(e),
            (energy(u[:, 0]-e)+energy(u[:, 1]-(s+e)))/(energy(e)+energy(s+e)),
        ], axis=-1))
    return np.concatenate(rows)


def profile(predict, samples):
    timings = []
    for pulses in (1, 8, 64):
        x = samples[:pulses]
        for _ in range(5):
            predict(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(40):
            start = time.perf_counter()
            predict(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start)*1000)
        timings.append([pulses, np.median(times), torch.cuda.max_memory_allocated()])
    return np.array(timings)


def measure(data, path):
    from tools.paper2_baseline_suite import external_suite
    model, weights, digest = load_model()
    assert digest == PRIMARY_SHA
    samples = (data['s'][:8, 0]+data['epsilon'][:8, 0]).reshape(64, 1800)
    expected = restore(model, 'hybrid', samples[:8], 8)['main']
    del model
    standalone = load_receiver(weights, 'cuda')
    actual = recover(standalone, samples[:8], 8)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(recover(standalone, np.zeros_like(actual), 8), 0)
    hybrid = profile(lambda x: standalone.factor(torch.from_numpy(x).cuda())['restored'].cpu().numpy(), samples)
    del standalone
    cved, adapter, _ = external_suite.load_model()
    sealed = profile(lambda x: adapter.infer_numpy(cved, x, device='cuda', batch=64), samples)
    write(path, dict(max_abs_diff=float(np.max(abs(actual-expected))), zero_input=True,
                     receiver_sha=digest, cved_sha=external_suite.CKPT_SHA,
                     hybrid=hybrid.tolist(), cved=sealed.tolist(), torch=str(torch.__version__),
                     cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), python=sys.version))


@torch.inference_mode()
def main(folder):
    assert SERVER_MODE and sha(Path(__file__).with_name('vp_1103_recovp_hybrid.py')) == MODEL_SHA
    configure()
    paths = checkpoints()
    tools.__path__.append(str(ROOT/'tools'))
    from tools.submission_hybrid_models import StudyHybrid, ReCoVPHybrid
    data_sha = frozen_data(DEV)
    data = load_data(DEV)
    assert list(data['jam_types']) == ['direct', 'repeat', 'cyclic']
    plan = dict(data=data_sha, code=sha(Path(__file__)), weights={k: sha(p) for k, p in paths.items()},
                method_order=list(NAMES), parent_ids=data['parent_id'].tolist(),
                fields=['pc', 'E_U', 'D_S', 'E_epsilon', 'E_0'], solver='B1',
                device=os.environ['CUDA_VISIBLE_DEVICES'], primary=PRIMARY_SHA)
    registration = folder/'plan.json'
    if registration.exists():
        assert read(registration) == plan
    else:
        write(registration, plan)
    binding = sha(registration)
    if not (folder/'memory.json').exists():
        measure(data, folder/'memory.json')
    results = []
    for index, (name, path) in enumerate(paths.items()):
        file = folder/f'{name}.npz'
        if not complete(file, binding):
            model = ReCoVPHybrid() if name == 'full' else StudyHybrid(name)
            state = torch.load(path, map_location='cpu', weights_only=False)
            model.load_state_dict(state['model'], strict=True)
            variant(model, 'B1')
            values = evaluate(model.eval().cuda(), data)
            assert values.shape == (256, 3, 5)
            save_chunk(file, binding, dict(values=values))
            del model, state
        with np.load(file, allow_pickle=False) as saved:
            results.append(saved['values'])
        write(folder/'progress.json', dict(done=index+1, total=len(paths), utc=now()))
    save_chunk(folder/'result.npz', binding, dict(parent_id=data['parent_id'], values=np.stack(results)))
    write(folder/'DONE.json', dict(utc=now(), binding=binding, sha256=sha(folder/'result.npz'),
                                    memory=sha(folder/'memory.json')))


if __name__ == '__main__':
    main(Path(sys.argv[-1]))
