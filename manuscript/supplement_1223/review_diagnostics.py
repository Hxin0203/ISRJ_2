"""Frozen receiver diagnostics for the supplement. Run in the registered server environment."""
from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path
import sys
import textwrap
import types

import numpy as np
import torch
from scipy.ndimage import maximum_filter

from common import DEV, OUT, PRIMARY_SHA, ROOT, SERVER_MODE, now, read, sha, write
from paper2.radar_eval import ca_cfar, doppler_process, pulse_compress, target_peak_range
from paper2.evaluation_1103_v4 import states_from_components
from receiver import configure, frozen_data, load_data, load_model, restore, variant
from registered_main_grid import MASTER_PATH
from tools import vp_1103_recovp_hybrid as hybrid
from tools.submission_critical_eval import cells
from wave2a_models import build


PEAK_GRID = [(snr, jsr) for snr in (-30, -26, -22, -20, -10, 10) for jsr in (20, 35)]
SEEDS = (17, 41, 97)
CA = 436 * (1e-6 ** (-1 / 436) - 1)
SENSITIVITY = [(1e-4, 8), (1e-5, 8), (1e-3, 8), (1e-4, 4), (1e-4, 16)]
ROOT_SHA = '8fa2a6625a08fb00ed1e33c472199fd6b1f89c4f80fc5ee71b07e25c62314c30'
MASTER_SHA = '0c7f029b0d89c2fdaa9503dafd45c63e52874885337e139f63543622cafb6235'


def verified_job(job_id):
    receipt = read(OUT / 'wave2a/jobs' / job_id / 'EVAL_DONE.json')
    assert receipt['state'] == 'COMPLETED_VERIFIED' and receipt['job']['id'] == job_id
    for name, digest in receipt['source_sha256'].items():
        assert sha(ROOT / name) == digest, name
    path, = [ROOT / name for name in receipt['input_sha256'] if name.endswith('.pt')]
    assert sha(path) == receipt['checkpoint_sha256']
    return receipt['job'], path, receipt['checkpoint_sha256'], receipt['source_sha256']


def save_chunk(path, binding, values):
    if not all(np.isfinite(x).all() for x in values.values()):
        raise ArithmeticError(path)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as stream:
        np.savez_compressed(stream, **values)
    tmp.replace(path)
    write(path.with_suffix('.json'), dict(binding=binding, sha256=sha(path)))


def complete(path, binding):
    if not path.exists() or not path.with_suffix('.json').exists():
        return False
    meta = read(path.with_suffix('.json'))
    if meta['binding'] != binding or sha(path) != meta['sha256']:
        raise ValueError(f'Incompatible cached result: {path}')
    return True


def ca_ratio(power):
    """Rectangular CA with periodic Doppler and the registered complete range windows."""
    prefix = np.pad(power.cumsum(-1), ((0, 0), (0, 0), (1, 0)))
    outer = prefix[..., 73:] - prefix[..., :-73]
    inner = prefix[..., 49:-24] - prefix[..., 24:-49]
    ref = sum(np.roll(outer, shift, axis=1) for shift in range(-3, 4))
    ref -= sum(np.roll(inner, shift, axis=1) for shift in range(-1, 2))
    return power[..., 36:1165] / np.maximum(ref / 436, 1e-30)


def neighborhood(arr):
    return maximum_filter(arr, size=(1, 3, 3), mode=('nearest', 'wrap', 'constant'), cval=0)


def peak_metrics(raw, output, truth):
    """Compute location with no detection conditioning; pair null maps before and after."""
    def power(x):
        pc = pulse_compress(x.reshape(-1, 8, 1800))[0]
        return np.abs(doppler_process(pc)[0]) ** 2

    in_null, out_null = power(raw[:, 0]), power(output[:, 0])
    target = power(output[:, 1])
    before, after = ca_ratio(in_null), ca_ratio(out_null)
    for sample, ratio in ((in_null[0], before[0]), (out_null[0], after[0])):
        hit = ca_cfar(sample)[0][:, 36:1165]
        np.testing.assert_array_equal(ratio > CA, hit)
    in_mask, out_mask = before > CA, after > CA
    new_max = out_mask & (after == neighborhood(after)) & ~neighborhood(in_mask)
    strongest = target[..., 36:1165].max(axis=1).argmax(axis=1) + 36
    raw_range = power(raw[:, 1])[..., 36:1165].max(axis=1).argmax(axis=1) + 36
    axes = (1, 2)
    return dict(error=strongest-truth, raw_error=raw_range-truth,
                new_peak=new_max.any(axis=axes), raw_alarm=in_mask.any(axis=axes),
                out_alarm=out_mask.any(axis=axes),
                silent_to_alarm=out_mask.any(axis=axes) & ~in_mask.any(axis=axes))


def energy(x):
    return np.sum(np.abs(x.astype(np.complex128)) ** 2, axis=(-1, -2))


def network_response(net, y, family):
    if family == 'hybrid':
        return restore(net, family, y, 96)['main']
    flat = y.reshape(-1, 1800)
    restored = np.empty_like(flat)
    for lo in range(0, len(flat), 96):
        batch = flat[lo:lo+96]
        iq = torch.from_numpy(np.stack((batch.real, batch.imag), 1)).cuda()
        corr = net(iq).cpu().numpy()
        restored[lo:lo+len(batch)] = batch - (corr[:, 0] + 1j*corr[:, 1])
    return restored.reshape(y.shape)


def regularizer(net, floor, rho):
    """Evaluate the original forward function with two constants supplied at runtime."""
    source = textwrap.dedent(inspect.getsource(hybrid.ReCoVPStage1.forward))
    replacements = {
        'math.log(9)': 'math.log(1 + reference_rho)',
        'precision = 1e-4 +': 'precision = regularization_floor +',
        'right = torch.linalg.solve(normal, basis.mH)': 'right = None',
        'basis @ (right @ yd[..., None])': 'basis @ torch.linalg.solve(normal, basis.mH @ yd[..., None])',
    }
    for before, after in replacements.items():
        assert source.count(before) == 1
        source = source.replace(before, after)
    namespace = dict(vars(hybrid), reference_rho=rho, regularization_floor=floor)
    exec(compile(source, '<frozen_regularizer>', 'exec'), namespace)
    net.stage1.forward = types.MethodType(namespace['forward'], net.stage1)


def diagnostic(net, task, spec, data, family):
    sections = []
    if task == 'regularizer':
        regularizer(net, *spec)
    for lo in range(0, 256, 16):
        s, j, e = (data[k][lo:lo+16] for k in ('s', 'j', 'epsilon'))
        if task == 'regularizer':
            x = states_from_components(s, j, e)
            out = network_response(net, x, family)
            value = dict(E_U=energy(out[:, 3]-(s+e))/energy(s+e),
                         D_S=energy((out[:, 3]-out[:, 2])-s)/energy(s),
                         E_0=(energy(out[:, 0]-e)+energy(out[:, 1]-(s+e)))/(energy(e)+energy(s+e)),
                         E_epsilon=energy(out[:, 0]-e)/energy(e))
        else:
            snr, jsr = spec
            j = j * np.float32(10 ** (jsr/20))
            e = e * np.float32(10 ** (-snr/20))
            x = np.stack((j+e, s+j+e), axis=1)
            out = network_response(net, x, family)
            value = dict(E_U=energy(out[:, 1].astype(np.complex128)-(s.astype(np.complex128)+e)) /
                         energy(s.astype(np.complex128)+e),
                         D_S=energy((out[:, 1].astype(np.complex128)-out[:, 0])-s)/energy(s))
            if task.startswith('peak'):
                truth = target_peak_range(s.reshape(-1, 8, 1800))
                assert ((truth >= 36) & (truth < 1165)).all()
                value.update({k: a.reshape(len(s), 3) for k, a in peak_metrics(x, out, truth).items()})
        sections.append(value)
    return {k: np.concatenate([s[k] for s in sections]) for k in sections[0]}


@torch.inference_mode()
def run(task, folder):
    assert SERVER_MODE and sha(ROOT / 'tools/vp_1103_recovp_hybrid.py') == ROOT_SHA
    configure()
    family = 'hybrid'
    if task == 'regularizer':
        path, specs = DEV, SENSITIVITY
        net, _, digest = load_model()
        assert digest == PRIMARY_SHA
        sources = verified_job('10_hybrid_same_eval_e256_97')[-1]
    else:
        path = MASTER_PATH
        assert sha(path) == MASTER_SHA
        if task.startswith('peak'):
            _, ref, seed = task.split('_')
            assert ref in ('same', 'clean', 'indep') and int(seed) in SEEDS
            job_id = f'10_hybrid_{ref}_eval_e256_{seed}'
            specs = PEAK_GRID
        elif task == 'mred_grid':
            job_id = '13_mred_same_eval_e256_97'
            specs = [(c['snr'], c['jsr']) for c in cells('main')]
        else:
            raise ValueError(task)
        job, checkpoint, digest, sources = verified_job(job_id)
        family = job['model']
        net = build(family, job.get('steps'))
        payload = torch.load(checkpoint, weights_only=False, map_location='cpu')
        net.load_state_dict(payload.get('model', payload.get('state')), strict=True)
        net = net.eval().cuda()
        if family == 'hybrid':
            variant(net, 'B1')
    data_sha = frozen_data(path)
    data = load_data(path)
    ids = data['parent_id'][:256]
    assert len(np.unique(ids)) == 256 and list(data['jam_types']) == ['direct', 'repeat', 'cyclic']
    plan = dict(task=task, code=sha(Path(__file__)), model_sha=ROOT_SHA, sources=sources,
                data=data_sha, weights=digest, parent_ids=ids.tolist(), settings=[list(x) for x in specs],
                solver='B1' if family=='hybrid' else 'none', device=os.environ['CUDA_VISIBLE_DEVICES'],
                ca=CA, reference='target-only compressed peak, global valid RD power argmax, ±1 bin',
                new_peak='3x3 CA-ratio local maximum above CA with no raw detection in the same neighborhood',
                torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__)
    registration = folder / 'plan.json'
    if registration.exists():
        assert read(registration) == plan
    else:
        write(registration, plan)
    binding = sha(registration)
    chunks = []
    for index, spec in enumerate(specs):
        path = folder / f'part_{index:03d}.npz'
        if not complete(path, binding):
            values = diagnostic(net, task, spec, data, family)
            save_chunk(path, binding, values)
        with np.load(path, allow_pickle=False) as part:
            chunks.append(dict(part))
        write(folder / 'progress.json', dict(done=len(chunks), total=len(specs), utc=now()))
    all_values = {key: np.stack([q[key] for q in chunks]) for key in chunks[0]}
    assert all(q.shape == (len(specs), 256, 3) for q in all_values.values())
    save_chunk(folder / 'result.npz', binding, dict(parent_id=ids, grid=np.asarray(specs), **all_values))
    write(folder / 'DONE.json', dict(task=task, utc=now(), parts=len(specs),
                                    sha256=sha(folder / 'result.npz'), binding=binding))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task')
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    run(args.task, args.folder)
