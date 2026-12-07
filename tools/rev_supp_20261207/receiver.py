from __future__ import annotations

import ast
import inspect
import sys
import textwrap
import types

import numpy as np
import torch

from common import CODE, OUT, ROOT, read, sha
from frozen_import import checkpoint
from paper2.evaluation_1103_v4 import group_metrics, radar_metrics, states_from_components
from tools import vp_1103_recovp_hybrid as frozen

CVE_PATH = ROOT / 'outputs/wp7_external/cvednet_e320.pt'
CVE_SHA = '8cbdad0225b315ba34d0f2b3ed8d456995760eba0d2498b515087f7da923663a'
SOLVE = '''right = torch.linalg.solve(normal, basis.mH)
correction_norm = (basis @ (right @ yd[..., None]))[..., 0]'''
BACKENDS = {
    'B0': 'coeff = right @ yd[..., None]',
    'B1': 'coeff = torch.linalg.solve(normal, rhs)',
    'B2': 'coeff = torch.cholesky_solve(rhs, torch.linalg.cholesky(normal))',
    'B3': ('approx = torch.linalg.solve(normal.cfloat(), rhs.cfloat()).cdouble()\n'
           'coeff = approx + torch.linalg.solve(normal.cfloat(), (rhs - normal @ approx).cfloat()).cdouble()'),
    'B4': 'coeff = torch.linalg.solve(normal.cfloat(), rhs.cfloat()).cdouble()',
}


def configure():
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable on the local workstation')


def variant(model, backend='B0', anchors=16, capture=False):
    """Keep the frozen feature calculations and replace only the linear solve."""
    if backend == 'B0' and anchors == 16 and not capture:
        model.stage1.forward = types.MethodType(frozen.ReCoVPStage1.forward, model.stage1)
        return model
    source = textwrap.dedent(inspect.getsource(frozen.ReCoVPStage1.forward))
    frozen_pair = '\n    '.join(SOLVE.splitlines())
    if source.count(frozen_pair) != 1 or source.count('"precision": precision, "rho": rho}') != 1:
        raise RuntimeError('Frozen solver source no longer matches the audited replacement')
    lines = ['rhs = basis.mH @ yd[..., None]',
             'right = torch.linalg.solve(normal, basis.mH)' if backend == 'B0' else 'right = None',
             *BACKENDS[backend].splitlines(), 'correction_norm = (basis @ coeff)[..., 0]']
    source = source.replace(frozen_pair, '\n    '.join(lines))
    source = source.replace('"precision": precision, "rho": rho}',
                            '"precision": precision, "rho": rho, "sigma": sigma, '
                            '"normal": normal, "coeff": coeff, "correction_norm64": correction_norm}')
    namespace = {**vars(frozen), 'ANCHOR_COUNT': anchors}
    anchor_code = textwrap.dedent(inspect.getsource(frozen._rect_k16_anchors))
    tree = ast.parse(anchor_code + '\n' + source)
    exec(compile(tree, str(inspect.getfile(frozen)), 'exec'), namespace)
    model.stage1.forward = types.MethodType(namespace['forward'], model.stage1)
    return model


def load_model(family='hybrid', seed=97, epoch=512):
    if family == 'cvednet':
        from functools import partial
        from tools.paper2_baseline_suite.external_suite import VENDOR_SHA

        if sha(CVE_PATH) != CVE_SHA:
            raise ValueError('CVED-Net checkpoint SHA mismatch')
        vendor = ROOT / 'tools/paper2_baseline_suite/cvednet_vendor'
        for name, digest in VENDOR_SHA.items():
            if sha(vendor / name) != digest:
                raise ValueError(f'CVED-Net vendor SHA mismatch: {name}')
        sys.path.insert(0, str(vendor))
        import cvednet_adapter

        net = cvednet_adapter.build_model('cuda')
        payload = torch.load(CVE_PATH, map_location='cpu', weights_only=True)
        net.load_state_dict(payload['model'], strict=True)
        net.eval()
        return partial(cvednet_adapter.infer_numpy, net, device='cuda'), CVE_PATH, CVE_SHA
    path, digest = checkpoint(family, seed, epoch)
    # Historical checkpoint envelopes include NumPy RNG objects.
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if (int(payload.get('seed', seed)) != seed or int(payload.get('epoch', epoch)) != epoch
            or int(payload.get('identity', {}).get('seed', seed)) != seed):
        raise ValueError(f'Checkpoint identity mismatch: {path}')
    if family == 'hybrid':
        model = frozen.ReCoVPHybrid()
    elif family in ('unet', 'tail'):
        from tools.unet_ablation.models import PlainUNet

        model = PlainUNet()
    else:
        raise ValueError(f'Unexpected model family {family}')
    model.load_state_dict(payload.get('model', payload.get('state')), strict=True)
    return model.cuda().eval(), path, digest


def load_data(path, keys=('s', 'j', 'epsilon', 'parent_id', 'doppler_hz', 'snr_db', 'jsr_db', 'jam_types')):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in keys}


def frozen_data(path, expected=None):
    name = path.relative_to(ROOT).as_posix()
    actual = sha(path)
    if expected is None:
        expected = read(OUT / 'WP00_protocol/PROTOCOL_SPEC.json')['data_sha256'][name]
    if actual != expected:
        raise ValueError(f'Frozen dataset SHA mismatch: {name}')
    return {name: actual}


def source_paths():
    return [CODE / 'receiver.py', ROOT / 'tools/vp_1103_recovp_hybrid.py',
            ROOT / 'paper2/radar_eval.py', ROOT / 'paper2/evaluation_1103_v4.py']


def evaluation_backend():
    validation = OUT / 'WP23_profiling/SOLVER_VALIDATION.json'
    if validation.is_file():
        checks = read(validation)['checks']
        if checks['fp64_forward_limit'] and checks['dev_detection_exact'] and checks['dev_continuous_within_fp32_roundoff']:
            return 'B1'
    return 'B0'


def restore(model, family, observations, pulse_batch):
    original = observations.shape
    flat = observations.reshape(-1, original[-1]).astype(np.complex64, copy=False)
    labels = ('main', 'stage1') if family == 'hybrid' else ('main',)
    output = {name: np.empty_like(flat) for name in labels}
    with torch.inference_mode():
        for lo in range(0, len(flat), pulse_batch):
            hi = min(lo + pulse_batch, len(flat))
            data = flat[lo:hi]
            if family == 'hybrid':
                factors = model.factor(torch.from_numpy(np.ascontiguousarray(data)).cuda())
                output['main'][lo:hi] = factors['restored'].cpu().numpy()
                output['stage1'][lo:hi] = factors['stage1_restored'].cpu().numpy()
                del factors
            elif family == 'cvednet':
                output['main'][lo:hi] = model(data, batch=pulse_batch)
            else:
                iq = np.stack((data.real, data.imag), axis=1)
                correction = model(torch.from_numpy(iq).cuda()).cpu().numpy()
                output['main'][lo:hi] = data - (correction[:, 0] + 1j * correction[:, 1])
    return {name: value.reshape(original) for name, value in output.items()}


def measurements(s, j, e, restored, fd):
    count, mechanisms, pulses, samples = s.shape
    s, j, e = [x.reshape(-1, pulses, samples).astype(np.complex128) for x in (s, j, e)]
    restored = restored.transpose(0, 2, 1, 3, 4).reshape(len(s), 4, pulses, samples)
    observed = states_from_components(s, j, e)
    values = group_metrics(s, j, e, restored)
    values.update(radar_metrics(s, observed, restored, np.repeat(fd, mechanisms)))
    return {k: v.reshape(count, mechanisms) for k, v in values.items()}


def evaluate_dev(model, pulse_batch, data):
    buffer = {}
    for lo in range(0, len(data['parent_id']), 4):
        block = slice(lo, lo + 4)
        s, j, e = [data[k][block] for k in ('s', 'j', 'epsilon')]
        states = states_from_components(s, j, e)
        outputs = restore(model, 'hybrid', states, pulse_batch)
        for stage, output in outputs.items():
            metrics = measurements(s, j, e, output, data['doppler_hz'][block])
            for key, value in metrics.items():
                buffer.setdefault(f'{stage}.{key}', []).append(value)
    return {key: np.concatenate(blocks) for key, blocks in buffer.items()}
