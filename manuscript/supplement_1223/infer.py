"""Recover a complex pulse array using the specified ReCoVP-Hybrid checkpoint."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from vp_1103_recovp_hybrid import ReCoVPHybrid


CHECKPOINT_SHA = '432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed'


def load_receiver(weights, device):
    with weights.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != CHECKPOINT_SHA:
            raise ValueError('Expected the registered seed-97 epoch-512 archive.')
        stream.seek(0)
        # This particular verified training archive also carries optimizer/RNG state.
        checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
    model = ReCoVPHybrid()
    model.load_state_dict(checkpoint.get('model', checkpoint.get('state')), strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def recover(model, observations, batch):
    y = np.asarray(observations)
    if y.ndim < 1 or y.shape[-1] != 1800 or not np.iscomplexobj(y) or not y.size:
        raise ValueError('Expected a nonempty complex array with 1800 samples on its last axis.')
    if not np.isfinite(y).all() or batch < 1:
        raise ValueError('Use finite observations and a positive batch size.')
    pulses = y.reshape(-1, 1800)
    rms = np.sqrt(np.mean(np.abs(pulses.astype(np.complex128))**2, axis=1))
    if np.any((rms > 1e12) | ((rms > 0) & (rms < 1e-12))):
        raise ValueError('A nonzero input RMS lies outside the documented numerical domain.')
    result = np.empty(pulses.shape, dtype=np.complex64)
    device = next(model.parameters()).device
    for start in range(0, len(pulses), batch):
        stop = start + batch
        values = np.ascontiguousarray(pulses[start:stop], dtype=np.complex64)
        output = model.factor(torch.from_numpy(values).to(device))['restored']
        result[start:stop] = output.cpu().numpy()
    if not np.isfinite(result).all():
        raise ArithmeticError('Nonfinite output')
    return result.reshape(y.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = load_receiver(args.weights, args.device)
    result = recover(model, np.load(args.input, allow_pickle=False), args.batch)
    with args.output.open('xb') as stream:
        np.save(stream, result, allow_pickle=False)
    print(f'{result.shape} {result.dtype} -> {args.output}')


if __name__ == '__main__':
    main()
