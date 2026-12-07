from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from common import ROOT, sha, write, read
from paper2.evaluation_1103_v4 import states_from_components
from paper2.radar_eval import mainlobe_guard, pulse_compress, target_peak_range
from receiver import frozen_data, load_data, load_model, measurements, restore, variant
from tools.paper2_baseline_suite.equal_pfa_suite import frame_scores
from wp00_protocol_audit import CAL, EVAL

POINTS = (0.01, 0.02, 0.05, 0.10)
METHODS = (('Hybrid', 'hybrid', 97, 512), ('PlainUNet', 'unet', 17, 256), ('U-Net-Tail', 'tail', 17, 256),
           ('CVED-Net', 'cvednet', None, 320), ('Max-TF', 'max_tf_isrj1', None, None),
           ('GMM-OMP', 'gmm_omp', None, None))


def npz_write(path, **arrays):
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as file:
        np.savez_compressed(file, **arrays)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def contrast(s, j, e, u, fd):
    values = measurements(s, j, e, u, fd)
    before = s + j + e
    output = u[:, 3]
    target = pulse_compress(s)[0]
    residual = pulse_compress(output - s)[0]
    target_power = (np.abs(target)**2).sum(-2)
    residual_power = (np.abs(residual)**2).sum(-2)
    truth = target_power.argmax(-1)
    guard = abs(np.arange(target_power.shape[-1]) - truth[..., None]) <= mainlobe_guard()
    main = np.max(np.where(guard, target_power, 0), axis=-1).clip(1e-24)
    main_sum = np.sum(np.where(guard, target_power, 0), axis=-1).clip(1e-24)
    combined_power = (np.abs(pulse_compress(output)[0])**2).sum(-2)
    combined_main = np.max(np.where(guard, combined_power, 0), axis=-1).clip(1e-24)
    combined_main_sum = np.sum(np.where(guard, combined_power, 0), axis=-1).clip(1e-24)
    out_of_peak = np.where(~guard, combined_power, 0)
    before_error = np.sum(np.abs(before - s - e)**2, axis=(-2, -1)).clip(1e-24)
    after_error = np.sum(np.abs(output - s - e)**2, axis=(-2, -1)).clip(1e-24)
    result = {k: values[k] for k in ('pd', 'frame_pfa_jammer', 'u_nmse', 'damage', 'sjrif_db', 'false_peak_suppression_db')}
    result.update(pslr_db=10*np.log10(out_of_peak.max(-1).clip(1e-24) / combined_main),
                  islr_db=10*np.log10(out_of_peak.sum(-1).clip(1e-24) / combined_main_sum),
                  pc_sir_out_db=10*np.log10(main_sum / residual_power.sum(-1).clip(1e-24)),
                  jsr_improvement_db=10*np.log10(before_error / after_error))
    return result


def score_method(folder, method, pulse_batch, backend, *, calibration, contrast_metrics):
    name, family, seed, epoch = method
    directory = folder / 'scores' / name
    directory.mkdir(parents=True, exist_ok=True)
    if family in ('max_tf_isrj1', 'gmm_omp'):
        from tools.paper2_baseline_suite import classical_suite

        source = Path(classical_suite.__file__)
        model_path, model_sha = source, sha(source)

        def predict(states, j):
            return {'main': classical_suite.restore(family, states, j)}
    else:
        model, model_path, model_sha = load_model(family, seed, epoch)
        if family == 'hybrid':
            variant(model, backend)

        def predict(states, _):
            return restore(model, family, states, pulse_batch)

    inputs = {model_path.relative_to(ROOT).as_posix(): model_sha}
    outputs = {}
    roles = [('cal', CAL), ('eval', EVAL)] if calibration else [('eval', EVAL)]
    for role, path in roles:
        data_binding = frozen_data(path)
        inputs.update(data_binding)
        data = load_data(path)
        target_index = target_peak_range(data['s'][:, 0])
        collected = {}
        for lo in range(0, len(target_index), 16):
            hi = min(lo + 16, len(target_index))
            block_path = directory / f'{role}_{lo:04d}.npz'
            sidecar = block_path.with_suffix('.json')
            identity = dict(input_sha256=inputs, method=name, solver=backend, first=lo, last=hi,
                            contrast_metrics=contrast_metrics, metrics_source_sha256=sha(Path(__file__)))
            if sidecar.is_file() and block_path.is_file() and read(sidecar) == {**identity, 'file_sha256': sha(block_path)}:
                with np.load(block_path, allow_pickle=False) as archive:
                    scores = {key: archive[key] for key in archive.files}
            else:
                s, j, e = (data[key][lo:hi] for key in ('s', 'j', 'epsilon'))
                fd = data['doppler_hz'][lo:hi]
                states = states_from_components(s, j, e)
                scores = {}
                for label, restored in predict(states, j).items():
                    frame = frame_scores(restored, s, e, fd, target_index[lo:hi], role == 'eval')
                    if role == 'eval' and contrast_metrics:
                        frame.update(contrast(s, j, e, restored, fd))
                    scores.update({f'{label}.{key}': value for key, value in frame.items()})
                if not all(np.isfinite(value).all() for value in scores.values()):
                    raise ValueError(f'Nonfinite output at {name}/{role}/{lo}')
                npz_write(block_path, **scores)
                write(sidecar, {**identity, 'file_sha256': sha(block_path)})
                if hi % 128 == 0:
                    print(f'{name} {role}: {hi}/{len(target_index)} parents', flush=True)
            for key, value in scores.items():
                collected.setdefault(key, []).append(value)
        outputs[role] = {key: np.concatenate(value) for key, value in collected.items()}
        outputs[role].update(parent_id=data['parent_id'], jam_types=data['jam_types'], snr_db=data['snr_db'])
        locked = directory / f'{role.upper()}_SCORES.npz'
        npz_write(locked, **outputs[role])
        write(locked.with_suffix('.json'), dict(inputs=inputs, file_sha256=sha(locked), method=name,
                                                backend=backend, physical_parents=len(target_index)))
        del data
    return outputs, inputs


def strata(data):
    snr = np.asarray(data['snr_db']).mean(-1)
    return {'all': np.ones(len(snr), dtype=bool), 'extreme': (snr >= -30) & (snr < -20),
            'ordinary': (snr >= -20) & (snr <= 0), 'positive': snr > 0}
