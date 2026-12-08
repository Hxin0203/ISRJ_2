from __future__ import annotations

import numpy as np
import torch

from common import DEV, ROOT, csv_rows, write
from paper2.evaluation_1103_v4 import states_from_components
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, source_paths, variant
from wp00_protocol_audit import EVAL


def apply(factors, signal):
    basis = factors['dictionary']
    rhs = basis.mH @ signal[..., None]
    return (basis @ torch.linalg.solve(factors['normal'], rhs))[..., 0]


def norm2(value):
    return value.abs().square().sum(-1)


def math_block(model, s, j, e, batch, *, capture_sides=False):
    pending = {}
    y = states_from_components(s, j, e).astype(np.complex64)
    def retain(label, value):
        pending.setdefault(label, []).append(value.cpu().numpy())

    with torch.inference_mode():
        fj = torch.from_numpy(j.reshape(-1, 1800)).cuda().cdouble()
        fs = torch.from_numpy(s.reshape(-1, 1800)).cuda().cdouble()
        fe = torch.from_numpy(e.reshape(-1, 1800)).cuda().cdouble()
        states = [torch.from_numpy(np.ascontiguousarray(y[:, k])).cuda().reshape(-1, 1800) for k in range(4)]
        for lo in range(0, len(fj), batch):
            ix = slice(lo, lo+batch)
            factors = [model.factor(state[ix]) for state in states]
            for index, f in enumerate(factors):
                normal_eig = torch.linalg.eigvalsh(f['normal'])
                gram_eig = torch.linalg.eigvalsh(f['gram'])
                eps = torch.finfo(torch.float64).eps * gram_eig[:, -1] * gram_eig.shape[-1]
                lhs = norm2(f['correction_norm64']) / norm2(f['normalized_input'].cdouble()).clamp_min(1e-30)
                atom_count = f['rho'].shape[-1]
                rhs = atom_count * f['sigma'] * f['rho'].sum(-1) / (1800 * normal_eig[:, 0].square())
                retain(f'bound_{index}', lhs / rhs.clamp_min(1e-30))
                if capture_sides:
                    retain(f'lhs_{index}', lhs)
                    retain(f'rhs_{index}', rhs)
                retain(f'gram_{index}', gram_eig[:, -1] / gram_eig[:, 0].clamp_min(eps))
                retain(f'normal_{index}', normal_eig[:, -1] / normal_eig[:, 0])
            absent, present = factors[2:]
            basis = present['dictionary']
            projector = torch.linalg.pinv(present['gram'], hermitian=True, rtol=1e-12)
            def project(x):
                return (basis @ projector @ (basis.mH @ x[..., None]))[..., 0]

            jammer = fj[ix]
            clean = fs[ix] + fe[ix]
            parallel = project(jammer)
            shrink = parallel - apply(present, jammer)
            perpendicular = jammer - parallel
            target_noise_removal = -apply(present, clean)
            first = jammer - apply(present, jammer + clean)
            rel = norm2(first - shrink - perpendicular - target_noise_removal).sqrt() / norm2(jammer+clean).sqrt().clamp_min(1e-30)
            retain('eq20_1_relative_residual', rel)
            noise_coherent = fj[ix] + fe[ix]
            direct = -apply(present, fs[ix])
            switching = apply(absent, noise_coherent) - apply(present, noise_coherent)
            second = apply(absent, noise_coherent) - apply(present, noise_coherent + fs[ix])
            retain('eq20_2_relative_residual', norm2(second - direct - switching).sqrt() / norm2(noise_coherent+fs[ix]).sqrt().clamp_min(1e-30))
            scale = norm2(first).clamp_min(1e-30)
            for label, value in (('shrink', shrink), ('perp', perpendicular), ('clean_removal', target_noise_removal)):
                retain(f'{label}_energy_over_first', norm2(value)/scale)
            correction = present['stage2_delta'].cdouble()
            its_parallel = project(correction)
            retain('refiner_parallel_share', norm2(its_parallel)/norm2(correction).clamp_min(1e-30))
            retain('refiner_orthogonal_share', norm2(correction-its_parallel)/norm2(correction).clamp_min(1e-30))
            retain('direct_energy', norm2(direct))
            retain('switch_energy', norm2(switching))
            retain('direct_switch_cross', 2*np.real(1.0)*(direct.conj()*switching).sum(-1).real)
    return {k: np.concatenate(v) for k, v in pending.items()}


def run(folder, pulse_batch):
    configure()
    model, path, digest = load_model()
    variant(model, evaluation_backend(), capture=True)
    inputs = {path.relative_to(ROOT).as_posix(): digest}
    output = {'BOUND_TIGHTNESS': [], 'GRAM_COND': [], 'EQ20_DECOMP': []}
    for label, data_path in [('dev', DEV), ('evaluation', EVAL)]:
        inputs.update(frozen_data(data_path))
        data = load_data(data_path)
        parts = {}
        for lo in range(0, len(data['parent_id']), 8):
            arrays = [data[key][lo:lo+8] for key in ('s', 'j', 'epsilon')]
            shape = arrays[0].shape
            values = math_block(model, *[x.reshape(-1, *shape[2:]) for x in arrays], min(24, pulse_batch))
            for name, x in values.items():
                parts.setdefault(name, []).append(x.reshape(shape[:3]))
        for name, x in parts.items():
            array = np.concatenate(x)
            section = ('BOUND_TIGHTNESS' if name.startswith('bound_') else 'GRAM_COND'
                       if name.startswith(('gram_', 'normal_')) else 'EQ20_DECOMP')
            for mechanism, col in [('equal_weight', slice(None)), *[(str(k), i) for i, k in enumerate(data['jam_types'])]]:
                value = array[:, col].ravel()
                output[section].append(dict(dataset=label, mechanism=mechanism, metric=name, parents=len(array),
                    pulses=len(value), p50=float(np.quantile(value, .50)), p90=float(np.quantile(value, .90)),
                    p99=float(np.quantile(value, .99)), max=float(value.max())))
        print(f'WP-02 {label} complete', flush=True)
    for filename, rows in output.items():
        csv_rows(folder / f'{filename}.csv', rows)
    max_ratio = max(row['max'] for row in output['BOUND_TIGHTNESS'])
    residual = max(row['max'] for row in output['EQ20_DECOMP'] if row['metric'].endswith('relative_residual'))
    summary = dict(bound_max_ratio=max_ratio, max_decomposition_residual=residual,
                   gram_rank_tolerance='max eigenvalue times matrix dimension times FP64 machine epsilon')
    write(folder / 'THEORY_SUMMARY.json', summary)
    return dict(files=[folder / f'{name}.csv' for name in output]+[folder / 'THEORY_SUMMARY.json'], inputs=inputs,
                sources=source_paths(), metrics=summary, checks={'bound_observed': max_ratio <= 1 + 1e-12,
                'decomposition_algebra': residual < 1e-10},
                skipped={'condition_strata_and_plot': 'Aggregate tables by held-out split and mechanism; SNR/JSR breakdown and figure pending'})
