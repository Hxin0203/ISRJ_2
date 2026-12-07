from __future__ import annotations

import csv

import numpy as np
import torch

from common import DEV, MASTER, ROOT, SEEDS, csv_rows, sha, write
from receiver import (configure, evaluation_backend, frozen_data, load_data, load_model, restore, source_paths, variant)
from tools.submission_critical_eval import COMPARISON_SNRS

HISTORICAL = ROOT / 'manuscript/v14_seed97_512/tables/MAIN_STRATA.csv'


def powers(x):
    return np.sum(np.abs(x.astype(np.complex128))**2, axis=(-2, -1))


def diagnostic(model, clean, noise, pulse_batch):
    y = clean + noise
    parts = {k: [] for k in ('stage1', 'final', 'rho', 'window_duty', 'lambda', 'alpha')}
    with torch.inference_mode():
        for batch in torch.from_numpy(y.reshape(-1, 1800)).split(pulse_batch):
            value = model.factor(batch.cuda())
            strongest = value['rho'].argmax(-1)[:, None]
            parts['stage1'].append(value['stage1_restored'].cpu().numpy())
            parts['final'].append(value['restored'].cpu().numpy())
            parts['rho'].append(value['rho'].amax(-1).cpu().numpy())
            parts['window_duty'].append(value['mask'].mean(-1).gather(-1, strongest).cpu().numpy())
            parts['lambda'].append(value['precision'].amin(-1).cpu().numpy())
            parts['alpha'].append(value['alpha'].cpu().numpy())
    denominator = powers(y).clip(1e-24)
    first, final = [np.concatenate(parts[k]).reshape(y.shape) for k in ('stage1', 'final')]
    first_error = first - y
    second_error = final - first
    error = final - y
    gain = (clean.conj() * error).sum((-2, -1)) / powers(clean).clip(1e-24) + 1
    cross = 2 * np.real((first_error.astype(np.complex128).conj() * second_error).sum((-2, -1))) / denominator
    return dict(stage1_e10=float(np.mean(powers(first_error) / denominator)),
                stage2_standalone_e10=float(np.mean(powers(second_error) / denominator)),
                stage_cross_e10=float(cross.mean()), final_e10=float(np.mean(powers(error) / denominator)),
                gain_amplitude_error=float(np.mean((np.abs(gain) - 1)**2)),
                gain_phase_error=float(np.mean(2 * np.abs(gain) * (1 - np.cos(np.angle(gain))))),
                orthogonal_error=float(np.mean(powers(error - (gain - 1)[:, None, None] * clean) / powers(clean).clip(1e-24))),
                **{k: float(np.concatenate(parts[k]).mean()) for k in ('rho', 'window_duty', 'lambda', 'alpha')})


def historical_condition(model, clean, noise, pulse_batch):
    target_state = (clean + noise).astype(np.complex64)
    pair = np.stack((noise, target_state)).astype(np.complex64)
    restored = restore(model, 'hybrid', pair, pulse_batch)
    first = (restored['stage1'] - pair).astype(np.complex128)
    second = (restored['main'] - restored['stage1']).astype(np.complex128)
    total = (restored['main'] - pair).astype(np.complex128)
    denominator = powers(pair[0]) + powers(pair[1])
    return dict(stage1_e0=float(np.mean((powers(first[0])+powers(first[1]))/denominator)),
                stage2_alone_e0=float(np.mean((powers(second[0])+powers(second[1]))/denominator)),
                cross_e0=float(np.mean(2*np.sum(np.real(first.conj()*second),axis=(0,-2,-1))/denominator)),
                total_e0=float(np.mean((powers(total[0])+powers(total[1]))/denominator)))


def run(folder, pulse_batch):
    configure()
    inputs = frozen_data(DEV)
    data = load_data(DEV, ('s', 'epsilon', 'parent_id'))
    clean, raw_noise = [data[k][:, 0] for k in ('s', 'epsilon')]
    # Whole-CPI energy SNR is a new, explicit receiver-only diagnostic convention.
    ratio = np.sqrt(powers(clean) / powers(raw_noise).clip(1e-24))[:, None, None]
    base_noise = (raw_noise * ratio).astype(np.complex64)
    master_path = MASTER / 'components/test_0_0.npz'
    inputs.update(frozen_data(master_path))
    master_data = load_data(master_path, ('s','epsilon','parent_id'))
    hist_rows = []
    rows, missing = [], {}
    backend = evaluation_backend()
    for epoch in (512, 256):
        for seed in SEEDS:
            try:
                model, path, digest = load_model('hybrid', seed, epoch)
            except (FileNotFoundError, ValueError) as error:
                missing[f'{seed}/{epoch}'] = str(error)
                continue
            inputs[path.relative_to(ROOT).as_posix()] = digest
            variant(model, backend, capture=True)
            for snr in range(-20, 21, 2):
                noise = (base_noise * 10**(-snr / 20)).astype(np.complex64)
                rows.append(dict(seed=seed, epoch=epoch, snr_db=snr, solver=backend,
                                 physical_parents=len(clean), **diagnostic(model, clean, noise, pulse_batch)))
            for snr in (level for level in COMPARISON_SNRS if level > 0):
                controls = []
                for mechanism in range(master_data['s'].shape[1]):
                    signal = master_data['s'][:256,mechanism]
                    noise = master_data['epsilon'][:256,mechanism] * np.float32(10**(-snr/20))
                    controls.append(historical_condition(model, signal, noise, pulse_batch))
                hist_rows.append(dict(seed=seed,epoch=epoch,snr_db=snr,physical_parents=256,
                                      **{k:float(np.mean([c[k] for c in controls])) for k in controls[0]}))
            csv_rows(folder / 'CLEAN_TARGET_E10_BY_SEED.csv', rows)
            csv_rows(folder / 'HISTORICAL_POSITIVE_E0_BY_SEED.csv', hist_rows)
            print(f'WP-09 {seed}/{epoch} complete', flush=True)
    positive = [r for r in rows if r['epoch'] == 512 and r['snr_db'] > 0]
    primary = [r for r in positive if r['seed'] == 97]
    first, second, cross, final = (float(np.mean([r[k] for r in primary])) for k in
                                   ('stage1_e10', 'stage2_standalone_e10', 'stage_cross_e10', 'final_e10'))
    breakdown = {str(seed): float(np.mean([r['final_e10'] for r in positive if r['seed'] == seed]))
                 for seed in sorted({r['seed'] for r in positive})}
    with HISTORICAL.open(encoding='utf-8',newline='') as file:
        reference = {r['method']:float(r['E_0']) for r in csv.DictReader(file) if r['stratum']=='positive'}
    inputs[HISTORICAL.relative_to(ROOT).as_posix()] = sha(HISTORICAL)
    hist = {}
    for label,seed,epoch in [('Hybrid seed97 epoch512',97,512),('Hybrid67 epoch256',67,256)]:
        selected = [r for r in hist_rows if r['seed']==seed and r['epoch']==epoch]
        values = {key:float(np.mean([r[key] for r in selected])) for key in ('stage1_e0','stage2_alone_e0','cross_e0','total_e0')}
        hist[f'{seed}/{epoch}'] = {**values, 'historical_e0':reference[label], 'absolute_difference':abs(values['total_e0']-reference[label])}
    historical_primary = hist['97/512']
    summary = dict(e10_seed97_positive_grid=dict(stage1=first, stage2_alone=second, cross=cross, final=final),
                   e10_by_seed512_positive_grid=breakdown, historical_positive_e0=hist, gate_summary_zh=[
                       f'seed 97 的正 SNR 网格均值中，第一阶段 E10 为 {first:.6g}，第二阶段单独贡献为 {second:.6g}，交叉项为 {cross:.6g}，总 E10 为 {final:.6g}。',
                       f'按历史正 SNR 主表协议，seed 97 的本机合并 E0 为 {historical_primary["total_e0"]:.6g}。其中第一阶段为 {historical_primary["stage1_e0"]:.6g}，第二阶段单独贡献为 {historical_primary["stage2_alone_e0"]:.6g}，交叉项为 {historical_primary["cross_e0"]:.6g}。',
                   ])
    write(folder / 'E10_SUMMARY.json', summary)
    return dict(files=[folder / 'CLEAN_TARGET_E10_BY_SEED.csv',folder / 'HISTORICAL_POSITIVE_E0_BY_SEED.csv',folder / 'E10_SUMMARY.json'],
                inputs=inputs,sources=[*source_paths(), ROOT/'tools/submission_critical_eval.py'],metrics=summary,
                checks={'energy_identity': abs(first+second+cross-final) < 2e-8,
                        'historical_e0_reproduced': all(r['absolute_difference'] < 1e-5 for r in hist.values())},skipped=missing)
