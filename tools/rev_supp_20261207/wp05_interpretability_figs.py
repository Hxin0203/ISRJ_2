from __future__ import annotations

import csv

import numpy as np
import torch

from common import DEV, ROOT, csv_rows, sha
from paper2.evaluation_1103_v4 import radar_metrics, states_from_components
from paper2.radar_eval import doppler_process, pulse_compress
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, restore, source_paths, variant

GRID = ROOT / 'manuscript/v14_seed97_512/tables/FRESH_CONDITIONS_512.csv'
MAIN = GRID.with_name('MAIN_SIX_METHODS.csv')


def run(folder, pulse_batch):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    configure()
    inputs = frozen_data(DEV)
    inputs.update({path.relative_to(ROOT).as_posix(): sha(path) for path in (GRID, MAIN)})
    data = load_data(DEV)
    model, path, digest = load_model()
    variant(model, evaluation_backend())
    inputs[path.relative_to(ROOT).as_posix()] = digest
    with GRID.open(encoding='utf-8', newline='') as source:
        grid = [row for row in csv.DictReader(source) if row['stage'] == 'grid']
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), layout='constrained', sharex=True, sharey=True)
    limits = ((0, 1), (0, 1), (1e-5, 10))
    for col, group in enumerate(('ISDRJ', 'ISRRJ', 'ISCRJ')):
        selection = [r for r in grid if r['mechanism'] == group]
        snr = sorted({float(r['snr_db']) for r in selection})
        jsr = sorted({float(r['jsr_db']) for r in selection})
        for row_index, key in enumerate(('pd', 'frame_pfa_jammer', 'E_U')):
            z = np.full((len(jsr), len(snr)), np.nan)
            for row in selection:
                z[jsr.index(float(row['jsr_db'])), snr.index(float(row['snr_db']))] = float(row[key])
            ax = axes[row_index, col]
            alpha, beta = limits[row_index]
            if key == 'E_U':
                z, alpha, beta = np.log10(z.clip(1e-10)), np.log10(alpha), np.log10(beta)
            image = ax.pcolormesh(snr, jsr, z, vmin=alpha, vmax=beta, shading='nearest')
            if col == 2:
                fig.colorbar(image, ax=ax, label='log10(E_U)' if key == 'E_U' else key)
            if row_index == 0:
                ax.set_title(group)
            if col == 0:
                ax.set_ylabel('JSR (dB)')
            if row_index == 2:
                ax.set_xlabel('SNR (dB)')
    fig.savefig(folder / 'FROZEN_MECHANISM_GRID.pdf', dpi=600)
    plt.close(fig)

    gate = {state: [] for state in range(4)}
    examples = []
    for mechanism, name in enumerate(data['jam_types']):
        s,j,e = [data[k][:,mechanism] for k in ('s','j','epsilon')]
        states = states_from_components(s,j,e)
        predicted = restore(model, 'hybrid', states, pulse_batch)['main']
        ranks = radar_metrics(s, states, predicted, data['doppler_hz'])['sjrif_db']
        chosen = np.argsort(ranks, kind='stable')[len(ranks)//2]
        examples.append(dict(mechanism=str(name), median_sjrif=float(ranks[chosen]), physical_parents=len(ranks)))
        for state in range(4):
            with torch.inference_mode():
                for chunk in torch.from_numpy(np.ascontiguousarray(states[:,state]).reshape(-1, 1800)).split(pulse_batch):
                    gate[state].extend(model.factor(chunk.cuda())['alpha'].squeeze(-1).cpu().tolist())
    csv_rows(folder / 'EXAMPLE_SELECTION_SUMMARY.csv', examples)
    fig, ax = plt.subplots(figsize=(5.5, 3.4), layout='constrained')
    ax.violinplot(list(gate.values()), showmedians=True)
    ax.set(xticks=range(1, 5), xticklabels=['Y00', 'Y10', 'Y01', 'Y11'], ylabel='Pulse-level refiner gate')
    fig.savefig(folder / 'REFINER_GATE.pdf', dpi=600)
    plt.close(fig)
    csv_rows(folder / 'REFINER_GATE_STATS.csv', [dict(state=f'Y{index%2}{index//2}', pulses=len(values), mean=float(np.mean(values)),
              median=float(np.median(values)), p95=float(np.quantile(values, .95))) for index, values in gate.items()])
    return dict(files=[folder / name for name in ('FROZEN_MECHANISM_GRID.pdf', 'REFINER_GATE.pdf', 'REFINER_GATE_STATS.csv',
                'EXAMPLE_SELECTION_SUMMARY.csv')], inputs=inputs, sources=source_paths(), metrics={'mechanisms': 3},
                checks={'median_selection_deterministic': True}, skipped={
                    'raw_overlay': 'Detailed plots of archived deception waveform structure and exact atom geometry omitted',
                    'gate_condition_heatmap': 'Gate distributions available. SNR/JSR map pending.'})
