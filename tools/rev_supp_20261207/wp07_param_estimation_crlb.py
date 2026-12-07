from __future__ import annotations

import numpy as np

from common import DEV, MASTER, ROOT, csv_rows, read
from paper2.evaluation_1103_v4 import states_from_components
from paper2.radar_eval import FS_HZ, PRI_S, PRF_HZ, lfm_reference, pulse_compress
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, restore, source_paths, variant


def interpolate(values, peak, wrapped=False):
    n = values.shape[-1]
    if not wrapped and not 0 < peak < n - 1:
        return float(peak)
    left, center, right = values[(peak-1) % n], values[peak], values[(peak+1) % n]
    denominator = left - 2*center + right
    return float(peak + np.clip(.5*(left-right)/denominator, -.5, .5)) if denominator != 0 else float(peak)


def estimates(compressed, fft_bins=128):
    rd = np.abs(np.fft.fftshift(np.fft.fft(compressed, n=fft_bins, axis=0), axes=0))**2
    doppler, delay = np.unravel_index(rd.argmax(), rd.shape)
    d = interpolate(rd[:, delay], doppler, True)
    t = interpolate(rd[doppler], delay)
    return t, (d - fft_bins/2) / (fft_bins*PRI_S)


def run(folder, pulse_batch):
    configure()
    model, path, digest = load_model()
    variant(model, evaluation_backend())
    inputs = {path.relative_to(ROOT).as_posix(): digest}
    datasets = [DEV, *sorted((MASTER / 'validation').glob('*.npz'))]
    rows = []
    template = lfm_reference()
    frequencies = np.fft.fftfreq(len(template), 1 / FS_HZ)
    density = np.abs(np.fft.fft(template))**2
    frequency_variance = np.sum(density*frequencies**2)/density.sum() - (np.sum(density*frequencies)/density.sum())**2
    slow_variance = np.var(np.arange(8)*PRI_S)
    meter_per_sample = 299_792_458 / (2*FS_HZ)
    for source in datasets:
        expected = None if source == DEV else read(source.with_suffix('.receipt.json'))['sha256']
        inputs.update(frozen_data(source, expected))
        data = load_data(source)
        output = {}
        for lo in range(0, len(data['parent_id']), 8):
            ix = slice(lo, lo+8)
            s,j,e = [data[k][ix] for k in ('s','j','epsilon')]
            states = states_from_components(s,j,e)
            wave = restore(model, 'hybrid', states, pulse_batch)['main']
            target = pulse_compress(s)[0]
            template_snr = np.sum(np.abs(s)**2, axis=(-2, -1)) / np.mean(np.abs(e)**2, axis=(-2, -1)).clip(1e-24)
            for stage, restored in [('operational', wave[:,3]), ('increment', wave[:,3]-wave[:,2]),
                                     ('jammer_free_reference', s+e)]:
                pc = pulse_compress(restored)[0]
                for i in range(len(pc)):
                    for jtype, mode in enumerate(data['jam_types']):
                        expected_pc = target[i,jtype]
                        t0, d0 = estimates(expected_pc)
                        t, d = estimates(pc[i,jtype])
                        dr = (t-t0)*meter_per_sample
                        dd = (d-d0+PRF_HZ/2)%PRF_HZ-PRF_HZ/2
                        energy = np.sum(np.abs(expected_pc[:, round(t0)])**2).clip(1e-24)
                        coherent = np.abs(np.vdot(expected_pc[:, round(t0)], pc[i,jtype,:,round(t0)]))**2 / energy**2
                        information = 8*np.pi**2*template_snr[i,jtype]
                        snr = float(np.mean(data['snr_db'][lo+i]))
                        jsr = float(np.mean(data['jsr_db'][lo+i,jtype]))
                        key = (stage, str(mode), '[-30,-20)' if snr < -20 else '[-20,0]' if snr <= 0 else '(0,+inf)',
                               '<0' if jsr < 0 else '0_to_20' if jsr <= 20 else '>20')
                        output.setdefault(key, []).append((dr**2, dd**2, 10*np.log10(max(coherent, 1e-24)),
                                                          (299_792_458/2)**2/(information*frequency_variance),
                                                          1/(information*slow_variance)))
        for (stage, mode, snr, jsr), values in output.items():
            dr, dd, gain, tr_bound, fd_bound = np.mean(values, axis=0)
            rows.append(dict(dataset=source.stem, output=stage, mechanism=mode, snr_stratum=snr, jsr_stratum=jsr,
                             physical_parents=len(values), range_rmse_m=float(np.sqrt(dr)), doppler_rmse_hz=float(np.sqrt(dd)),
                             coherent_projection_power_db=float(gain), range_crlb_reference_m=float(np.sqrt(tr_bound)),
                             doppler_crlb_reference_hz=float(np.sqrt(fd_bound))))
        csv_rows(folder / 'FROZEN_PARAMETER_ESTIMATION.csv', rows)
    return dict(files=[folder / 'FROZEN_PARAMETER_ESTIMATION.csv'], inputs=inputs, sources=source_paths(),
                metrics={'locally_registered_datasets': len(datasets), 'rows': len(rows)}, checks={'frozen_only': True},
                skipped={'condition_grid': 'Local inputs cover native DEV and two frozen engineering cells. The full requested condition grid is unavailable as frozen arrays.',
                         'snr_gain_reference': 'Coherent projected power versus target reference is reported. Noise-relative accumulation gain needs a separate noise-estimation definition.'})
