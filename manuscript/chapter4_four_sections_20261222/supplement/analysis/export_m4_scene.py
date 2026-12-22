"""Convert the selected measured frame to non-IQ plotting data."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat


def db(power, reference, floor=-85):
    return 10 * np.log10(np.maximum(power / reference, 10 ** (floor / 10)))


def export(cache, out):
    scene = json.loads((cache / "selected_scene.json").read_text(encoding="utf-8"))
    path = cache / f"case_{scene['case']:02}.npz"
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == scene["server_plot_input_sha256"]
    runs = pd.concat([
        pd.read_csv(cache / f"m4_{name}_cases.csv").assign(series=name)
        for name in ("high_snr", "continuation")
    ], ignore_index=True)
    assert runs.case.nunique() == 20 and runs.M.eq(4).all()
    assert runs.target_delay_bin.between(600, 800).all()
    assert scene["ridge_windows"] == scene["ridge_windows_at_least_minus6"]
    runs.to_csv(out / "m4_candidate_results.csv", index=False, lineterminator="\n")
    with np.load(path, allow_pickle=False) as source:
        pulse = scene["pulse_1based"] - 1
        wave = np.stack([source[name][pulse] for name in ("u", "y", "first", "final")])
        interference = source["j"][pulse]
        window = source["window"][pulse]
        pc = source["pc"]
        stft = source["stft_power"]
        clean = source["s"][pulse]
    width = scene["width_samples"]
    first, stop = scene["checked_burst"]
    copy_edges = np.arange(first, stop + 1, width)
    copies = np.column_stack((copy_edges[:-1], copy_edges[1:]))
    assert len(copies) == 4 and all(interference[a:b].size == width for a, b in copies)
    ranges = np.arange(pc.shape[-1], dtype=float)
    work = int(scene["target_delay_bin"])
    s_lo, s_hi = scene["target_support"]
    assert np.array_equal(np.flatnonzero(clean), np.arange(s_lo, s_hi))
    stft_t = np.arange(stft.shape[-1]) * 4 + 39.5
    active = (stft_t >= s_lo + 16) & (stft_t < s_hi - 16)
    common = np.quantile(stft[0][:, active].max(axis=0), .95)
    stft_db = db(stft, common)
    rms = np.sqrt(np.mean(abs(wave[0, s_lo:s_hi]) ** 2))
    amplitude = abs(wave) / rms
    amplitude_error = amplitude[1:] - amplitude[0]
    phase_error = np.rad2deg(np.angle(wave[1:] * wave[0].conj()))
    phase_error[:, abs(wave[0]) < .25 * rms] = np.nan
    profile = (abs(pc) ** 2).mean(axis=1)
    rd = abs(np.fft.fftshift(np.fft.fft(pc, n=64, axis=1), axes=1)) ** 2
    rd_db = db(rd, rd[0].max())
    fd_khz = np.fft.fftshift(np.fft.fftfreq(rd.shape[1], 30e-6)) / 1000
    readings = []
    off_target = abs(ranges - work) > 12
    for idx, label in enumerate(("reference", "input", "stage1", "output")):
        readings.append(dict(
            stage=label, strongest_delay_bin=int(profile[idx].argmax()),
            target_pc_power_db=float(db(profile[idx, work], profile[0, work])),
            strongest_off_target_rd_db=float(rd_db[idx][:, off_target].max()),
            target_rd_peak_db=float(rd_db[idx, :, work].max()),
        ))
    scene.update(rx_samples=1800, pc_delay_bins=int(len(ranges)), range_guard_bins=12,
                 copy_intervals_samples=copies.tolist(), copy_intervals_us=(copies / 60).tolist(),
                 stft_window=80, stft_hop=4, stft_fft=512,
                 native_doppler_spacing_hz=1 / (8 * 30e-6), rd_display_fft=64,
                 stft_reference_power=float(common), readouts=readings,
                 plotted_stft_limits_db=[-15, 15],
                 process_reference_rms=float(rms),
                 process_time_limits_us=[11.0, 25.0],
                 plotted_window_definition="maximum of the 16 normalized candidate masks at each sample",
                 pulse_refinement_error_reduction=1-scene["pulse_E_U_final"]/scene["pulse_E_U_stage1"])
    (out / "m4_selected_scene.json").write_text(json.dumps(scene, indent=2), encoding="utf-8")
    savemat(
        out / "figure3_4_plot_values.mat",
        dict(t=np.arange(1800) / 60, amp=amplitude, stft=stft_db, t_stft=stft_t / 60,
             frequency=np.fft.fftshift(np.fft.fftfreq(512, d=1 / 60e6)) / 1e6,
             stft_limits=np.array([-15, 15]),
             copies_us=copies / 60, zoom_us=np.array([first - 20, stop + 20]) / 60,
             process_xlim_us=np.array([11.0, 25.0]),
             target_region_us=np.array([s_lo, s_hi]) / 60,
             remove_amp=abs(wave[1] - wave[3]) / rms, simulated_j_amp=abs(interference) / rms,
             first_remove_amp=abs(wave[1] - wave[2]) / rms,
             recovery_residual_amp=abs(wave[2:] - wave[0]) / rms,
             window_score=window, amplitude_error=amplitude_error, phase_error=phase_error,
             pc_db=db(profile, profile[0, work]), rd_db=rd_db, fd_khz=fd_khz, target_bin=work,
             range_bins=ranges),
        do_compression=True, oned_as="row",
    )
    print(json.dumps(scene, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.cache, args.out)
