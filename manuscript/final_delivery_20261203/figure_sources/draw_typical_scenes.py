from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from paper2.radar_eval import FS_HZ, PRI_S, doppler_process, pulse_compress, target_peak_range
from tools import submission_figure_export


HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "figures"
OUT.mkdir(parents=True, exist_ok=True)

if not (submission_figure_export.SCRIPTS / "audit_panel_alignment.py").is_file():
    submission_figure_export.SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"

plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.linewidth": 0.75,
})

COLORS = {
    "input": "#D3544D",
    "reference": "#477AA6",
    "output": "#3A9475",
}
DISPLAY = {
    "input": "Interfered input",
    "reference": "Target + noise",
    "output": "ReCoVP-Hybrid",
}
CONDITIONS = {
    "typical_0_20": "SNR = 0 dB, JSR = 20 dB",
    "boundary_minus20_20": "SNR = −20 dB, JSR = 20 dB",
    "boundary_minus30_35": "SNR = −30 dB, JSR = 35 dB",
}


def load_pack(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def condition_data(pack: dict[str, np.ndarray], prefix: str) -> dict[str, object]:
    target_noise = pack[f"{prefix}_observed_target_noise"]
    interfered = pack[f"{prefix}_observed_interfered"]
    restored = pack[f"{prefix}_restored_interfered"]
    compressed = {
        "reference": pulse_compress(target_noise)[0],
        "input": pulse_compress(interfered)[0],
        "output": pulse_compress(restored)[0],
    }
    lags = pulse_compress(target_noise)[1]
    reference_profile = np.sqrt(np.mean(np.abs(compressed["reference"]) ** 2, axis=0))
    target_range = int(target_peak_range(pack[f"{prefix}_target_echo"]))
    target_index = int(np.argmin(np.abs(lags - target_range)))
    scale = float(reference_profile[target_index])
    profiles = {
        key: np.sqrt(np.mean(np.abs(value) ** 2, axis=0))
        for key, value in compressed.items()
    }
    guard = np.abs(lags - target_range) <= 24
    valid = (lags >= 36) & (lags < 1165) & ~guard
    false_index = int(np.flatnonzero(valid)[np.argmax(profiles["input"][valid])])
    return {
        "target_noise": target_noise,
        "compressed": compressed,
        "lags": lags,
        "profiles": profiles,
        "target_range": target_range,
        "target_index": target_index,
        "false_index": false_index,
        "scale": max(scale, np.finfo(float).tiny),
    }


def db_relative(values: np.ndarray, reference: float, floor_db: float = -65.0) -> np.ndarray:
    decibels = 20 * np.log10(np.maximum(np.abs(values), np.finfo(float).tiny) / reference)
    return np.maximum(decibels, floor_db)


def matched_doppler_curves(data: dict[str, object], range_index: int, nfft: int = 256):
    compressed = data["compressed"]
    frequencies = np.fft.fftshift(np.fft.fftfreq(nfft, d=PRI_S))
    native_frequencies = np.fft.fftshift(np.fft.fftfreq(8, d=PRI_S))
    smooth = {}
    native = {}
    for key, values in compressed.items():
        slow_time = values[:, range_index]
        smooth[key] = np.fft.fftshift(np.fft.fft(slow_time, n=nfft))
        native[key] = np.fft.fftshift(np.fft.fft(slow_time, n=8))
    reference_level = max(float(np.max(np.abs(smooth["reference"]))), np.finfo(float).tiny)
    return frequencies, native_frequencies, smooth, native, reference_level


def add_series_legend(fig, handles):
    fig.legend(
        handles,
        [DISPLAY[key] for key in ("input", "reference", "output")],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=3,
        frameon=False,
        handlelength=2.5,
    )


def draw_main(pack: dict[str, np.ndarray]) -> None:
    data = condition_data(pack, "typical_0_20")
    lags = data["lags"]
    target_range = data["target_range"]
    target_index = data["target_index"]
    false_index = data["false_index"]
    scale = data["scale"]
    ranges_m = (lags - target_range) * 299_792_458.0 / (2 * FS_HZ)
    profiles = data["profiles"]
    compressed = data["compressed"]

    plt.rcParams["axes.titlepad"] = 14
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.5), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.18, top=0.91, wspace=0.28, hspace=1.05)
    axes[0, 0].set_title("(a) Pulse-compression response", loc="left")
    axes[0, 1].set_title("(b) Doppler response at target range", loc="left")
    axes[1, 0].set_title("(c) Detail around strongest false peak", loc="left")
    axes[1, 1].set_title("(d) Doppler at the off-target peak", loc="left")

    styles = {
        "input": ("-", COLORS["input"]),
        "reference": ((0, (7, 3)), COLORS["reference"]),
        "output": ((0, (2, 2)), COLORS["output"]),
    }
    handles = []
    for key in ("input", "reference", "output"):
        line, = axes[0, 0].plot(
            ranges_m,
            db_relative(profiles[key], scale),
            linestyle=styles[key][0],
            color=styles[key][1],
            linewidth=1.2,
            label=DISPLAY[key],
        )
        handles.append(line)
    axes[0, 0].axvline(0, color="#777777", linewidth=0.65, linestyle=":")
    axes[0, 0].set_xlim(ranges_m.min(), ranges_m.max())

    frequencies, native_frequencies, smooth, native, reference_level = matched_doppler_curves(data, target_index)
    for key in ("input", "reference", "output"):
        axes[0, 1].plot(
            frequencies / 1e3,
            db_relative(smooth[key], reference_level),
            linestyle=styles[key][0],
            color=styles[key][1],
            linewidth=1.2,
        )
        axes[0, 1].plot(
            native_frequencies / 1e3,
            db_relative(native[key], reference_level),
            linestyle="none",
            marker="o",
            markersize=2.2,
            markeredgewidth=0,
            color=styles[key][1],
        )
    axes[0, 1].set_xlim(-1 / (2 * PRI_S * 1e3), 1 / (2 * PRI_S * 1e3))

    detail = np.abs(lags - lags[false_index]) <= 50
    detail_range = (lags[detail] - lags[false_index]) * 299_792_458.0 / (2 * FS_HZ)
    for key in ("input", "reference", "output"):
        axes[1, 0].plot(
            detail_range,
            db_relative(profiles[key][detail], scale),
            linestyle=styles[key][0],
            color=styles[key][1],
            linewidth=1.2,
        )
    axes[1, 0].axvline(0, color="#777777", linewidth=0.65, linestyle=":")

    frequencies, native_frequencies, smooth, native, reference_level = matched_doppler_curves(data, false_index)
    for key in ("input", "reference", "output"):
        axes[1, 1].plot(
            frequencies / 1e3,
            db_relative(smooth[key], reference_level),
            linestyle=styles[key][0],
            color=styles[key][1],
            linewidth=1.2,
        )
        axes[1, 1].plot(
            native_frequencies / 1e3,
            db_relative(native[key], reference_level),
            linestyle="none",
            marker="o",
            markersize=2.2,
            markeredgewidth=0,
            color=styles[key][1],
        )
    axes[1, 1].set_xlim(-1 / (2 * PRI_S * 1e3), 1 / (2 * PRI_S * 1e3))

    axes[0, 0].set_ylabel("Relative amplitude (dB)")
    axes[1, 0].set_ylabel("Relative amplitude (dB)")
    axes[1, 0].set_xlabel("Range offset from false peak (m)")
    axes[0, 0].set_xlabel("Range offset from target (m)")
    axes[0, 1].set_xlabel("Doppler frequency (kHz)")
    axes[1, 1].set_xlabel("Doppler frequency (kHz)")
    upper_limit = max(20, 5 + 5*np.ceil(max(float(np.max(line.get_ydata())) for panel in axes.flat for line in panel.lines if len(line.get_ydata()) > 2)/5))
    for axis in axes.flat:
        axis.set_ylim(-65, upper_limit)
        axis.grid(axis="y", color="#D8DEE1", linewidth=0.55, alpha=0.75)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(True)
        axis.spines["right"].set_visible(True)
    add_series_legend(fig, handles)
    submission_figure_export.export(fig, OUT / "Fig3")
    plt.close(fig)


def range_doppler_db(waveform: np.ndarray, target_range: int, reference_peak: float, nfft: int = 256):
    compressed = pulse_compress(waveform)[0]
    rd = np.fft.fftshift(np.fft.fft(compressed, n=nfft, axis=0), axes=0)
    frequencies = np.fft.fftshift(np.fft.fftfreq(nfft, d=PRI_S)) / 1e3
    lags = pulse_compress(waveform)[1]
    ranges_m = (lags - target_range) * 299_792_458.0 / (2 * FS_HZ)
    power_db = 20 * np.log10(np.maximum(np.abs(rd), np.finfo(float).tiny) / reference_peak)
    return ranges_m, frequencies, np.maximum(power_db, -55)


def draw_boundary_rd(pack: dict[str, np.ndarray]) -> None:
    plt.rcParams["axes.titlepad"] = 4
    prefixes = ["typical_0_20", "boundary_minus20_20", "boundary_minus30_35"]
    fig, axes = plt.subplots(3, 2, figsize=(7.35, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.11, right=0.91, bottom=0.085, top=0.93, wspace=0.06, hspace=0.19)
    image = None
    for row, prefix in enumerate(prefixes):
        data = condition_data(pack, prefix)
        ref_pc = pulse_compress(data["target_noise"])[0]
        ref_rd = np.fft.fftshift(np.fft.fft(ref_pc, n=256, axis=0), axes=0)
        ref_peak = max(float(np.max(np.abs(ref_rd))), np.finfo(float).tiny)
        for col, key in enumerate(("input", "output")):
            wave = pack[f"{prefix}_observed_interfered"] if key == "input" else pack[f"{prefix}_restored_interfered"]
            ranges_m, frequencies_khz, power_db = range_doppler_db(
                wave, data["target_range"], ref_peak
            )
            image = axes[row, col].pcolormesh(
                ranges_m,
                frequencies_khz,
                power_db,
                shading="auto",
                cmap="cividis",
                vmin=-55,
                vmax=15,
                rasterized=True,
            )
            axes[row, col].set_title(
                f"({'abcdef'[2*row+col]}) {CONDITIONS[prefix]} · "
                f"{'Interfered input' if key == 'input' else 'ReCoVP-Hybrid'}",
                loc="left",
                fontsize=8.5,
            )
            axes[row, col].axvline(0, color="white", linewidth=0.5, linestyle=":")
            axes[row, col].grid(False)
    axes[-1, 0].set_xlabel("Range offset from target (m)")
    axes[-1, 1].set_xlabel("Range offset from target (m)")
    for row in range(3):
        axes[row, 0].set_ylabel("Doppler frequency (kHz)")
    colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.025)
    colorbar.set_label("Relative amplitude (dB)")
    submission_figure_export.export(fig, OUT / "FigS1")
    plt.close(fig)


def draw_waveform(pack: dict[str, np.ndarray]) -> None:
    prefix = "typical_0_20"
    signals = {
        "input": pack[f"{prefix}_observed_interfered"][0],
        "reference": pack[f"{prefix}_observed_target_noise"][0],
        "output": pack[f"{prefix}_restored_interfered"][0],
    }
    scale = max(float(np.sqrt(np.mean(np.abs(signals["reference"]) ** 2))), np.finfo(float).tiny)
    time_us = np.arange(signals["input"].size) / FS_HZ * 1e6
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.1), sharex=True)
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.18, top=0.90, hspace=0.36)
    for axis, component, title in zip(axes, ("real", "imag"), ("(a) In-phase component", "(b) Quadrature component")):
        axis.set_title(title, loc="left")
        for key, color, style in [
            ("input", COLORS["input"], "-"),
            ("reference", COLORS["reference"], "--"),
            ("output", COLORS["output"], "-."),
        ]:
            values = signals[key].real if component == "real" else signals[key].imag
            axis.plot(time_us, values / scale, color=color, linestyle=style, linewidth=0.75, label=DISPLAY[key])
        axis.grid(axis="y", color="#D8DEE1", linewidth=0.55, alpha=0.75)
        axis.set_ylabel("Amplitude / reference RMS")
        axis.spines["top"].set_visible(True)
        axis.spines["right"].set_visible(True)
    axes[-1].set_xlabel("Fast time (μs)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, frameon=False)
    submission_figure_export.export(fig, OUT / "FigS2")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-pack", type=Path, required=True)
    args = parser.parse_args()
    pack = load_pack(args.scene_pack)
    draw_main(pack)
    draw_boundary_rd(pack)
    draw_waveform(pack)
    print("Rendered Fig3, FigS1 and FigS2 from selected evaluation scenes.")


if __name__ == "__main__":
    main()
