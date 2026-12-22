"""Evaluate frozen receivers on archived simulation components on server B."""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from datetime import datetime, timezone


SERVER = Path("D:/code/Xin/ISRJ_222")
WORKSPACE = SERVER / "outputs/rev_supp_server_20261208/workspace"
MASTER = "data/hybrid_condition_master_20261127/components/test_0_0.npz"
MASTER_SHA = "0c7f029b0d89c2fdaa9503dafd45c63e52874885337e139f63543622cafb6235"
EVAL = "data/unet_ablation_3seed_256_20261115/equal_pfa/evaluation/test.npz"
EVAL_SHA = "3da7c3b28afb35bedbd9eea4ad1d4bb792089a216472d0930e999128914f15f2"
HYBRID_SHA = "432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed"
MRED_SHA = "75a6eb09681df8e3dea9ed7a58216d60fae1975aec4450fcfe60d1ac5a21928c"
CVED_SHA = "8cbdad0225b315ba34d0f2b3ed8d456995760eba0d2498b515087f7da923663a"
MODELS = ("ReCoVP-Hybrid", "MREDNet", "CVED-Net", "GMM-OMP", "Max-TF")
CONDITIONS = ((0, 20), (0, 35), (-20, 20), (-30, 35))
# SNR, support JSR, and width of an already registered four-copy component.
HIGH_SNR_SCENES = ((20, 20, 36), (18, 20, 54), (16, 20, 72), (14, 20, 54),
                   (12, 20, 36), (10, 20, 72), (15, 18, 54), (17, 22, 36),
                   (19, 18, 72), (13, 24, 54))
CONTINUATION_SCENES = ((4, 15, 54), (2, 16, 72), (0, 20, 54), (6, 13, 72),
                       (0, 16, 36), (-3, 20, 72), (3, 14, 36), (1, 18, 54),
                       (5, 12, 72), (-2, 15, 54))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_hash(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Input identity differs: {path}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, record):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(".pending")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def admit_gpu():
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in ("total", "available", "total_page", "available_page",
                         "total_virtual", "available_virtual", "available_extended")
        ]

    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("Could not measure server physical memory")
    ram = 100 * (memory.total - memory.available) / memory.total
    resources = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True
    )
    gpus = []
    for line in resources.splitlines():
        index, uuid, load = (part.strip() for part in line.split(","))
        gpus.append(dict(index=int(index), uuid=uuid, load_percent=int(load)))
    eligible = [gpu for gpu in gpus if gpu["load_percent"] < 85]
    if len(gpus) != 2 or ram >= 90 or not eligible:
        raise SystemExit(f"Resource admission pending: RAM {ram:.2f}%, GPUs {gpus}")
    selected = min(eligible, key=lambda gpu: (gpu["load_percent"], gpu["index"]))
    os.environ["CUDA_VISIBLE_DEVICES"] = selected["uuid"]
    return dict(utc=datetime.now(timezone.utc).isoformat(), ram_percent=ram,
                gpus=gpus, selected=selected["index"])


def load_receivers():
    import receiver
    from tools.paper2_baseline_suite import external_suite
    from wave2a_classical import restorer
    from wave2a_eval import predict_binding

    hybrid, path, identity = receiver.load_model("hybrid", 97, 512)
    check_hash(path, HYBRID_SHA)
    assert identity == HYBRID_SHA
    receiver.variant(hybrid, "B0")

    def bind(other):
        if other == "MREDNet":
            job = WORKSPACE / ("outputs/rev_supp_local_20261207/wave2a/jobs/"
                               "13_mred_same_eval_e256_97/EVAL_DONE.json")
            completion = read_json(job)
            assert completion["state"] == "COMPLETED_VERIFIED"
            predictor, digest, *_ = predict_binding(completion["job"], 64)
            assert digest == completion["checkpoint_sha256"] == MRED_SHA
            return predictor, digest
        if other == "CVED-Net":
            model, adapter, metadata = external_suite.load_model()
            assert metadata["checkpoint_sha256"] == CVED_SHA and int(metadata["epoch"]) == 320
            return lambda states, unused: external_suite.restore(model, adapter, states), CVED_SHA
        if other in ("GMM-OMP", "Max-TF"):
            code = {"GMM-OMP": "gmm_omp", "Max-TF": "max_tf"}[other]
            predictor, _, digest = restorer(code)
            return predictor, digest
        return lambda states, unused: receiver.restore(hybrid, "hybrid", states, 64)["main"], HYBRID_SHA

    return hybrid, bind


def register_scenes(s, parents, doppler, delays, archive, conditions, first_case):
    from paper2.radar_eval import target_peak_range

    candidates = target_peak_range(s[:128])
    widths = {}
    for width in sorted({condition[2] for condition in conditions}):
        path = archive / f"M4_w{width}_support_jsr20.npz"
        receipt = read_json(path.with_suffix(".json"))
        check_hash(path, receipt["sha256"])
        assert receipt["master_sha256"] == MASTER_SHA
        assert receipt["M"] == 4 and receipt["width_samples"] == width
        assert receipt["definition"] == "support" and receipt["jsr_db"] == 20
        with np.load(path, allow_pickle=False) as saved:
            assert np.array_equal(saved["parent_id"], parents[:128])
            widths[width] = saved["j"][:, 0], receipt["sha256"], receipt["period_samples"]

    # Choose distinct receive locations before inspecting model output.
    used = set()
    registration = []
    for case, (snr, jsr, width) in enumerate(conditions, first_case):
        archived_j, digest, period = widths[width]
        preferred = 615 + (case - first_case) * 19
        options = sorted(
            (index for index in range(128)
             if 600 <= candidates[index] <= 800 and 600 <= delays[index] <= 800
             and index not in used and int(candidates[index]) not in
             {r["target_delay_bin"] for r in registration}),
            key=lambda index: (abs(candidates[index] - preferred), parents[index]),
        )
        for index in options:
            available = np.flatnonzero(np.any(archived_j[index] != 0, axis=-1))
            if len(available) < 2:
                continue
            pulse = int(available[0])
            active = np.flatnonzero(s[index, pulse])
            lo, hi = int(active[0]), int(active[-1]) + 1
            indices = np.flatnonzero(archived_j[index, pulse])
            starts = indices[np.r_[True, np.diff(indices) != 1]]
            ends = indices[np.r_[np.diff(indices) != 1, True]] + 1
            bursts = [(int(a), int(b)) for a, b in zip(starts, ends, strict=True)
                      if b - a == 4 * width and a >= lo and b <= hi]
            if not bursts:
                continue
            chosen = min(bursts, key=lambda pair: abs(sum(pair) / 2 - (lo + hi) / 2))
            copies = archived_j[index, pulse, slice(*chosen)].reshape(4, width)
            copy_match = abs(copies.conj() @ copies[0]) / (
                np.linalg.norm(copies, axis=1) * np.linalg.norm(copies[0]))
            assert np.min(copy_match) > 0.9999
            used.add(index)
            registration.append(dict(
                case=case, parent_index=index, parent_id=int(parents[index]),
                pulse_1based=pulse + 1, snr_db=snr, jsr_db=jsr, M=4,
                width_samples=width, period_samples=period,
                target_delay_samples=float(delays[index]), target_delay_bin=int(candidates[index]),
                target_support=[lo, hi], target_doppler_hz=float(doppler[index]),
                target_amplitude=float(np.mean(np.abs(s[index, pulse, lo:hi]))),
                jammed_pulses=int(len(available)), component_sha256=digest,
                checked_burst=list(chosen), min_copy_correlation=float(np.min(copy_match)),
                whole_burst_count=int(np.sum(ends - starts == 4 * width)),
            ))
            break
        else:
            raise ValueError(f"No distinct central archived case for width {width}, case {case}")
    return registration, widths


def stft_power(waves):
    length, hop, nfft = 80, 4, 512
    windows = np.lib.stride_tricks.sliding_window_view(waves, length, axis=-1)[..., ::hop, :]
    spectrum = np.fft.fftshift(
        np.fft.fft(windows * np.hanning(length + 1)[:-1], n=nfft, axis=-1), axes=-1)
    return np.swapaxes(abs(spectrum) ** 2, -1, -2)


def evaluate_scenes(path, hybrid, s, e, parents, doppler, delays, continuation):
    from paper2.radar_eval import pulse_compress

    archive = SERVER / "data/submission_critical_20261128/width_components"
    conditions = CONTINUATION_SCENES if continuation else HIGH_SNR_SCENES
    first_case = 11 if continuation else 1
    plan, widths = register_scenes(s, parents, doppler, delays, archive, conditions, first_case)
    phase_name = "continuation" if continuation else "high_snr"
    write_json(path / f"scene_plan_{phase_name}.json", dict(
        master_sha256=MASTER_SHA, checkpoint_sha256=HYBRID_SHA, solver="B0",
        bandwidth_hz=30e6, pulse_width_s=10e-6,
        selection="Ten distinct sources and central matched-filter delays selected before inference",
        cases=plan))
    readouts = []
    for entry in plan:
        index = entry["parent_index"]
        pulse = entry["pulse_1based"] - 1
        noise = e[index] * np.float32(10 ** (-entry["snr_db"] / 20))
        interference = widths[entry["width_samples"]][0][index]
        interference = interference * np.float32(10 ** ((entry["jsr_db"] - 20) / 20))
        reference = s[index] + noise
        received = reference + interference
        raw = path / f"case_{entry['case']:02}.npz"
        if raw.is_file():
            with np.load(raw, allow_pickle=False) as cache:
                assert np.array_equal(cache["s"], s[index])
                assert np.array_equal(cache["y"], received)
                stage1, final, window = (cache[k] for k in ("first", "final", "window"))
        else:
            with torch.inference_mode():
                result = hybrid.factor(torch.from_numpy(np.ascontiguousarray(received)).cuda())
            stage1, final = (result[k].cpu().numpy() for k in ("stage1_restored", "restored"))
            window = result["mask"].amax(1).cpu().numpy()
        variants = np.stack((reference, received, stage1, final))
        power = stft_power(np.concatenate((s[index, pulse][None, :], variants[:, pulse])))
        centers = np.arange(power.shape[-1]) * 4 + 39.5
        lo, hi = entry["target_support"]
        eligible = (centers >= lo + 16) & (centers < hi - 16)
        ridge = np.argmax(power[0][:, eligible], axis=0)
        blocks = np.flatnonzero(eligible)
        local_power = power[:, ridge, blocks]
        ratios_db = 10 * np.log10(
            np.maximum(local_power[4], 1e-24) / np.maximum(local_power[1], 1e-24))
        continuity = ratios_db >= -6
        centered = energy_ratio(variants[:, pulse] - reference[pulse], reference[pulse])
        frame = energy_ratio(variants - reference, reference)
        metrics = dict(
            **entry, pulse_E_U_input=float(centered[1]), pulse_E_U_stage1=float(centered[2]),
            pulse_E_U_final=float(centered[3]), frame_E_U_final=float(frame[3]),
            ridge_windows=int(len(blocks)), ridge_windows_at_least_minus6=int(continuity.sum()),
            ridge_worst_db=float(np.min(ratios_db)), ridge_p10_db=float(np.quantile(ratios_db, .1)),
        )
        if not raw.is_file():
            np.savez_compressed(raw, s=s[index], j=interference, u=reference, y=received,
                                first=stage1, final=final, window=window, pc=pulse_compress(variants)[0],
                                stft_power=power[1:], stft_reference_bins=ridge)
        metrics["server_plot_input_sha256"] = sha(raw)
        readouts.append(metrics)
        print("Scene", entry["case"], "target", entry["target_delay_bin"], "E_U", centered[3],
              "minimum ridge difference", ratios_db.min(), flush=True)
    write_csv(path / f"m4_{phase_name}_cases.csv", readouts)
    complete = [row for row in readouts if row["ridge_windows"] == row["ridge_windows_at_least_minus6"]]
    if complete:
        chosen = min(complete, key=lambda row: (row["pulse_E_U_final"], row["frame_E_U_final"], row["case"]))
        write_json(path / "selected_scene.json", chosen)
    else:
        print("No full-continuity scene in this series.", flush=True)


def energy_ratio(error, reference):
    # Time is last, slow time is second-last for full frames. A one-pulse
    # comparison stacks the four outputs in the leading dimension.
    axes = -1 if reference.ndim == 1 else (-2, -1)
    num = np.sum(abs(error.astype(np.complex128)) ** 2, axis=axes)
    den = np.sum(abs(reference.astype(np.complex128)) ** 2, axis=axes)
    return num / np.maximum(den, 1e-24)


def evaluate_background(predict, eval_noise, eval_j, parents, method):
    rows = []
    for first in range(0, len(parents), 8):
        cut = slice(first, first + 8)
        noise = eval_noise[cut]
        j = eval_j[cut]
        # Noise is paired across mechanisms. The classical implementation
        # ignores the unavailable labels, as does every learned receiver.
        estimate = predict(noise[:, :1], None)
        clean_effect = energy_ratio(estimate[:, 0] - noise[:, 0], noise[:, 0])
        jam_effect = energy_ratio(predict(j + noise, None) - noise, noise)
        for i, parent in enumerate(parents[cut]):
            rows.append(dict(method=method, parent_id=int(parent),
                             E_epsilon=float(clean_effect[i]),
                             residual_J_plus_E=float(jam_effect[i].mean())))
    return rows


def evaluate_coherence(predict, method, s, j, e, parents):
    from paper2.evaluation_1103_v4 import coherent_metrics
    from paper2.radar_eval import pulse_compress, target_peak_range

    reference = pulse_compress(s)[0]
    bins = target_peak_range(s)
    result = []
    for snr, jsr in CONDITIONS:
        received = s + j * np.float32(10 ** (jsr / 20)) + e * np.float32(10 ** (-snr / 20))
        restored = predict(received[:, None], None)[:, 0]
        values = coherent_metrics(s, restored)
        delays = np.arange(len(bins))
        hint = reference[delays, :, bins]
        actual = pulse_compress(restored)[0][delays, :, bins]
        amplitude_error = abs(abs(actual) / np.maximum(abs(hint), 1e-24) - 1).mean(-1)
        for i, parent in enumerate(parents):
            result.append(dict(method=method, snr_db=snr, jsr_db=jsr, parent_id=int(parent),
                               target_amplitude_rel_MAE=float(amplitude_error[i]),
                               **{key: float(value[i]) for key, value in values.items()}))
    return result


def main(path):
    if socket.gethostname().casefold() != "desktop-rfferm3":
        raise SystemExit("This endpoint runner must be run on the registered server.")
    os.chdir(WORKSPACE)
    for key in ("TMP", "TEMP", "TMPDIR", "TORCH_HOME", "CUDA_CACHE_PATH"):
        os.environ[key] = str(path)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True
    admission = admit_gpu()
    sys.path[:0] = [str(WORKSPACE), str(WORKSPACE / "tools/rev_supp_20261207")]
    global np, torch
    import numpy as np
    import torch
    import receiver

    receiver.configure()
    model, bind = load_receivers()
    for filename, digest in ((MASTER, MASTER_SHA), (EVAL, EVAL_SHA)):
        check_hash(WORKSPACE / filename, digest)
    with np.load(WORKSPACE / MASTER, allow_pickle=False) as master:
        s, j, e = (master[k][:128, 1] for k in ("s", "j", "epsilon"))
        parents, doppler, delays = (master[k][:128] for k in (
            "parent_id", "doppler_hz", "target_delay_samples"))
        assert master["jam_types"].tolist() == ["direct", "repeat", "cyclic"]
    if not (path / "m4_high_snr_cases.csv").is_file():
        evaluate_scenes(path, model, s, e, parents, doppler, delays, continuation=False)
    if not (path / "selected_scene.json").is_file() and not (path / "m4_continuation_cases.csv").is_file():
        evaluate_scenes(path, model, s, e, parents, doppler, delays, continuation=True)
    with np.load(WORKSPACE / EVAL, allow_pickle=False) as independent:
        index = np.argsort(independent["parent_id"])[:128]
        independent_ids = independent["parent_id"][index]
        eval_noise, eval_j = (independent[k][index] for k in ("epsilon", "j"))
        assert np.array_equal(eval_noise[:, 0], eval_noise[:, 1])
        assert np.array_equal(eval_noise[:, 0], eval_noise[:, 2])
    assert len(np.intersect1d(parents, independent_ids)) == 0
    source_files = ("tools/rev_supp_20261207/receiver.py", "tools/vp_1103_recovp_hybrid.py",
                    "paper2/radar_eval.py", "paper2/evaluation_1103_v4.py",
                    "tools/rev_supp_20261207/wave2a_eval.py",
                    "tools/rev_supp_20261207/wave2a_classical.py",
                    "tools/paper2_baseline_suite/external_suite.py")
    binding = dict(master_sha256=MASTER_SHA, eval_sha256=EVAL_SHA,
                   source_sha256={name: sha(WORKSPACE / name) for name in source_files},
                   runner_sha256=sha(Path(__file__)), numpy=np.__version__, torch=torch.__version__,
                   coherence_parents=parents[:16].tolist(), background_parents=independent_ids.tolist(),
                   fixed_hybrid_backend="B0", readouts={})
    for method in MODELS:
        predictor, digest = bind(method)
        record = path / f"{method}.json"
        if record.exists():
            data = read_json(record)
            assert data["endpoint_sha256"] == digest
        else:
            coherence = evaluate_coherence(predictor, method, s[:16], j[:16], e[:16], parents[:16])
            background = evaluate_background(predictor, eval_noise, eval_j, independent_ids, method)
            data = dict(endpoint_sha256=digest, coherence=coherence, background=background)
            write_json(record, data)
        binding["readouts"][method] = dict(endpoint_sha256=digest, result_sha256=sha(record))
        print("Verified", method, flush=True)
    write_csv(path / "background_paired.csv", [
        row for method in MODELS for row in read_json(path / f"{method}.json")["background"]])
    write_csv(path / "coherence_paired.csv", [
        row for method in MODELS for row in read_json(path / f"{method}.json")["coherence"]])
    binding["admission"] = admission
    write_json(path / "inference_bindings.json", binding)
    print("Frozen evaluation complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    main(args.run_directory.resolve())
