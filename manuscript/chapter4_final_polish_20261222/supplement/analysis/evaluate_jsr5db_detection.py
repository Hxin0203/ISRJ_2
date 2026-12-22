"""Evaluate the missing Chapter 4 JSR points with the frozen receivers."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
from pathlib import Path
import socket
import sys
from time import sleep

from evaluate_frozen import (
    MASTER, MASTER_SHA, MODELS, WORKSPACE, admit_gpu, check_hash,
    load_receivers, read_json, sha, write_csv, write_json,
)


PARENTS = 256
THRESHOLD = 14.036726631195176
SNR = -22
NEW_JSR = (5, 15, 25)
ANCHOR = 35
MECHANISMS = ("direct", "repeat", "cyclic")


def measure(cell_jsr, method, predict, data, np):
    from paper2.evaluation_1103_v4 import nearest_doppler_bin
    from paper2.radar_eval import ca_cfar, doppler_process, pulse_compress, target_peak_range

    s, j, e, doppler = (data[k] for k in ("s", "j", "epsilon", "doppler_hz"))
    j = j * np.float32(10 ** (cell_jsr / 20))
    e = e * np.float32(10 ** (-SNR / 20))
    hits = np.zeros(len(MECHANISMS), dtype=np.int64)
    for first in range(0, PARENTS, 8):
        cut = slice(first, first + 8)
        observed = s[cut] + j[cut] + e[cut]
        if method == "GMM-OMP":
            # The historical GMM convergence check depends on the 32-pulse batch.
            # Per parent the final batch is the last 8 H0 pulses and all 24 target pulses.
            trailing_h0 = (j[cut, -1] + e[cut, -1])
            target_pulses = observed.reshape(len(observed), 24, 1800)
            cohort = np.concatenate((trailing_h0, target_pulses), axis=1)
            output = predict(cohort, None)[:, 8:].reshape(observed.shape)
        else:
            output = predict(observed, None)
        assert output.shape == observed.shape and np.isfinite(output).all()
        rd, bins = doppler_process(pulse_compress(output)[0])
        power = np.abs(rd) ** 2
        ranges = target_peak_range(s[cut])
        for p, freq in enumerate(doppler[cut]):
            d = nearest_doppler_bin(float(freq), bins)
            for m, r in enumerate(ranges[p]):
                detected, _, valid, count, alpha = ca_cfar(power[p, m])
                assert count == 436 and abs(alpha - THRESHOLD) < 1e-12
                assert valid[d, r]
                hits[m] += int(detected[d, r-1:r+2].any())
    return [dict(method=method, snr_db=SNR, jsr_db=cell_jsr, mechanism=label,
                 physical_parents=PARENTS, target_trials=trials, hits=int(hit),
                 pd=int(hit)/trials, ca_score_threshold=THRESHOLD,
                 purpose="anchor_check" if cell_jsr == ANCHOR else "new_grid_point")
            for label, hit, trials in (
                ("equal_weight", hits.sum(), PARENTS * len(MECHANISMS)),
                *((label, hits[m], PARENTS) for m, label in enumerate(MECHANISMS)),
            )]


def verify_rows(rows, method, jsr):
    assert len(rows) == 4
    assert [row["mechanism"] for row in rows] == ["equal_weight", *MECHANISMS]
    for i, row in enumerate(rows):
        trials = PARENTS * (3 if i == 0 else 1)
        assert (row["method"], row["snr_db"], row["jsr_db"]) == (method, SNR, jsr)
        assert row["physical_parents"] == PARENTS and row["target_trials"] == trials
        assert type(row["hits"]) is int and 0 <= row["hits"] <= trials
        assert row["pd"] == row["hits"] / trials and row["ca_score_threshold"] == THRESHOLD
    assert rows[0]["hits"] == sum(row["hits"] for row in rows[1:])


def run_method(method, predict, digest, plan, data, np, directory, registration_sha):
    assert digest == plan["endpoint_sha256"][method], method
    expected = {row["mechanism"]: row["hits"] for row in plan["anchor_reference"]
                if row["method"] == method}
    all_rows = []
    for jsr in (ANCHOR, *NEW_JSR):
        path = directory / f"{method}_JSR_{jsr:02}.json"
        binding = dict(registration_sha256=registration_sha, method=method,
                       endpoint_sha256=digest, jsr_db=jsr)
        if path.exists():
            saved = read_json(path)
            assert saved["binding"] == binding, path
            rows = saved["rows"]
        else:
            rows = measure(jsr, method, predict, data, np)
        verify_rows(rows, method, jsr)
        if jsr == ANCHOR:
            actual = {row["mechanism"]: row["hits"] for row in rows}
            assert actual == expected, (method, "archive anchor differs", expected, actual)
        if not path.exists():
            write_json(path, dict(binding=binding, rows=rows))
        all_rows.extend(rows)
        print(f"{method} JSR {jsr:2d}: {rows[0]['hits']}/768 verified", flush=True)
    return all_rows


def main(directory):
    if socket.gethostname().casefold() != "desktop-rfferm3":
        raise RuntimeError("This experiment requires server B.")
    temp_dir = WORKSPACE / "outputs/rev_supp_local_20261207/_tmp"
    if not directory.is_relative_to(temp_dir.resolve()):
        raise ValueError("Use the dedicated server experiment directory.")
    os.chdir(WORKSPACE)
    for name in ("TMP", "TEMP", "TMPDIR", "TORCH_HOME", "CUDA_CACHE_PATH"):
        os.environ[name] = str(directory)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.dont_write_bytecode = True
    protocol = directory / "jsr5db_protocol.json"
    plan = read_json(protocol)
    assert plan["master_sha256"] == MASTER_SHA and plan["ca_score_threshold"] == THRESHOLD
    assert plan["parent_selection_zero_based_half_open"] == [0, PARENTS]
    assert plan["snr_db"] == SNR and plan["new_jsr_db"] == list(NEW_JSR)
    assert plan["anchor_jsr_db"] == ANCHOR and plan["mechanisms"] == list(MECHANISMS)
    assert set(plan["endpoint_sha256"]) == set(MODELS)
    check_hash(Path(__file__).with_name("evaluate_frozen.py"), plan["receiver_binding_source_sha256"])
    for relative, digest in plan["algorithm_sources"].items():
        check_hash(WORKSPACE / relative, digest)
    check_hash(WORKSPACE / MASTER, MASTER_SHA)
    while True:
        try:
            admission = admit_gpu()
            break
        except SystemExit as error:
            write_json(directory / "WAITING_RESOURCES.json", dict(reason=str(error)))
            sleep(30)

    sys.path[:0] = [str(WORKSPACE), str(WORKSPACE / "tools/rev_supp_20261207")]
    import numpy as np
    import torch
    import receiver
    from wave2a_classical import restorer

    receiver.configure()
    with np.load(WORKSPACE / MASTER, allow_pickle=False) as master:
        data = {name: master[name][:PARENTS] for name in ("s", "j", "epsilon", "doppler_hz", "parent_id")}
        assert master["jam_types"].tolist() == list(MECHANISMS)
    assert len(np.unique(data["parent_id"])) == PARENTS
    assert all(data[name].shape == (PARENTS, 3, 8, 1800) for name in ("s", "j", "epsilon"))
    extra_sources = ("tools/rev_supp_20261207/wave2a_models.py",
                     "tools/classical_baseline_dev_20261116.py",
                     "paper2/vendor/baselines_1103/max_tf.py",
                     "paper2/vendor/baselines_1103/paper_gmm_omp.py")
    registration = dict(protocol_sha256=sha(protocol), runner_sha256=sha(Path(__file__)),
                        parent_ids=data["parent_id"].tolist(), hybrid_solver="B0",
                        numpy=np.__version__, torch=torch.__version__,
                        extra_source_sha256={name: sha(WORKSPACE / name) for name in extra_sources})
    registered = directory / "REGISTERED.json"
    if registered.exists():
        assert read_json(registered) == registration
    else:
        write_json(registered, registration)
    identity = sha(registered)
    write_json(directory / "ADMISSION.json", admission)

    def run_cpu():
        rows = []
        for name, code in (("GMM-OMP", "gmm_omp"), ("Max-TF", "max_tf")):
            predict, _, digest = restorer(code)
            rows.extend(run_method(name, predict, digest, plan, data, np, directory, identity))
        return rows

    def run_gpu():
        _, bind = load_receivers()
        rows = []
        for name in ("ReCoVP-Hybrid", "MREDNet", "CVED-Net"):
            predict, digest = bind(name)
            rows.extend(run_method(name, predict, digest, plan, data, np, directory, identity))
        return rows

    with ThreadPoolExecutor(max_workers=2) as pool:
        cpu = pool.submit(run_cpu)
        gpu = pool.submit(run_gpu)
        results = gpu.result() + cpu.result()
    assert len(results) == 80
    output = directory / "jsr5db_measured.csv"
    write_csv(output, results)
    write_json(directory / "DONE.json", dict(
        state="COMPLETED_VERIFIED", registration=registration,
        registration_sha256=identity, resource_admission=admission,
        result_sha256=sha(output), new_method_points=15, matching_anchor_rows=20,
        completed_utc=datetime.now(timezone.utc).isoformat(),
    ))
    print("Five-method JSR sweep verified.", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
