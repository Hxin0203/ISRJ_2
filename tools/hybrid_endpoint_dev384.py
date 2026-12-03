"""Server-only matched DEV256 comparison of epochs 256 and 384."""
from __future__ import annotations

import argparse
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from paper2.io import ROOT, now, read
from paper2.evaluation_1103_v4 import group_metrics, radar_metrics, states_from_components, summarize
from tools.continuation_priority_policy import process_roots
from tools.durable_io import atomic_json, atomic_write
from tools import hybrid_endpoint_dev512 as original
from tools.server_gpu_admission import NoGpuAvailable, query_resources, require_server_identity, require_visible_gpu, select_gpu
from tools.stable_hash import sha

BASE = ROOT / "outputs/hybrid_endpoint_dev384_20261202"
DATA = ROOT / "data/paper2_1103/dev.npz"
OLD_PROTOCOL = original.BASE / "PROTOCOL.json"
MODULE = "tools.hybrid_endpoint_dev384"
SEEDS = original.SEEDS
METRICS = ("pd", "frame_pfa_jammer", "sjrif_db", "damage", "u_nmse", "no_jammer_pooled_nmse")


def paired_delta(before, after, before_ids, after_ids):
    if not np.array_equal(before_ids, after_ids) or len(np.unique(before_ids)) != len(before_ids):
        raise ValueError("DEV parent identities or order differ")
    if before.keys() != after.keys():
        raise ValueError("DEV metric keys differ")
    for name in before:
        if any(v.shape != (len(before_ids), 3) or not np.isfinite(v).all() for v in (before[name], after[name])):
            raise ValueError(f"Invalid paired metric array: {name}")
    return {k: after[k] - v for k, v in before.items()}


def milestone_matches(milestone, recovery, sidecar, complete=None):
    return (milestone == recovery == sidecar
            and (complete is None or (
                complete.get("milestones", {}).get("384") == milestone
                and complete.get("recovery_sha256", {}).get("384") == recovery)))


def protocol():
    path = BASE / "PROTOCOL.json"
    old = read(OLD_PROTOCOL)
    hashes = original.sources()
    if old["sources"] != hashes or old["data_sha256"] != sha(DATA):
        raise RuntimeError("Original evaluation source or data drift")
    value = {
        "goal": "Epoch 384 minus epoch 256, same seed and shared DEV256 physical parents",
        "epochs": [256, 384],
        "seeds": list(SEEDS),
        "data_sha256": old["data_sha256"],
        "reference_protocol_sha256": sha(OLD_PROTOCOL),
        "sources": hashes | {str(Path(__file__).relative_to(ROOT).as_posix()): sha(Path(__file__))},
        "threshold_policy": "Same fixed nominal CFAR as epoch 256/512; report empirical Pfa.",
        "bootstrap": "Identical physical-parent bootstrap as the original 256/512 evaluator.",
    }
    if path.is_file():
        if read(path) != value:
            raise RuntimeError("Frozen 384 comparison protocol changed")
    else:
        atomic_json(path, value)
    return value


def paths(seed):
    run = f"recovp_hybrid_512_seed{seed}"
    base = ROOT / "outputs" / run
    directory = base / f"seed_{seed}"
    return base, directory, directory / "epoch_384.pt"


def endpoint384(seed, prior_binding, parent):
    import torch

    base, directory, ckpt = paths(seed)
    recovery = directory / "recovery/epoch_384.pt"
    config_path = base / "CONFIG.json"
    config = read(config_path)
    side = read(ckpt.with_suffix(".json"))
    recovery_side = read(recovery.with_suffix(".json"))
    identity = side["identity"]
    complete_path = directory / "TRAINING_COMPLETE.json"
    complete = read(complete_path) if complete_path.is_file() else None
    digest = sha(ckpt)
    if not milestone_matches(digest, sha(recovery), side["checkpoint_sha256"], complete):
        raise RuntimeError("Epoch 384 milestone/recovery receipt mismatch")
    # The milestone copy and recovery receipt are written at different instants.
    if (any(side[key] != recovery_side[key] for key in ("epoch", "identity", "checkpoint_sha256"))
            or side["epoch"] != 384 or identity["seed"] != seed):
        raise RuntimeError("Epoch 384 identity differs")
    if (identity["config_sha256"] != sha(config_path) or config["seed"] != seed
            or config["source_sha256"] != identity["source_sha256"]
            or config["data_sha256"] != prior_binding["data_sha256"]
            or config["preflight_sha256"] != parent["identity"]["preflight_sha256"]
            or identity["parent_checkpoint_sha256"] != prior_binding["checkpoint_sha256"]
            or identity["train_sha256"] != parent["identity"]["train_sha256"]):
        raise RuntimeError("Continuation configuration does not match the epoch 256 parent")
    sources = {}
    for name, expected in identity["source_sha256"].items():
        actual = sha(ROOT / name)
        if expected != actual:
            if name != "tools/server_gpu_admission.py" or expected != original.LEGACY_ADMISSION:
                raise RuntimeError(f"Epoch 384 source drift: {name}")
            bridge = read(ROOT / "evidence/outputs" / base.name / "ADMISSION_SOURCE_BRIDGE.json")
            if (bridge["current_admission_sha256"], bridge["historical_admission_sha256"]) != (actual, expected):
                raise RuntimeError("Epoch 384 admission bridge mismatch")
            sources[name] = bridge
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    if payload["seed"] != seed or payload["epoch"] != 384 or payload["identity"] != identity:
        raise RuntimeError("Epoch 384 payload identity differs")
    return payload["model"], {"checkpoint_sha256": digest, "config_sha256": identity["config_sha256"],
                              "source_exceptions": sources, "preflight_exceptions": prior_binding["exceptions"]}


def previous_metrics(seed, ids, binding, precision, regime):
    source = original.BASE / f"seed_{seed}"
    if not (source / "DONE.json").is_file():
        return None, None
    done, result = read(source / "DONE.json"), read(source / "RESULT.json")
    raw = source / "PAIRED_PARENT_METRICS.npz"
    if (done["protocol_sha256"] != regime["reference_protocol_sha256"]
            or done["result_sha256"] != sha(source / "RESULT.json")
            or result["raw_sha256"] != sha(raw)
            or result["binding"]["precision"] != precision
            or result["binding"]["endpoints"]["256"] != binding):
        raise RuntimeError("Reuse of the existing epoch 256 DEV metrics failed validation")
    with np.load(raw, allow_pickle=False) as archive:
        if not np.array_equal(ids, archive["parent_id"]):
            raise ValueError("Existing DEV parent IDs differ")
        before = {k[6:]: archive[k].copy() for k in archive.files if k.startswith("e256__")}
    return before, done["result_sha256"]


def evaluate(seed):
    import torch

    require_server_identity()
    device = require_visible_gpu()
    regime = protocol()
    precision = original.configure_precision()
    torch.set_num_threads(2)
    folder = BASE / f"seed_{seed}"
    parent, parent_binding = original.endpoint(seed, 256)
    weights, current_binding = endpoint384(seed, parent_binding, parent)
    with np.load(DATA, allow_pickle=False) as archive:
        values = {k: archive[k] for k in ("s", "j", "epsilon", "parent_id", "doppler_hz", "snr_db", "jsr_db")}
    ids = values["parent_id"]
    if len(ids) != 256 or len(np.unique(ids)) != 256 or values["s"].shape[1:] != (3, 8, 1800):
        raise RuntimeError("Unexpected DEV256 shape or parent identity")
    binding_path = folder / "BINDING.json"
    old_binding = read(binding_path) if binding_path.is_file() else None
    # Persist the original reuse decision so retries remain reproducible.
    reuse, source_sha = (None, None) if old_binding and old_binding["baseline_result_sha256"] is None else (
        previous_metrics(seed, ids, parent_binding, precision, regime))
    binding = {"seed": seed, "protocol_sha256": sha(BASE / "PROTOCOL.json"),
               "baseline_result_sha256": source_sha, "precision": precision,
               "endpoints": {"256": parent_binding["checkpoint_sha256"], "384": current_binding},
               "gpu_uuid": device["gpu_uuid"]}
    if old_binding and old_binding != binding:
        raise RuntimeError("Resume binding differs")
    if not old_binding:
        atomic_json(binding_path, binding)
    binding_sha = sha(binding_path)
    model384 = original.ReCoVPHybrid().cuda().eval()
    model384.load_state_dict(weights, strict=True)
    model256 = None
    if reuse is None:
        model256 = original.ReCoVPHybrid().cuda().eval()
        model256.load_state_dict(parent["model"], strict=True)
    del weights, parent
    parts = []
    for i in range(len(ids)):
        path = folder / "chunks" / f"parent_{i:03}.npz"
        side = path.with_suffix(".json")
        if path.is_file() and side.is_file():
            if read(side) != {"sha256": sha(path), "binding_sha256": binding_sha}:
                raise RuntimeError("Saved parent chunk binding or hash differs")
            with np.load(path, allow_pickle=False) as archive:
                row = {k: archive[k].copy() for k in archive.files}
            if not np.array_equal(row["parent_id"], ids[i:i + 1]):
                raise ValueError("Saved chunk parent identity differs")
        else:
            s, j, e = (values[k][i:i + 1] for k in ("s", "j", "epsilon"))
            s3, j3, e3 = (x.reshape(3, 8, 1800) for x in (s, j, e))
            observed = states_from_components(s3, j3, e3)
            row = {"parent_id": ids[i:i + 1]}
            if reuse is not None:
                row.update({f"e256__{k}": v[i:i + 1] for k, v in reuse.items()})
            for epoch, model in [(384, model384)] + ([(256, model256)] if model256 is not None else []):
                restored, _, _ = original._factor_batch(model, s, j, e)
                output = restored.reshape(3, 4, 8, 1800)
                metrics = group_metrics(s3, j3, e3, output)
                metrics.update(radar_metrics(s3, observed, output, np.repeat(values["doppler_hz"][i], 3)))
                row.update({f"e{epoch}__{k}": v.reshape(1, 3) for k, v in metrics.items()})
            atomic_write(path, lambda f: np.savez_compressed(f, **row))
            atomic_json(side, {"sha256": sha(path), "binding_sha256": binding_sha})
        parts.append(row)
        atomic_json(folder / "STATUS.json", {"parents": i + 1, "pid": os.getpid(), "utc": now()})
    arrays = {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}
    before = {k[6:]: v for k, v in arrays.items() if k.startswith("e256__")}
    after = {k[6:]: v for k, v in arrays.items() if k.startswith("e384__")}
    delta = paired_delta(before, after, ids, arrays["parent_id"])
    snr = values["snr_db"].mean(axis=1)
    groups = {"all": np.ones(len(ids), dtype=bool), "extreme_snr": (snr >= -30) & (snr < -20),
              "ordinary_snr": (snr >= -20) & (snr <= 0), "positive_snr": snr > 0}
    raw = folder / "PAIRED_PARENT_METRICS.npz"
    atomic_write(raw, lambda f: np.savez_compressed(f, snr_db=values["snr_db"], jsr_db=values["jsr_db"], **arrays))
    metrics = {name: {"physical_parents": int(mask.sum()),
                      "epoch256": original.summary(before, mask, seed),
                      "epoch384": original.summary(after, mask, seed),
                      "paired_384_minus_256": original.summary(delta, mask, seed)}
               for name, mask in groups.items() if mask.any()}
    report = {"seed": seed, "epochs": [256, 384], "physical_parents": len(ids), "binding": binding,
              "metrics": metrics, "absent_groups": [k for k, v in groups.items() if not v.any()],
              "per_mechanism_paired_differences": {str(i): {k: summarize(v[:, i], seed=seed)
                                                         for k, v in delta.items()} for i in range(3)},
              "raw_sha256": sha(raw), "created_utc": now()}
    atomic_json(folder / "RESULT.json", report)
    atomic_json(folder / "DONE.json", {"state": "COMPLETED_VERIFIED", "seed": seed,
                "result_sha256": sha(folder / "RESULT.json"), "protocol_sha256": binding["protocol_sha256"]})


def workers(seed):
    matches = []
    for process in psutil.process_iter(["pid", "ppid", "name", "cmdline", "create_time"]):
        row = process.info
        if (row["name"] or "").lower() not in ("python.exe", "pythonw.exe"):
            continue
        if (row["cmdline"] or [])[-3:] == [MODULE, "--seed", str(seed)]:
            matches.append({k: row[k] for k in ("pid", "ppid", "create_time")})
    return process_roots(matches)


def write_summary(results):
    rows = []
    for result in results:
        table = result["metrics"]["all"]
        rows.append({"seed": result["seed"], "result_sha256": result["result_sha256"],
                     **{k: {part: table[part][k]["mean"] for part in ("epoch256", "epoch384", "paired_384_minus_256")}
                        for k in METRICS}})
    stats = {}
    for key in METRICS:
        values = [r[key]["paired_384_minus_256"] for r in rows]
        stats[key] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values) if len(values) > 1 else None}
    atomic_json(BASE / "SUMMARY.json", {"epochs": [256, 384], "paired_seeds": rows,
                "expected_seeds": list(SEEDS), "delta_384_minus_256": stats, "updated_utc": now()})


def run_queue():
    from tools.run_recovp_hybrid_continue512_after_submission import primary_gpu_barrier

    require_server_identity()
    protocol()
    status_path = BASE / "QUEUE_STATUS.json"
    state = read(status_path) if status_path.is_file() else {
        "tasks": {str(seed): {"state": "WAIT_CHECKPOINT", "attempts": 0, "failures": 0} for seed in SEEDS}}
    while True:
        results = []
        launched = False
        priority = primary_gpu_barrier()
        for seed in SEEDS:
            row = state["tasks"][str(seed)]
            folder = BASE / f"seed_{seed}"
            if (folder / "DONE.json").is_file():
                done = read(folder / "DONE.json")
                if done["protocol_sha256"] != sha(BASE / "PROTOCOL.json") or done["result_sha256"] != sha(folder / "RESULT.json"):
                    raise RuntimeError(f"Completion receipt mismatch: seed {seed}")
                results.append(read(folder / "RESULT.json") | {"result_sha256": done["result_sha256"]})
                row["state"] = "COMPLETED_VERIFIED"
                continue
            active = workers(seed)
            if active:
                row.update(state="RUNNING" if len(active) == 1 else "NEEDS_ATTENTION", processes=active)
                continue
            if row["state"] == "RUNNING":
                log = Path(row["log"]).read_text(encoding="utf8", errors="replace")[-4000:]
                if "NoGpuAvailable" not in log:
                    row["failures"] += 1
                row.update(state="RETRY_WAIT", retry_after=time.time() + 60)
            if row["failures"] >= 4:
                row["state"] = "NEEDS_ATTENTION"
                continue
            _, _, target = paths(seed)
            if not target.is_file() or not target.with_suffix(".json").is_file():
                row["state"] = "WAIT_CHECKPOINT"
                continue
            if not priority["ready"]:
                row["state"] = "WAIT_SUBMISSION_PRIORITY"
                continue
            if launched or time.time() < row.get("retry_after", 0):
                continue
            resources = query_resources()
            try:
                gpu = select_gpu(resources["gpus"], resources["memory"])
            except NoGpuAvailable:
                row["state"] = "WAIT_RESOURCES"
                continue
            bind_path = folder / "BINDING.json"
            if bind_path.is_file():
                frozen_uuid = read(bind_path)["gpu_uuid"]
                gpu = next(g for g in resources["gpus"] if g["gpu_uuid"] == frozen_uuid)
                if gpu["utilization_percent"] >= 85:
                    row["state"] = "WAIT_RESOURCES"
                    continue
            folder.mkdir(parents=True, exist_ok=True)
            log = folder / f"attempt_{row['attempts'] + 1}.log"
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu["physical_gpu_index"]),
                   "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONUTF8": "1"}
            with log.open("ab", buffering=0) as stream:
                process = subprocess.Popen([sys.executable, "-u", "-m", MODULE, "--seed", str(seed)],
                                           cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream,
                                           stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            row.update(state="RUNNING", pid=process.pid, log=str(log), attempts=row["attempts"] + 1,
                       resources=resources, gpu_uuid=gpu["gpu_uuid"])
            launched = True
        if results:
            write_summary(results)
        state.update(state="COMPLETE" if len(results) == len(SEEDS) else "MONITORING",
                     controller_pid=os.getpid(), updated_utc=now())
        atomic_json(status_path, state)
        if state["state"] == "COMPLETE":
            return
        time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", type=int, choices=SEEDS)
    group.add_argument("--queue", action="store_true")
    args = parser.parse_args()
    run_queue() if args.queue else evaluate(args.seed)
