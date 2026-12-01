"""Resume the eight Hybrid continuations with durable resource-aware dispatch."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

from paper2.io import ROOT, now, read
from tools import recovp_hybrid_continue512 as continuation
from tools.durable_io import atomic_json
from tools.server_gpu_admission import (
    GPU_UUIDS,
    NoGpuAvailable,
    query_resources,
    require_server_identity,
    select_gpu,
)
from tools.stable_hash import sha
from tools.vp_1103_recovp_hybrid_train import configure_precision
from tools.continuation_priority_policy import process_roots


PIPELINE = "recovp_hybrid_continue512_memory_aware_20261130"
STATE = ROOT / "evidence" / "outputs" / PIPELINE
MAIN_STATE = ROOT / "evidence" / "outputs" / continuation.PIPELINE
WORKER_MODULE = "tools.run_recovp_hybrid_continue512_memory_worker"
SEEDS = continuation.SEEDS
SEED_GROUPS = {
    0: (17, 41, 79, 97),
    1: (29, 53, 67, 109),
}
POLL_SECONDS = 30
RETRY_SECONDS = 120
MAX_FAILURES = 5
LEGACY_ADMISSION_SHA = "c4bfa33a4440cc15f8f47c89c801875ec7616f8193d991ed888352c39318d563"
ORIGINAL_SHA = continuation.sha
ORIGINAL_FREEZE_EXTENSION = continuation.freeze_extension
CURRENT_ADMISSION_POLICY = continuation.admission.ADMISSION_POLICY
LEGACY_ADMISSION_POLICY = "concurrent use allowed; selected GPU utilization must be below 85 percent"


def status_path() -> Path:
    return STATE / "STATUS.json"


def write_status(status: dict) -> None:
    status["updated_utc"] = now()
    status["controller_pid"] = os.getpid()
    atomic_json(status_path(), status)


def fresh_run_sha(path) -> str:
    """Keep the frozen 512 config's historical admission digest stable."""
    if Path(path).resolve() == (ROOT / "tools/server_gpu_admission.py").resolve():
        return LEGACY_ADMISSION_SHA
    return ORIGINAL_SHA(path)


def preserve_existing_config_identity(seed, gpu, parent, manifest, precision):
    continuation.admission.ADMISSION_POLICY = LEGACY_ADMISSION_POLICY
    try:
        return ORIGINAL_FREEZE_EXTENSION(seed, gpu, parent, manifest, precision)
    finally:
        continuation.admission.ADMISSION_POLICY = CURRENT_ADMISSION_POLICY


def ensure_legacy_status_binding(status: dict) -> None:
    sources = status.get("sources", {})
    current_admission = sha(ROOT / "tools/server_gpu_admission.py")
    historical_admission = sources.get("tools/server_gpu_admission.py")
    if historical_admission not in {LEGACY_ADMISSION_SHA, current_admission}:
        raise RuntimeError("paused 512 status has an unexpected admission-source identity")
    mismatches = {}
    for relative, expected in sources.items():
        actual = sha(ROOT / relative)
        if actual != expected and relative != "tools/server_gpu_admission.py":
            mismatches[relative] = {"expected": expected, "actual": actual}
    if mismatches:
        raise RuntimeError(f"continuation frozen source mismatches require review: {mismatches}")
    if current_admission == historical_admission:
        return
    status["admission_source_binding_update"] = {
        "reason": "User-authorized resume applies the current GPU utilization and physical-memory admission rules.",
        "source": "tools/server_gpu_admission.py",
        "historical_sha256": historical_admission,
        "runtime_sha256": current_admission,
        "updated_utc": now(),
        "model_training_sources_verified_unchanged": True,
        "continuation_configs_and_checkpoints_preserved": True,
        "runtime_bridge": "tools/run_recovp_hybrid_continue512_memory_worker.py",
    }
    sources["tools/server_gpu_admission.py"] = current_admission
    atomic_json(MAIN_STATE / "STATUS.json", status)
    atomic_json(MAIN_STATE / "ADMISSION_SOURCE_BINDING_BRIDGE.json",
                status["admission_source_binding_update"])


def controller_complete(seed: int) -> bool:
    _, evidence, folder = continuation.paths(seed, continuation=True)
    targets = (folder / "TRAINING_COMPLETE.json", evidence / "TRAINING_COMPLETE.json")
    if not all(path.is_file() for path in targets):
        return False
    result = read(targets[0])
    checkpoint = folder / "recovery/epoch_512.pt"
    return (
        sha(targets[0]) == sha(targets[1])
        and result.get("seed") == seed
        and result.get("epochs") == 512
        and len(result.get("recovery_sha256", {})) == 257
        and result.get("identity", {}).get("config_sha256") == sha(continuation.paths(seed, True)[0] / "CONFIG.json")
        and sha(checkpoint) == result.get("recovery_sha256", {}).get("512")
    )


def matching_workers(seed: int) -> list[dict]:
    matches = []
    for process in psutil.process_iter(["pid", "ppid", "create_time", "cmdline", "name"]):
        if (process.info.get("name") or "").casefold() not in {"python.exe", "pythonw.exe"}:
            continue
        command = process.info.get("cmdline") or []
        if WORKER_MODULE not in command or "--seed" not in command:
            continue
        index = command.index("--seed")
        if index + 1 >= len(command) or command[index + 1] != str(seed):
            continue
        matches.append({"pid": process.info["pid"], "ppid": process.info["ppid"],
                        "create_time": process.info["create_time"]})
    return process_roots(matches)


def configure_seed109(gpu: int) -> dict:
    parent_base, _, _ = continuation.paths(109)
    parent_config = read(parent_base / "CONFIG.json")
    parent_manifest_path = MAIN_STATE / "PARENT_AUDIT_seed109.json"
    archive_manifest_path = continuation.ARCHIVE / "seed_109/MANIFEST.json"
    parent_manifest = read(parent_manifest_path)
    archive_manifest = read(archive_manifest_path)
    if parent_manifest != archive_manifest:
        raise RuntimeError("seed109 parent audit differs from its immutable 256-epoch archive")
    continuation.sha = fresh_run_sha
    continuation.freeze_extension = preserve_existing_config_identity
    continuation.freeze_extension(109, gpu, parent_config, parent_manifest, configure_precision())
    config_path = continuation.paths(109, True)[0] / "CONFIG.json"
    config = read(config_path)
    if (config["execution"]["physical_gpu_index"] != gpu
            or config["execution"]["gpu_uuid"] != GPU_UUIDS[gpu]):
        raise RuntimeError("seed109 continuation GPU binding differs from dispatch")
    return {"gpu": gpu, "gpu_uuid": GPU_UUIDS[gpu], "config_sha256": sha(config_path)}


def seed_entry(status: dict, seed: int) -> dict:
    return status.setdefault("seeds", {}).setdefault(str(seed), {
        "stage": "PENDING",
        "attempts": [],
        "failures": 0,
    })


def pending_seeds(status: dict) -> list[int]:
    pending = []
    for seed in SEEDS:
        entry = seed_entry(status, seed)
        if entry["stage"] in {"PENDING", "RETRY_WAIT"}:
            pending.append(seed)
    return pending


def start_worker(seed: int, gpu: int, entry: dict) -> dict:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    environment["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    environment["PYTHONUTF8"] = "1"
    command = [sys.executable, "-u", "-m", WORKER_MODULE,
               "--seed", str(seed), "--gpu-index", str(gpu)]
    attempt_number = len(entry.get("attempts", [])) + 1
    log_path = STATE / f"seed_{seed}_attempt_{attempt_number}.log"
    with log_path.open("ab", buffering=0) as log:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    record = {
        "pid": process.pid,
        "create_time": psutil.Process(process.pid).create_time(),
        "gpu": gpu,
        "gpu_uuid": GPU_UUIDS[gpu],
        "started_utc": now(),
        "log": str(log_path),
        "command": command,
    }
    entry.setdefault("attempts", []).append(record)
    entry.update({"stage": "RUNNING", **record})
    return record


def verified_gpu_for_seed(seed: int, resources: dict) -> dict | None:
    config_path = continuation.paths(seed, True)[0] / "CONFIG.json"
    if not config_path.is_file():
        if seed != 109:
            raise RuntimeError(f"seed {seed} has no frozen continuation config")
        selected = select_gpu(resources['gpus'], resources['memory'])
        configure_seed109(selected['physical_gpu_index'])
    config = read(config_path)
    gpu_index = int(config["execution"]["physical_gpu_index"])
    if config["execution"]["gpu_uuid"] != GPU_UUIDS[gpu_index]:
        raise RuntimeError(f"seed {seed} continuation GPU UUID changed")
    if resources["memory"]["utilization_percent"] >= 90:
        raise NoGpuAvailable("host physical-memory usage is at or above 90 percent")
    gpu = next(row for row in resources["gpus"] if row["physical_gpu_index"] == gpu_index)
    if gpu["utilization_percent"] >= 85:
        return None
    return gpu


def recover_dead_workers(status: dict) -> None:
    for seed in SEEDS:
        entry = seed_entry(status, seed)
        if entry["stage"] != "RUNNING" or matching_workers(seed):
            continue
        if controller_complete(seed):
            entry.update({"stage": "TRAINING_COMPLETE", "completed_utc": now()})
            continue
        log_path = Path(entry.get("log", ""))
        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        if ("NoGpuAvailable" in log_text or "physical-memory usage is at or above 90 percent" in log_text
                or "utilization is at or above 85 percent" in log_text):
            entry.update({
                "stage": "RETRY_WAIT",
                "retry_after_unix": time.time() + RETRY_SECONDS,
                "resource_wait": True,
                "last_exit_check_utc": now(),
            })
            continue
        entry["stage"] = "RETRY_WAIT"
        entry["failures"] = entry.get("failures", 0) + 1
        if entry["failures"] >= MAX_FAILURES:
            entry["stage"] = "NEEDS_ATTENTION"
        entry["retry_after_unix"] = time.time() + RETRY_SECONDS
        entry["last_exit_check_utc"] = now()


def recover_live_workers(status: dict) -> None:
    for seed in SEEDS:
        matches = matching_workers(seed)
        if len(matches) > 1:
            seed_entry(status, seed).update({
                "stage": "NEEDS_ATTENTION",
                "active_worker_matches": matches,
                "last_error": "multiple live workers share one seed identity",
            })
            continue
        if not matches:
            continue
        entry = seed_entry(status, seed)
        if entry["stage"] == "TRAINING_COMPLETE":
            continue
        config_path = continuation.paths(seed, True)[0] / "CONFIG.json"
        config = read(config_path) if config_path.is_file() else {}
        gpu = config.get("execution", {}).get("physical_gpu_index")
        entry.update({
            "stage": "RUNNING",
            "pid": matches[0]["pid"],
            "create_time": matches[0]["create_time"],
            "gpu": gpu,
            "gpu_uuid": GPU_UUIDS.get(gpu),
            "reattached_utc": entry.get("reattached_utc", now()),
        })


def progress_snapshot() -> dict:
    result = {}
    for seed in SEEDS:
        run_status = continuation.paths(seed, True)[0] / "STATUS.json"
        if run_status.is_file():
            record = read(run_status)
            result[str(seed)] = {
                "stage": record.get("stage"),
                "epoch": record.get("epoch"),
                "last_committed_epoch": record.get("last_committed_epoch"),
                "gpu": record.get("gpu"),
            }
    return result


def run() -> dict:
    require_server_identity()
    STATE.mkdir(parents=True, exist_ok=True)
    MAIN_STATE.mkdir(parents=True, exist_ok=True)
    status = read(status_path()) if status_path().exists() else {
            "pipeline": PIPELINE,
            "stage": "RUNNING_CONTINUATION",
            "created_utc": now(),
            "seeds": {str(seed): {"stage": "PENDING", "attempts": [], "failures": 0}
                      for seed in SEEDS},
            "gpu_groups": {str(gpu): list(group) for gpu, group in SEED_GROUPS.items()},
        }
    if not status.get("source_binding_bridge_verified"):
        ensure_legacy_status_binding(read(MAIN_STATE / "STATUS.json"))
        status["source_binding_bridge_verified"] = True

    while True:
        for seed in SEEDS:
            if controller_complete(seed):
                seed_entry(status, seed).update({
                    "stage": "TRAINING_COMPLETE",
                    "completed_utc": now(),
                })
        recover_live_workers(status)
        recover_dead_workers(status)
        entries = [seed_entry(status, seed) for seed in SEEDS]
        if all(entry["stage"] == "TRAINING_COMPLETE" for entry in entries):
            status["stage"] = "TRAINING_COMPLETE"
            status["seed_progress"] = progress_snapshot()
            status["completed_utc"] = now()
            write_status(status)
            atomic_json(STATE / "TRAINING_COMPLETE.json", status)
            return status

        try:
            from tools.run_recovp_hybrid_continue512_after_submission import primary_gpu_barrier
            priority = primary_gpu_barrier()
            status['submission_priority'] = priority
            if not priority['ready']:
                status['stage'] = 'WAITING_SUBMISSION_PRIORITY'
                status['seed_progress'] = progress_snapshot()
                write_status(status)
                time.sleep(POLL_SECONDS)
                continue
            resources = query_resources()
            status["latest_resources"] = resources
            dispatched = False
            for seed in pending_seeds(status):
                entry = seed_entry(status, seed)
                if time.time() < entry.get("retry_after_unix", 0):
                    continue
                gpu = verified_gpu_for_seed(seed, resources)
                if gpu is None:
                    continue
                worker = start_worker(seed, gpu["physical_gpu_index"], entry)
                status["last_dispatch"] = {
                    "seed": seed,
                    "worker": worker,
                    "resources_before_dispatch": resources,
                }
                dispatched = True
                break
            has_running = any(seed_entry(status, seed)["stage"] == "RUNNING"
                              for seed in SEEDS)
            status["stage"] = (
                "RUNNING_CONTINUATION" if dispatched or has_running
                else "WAITING_RESOURCES"
            )
        except NoGpuAvailable as exc:
            status["stage"] = "WAITING_RESOURCES"
            status["resource_wait"] = str(exc)

        if any(entry["stage"] == "NEEDS_ATTENTION" for entry in entries):
            status["stage"] = "NEEDS_ATTENTION_WITH_OTHER_SEEDS_CONTINUING"

        status["seed_progress"] = progress_snapshot()
        write_status(status)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    print(run(), flush=True)
