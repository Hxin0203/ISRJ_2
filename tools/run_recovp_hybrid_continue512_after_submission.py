"""Queue the 512-epoch continuation behind the active submission GPU work."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from paper2.io import ROOT, now, read
from tools.durable_io import atomic_copy, atomic_json
from tools.server_gpu_admission import GPU_UUIDS, require_server_identity
from tools.stable_hash import sha
from tools.submission_critical_pipeline import jobs as submission_jobs
from tools.continuation_priority_policy import priority_blockers


PIPELINE = "recovp_hybrid_continue512_after_submission_20261130"
STATE = ROOT / "evidence" / "outputs" / PIPELINE
PRIMARY_QUEUE = ROOT / "outputs" / "submission_critical_20261128" / "QUEUE_STATUS.json"
SEED97_QUEUE = ROOT / "outputs" / "submission_critical_20261128" / "seed_supplement_seed97" / "R5_detection" / "QUEUE_STATUS.json"
SEED97_DONE = ROOT / "outputs" / "submission_critical_20261128" / "seed_supplement_seed97" / "R5_detection" / "seed_97" / "DONE.json"
CONTINUATION_STATE = ROOT / "evidence" / "outputs" / "recovp_hybrid_continue512_20261127"
CONTINUATION_STATUS = ROOT / "evidence" / "outputs" / "recovp_hybrid_continue512_memory_aware_20261130" / "STATUS.json"
CONTINUATION_MODULE = "tools.run_recovp_hybrid_continue512_memory_aware"

SEED_GROUPS = {
    0: (17, 41, 79, 97),
    1: (29, 53, 67, 109),
}
TERMINAL_GPU_STATES = {"COMPLETED_VERIFIED", "ARCHIVED_USER_SCOPE"}
POLL_SECONDS = 60
MAX_LAUNCH_FAILURES = 10
RETRY_SECONDS = 120


def write_status(status: dict) -> None:
    status["updated_utc"] = now()
    status["controller_pid"] = os.getpid()
    atomic_json(STATE / "STATUS.json", status)


def source_manifest() -> dict[str, str]:
    paths = (
        "tools/run_recovp_hybrid_continue512_after_submission.py",
        "tools/start_recovp_hybrid_continue512_after_submission.ps1",
        "tools/run_recovp_hybrid_continue512.py",
        "tools/recovp_hybrid_continue512.py",
        "tools/start_recovp_hybrid_continue512.ps1",
        "tools/run_recovp_hybrid_continue512_memory_aware.py",
        "tools/run_recovp_hybrid_continue512_memory_worker.py",
        "tools/server_gpu_admission.py",
        "tools/stable_hash.py",
        "tools/submission_critical_pipeline.py",
        "tools/seed97_dense_detection.py",
        "tools/continuation_priority_policy.py",
    )
    return {relative: sha(ROOT / relative) for relative in paths}


def register() -> dict:
    STATE.mkdir(parents=True, exist_ok=True)
    record = {
        "pipeline": PIPELINE,
        "created_utc": now(),
        "target_epochs": 512,
        "resume_policy": "resume each verified latest continuation checkpoint, or the preserved epoch-256 parent when no continuation checkpoint exists",
        "parent_archive": "backups/recovp_hybrid_256_before512_20261127",
        "continuation_outputs": "outputs/recovp_hybrid_512_seed{seed}",
        "seed_groups_by_physical_gpu": {
            str(gpu): list(seeds) for gpu, seeds in SEED_GROUPS.items()
        },
        "predecessor_barrier": {
            "primary_pipeline": "every registered GPU job in submission_critical_pipeline.jobs() is COMPLETED_VERIFIED or ARCHIVED_USER_SCOPE",
            "seed97_supplement": "150/150 cells with a verified DONE.json receipt",
        },
        "admission": "memory-aware continuation controller checks selected GPU utilization and host physical-memory usage before each dispatch and checks both again before CUDA initialization",
        "sources": source_manifest(),
    }
    path = STATE / "REGISTRATION.json"
    if path.exists():
        existing = read(path)
        stable_existing = {key: value for key, value in existing.items()
                           if key not in {"created_utc", "sources", "registration_history", "admission"}}
        stable_record = {key: value for key, value in record.items()
                         if key not in {"created_utc", "sources", "registration_history", "admission"}}
        if stable_existing != stable_record:
            raise RuntimeError("continuation registration differs from the queued experiment identity")
        if existing.get("sources") == record["sources"]:
            return existing
        history = STATE / "registration_history"
        history.mkdir(parents=True, exist_ok=True)
        prior_hash = sha(path)
        prior_path = history / f"REGISTRATION_{prior_hash[:12]}.json"
        if not prior_path.exists():
            atomic_copy(path, prior_path)
        record["created_utc"] = existing.get("created_utc", record["created_utc"])
        record["registration_history"] = [
            *existing.get("registration_history", []),
            {"path": str(prior_path), "sha256": prior_hash, "superseded_utc": now()},
        ]
        atomic_json(path, record)
        return record
    atomic_json(path, record)
    return record


def verify_sources(registration: dict) -> None:
    for relative, expected in registration["sources"].items():
        actual = sha(ROOT / relative)
        if actual != expected:
            raise RuntimeError(f"registered source changed: {relative}")


def primary_gpu_barrier() -> dict:
    if not PRIMARY_QUEUE.is_file():
        return {"ready": False, "reason": "primary queue status is missing"}
    queue = read(PRIMARY_QUEUE)
    task_state = queue.get("tasks", {})
    required = [task["id"] for task in submission_jobs() if task["gpu"]]
    missing = [task_id for task_id in required if task_id not in task_state]
    pending = {
        task_id: task_state[task_id].get("state", "UNKNOWN")
        for task_id in required
        if task_id in task_state
        and task_state[task_id].get("state") not in TERMINAL_GPU_STATES
    }
    fresh = queue.get("state") != "RUNNING" or heartbeat_is_fresh(queue.get("heartbeat_utc"))
    active_workers = {}
    for task_id in required:
        task = task_state.get(task_id)
        if task and task.get("state") in TERMINAL_GPU_STATES:
            active = active_recorded_processes(task)
            if active:
                active_workers[task_id] = active
    ready = not missing and not pending and not active_workers
    authorization = STATE / "USER_RESUME_20261201.json"
    if authorization.is_file() and read(authorization).get("allow_spare_capacity_resume") is True:
        # Latest user request permits continuation alongside already dispatched
        # submission work. Resource admission remains in the child controller.
        blockers = priority_blockers(submission_jobs(), task_state)
        ready = not missing and not blockers and fresh
    reason = None
    if missing:
        reason = "registered GPU task status is missing"
    elif pending:
        reason = "registered GPU tasks remain active or pending"
    elif active_workers:
        reason = "a registered GPU worker process is still alive"
    if ready:
        reason = None
    return {
        "ready": ready,
        "reason": reason,
        "queue_state": queue.get("state"),
        "heartbeat_utc": queue.get("heartbeat_utc"),
        "required_gpu_tasks": len(required),
        "missing_tasks": missing,
        "pending_tasks": pending,
        "active_workers": active_workers,
        "heartbeat_fresh": fresh,
        "spare_capacity_resume_authorized": authorization.is_file(),
    }


def heartbeat_is_fresh(value: str | None) -> bool:
    if not value:
        return False
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    age_seconds = time.time() - parsed.timestamp()
    return age_seconds <= 600


def active_recorded_processes(task: dict) -> list[int]:
    active = []
    for record in task.get("processes", []):
        pid = record.get("pid")
        create_time = record.get("create_time")
        if not pid or not create_time:
            continue
        try:
            process = psutil.Process(int(pid))
            if process.is_running() and abs(process.create_time() - float(create_time)) < 1.0:
                active.append(int(pid))
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
            continue
    return active


def seed97_barrier() -> dict:
    if not SEED97_QUEUE.is_file() or not SEED97_DONE.is_file():
        return {"ready": False, "reason": "seed97 dense-grid completion receipt is missing"}
    queue = read(SEED97_QUEUE)
    task = queue.get("tasks", {}).get("97", {})
    done = read(SEED97_DONE)
    ready = (
        task.get("state") == "COMPLETED_VERIFIED"
        and task.get("completed_cells") == 150
        and done.get("completed_cells") == 150
        and done.get("seed") == 97
    )
    return {
        "ready": ready,
        "state": task.get("state"),
        "completed_cells": done.get("completed_cells"),
        "total_cells": 150,
        "reason": None if ready else "seed97 dense-grid completion has not been verified",
    }


def matching_controllers() -> list[dict]:
    matches = []
    for process in psutil.process_iter(["pid", "create_time", "cmdline", "name"]):
        name = (process.info.get("name") or "").casefold()
        command = " ".join(process.info.get("cmdline") or [])
        if name not in {"python.exe", "pythonw.exe"}:
            continue
        if CONTINUATION_MODULE in command:
            matches.append({
                "pid": process.info["pid"],
                "create_time": process.info["create_time"],
            })
    return matches


def continuation_complete() -> bool:
    if not CONTINUATION_STATUS.is_file():
        return False
    status = read(CONTINUATION_STATUS)
    return status.get("stage") == "TRAINING_COMPLETE"


def seed_progress() -> dict:
    if not CONTINUATION_STATUS.is_file():
        return {}
    status = read(CONTINUATION_STATUS)
    return status.get("seed_progress", {})


def launch_continuation() -> dict:
    log_path = STATE / "continuation_controller.log"
    command = [sys.executable, "-u", "-m", CONTINUATION_MODULE]
    with log_path.open("ab", buffering=0) as log:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env={**os.environ, "PYTHONUTF8": "1"},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return {
        "controllers": [{"pid": process.pid,
                         "create_time": psutil.Process(process.pid).create_time()}],
        "command": command,
        "log": str(log_path),
    }


def run() -> None:
    require_server_identity()
    registration = register()
    status_path = STATE / "STATUS.json"
    status = read(status_path) if status_path.exists() else {
        "pipeline": PIPELINE,
        "stage": "WAITING_FOR_CURRENT_GPU_WORK",
        "launch_attempts": 0,
        "launch_failures": 0,
        "created_utc": now(),
    }
    if status.get("last_error"):
        status.setdefault("recovered_coordinator_errors", []).append(status.pop("last_error"))
        status["launch_failures"] = 0
        status["coordinator_recovery_utc"] = now()
    retry_after = 0.0

    while True:
        try:
            verify_sources(registration)
            gpu_barrier = primary_gpu_barrier()
            seed97 = seed97_barrier()
            status["predecessors"] = {
                "primary_gpu_tasks": gpu_barrier,
                "seed97_supplement": seed97,
            }

            if not gpu_barrier["ready"] or not seed97["ready"]:
                status["stage"] = "WAITING_FOR_CURRENT_GPU_WORK"
                status["next_action"] = "recheck predecessor queues"
                write_status(status)
                time.sleep(POLL_SECONDS)
                continue

            if continuation_complete():
                status["stage"] = "COMPLETED_VERIFIED"
                status["seed_progress"] = seed_progress()
                status["completed_utc"] = status.get("completed_utc", now())
                write_status(status)
                return

            active = matching_controllers()
            if active:
                status["stage"] = "RUNNING_CONTINUATION"
                status["active_controllers"] = active
                status["seed_progress"] = seed_progress()
                status["next_action"] = "monitor the existing 512-epoch controller"
                write_status(status)
                time.sleep(POLL_SECONDS)
                continue

            if time.time() < retry_after:
                status["stage"] = "RETRY_WAIT"
                write_status(status)
                time.sleep(POLL_SECONDS)
                continue

            status["stage"] = "STARTING_CONTINUATION"
            status["next_action"] = "launch the verified continuation controller"
            write_status(status)
            launched = launch_continuation()
            status["launch_attempts"] = status.get("launch_attempts", 0) + 1
            status["active_controllers"] = launched["controllers"]
            status["launcher_command"] = launched["command"]
            status["controller_log"] = launched["log"]
            status["stage"] = "RUNNING_CONTINUATION"
            status["next_action"] = "monitor the existing 512-epoch controller"
            write_status(status)
            retry_after = 0.0
            time.sleep(POLL_SECONDS)
        except Exception as exc:
            status["last_error"] = {
                "at_utc": now(),
                "type": type(exc).__name__,
                "message": str(exc),
            }
            status["launch_failures"] = status.get("launch_failures", 0) + 1
            status["stage"] = "WAITING_FOR_VALIDATION_OR_RECOVERY"
            write_status(status)
            if status["launch_failures"] <= MAX_LAUNCH_FAILURES:
                retry_after = time.time() + RETRY_SECONDS
            time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    run()
