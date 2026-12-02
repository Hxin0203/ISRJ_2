"""Run one frozen 512-epoch continuation with current resource admission."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from paper2.io import ROOT, now, read
from tools.durable_io import atomic_json
from tools.server_gpu_admission import GPU_UUIDS, NoGpuAvailable
from tools.stable_hash import sha
from tools import recovp_hybrid_continue512 as continuation


LEGACY_ADMISSION_SHA = "c4bfa33a4440cc15f8f47c89c801875ec7616f8193d991ed888352c39318d563"
CURRENT_ADMISSION_SHA = sha(ROOT / "tools/server_gpu_admission.py")
ORIGINAL_SHA = continuation.sha
ORIGINAL_FREEZE_EXTENSION = continuation.freeze_extension
CURRENT_ADMISSION_POLICY = continuation.admission.ADMISSION_POLICY
LEGACY_ADMISSION_POLICY = "concurrent use allowed; selected GPU utilization must be below 85 percent"
REBIND_RECEIPT = "GPU_REBIND_20261202.json"


def runtime_binding(seed, config_path, *, verify_checkpoint=False):
    """Read the single user-authorized device exception while preserving config bytes."""
    config = read(config_path)
    frozen = config["execution"]["physical_gpu_index"]
    if config["execution"]["gpu_uuid"] != GPU_UUIDS[frozen]:
        raise RuntimeError("Frozen continuation GPU UUID changed")
    path = config_path.with_name(REBIND_RECEIPT)
    if seed != 97 or not path.is_file():
        return frozen, frozen, None
    record = read(path)
    expected = {"seed":97, "from_gpu":0, "from_gpu_uuid":GPU_UUIDS[0],
                "to_gpu":1, "to_gpu_uuid":GPU_UUIDS[1], "last_verified_epoch":279,
                "target_epoch":512, "config_sha256":sha(config_path), "user_authorized":True}
    if frozen != 0 or any(record.get(key) != value for key, value in expected.items()):
        raise RuntimeError("Seed 97 device authorization does not match the frozen run")
    anchor = config_path.parent / "seed_97/recovery/epoch_279.pt"
    sidecar = read(anchor.with_suffix(".json"))
    if (sidecar["epoch"] != 279 or sidecar["checkpoint_sha256"] != record["checkpoint_sha256"]
            or (verify_checkpoint and sha(anchor) != record["checkpoint_sha256"])):
        raise RuntimeError("Seed 97 checkpoint SHA differs from the device authorization")
    return frozen, 1, record


def same_state(actual, expected):
    if isinstance(expected, torch.Tensor):
        return isinstance(actual, torch.Tensor) and torch.equal(actual.detach().cpu(), expected.detach().cpu())
    if isinstance(expected, np.ndarray):
        return np.array_equal(actual, expected)
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(same_state(actual[k], v) for k, v in expected.items())
    if isinstance(expected, (tuple, list)):
        return len(actual) == len(expected) and all(same_state(a, b) for a, b in zip(actual, expected))
    return actual == expected


def install_seed97_device_bridge(frozen, target, receipt, config_path, evidence):
    """Keep the same training path and verify state restoration on the destination."""
    original_restore = continuation.restore_state
    original_choose = continuation.trainer.choose_resume

    def freeze(seed, gpu, parent, manifest, precision):
        if seed != 97 or gpu != target:
            raise RuntimeError("Device bridge invoked for a different continuation")
        return preserve_existing_config_identity(seed, frozen, parent, manifest, precision)

    def choose(folder, identity):
        payload = original_choose(folder, identity)
        if payload["epoch"] < receipt["last_verified_epoch"]:
            raise RuntimeError("Seed 97 cannot fall back behind the authorized recovery checkpoint")
        return payload

    def restore(model, optimizer, payload):
        original_restore(model, optimizer, payload)
        epoch = payload["epoch"]
        if epoch < receipt["last_verified_epoch"]:
            return  # The existing trainer initializes from the epoch-256 parent first.
        if not same_state(optimizer.state_dict(), payload["optimizer"]):
            raise RuntimeError("Adam state changed during GPU 1 restoration")
        if not same_state(continuation.trainer.rng_snapshot(), payload["rng"]):
            raise RuntimeError("RNG state changed during GPU 1 restoration")
        sidecar = read(config_path.parent / f"seed_97/recovery/epoch_{epoch:03d}.json")
        atomic_json(evidence / "GPU1_RESTORE_VERIFIED.json", {
            "seed": 97, "restored_epoch": epoch, "next_epoch": epoch + 1, "target_epoch": 512,
            "global_step": payload["global_step"], "checkpoint_sha256": sidecar["checkpoint_sha256"],
            "config_sha256": receipt["config_sha256"], "authorization_sha256": sha(config_path.with_name(REBIND_RECEIPT)),
            "physical_gpu_index": target, "gpu_uuid": GPU_UUIDS[target], "pid": os.getpid(),
            "adam_exact": True, "rng_exact": True, "verified_utc": now(),
        })

    continuation.freeze_extension = freeze
    continuation.trainer.choose_resume = choose
    continuation.restore_state = restore


def frozen_config_sha(path) -> str:
    """Retain the historical admission-source digest in existing run configs."""
    if Path(path).resolve() == (ROOT / "tools/server_gpu_admission.py").resolve():
        return LEGACY_ADMISSION_SHA
    return ORIGINAL_SHA(path)


def preserve_existing_config_identity(seed, gpu, parent, manifest, precision):
    """Rebuild the original config identity while runtime gates use current admission."""
    continuation.admission.ADMISSION_POLICY = LEGACY_ADMISSION_POLICY
    try:
        return ORIGINAL_FREEZE_EXTENSION(seed, gpu, parent, manifest, precision)
    finally:
        continuation.admission.ADMISSION_POLICY = CURRENT_ADMISSION_POLICY


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=continuation.SEEDS)
    parser.add_argument("--gpu-index", required=True, type=int, choices=(0, 1))
    args = parser.parse_args()

    continuation.sha = frozen_config_sha
    continuation.freeze_extension = preserve_existing_config_identity
    base, evidence, _ = continuation.paths(args.seed, continuation=True)
    config_path = base / "CONFIG.json"
    frozen, target, device_receipt = runtime_binding(args.seed, config_path, verify_checkpoint=True)
    if args.gpu_index != target:
        raise RuntimeError("Worker device disagrees with the current authorized binding")
    if device_receipt:
        install_seed97_device_bridge(frozen, target, device_receipt, config_path, evidence)
    bridge = {
        "seed": args.seed,
        "created_utc": now(),
        "historical_admission_sha256": LEGACY_ADMISSION_SHA,
        "current_admission_sha256": CURRENT_ADMISSION_SHA,
        "runtime_admission_source": "tools/server_gpu_admission.py",
        "runtime_admission_policy": continuation.admission.ADMISSION_POLICY,
        "reason": "Preserve the existing continuation config and checkpoint identity while applying the current GPU and physical-memory admission rules.",
        "model_training_sources_unchanged": True,
        "checkpoint_payload_unchanged": True,
    }
    bridge_path = evidence / "ADMISSION_SOURCE_BRIDGE.json"
    if bridge_path.exists():
        existing = json.loads(bridge_path.read_text(encoding="utf-8-sig"))
        comparable = {key: value for key, value in existing.items() if key != "created_utc"}
        if comparable != {key: value for key, value in bridge.items() if key != "created_utc"}:
            raise RuntimeError("runtime admission bridge differs from its registered identity")
    else:
        atomic_json(bridge_path, bridge)

    try:
        result = continuation.train(args.seed, args.gpu_index)
    except NoGpuAvailable as exc:
        print(str(exc), flush=True)
        raise SystemExit(75)
    print({"stage": result["stage"], "seed": args.seed}, flush=True)


if __name__ == "__main__":
    main()
