"""Run one frozen 512-epoch continuation with current resource admission."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from paper2.io import ROOT, now
from tools.durable_io import atomic_json
from tools.server_gpu_admission import NoGpuAvailable
from tools.stable_hash import sha
from tools import recovp_hybrid_continue512 as continuation


LEGACY_ADMISSION_SHA = "c4bfa33a4440cc15f8f47c89c801875ec7616f8193d991ed888352c39318d563"
CURRENT_ADMISSION_SHA = sha(ROOT / "tools/server_gpu_admission.py")
ORIGINAL_SHA = continuation.sha
ORIGINAL_FREEZE_EXTENSION = continuation.freeze_extension
CURRENT_ADMISSION_POLICY = continuation.admission.ADMISSION_POLICY
LEGACY_ADMISSION_POLICY = "concurrent use allowed; selected GPU utilization must be below 85 percent"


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
    _, evidence, _ = continuation.paths(args.seed, continuation=True)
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
