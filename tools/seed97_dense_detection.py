"""Seed-97 supplemental dense detection evaluation on server B.

This wrapper reuses the verified R5 evaluator while changing only the
registered seed and output roots. It preserves the seed-67 primary run and
keeps seed-97 results in a separate supplemental scope.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tools.durable_io import atomic_json
from tools.stable_hash import sha
from tools.server_gpu_admission import NoGpuAvailable

from tools import original_replication_detection as base

ROOT = Path(__file__).resolve().parents[1]
BASE_OUT = ROOT / "outputs/submission_critical_20261128/seed_supplement_seed97/R5_detection"
BASE_DATA = ROOT / "data/submission_critical_20261128/seed_supplement_seed97/R5_detection"

base.OUT = BASE_OUT
base.DATA = BASE_DATA
base.SEEDS = (97,)
# The queue launches workers through ``python -m``. When this wrapper is the
# entry point, ``__name__`` is ``__main__`` and cannot be reused as a module
# name for child workers.
base.MODULE = "tools.seed97_dense_detection"


def wrapper_registration() -> dict:
    BASE_DATA.mkdir(parents=True, exist_ok=True)
    record = base.register()
    receipt = {
        "scope": "post-core seed supplement",
        "seed": 97,
        "epoch": 256,
        "primary_scope_unchanged": True,
        "checkpoint": str(ROOT / "outputs/recovp_hybrid_seed97/seed_97/epoch_256.pt"),
        "base_registration_sha256": sha(BASE_DATA / "REGISTRATION.json"),
        "wrapper_source_sha256": sha(Path(__file__)),
        "registration": record,
    }
    path = BASE_DATA / "SUPPLEMENT_REGISTRATION.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8-sig"))
        if existing != receipt:
            raise RuntimeError("seed97 supplemental registration identity differs")
    else:
        atomic_json(path, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("register", "queue", "worker"))
    parser.add_argument("--seed", type=int, choices=(97,))
    args = parser.parse_args()
    wrapper_registration()
    if args.action == "register":
        return
    if args.action == "queue":
        base.queue()
        return
    base.worker(args.seed)


if __name__ == "__main__":
    try:
        main()
    except NoGpuAvailable:
        raise SystemExit(75)
