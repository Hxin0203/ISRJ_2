from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


CONDITIONS = {
    "typical_0_20": (0, 20),
    "boundary_minus20_20": (-20, 20),
    "boundary_minus30_35": (-30, 35),
}
EXPECTED_MECHANISMS = ["ISDRJ", "ISRRJ", "ISCRJ"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(topics_root: Path, output: Path) -> dict:
    arrays: dict[str, np.ndarray] = {}
    records = []
    for name, (snr, jsr) in CONDITIONS.items():
        folder = topics_root / f"snr_{snr}_jsr_{jsr}"
        source = folder / "parents_0000_0016.npz"
        audit_path = folder / "BACKGROUND_DIAGNOSTICS.json"
        if not source.is_file() or not audit_path.is_file():
            raise FileNotFoundError(f"Required topic evaluation files are missing under {folder}")
        audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
        if audit.get("mechanism_order") != EXPECTED_MECHANISMS or audit.get("physical_parents") != 16:
            raise ValueError(f"Unexpected mechanism order or parent count in {audit_path.name}")
        with np.load(source, allow_pickle=False) as archive:
            scores = archive["sjrif_db"][:, 1].astype(np.float64)
            order = np.argsort(scores, kind="stable")
            parent_index = int(order[len(order) // 2])
            parent_id = int(archive["parent_id"][parent_index])
            fields = {
                "parent_id": np.int64(parent_id),
                "parent_index": np.int64(parent_index),
                "sjrif_db": np.float64(scores[parent_index]),
                "snr_db": np.int64(snr),
                "jsr_db": np.int64(jsr),
                "observed_target_noise": archive["observed"][parent_index, 1, 1],
                "observed_interfered": archive["observed"][parent_index, 3, 1],
                "restored_interfered": archive["restored"][parent_index, 3, 1],
                "target_echo": archive["s"][parent_index, 1],
                "noise": archive["epsilon"][parent_index, 1],
                "jammer": archive["j"][parent_index, 1],
                "doppler_grid_hz": archive["doppler_hz"],
            }
            arrays.update({f"{name}_{key}": value for key, value in fields.items()})
        records.append({
            "condition": name,
            "snr_db": snr,
            "jsr_db": jsr,
            "mechanism": "ISRRJ",
            "physical_parent_count": 16,
            "selection": "upper median (rank 9 of 16), stable tie order",
            "selected_parent_id": parent_id,
            "selected_parent_index": parent_index,
            "selected_SJRIF_dB": float(scores[parent_index]),
            "source_relative_path": f"topics/Hybrid67/snr_{snr}_jsr_{jsr}/parents_0000_0016.npz",
            "source_sha256": sha256(source),
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps({"selection_rule": "upper median SJRIF within the 16-parent ISRRJ topic set", "records": records},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {"scene_pack": str(output), "manifest": str(manifest_path), "records": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topics-root", type=Path, required=True,
                        help="Directory containing the Hybrid67/SNR-JSR topic scene folders.")
    parser.add_argument("--output", type=Path, required=True,
                        help="Temporary compact scene pack destination. Do not publish this file.")
    args = parser.parse_args()
    result = extract(args.topics_root, args.output)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
