"""Make the local, numeric-only MATLAB input from the archived Chapter 4 run."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat


FIGURE = Path(__file__).resolve().parents[1]
PROJECT = FIGURE.parents[2]
MASTER = PROJECT / "data/hybrid_condition_master_20261127"
RESULTS = PROJECT / "outputs/rev_supp_local_20261207/_tmp/chapter4_revision/server_results"
CHAPTER = PROJECT / "manuscript/chapter4_final_polish_20261222/supplement/data"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Archive mismatch: {path}")


def main():
    endpoint = read_json(PROJECT / "manuscript/PRIMARY_ENDPOINT.json")
    design = read_json(RESULTS / "scene_plan_continuation.json")
    scene = read_json(CHAPTER / "m4_selected_scene.json")
    row = next(row for row in design["cases"] if row["case"] == 20)
    if any(scene[k] != value for k, value in row.items()):
        raise ValueError("Chapter and archived evaluation refer to different pulses")
    if (endpoint["seed"], endpoint["epoch"], endpoint["checkpoint_sha256"]) != (
        97, 512, design["checkpoint_sha256"]
    ):
        raise ValueError("The archived run is not the selected manuscript endpoint")
    parent = row["parent_index"]
    pulse = row["pulse_1based"] - 1
    master = MASTER / "components/test_0_0.npz"
    metadata = MASTER / "STRUCTURAL_METADATA.json.gz"
    case = RESULTS / "case_20.npz"
    check(master, design["master_sha256"])
    check(metadata, read_json(MASTER / "STRUCTURAL_METADATA_AUDIT.json")["sha256"])
    check(case, scene["server_plot_input_sha256"])

    with gzip.open(metadata, "rt", encoding="utf-8") as stream:
        labels = json.load(stream)
    target = labels["targets"][parent]
    channel, = (item for item in labels["jammed_pulses"]
                if item["parent_index"] == parent and item["pulse_index"] == pulse
                and item["jam_type"] == "repeat")
    with np.load(master, allow_pickle=False) as base, np.load(case, allow_pickle=False) as run:
        if base["parent_id"][parent] != row["parent_id"] or base["jam_types"][1] != "repeat":
            raise ValueError("Unexpected physical parent or jammer")
        signal = base["s"][parent, 1, pulse]
        noise = base["epsilon"][parent, 1, pulse]
        fields = {k: run[k][pulse] for k in ("s", "j", "u", "y", "first", "final")}
    np.testing.assert_array_equal(fields["s"], signal)
    np.testing.assert_array_equal(fields["u"], signal + noise * np.float32(10 ** (-row["snr_db"] / 20)))
    np.testing.assert_array_equal(fields["y"], fields["u"] + fields["j"])
    # Preserve the reference generator's float32 reduction before rescaling to 20 dB.
    fields.update(noise_0db=noise, active_power=np.mean(np.abs(signal[signal != 0]) ** 2),
                  amplitude=target["amplitude"], phi0=target["initial_phase_rad"],
                  delay=target["delay_samples"], doppler=target["doppler_hz"],
                  channel_phase=channel["channel_phase_rad"], offset=channel["frequency_offset_hz"])
    dest = FIGURE / "data" / "case20_pulse2.mat"
    dest.parent.mkdir(exist_ok=True)
    savemat(dest, fields, oned_as="column", do_compression=True)
    print(f"{dest.name}: registered parent {row['parent_id']}, pulse {pulse + 1}, {design['solver']}")


if __name__ == "__main__":
    main()
