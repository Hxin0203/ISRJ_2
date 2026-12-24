"""Bind the archived Stage-1 readout to the exact Chapter 4 pulse and replay inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


FIGURE = Path(__file__).resolve().parents[1]
PROJECT = FIGURE.parents[2]
CASE = PROJECT / "outputs/rev_supp_local_20261207/_tmp/chapter4_revision/server_results/case_20.npz"
SCENE = PROJECT / "manuscript/chapter4_final_polish_20261222/supplement/data/m4_selected_scene.json"
SOURCE = PROJECT / "tools/vp_1103_recovp_hybrid.py"
READOUT = FIGURE.parent / "v10/data/case20_pulse2.mat"
REPLAY = FIGURE.parent / "v11/data/case20_pulse2.mat"
HASHES = {
    CASE: "896c4983644440c9c7fdcbc485f3250487318ca41c18d637374b4d8284610bc7",
    SOURCE: "8fa2a6625a08fb00ed1e33c472199fd6b1f89c4f80fc5ee71b07e25c62314c30",
    READOUT: "94b6380f9867ffc0620fd30b80674f1ae5a2a6e24bb186c5b55095e9f0344b6a",
    REPLAY: "695a09629e2ba3b06cec406ade1d432b4bfbdee6632a8cdca3f5d2990904b9da",
}
CHECKPOINT = "432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed"


def main():
    for path, expected in HASHES.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected source file: {path}")
    endpoint = json.loads((PROJECT / "manuscript/PRIMARY_ENDPOINT.json").read_text(encoding="utf-8-sig"))
    scene = json.loads(SCENE.read_text(encoding="utf-8-sig"))
    if (endpoint["seed"], endpoint["epoch"], endpoint["checkpoint_sha256"]) != (97, 512, CHECKPOINT):
        raise ValueError("The primary checkpoint has changed.")
    if (scene["case"], scene["pulse_1based"], scene["M"], scene["server_plot_input_sha256"]) != (
        20, 2, 4, HASHES[CASE]
    ):
        raise ValueError("The manuscript uses a different scene.")

    readout = loadmat(READOUT)
    replay = {k: v for k, v in loadmat(REPLAY).items() if not k.startswith("_")}
    pulse = scene["pulse_1based"] - 1
    with np.load(CASE, allow_pickle=False) as case:
        for key in ("s", "j", "u", "y", "first", "final"):
            np.testing.assert_array_equal(readout[key], replay[key])
            np.testing.assert_array_equal(readout[key][:, 0], case[key][pulse])
        np.testing.assert_array_equal(readout["mask"].max(axis=1), case["window"][pulse])
    # The physical echo delay and the 16 learned dictionary delays have different meanings.
    fields = ("anchors", "delay", "mask", "normalized_input", "scale", "v", "rho", "precision")
    replay["stage1"] = {k: readout[k] for k in fields}
    replay["provenance"] = dict(case_sha256=HASHES[CASE], checkpoint_sha256=CHECKPOINT,
                                source_sha256=HASHES[SOURCE], readout_sha256=HASHES[READOUT],
                                replay_sha256=HASHES[REPLAY], parent_id=str(scene["parent_id"]))
    dest = FIGURE / "data/case20_pulse2.mat"
    dest.parent.mkdir(exist_ok=True)
    savemat(dest, replay, do_compression=True)
    print(f"{dest.name} verified against all six IQ traces and the archived window envelope.")


if __name__ == "__main__":
    main()
