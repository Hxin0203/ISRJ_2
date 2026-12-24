"""Curate the requested comparisons and recompute their condition-wise rankings.

No inference, training, interpolation or selection of new model endpoints occurs.
Existing per-scene and per-condition measurements are retained at full precision.
"""

from pathlib import Path
import argparse
import hashlib
import json
import re
import shutil

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

METHODS = ["ReCoVP-Hybrid", "CVED-Net", "GMM-OMP", "Max-TF"]
REMOVED = re.compile(
    r"plain.?unet|u.?net|eqcunet|mred|attn|fista|oracle|bcs_oracle|"
    r"rsdr.?net|correctionnet",
    re.IGNORECASE,
)
IDENTITY_COLUMNS = ("method", "model", "receiver", "architecture", "comparator", "item")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curate(old, target):
    """Copy retained measurements without including removed model rows or arrays."""
    source = Path(old) / "作者核查与复算"
    target = Path(target)
    manifest = []
    for group in ("source", "derived", "review"):
        for path in sorted((source / "data" / group).rglob("*.csv")):
            relative = path.relative_to(source)
            output = target / relative
            if path.name == "S2_settings.csv":
                # Rebuilt from the retained manuscript tables below.
                continue
            frame = pd.read_csv(path)
            source_count = len(frame)
            if path.name == "S2_implementations.csv":
                # The former adaptation subsection has been removed from the paper.
                frame = frame.loc[frame["section"] != "S2.5"].copy()
            mask = pd.Series(True, index=frame.index)
            for column in IDENTITY_COLUMNS:
                if column in frame:
                    labels = frame[column].fillna("").astype(str)
                    mask &= ~labels.str.contains(REMOVED)
                    # The short historical names below mean external controls.
                    mask &= ~labels.str.fullmatch(r"unet|tail", case=False)
            selected = frame.loc[mask].copy()
            # Historical comparison differences can also be encoded as columns.
            keep_columns = [c for c in selected if not REMOVED.search(c)]
            selected = selected[keep_columns]
            if selected.empty or not len(selected.columns):
                if output.exists():
                    output.unlink()
                continue
            if path.name in ("S4_best_other.csv", "minima_145.csv"):
                # These depend on the comparison set and are rebuilt below.
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            selected.to_csv(output, index=False, encoding="utf-8-sig")
            manifest.append({
                "file": relative.as_posix(),
                "source_sha256": digest(path),
                "source_rows": source_count,
                "retained_rows": len(selected),
                "output_sha256": digest(output),
            })
    paired = np.load(source / "data/paired/metrics.npz", allow_pickle=False)
    arrays = {k: paired[k] for k in paired.files}
    keep = np.array([not REMOVED.search(k) for k in arrays["methods"]])
    arrays["main"] = arrays["main"][keep]
    arrays["methods"] = arrays["methods"][keep]
    keep = np.array([not REMOVED.search(k) for k in arrays["control_names"]])
    arrays["independent"] = arrays["independent"][keep]
    arrays["control_names"] = arrays["control_names"][keep]
    (target / "data/paired").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target / "data/paired/metrics.npz", **arrays)
    # These source files define only the author's Hybrid model and its interface.
    (target / "scripts").mkdir(exist_ok=True)
    for name in ("infer.py", "vp_1103_recovp_hybrid.py"):
        shutil.copy2(source / "scripts" / name, target / "scripts" / name)
    retained_arrays = {
        k: v for k, v in loadmat(source / "data/derived/supplement.mat").items()
        if not k.startswith("__") and not k.startswith(("S3_", "S4_", "S5_"))
    }
    # Unchanged own-model figure arrays, each already traced to its source CSV.
    savemat(target / "data/derived/unchanged_figures.mat", retained_arrays)
    (target / "来源与筛选记录.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manuscript = target.parent / "03_补充材料_中文.md"
    settings = []
    for block in manuscript.read_text(encoding="utf-8").split("\n\n"):
        if block.startswith("|"):
            settings.append(block)
        if len(settings) == 4:
            break
    rows = []
    for table, block in enumerate(settings, 1):
        cells = [[c.strip() for c in line.strip().strip("|").split("|")]
                 for line in block.splitlines()]
        for row in cells[2:]:
            for header, value in zip(cells[0][1:], row[1:]):
                rows.append({"table": f"S{table}", "item": row[0],
                             "field": header, "value": value})
    pd.DataFrame(rows).to_csv(
        target / "data/derived/S2_settings.csv", index=False, encoding="utf-8-sig"
    )


def derive(bundle):
    bundle = Path(bundle)
    source = bundle / "data/source"
    derived = bundle / "data/derived"

    def save(name, frame):
        frame.to_csv(derived / f"{name}.csv", index=False, encoding="utf-8-sig")

    def read(group, name):
        return pd.read_csv(source / group / f"{name}.csv")

    main = read("paper", "main145_by_mechanism_seed")
    main = main.query("endpoint in ['97','fixed','sealed']")
    grid = main.query("mechanism=='equal_weight'").copy()
    assert set(grid.method) == set(METHODS) and len(grid) == 4 * 145
    measure = ["E_U", "D_S", "E_0", "sjrif_db", "pd"]
    save("main145_four_methods", grid)
    means = grid.groupby("method")[measure].mean().reindex(METHODS)
    save("main145_means", means.reset_index())
    save("main145_by_snr_group", grid.groupby(["method", "snr_group"])[measure].mean().reset_index())
    gaps = []
    plots = {}
    for metric in ("E_U", "D_S", "sjrif_db"):
        pivot = grid.pivot(index=["snr_db", "jsr_db"], columns="method", values=metric)
        own = pivot.pop("ReCoVP-Hybrid")
        other = pivot.max(axis=1) if metric == "sjrif_db" else pivot.min(axis=1)
        winner = pivot.idxmax(axis=1) if metric == "sjrif_db" else pivot.idxmin(axis=1)
        delta = own - other if metric == "sjrif_db" else 10 * np.log10(other / own)
        result = pd.DataFrame({
            "hybrid": own, "best_other": other, "other_method": winner,
            "gain_dB": delta, "strict_win": delta > 0,
        }).reset_index().assign(metric=metric)
        gaps.append(result)
        plots["S3_" + metric] = result.pivot(
            index="jsr_db", columns="snr_db", values="gain_dB"
        ).to_numpy()
    gaps = pd.concat(gaps, ignore_index=True)
    save("S4_best_other", gaps)
    ranking = gaps.groupby("metric").agg(
        strict_wins=("strict_win", "sum"), total=("strict_win", "size"),
        median_gain_db=("gain_dB", "median"), min_gain_db=("gain_dB", "min"),
        max_gain_db=("gain_dB", "max"),
    ).reset_index()
    save("ranking_summary", ranking)
    error = read("paper", "figure5_EU")
    detection = read("paper", "figure6_fixed_pd")
    assert set(error.method) == set(detection.method) == set(METHODS)
    for panel in ("SNR", "JSR"):
        err = error.query("panel==@panel").pivot(index="x", columns="method", values="E_U")
        pd_curve = detection.query("panel==@panel").pivot(index="x", columns="method", values="pd")
        plots["main_EU_" + panel] = err.reindex(columns=METHODS).to_numpy()
        plots["main_EU_x_" + panel] = err.index.to_numpy(dtype=float)
        plots["main_PD_" + panel] = pd_curve.reindex(columns=METHODS).to_numpy()
        plots["main_PD_x_" + panel] = pd_curve.index.to_numpy(dtype=float)
    roc = read("extensions", "figure9_roc_curve")
    for index, method in enumerate(METHODS, 1):
        label = "Hybrid" if method == "ReCoVP-Hybrid" else method
        curve = roc[roc.method == label]
        assert len(curve) > 0
        plots[f"S4_roc{index}"] = curve[["fa_percent", "pd_percent"]].to_numpy(dtype=float)
    local = read("diagnostics", "C_preserve_seeds")
    # GMM-OMP was not measured on this local-preservation protocol.
    for index, method in enumerate(("ReCoVP-Hybrid", "CVED-Net", "Max-TF"), 1):
        curve = local[local.method == method].groupby("snr_db").Ec.mean()
        plots[f"S4_local{index}"] = np.column_stack([curve.index, curve])
    supervision = read("controls10", "WAVE2A_MAIN145_BY_SEED").query(
        "mechanism=='equal_weight' and loss_control=='standard'"
    ).copy()
    assert set(supervision.model) == {"hybrid"}
    assert len(supervision) == 3 * 3 * 145
    supervision["gain_error"] = supervision.damage_amp + supervision.damage_phase
    for metric in ("gain_error", "E_0"):
        frame = supervision.groupby(["snr_db", "reference"])[metric].mean().unstack()
        plots["S5_" + metric] = frame[["clean", "indep", "same"]].to_numpy()
        plots["S5_snr"] = frame.index.to_numpy(dtype=float)
    plots["snr"] = np.sort(grid.snr_db.unique()).astype(float)
    plots["method_names"] = np.array(METHODS, dtype=object)
    savemat(derived / "comparison_figures.mat", plots, do_compression=True)
    print(ranking.to_string(index=False))
    print(means.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--curate-from", type=Path)
    arguments = parser.parse_args()
    if arguments.curate_from:
        curate(arguments.curate_from, arguments.bundle)
    derive(arguments.bundle)
