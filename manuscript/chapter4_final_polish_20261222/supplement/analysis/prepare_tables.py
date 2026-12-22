"""Recompute chapter tables from the B archive and the registered frozen evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


NAMES = ("ReCoVP-Hybrid", "MREDNet", "CVED-Net", "GMM-OMP", "Max-TF")
SEEDS = (17, 41, 97)
FIELDS = ["E_U", "D_S", "E_0", "sjrif_db", "pd"]
ROOT_OUT = Path("outputs/rev_supp_local_20261207")
PAPER2_SNAPSHOT = Path("handoff/codex_taes_tsp_20261207/wave2a_progress/20261221T064406Z")
EVAL_SHA = "3da7c3b28afb35bedbd9eea4ad1d4bb792089a216472d0930e999128914f15f2"
CAL_SHA = "5ae29b5af490c5145bfda3c936fa7bfa5cf83331433cae63e1679fd3a3cd525f"
MASTER_SHA = "0c7f029b0d89c2fdaa9503dafd45c63e52874885337e139f63543622cafb6235"
MRED_SHA = "75a6eb09681df8e3dea9ed7a58216d60fae1975aec4450fcfe60d1ac5a21928c"
ALPHA = 14.036726631195176


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path, **kwargs):
    return pd.read_csv(path, encoding="utf-8-sig", **kwargs)


def write(frame, path):
    frame.to_csv(path, index=False, float_format="%.14g", lineterminator="\n")


def audit_inputs(repo, out):
    base = repo / "data/unet_ablation_3seed_256_20261115/equal_pfa"
    assets = (
        ("main256", repo / "data/hybrid_condition_master_20261127/components/test_0_0.npz", MASTER_SHA, 256),
        ("prior_calibration", base / "calibration/test.npz", CAL_SHA, 1024),
        ("independent2048", base / "evaluation/test.npz", EVAL_SHA, 2048),
    )
    parent_sets, fingerprints, records = {}, {}, []
    for name, path, expected, count in assets:
        assert sha(path) == expected
        with np.load(path, allow_pickle=False) as source:
            ids = source["parent_id"][:count]
            assert len(ids) == len(np.unique(ids)) == count
            fingerprint = [hashlib.sha256(row.tobytes()).hexdigest()
                           for row in source["epsilon"][:count, 0]]
        parent_sets[name] = set(ids.tolist())
        fingerprints[name] = set(fingerprint)
        records.append(dict(split=name, physical_parents=count, input_sha256=expected,
                            unique_noise_fingerprints=len(fingerprints[name])))
    for i, (name, *_) in enumerate(assets):
        for other, *_ in assets[i + 1:]:
            assert not (parent_sets[name] & parent_sets[other])
            assert not (fingerprints[name] & fingerprints[other])
    reported = [record for record in records if record["split"] != "prior_calibration"]
    write(pd.DataFrame(reported), out / "population_bindings.csv")


def prepare_grid(b, out):
    grid = read(b / "main145_by_mechanism_seed.csv", dtype={"endpoint": str})
    grid = grid[["method", "endpoint", "epoch", "snr_db", "jsr_db", "physical_parents",
                 "snr_group", "mechanism", *FIELDS]].copy()
    assert len(grid) == 5220
    displayed = grid[grid.mechanism.eq("equal_weight") &
                     grid.endpoint.isin(("97", "sealed", "fixed"))].copy()
    assert len(displayed) == 145 * 5 and set(displayed["method"]) == set(NAMES)
    assert displayed.groupby(["snr_db", "jsr_db"]).method.nunique().eq(5).all()
    keys = ["snr_db", "jsr_db"]
    minima = displayed.pivot(index=keys, columns="method", values=["E_U", "D_S"])
    ranks = minima["E_U"].idxmin(1).rename("min_E_U").to_frame()
    ranks["min_D_S"] = minima["D_S"].idxmin(1)
    for metric in ("E_U", "D_S"):
        for name in NAMES:
            ranks[f"{name}_{metric}"] = minima[metric][name]
    ranks = ranks.reset_index()
    assert ranks["min_E_U"].value_counts().reindex(NAMES, fill_value=0).tolist() == [140, 0, 4, 0, 1]
    assert ranks["min_D_S"].value_counts().reindex(NAMES, fill_value=0).tolist() == [132, 5, 8, 0, 0]
    assert set(ranks.loc[ranks.min_D_S.eq("CVED-Net"), "snr_db"]) == {18, 20}
    write(ranks, out / "minima_145.csv")
    write(grid, out / "main145_by_mechanism_seed.csv")
    write(displayed.groupby("method", as_index=False)[FIELDS].mean(), out / "main145_primary.csv")
    independent = read(b / "CA_shared_or_frozen_threshold_migration.csv")
    independent = independent[independent.target_frame_fa.eq("nominal")].copy()
    assert len(independent) == 5 and np.allclose(independent["threshold"], ALPHA)
    write(independent[["method", "threshold", "independent_pd"]].assign(physical_parents=2048),
          out / "independent_fixed_pd.csv")
    write(displayed.groupby(["method", "snr_group"], as_index=False)[FIELDS].mean(),
          out / "main145_primary_by_SNR_group.csv")
    trained = grid[grid["mechanism"].eq("equal_weight") & grid.method.isin(NAMES[:2])]
    per_seed = trained.groupby(["method", "endpoint"], as_index=False)[FIELDS].mean()
    write(per_seed, out / "main145_training_seeds.csv")
    seed = per_seed.groupby("method")[FIELDS].agg(["mean", "std"])
    seed.columns = [f"{metric}_{stat}" for metric, stat in seed.columns]
    write(seed.reset_index(), out / "main145_training_seed_summary.csv")
    detect = pd.concat((
        displayed[displayed.jsr_db.eq(35)].assign(panel="SNR", x=lambda x: x.snr_db),
        displayed[displayed.snr_db.eq(-22)].assign(panel="JSR", x=lambda x: x.jsr_db),
    ), ignore_index=True)
    detect = detect.assign(source="registered_MAIN145")
    measurement_path = out / "jsr5db_measured.csv"
    receipt = json.loads((out.parent / "provenance/jsr5db_done.json").read_text(encoding="utf-8"))
    assert receipt["state"] == "COMPLETED_VERIFIED" and sha(measurement_path) == receipt["result_sha256"]
    measured = read(measurement_path)
    points = measured[measured.purpose.eq("new_grid_point") & measured.mechanism.eq("equal_weight")]
    assert len(points) == 15 and points.groupby("method").size().reindex(NAMES).eq(3).all()
    assert points.snr_db.eq(-22).all() and sorted(points.jsr_db.unique()) == [5, 15, 25]
    extra = points.assign(panel="JSR", x=points.jsr_db, source="new_frozen_inference")
    columns = ["method", "panel", "x", "snr_db", "jsr_db", "pd", "physical_parents", "source"]
    detect = pd.concat((detect[columns], extra[columns]), ignore_index=True)
    jsr_rows = detect[detect.panel.eq("JSR")]
    for _, rows in jsr_rows.groupby("method"):
        assert sorted(rows.x) == list(range(0, 36, 5))
    write(detect.sort_values(["panel", "method", "x"], ascending=[False, True, True]),
          out / "figure6_fixed_pd.csv")
    e = read(b / "figure5_EU.csv")
    for panel, expected in (("SNR", list(range(-30, 21, 5))), ("JSR", list(range(0, 36, 5)))):
        assert sorted(e.loc[e.panel.eq(panel), "x"].unique()) == expected
    assert len(e) == 95 and e.physical_parents.eq(256).all()
    write(e, out / "figure5_EU.csv")
    strong = grid[(grid.method == NAMES[0]) & (grid.mechanism == "equal_weight") &
                  grid.jsr_db.eq(20) & grid.snr_db.isin((16, 18, 20))]
    assert len(strong) == 9
    write(strong[["endpoint", "snr_db", "jsr_db", "E_0", "D_S"]], out / "figure8_strong_target.csv")
    print(detect[(detect.snr_db == -22) & (detect.jsr_db == 35) & (detect.panel == "JSR")][
        ["method", "pd"]].to_string(index=False))


def summarize_damage(repo, b, out):
    source = repo / ROOT_OUT / "WP01_roc_contrast/scores"
    names = {NAMES[0]: "Hybrid", NAMES[2]: "CVED-Net", NAMES[3]: "GMM-OMP", NAMES[4]: "Max-TF"}
    parents, result = None, {}
    for name, folder in names.items():
        f = source / folder / "EVAL_SCORES.npz"
        receipt = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
        assert sha(f) == receipt["file_sha256"] and EVAL_SHA in receipt["inputs"].values()
        with np.load(f, allow_pickle=False) as scores:
            current_ids = scores["parent_id"]
            if parents is None:
                parents = current_ids.copy()
            assert np.array_equal(current_ids, parents)
            result[name] = scores["main.damage"].mean(axis=1)
    mred_scores = repo / ROOT_OUT / "_tmp/chapter4_B_20261221/wave2a_verified_scores.npz"
    with np.load(mred_scores, allow_pickle=False) as scores:
        binding = json.loads(str(scores["binding_json"]))["MRED97.eval"]["binding"]
        assert binding["input_sha256"] == EVAL_SHA and binding["endpoint_sha256"] == MRED_SHA
        assert np.array_equal(scores["MRED97.eval.parent_id"], parents)
        result[NAMES[1]] = sum(
            scores["MRED97.eval.damage_" + part] for part in ("amp", "phase", "shape")).mean(axis=1)
    assert len(np.unique(parents)) == 2048
    original = read(b / "independent_target_fidelity.csv")
    for row in original.itertuples():
        assert np.isclose(row.D_S, result[row.method].mean(), atol=1e-9, rtol=1e-8)
    write(original[["method", "gain_error", "shape_error", "D_S", "E_U", "E_S", "evaluation_parents"]],
          out / "independent_target_fidelity.csv")
    write(read(b / "independent_clean_and_same_noise.csv"), out / "independent_clean_and_same_noise.csv")
    write(pd.concat([
        pd.DataFrame(dict(method=name, D_S=np.sort(result[name]),
                          empirical_probability=np.arange(1, len(parents) + 1) / len(parents)))
        for name in NAMES], ignore_index=True), out / "paired_damage_ECDF.csv")
    a, c = result[NAMES[0]], result[NAMES[2]]
    draws = np.random.default_rng(2026122104).integers(0, len(a), (4000, len(a)), dtype=np.int16)
    # Same resampled physical parents on both branches.
    h_means, c_means = a[draws].mean(1), c[draws].mean(1)
    records = []
    for metric, value, samples in (
        ("mean_D_S_CVED_minus_Hybrid", c.mean() - a.mean(), c_means - h_means),
        ("one_minus_ratio_of_mean_D_S", 1 - a.mean() / c.mean(), 1 - h_means / c_means),
    ):
        low, high = np.quantile(samples, [.025, .975])
        records.append(dict(metric=metric, estimate=value, ci95_low=low, ci95_high=high,
                            parents=len(a), resamples=4000, rng_seed=2026122104))
    write(pd.DataFrame(records), out / "paired_damage_intervals.csv")
    diff = c - a
    write(pd.DataFrame([dict(parents=len(a), CVED_minus_Hybrid_median=np.median(diff),
                            CVED_minus_Hybrid_p90=np.quantile(diff, .9),
                            Hybrid_smaller=sum(diff > 0), CVED_smaller=sum(diff < 0),
                            equal=sum(diff == 0))]), out / "paired_damage_differences.csv")
    print(pd.DataFrame(records).to_string(index=False))


def prepare_ablation(repo, b, out):
    h = read(repo / ROOT_OUT / "WP10_supervision/WAVE2A_MAIN145_BY_SEED.csv")
    h = h[h.model.eq("hybrid") & h.loss_control.eq("standard")].assign(method=NAMES[0])
    m = read(repo / PAPER2_SNAPSHOT / "WP13_MAIN145_BY_SEED.csv")
    m = m[m.model.eq("mred_receiver")].assign(method=NAMES[1])
    subset = pd.concat((h, m), ignore_index=True)
    subset = subset[subset.epoch.eq(256) & subset.seed.isin(SEEDS) &
                    subset.mechanism.eq("equal_weight") & subset.reference.isin(["clean", "indep", "same"])]
    assert subset.groupby(["method", "seed", "reference"]).size().eq(145).all()
    assert len(subset) == 5 * 3 * 145
    cols = ["E_U", "E_0", "D_S", "damage_amp", "damage_phase", "damage_shape"]
    means = subset.groupby(["method", "reference", "seed"], as_index=False)[cols].mean()
    means["gain_error"] = means["damage_amp"] + means["damage_phase"]
    assert np.allclose(means["gain_error"] + means["damage_shape"], means["D_S"], atol=1e-7)
    for name, sign in ((NAMES[0], -1), (NAMES[1], 1)):
        paired = means[means.method.eq(name)].pivot(index="seed", columns="reference", values="damage_shape")
        assert ((paired["same"] - paired["clean"]) * sign > 0).all()
    write(means, out / "supervision256_by_seed.csv")
    write(means.groupby(["method", "reference"], as_index=False)[cols + ["gain_error"]].mean(),
          out / "supervision256_summary.csv")
    structure = read(b / "structure_512_3seeds.csv")
    write(structure[["method", "seed_count", "seeds", "epoch", "parameters", "E_U", "E_U_sd",
                     "D_S", "D_S_sd", "shape", "shape_sd", "pd", "pd_sd"]],
          out / "structure512_summary.csv")
    write(read(b / "paired_stage_outputs.csv"), out / "paired_stage_outputs.csv")
    write(read(b / "projection_gate_intervention_DEV256.csv"), out / "projection_gate_intervention_DEV256.csv")
    widths = read(repo / "manuscript/v14_seed97_512/tables/WIDTH_SUPPORT.csv")
    widths = widths[widths.jsr_db.eq(20) & widths.snr_db.isin(range(-20, 1, 2)) &
                    widths.jsr_definition.eq("support")].copy()
    widths["M"] = widths.cell.str.extract(r"M(\d+)_").astype(int)
    widths["width_us"] = widths.width_samples / 60
    assert len(widths) == 110 and widths.physical_parents.eq(128).all()
    write(widths[["M", "width_samples", "width_us", "snr_db", "jsr_db", "physical_parents",
                  "pd", "E_U", "sjrif_db"]].sort_values(["M", "width_samples", "snr_db"]),
          out / "support_J20_figure7_110.csv")
    selected_widths = widths[widths.width_samples.isin((18, 36, 72))]
    assert len(selected_widths) == 66
    write(selected_widths[["M", "width_samples", "width_us", "snr_db", "jsr_db",
                           "physical_parents", "pd", "E_U", "sjrif_db"]].sort_values(
                               ["M", "width_samples", "snr_db"]),
          out / "width_J20_M2_M4_selected66.csv")


def prepare_new(remote, out):
    binding = json.loads((remote / "inference_bindings.json").read_text(encoding="utf-8"))
    for method, meta in binding["readouts"].items():
        assert sha(remote / f"{method}.json") == meta["result_sha256"]
    frames = [json.loads((remote / f"{name}.json").read_text(encoding="utf-8")) for name in NAMES]
    bg = pd.DataFrame([row for frame in frames for row in frame["background"]])
    assert bg.groupby("method").parent_id.nunique().eq(128).all()
    for name in NAMES:
        assert set(bg.loc[bg.method.eq(name), "parent_id"]) == set(binding["background_parents"])
    write(bg, out / "background_paired.csv")
    stats = []
    for method, rows in bg.groupby("method"):
        for metric in ("E_epsilon", "residual_J_plus_E"):
            values = rows[metric].to_numpy()
            assert np.isfinite(values).all() and (values >= 0).all()
            q10, median, q90 = np.quantile(values, [.1, .5, .9])
            stats.append(dict(method=method, metric=metric, physical_parents=len(values),
                              mean=float(values.mean()), q10=q10, median=median, q90=q90,
                              exact_zero_count=int((values == 0).sum())))
    summary = pd.DataFrame(stats)
    write(summary, out / "background_summary.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("source_b", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--server-results", type=Path)
    opts = parser.parse_args()
    source_b = opts.source_b / "supplement/data"
    audit_inputs(opts.repo, opts.out)
    prepare_grid(source_b, opts.out)
    summarize_damage(opts.repo, source_b, opts.out)
    prepare_ablation(opts.repo, source_b, opts.out)
    if opts.server_results:
        prepare_new(opts.server_results, opts.out)
