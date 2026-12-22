"""Check chapter structure, table values, measured inputs, and final graphics."""

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import fitz
import numpy as np
import pandas as pd
from PIL import Image
from scipy.io import loadmat


NAMES = ("ReCoVP-Hybrid", "MREDNet", "CVED-Net", "GMM-OMP", "Max-TF")
THRESHOLD = 14.036726631195176
CHAPTER = "第四章_定稿"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def displayed_value(cell):
    text = cell.strip().removeprefix("**").removesuffix("**").strip("$").replace("−", "-").replace(",", "")
    if text.startswith(r"\mathbf{"):
        text = text[len(r"\mathbf{"):-1]
    exponent = 0
    if r"\times10" in text:
        mantissa, power = text.split(r"\times10")
        exponent = int(power.removeprefix("^").strip("{}"))
    else:
        mantissa = text
    decimals = len(mantissa.partition(".")[2])
    return float(mantissa) * 10 ** exponent, 10 ** (exponent - decimals)


def table_rows(chapter, number):
    _, table, _ = chapter.split(f"**表 {number} ", 1)[1].split("\n\n", 2)
    lines = table.splitlines()
    assert len(lines) == 7 and all(line.startswith("|") for line in lines)
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def compare_cells(cells, expected):
    assert len(cells) == len(expected)
    for cell, reference in zip(cells, expected):
        value, resolution = displayed_value(cell)
        assert abs(value - reference) <= .501 * resolution, (cell, reference)


def check_background_table(chapter, data):
    values = read(data / "background_paired.csv")
    summary = read(data / "background_summary.csv").set_index(["method", "metric"])
    assert set(values.method) == set(NAMES)
    for method, rows in values.groupby("method"):
        assert len(rows) == rows.parent_id.nunique() == 128
        for field in ("E_epsilon", "residual_J_plus_E"):
            actual = summary.loc[(method, field)]
            assert np.isclose(rows[field].mean(), actual["mean"], rtol=1e-11)
            assert np.isclose(rows[field].median(), actual["median"], rtol=1e-11)
            assert np.isclose(rows[field].quantile(.9), actual["q90"], rtol=1e-11)
    columns = (("E_epsilon", "mean"), ("E_epsilon", "q90"),
               ("residual_J_plus_E", "mean"), ("residual_J_plus_E", "q90"))
    for cells, method in zip(table_rows(chapter, 3), NAMES):
        assert cells[0].strip("*") == method
        compare_cells(cells[1:], [summary.loc[(method, metric), stat] for metric, stat in columns])


def check_other_tables(chapter, data):
    fidelity = read(data / "independent_target_fidelity.csv")
    assert fidelity.evaluation_parents.eq(2048).all()
    assert np.allclose(fidelity.gain_error + fidelity.shape_error, fidelity.D_S, atol=1e-12, rtol=0)
    for number, frame, columns in (
        (1, read(data / "main145_primary.csv"), ["E_U", "D_S", "sjrif_db"]),
        (2, fidelity, ["gain_error", "shape_error", "D_S"]),
    ):
        source = frame.set_index("method")
        for cells, method in zip(table_rows(chapter, number), NAMES):
            assert cells[0] == method
            compare_cells(cells[1:], source.loc[method, columns].tolist())

    source = read(data / "supervision256_summary.csv").set_index(["method", "reference"])
    columns = ["E_U", "gain_error", "damage_shape", "D_S"]
    labels = {"clean": "无噪声", "indep": "独立噪声", "same": "同噪声"}
    references = [(NAMES[0], ref) for ref in ("clean", "indep", "same")]
    references += [(NAMES[1], ref) for ref in ("clean", "same")]
    for cells, (method, ref) in zip(table_rows(chapter, 5), references):
        assert cells[0] == method and cells[1].startswith(labels[ref] + " ")
        compare_cells(cells[2:], source.loc[(method, ref), columns].tolist())

    source = read(data / "structure512_summary.csv").set_index("method")
    assert source.epoch.eq(512).all() and source.seed_count.eq(3).all()
    names = {"完整模型": "Hybrid", "第一阶段截断": "Stage 1 of full",
             "单独训练第一阶段": "Stage 1 (original)",
             "单独训练扩宽的第一阶段": "Stage 1 (matched)", "单独训练精修网络": "Refiner only"}
    for cells, (label, method) in zip(table_rows(chapter, 4), names.items()):
        assert cells[0] == label
        compare_cells(cells[1:], source.loc[method, ["parameters", "E_U", "D_S", "shape"]].tolist())

    intervals = read(data / "paired_damage_intervals.csv").set_index("metric")
    estimate = intervals.loc["one_minus_ratio_of_mean_D_S"]
    values = fidelity.set_index("method")["D_S"]
    assert np.isclose(estimate["estimate"], 1 - values[NAMES[0]]/values[NAMES[2]], atol=1e-12)
    assert all(f"{100*estimate[k]:.1f}%" in chapter for k in ("estimate", "ci95_low", "ci95_high"))


def check_detection(data, grid):
    provenance = data.parent / "provenance"
    plan_path = provenance / "jsr5db_protocol.json"
    measured_path = data / "jsr5db_measured.csv"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    done = json.loads((provenance / "jsr5db_done.json").read_text(encoding="utf-8"))
    assert done["state"] == "COMPLETED_VERIFIED"
    assert done["registration"]["protocol_sha256"] == sha(plan_path)
    assert done["registration"]["runner_sha256"] == sha(
        data.parent / "analysis/evaluate_jsr5db_detection.py")
    assert done["result_sha256"] == sha(measured_path)
    assert len(set(done["registration"]["parent_ids"])) == 256
    assert plan["snr_db"] == -22 and plan["ca_score_threshold"] == THRESHOLD

    measured = read(measured_path)
    assert len(measured) == 80 and measured.snr_db.eq(-22).all()
    assert measured.physical_parents.eq(256).all()
    assert set(measured.method) == set(NAMES) and sorted(measured.jsr_db.unique()) == [5, 15, 25, 35]
    assert measured.groupby(["method", "jsr_db"]).mechanism.nunique().eq(4).all()
    assert measured.hits.ge(0).all() and measured.hits.le(measured.target_trials).all()
    assert np.allclose(measured.ca_score_threshold, THRESHOLD, rtol=0, atol=1e-11)
    assert np.allclose(measured.pd, measured.hits / measured.target_trials, rtol=0, atol=1e-14)
    aggregate = measured[measured.mechanism.eq("equal_weight")]
    per_mode = measured[~measured.mechanism.eq("equal_weight")]
    assert aggregate.target_trials.eq(768).all() and per_mode.target_trials.eq(256).all()
    assert (per_mode.groupby(["method", "jsr_db"]).hits.sum() ==
            aggregate.set_index(["method", "jsr_db"]).hits.sort_index()).all()
    anchors = measured.loc[measured.jsr_db.eq(35), ["method", "mechanism", "target_trials", "hits"]]
    order = ["method", "mechanism"]
    pd.testing.assert_frame_equal(anchors.sort_values(order).reset_index(drop=True),
                                   pd.DataFrame(plan["anchor_reference"]).sort_values(order).reset_index(drop=True))

    plotted = read(data / "figure6_fixed_pd.csv")
    assert len(plotted) == 185 and set(plotted.method) == set(NAMES)
    assert plotted.pd.between(0, 1).all() and plotted.physical_parents.eq(256).all()
    jsr = plotted[plotted.panel.eq("JSR")]
    assert jsr.snr_db.eq(-22).all() and jsr.x.eq(jsr.jsr_db).all()
    for _, points in jsr.groupby("method"):
        assert sorted(points.jsr_db.tolist()) == list(range(0, 36, 5))
    columns = ["method", "snr_db", "jsr_db", "pd"]
    for label, evidence, count in (
        ("new_frozen_inference", aggregate[aggregate.jsr_db.ne(35)], 15),
        ("registered_MAIN145", grid[grid.mechanism.eq("equal_weight") &
                                     grid.endpoint.isin(("97", "sealed", "fixed"))], 170),
    ):
        rows = plotted[plotted.source.eq(label)]
        compared = rows.merge(evidence[columns], on=columns[:-1],
                              suffixes=("_plotted", "_source"), validate="many_to_one")
        assert len(rows) == len(compared) == count
        assert np.allclose(compared.pd_plotted, compared.pd_source, rtol=0, atol=1e-14)


def check_data(data):
    grid = read(data / "main145_by_mechanism_seed.csv")
    assert len(grid) == 5220 and set(grid.method) == set(NAMES)
    minima = read(data / "minima_145.csv")
    assert len(minima) == 145
    assert minima.min_E_U.value_counts().reindex(NAMES, fill_value=0).tolist() == [140, 0, 4, 0, 1]
    assert minima.min_D_S.value_counts().reindex(NAMES, fill_value=0).tolist() == [132, 5, 8, 0, 0]
    error = read(data / "figure5_EU.csv")
    assert len(error) == 95 and set(error.method) == set(NAMES)
    assert sorted(error.loc[error.panel.eq("SNR"), "x"].unique()) == list(range(-30, 21, 5))
    assert sorted(error.loc[error.panel.eq("JSR"), "x"].unique()) == list(range(0, 36, 5))
    check_detection(data, grid)
    independent = read(data / "independent_fixed_pd.csv")
    assert set(independent.method) == set(NAMES)
    assert np.allclose(independent.threshold, THRESHOLD, rtol=0, atol=1e-11)
    assert independent.physical_parents.eq(2048).all()
    widths = read(data / "support_J20_figure7_110.csv")
    assert len(widths) == 110 and widths.jsr_db.eq(20).all()
    assert widths.physical_parents.eq(128).all() and sorted(widths.M.unique()) == [2, 4]
    selected_widths = read(data / "width_J20_M2_M4_selected66.csv")
    expected_widths = widths[widths.width_samples.isin((18, 36, 72))].reset_index(drop=True)
    pd.testing.assert_frame_equal(selected_widths, expected_widths)
    assert len(selected_widths) == 66
    assert sorted(selected_widths.width_samples.unique()) == [18, 36, 72]
    assert selected_widths.groupby(["M", "width_samples"]).size().eq(11).all()
    scene = json.loads((data / "m4_selected_scene.json").read_text(encoding="utf-8"))
    assert scene["M"] == 4 and scene["rx_samples"] == 1800
    assert 600 <= scene["target_support"][0] <= 1000
    assert 400 <= scene["target_delay_bin"] <= 800
    assert len(scene["copy_intervals_samples"]) == 4
    assert scene["ridge_windows"] == scene["ridge_windows_at_least_minus6"] == 142
    assert scene["ridge_worst_db"] > -6
    assert np.isclose(scene["pulse_refinement_error_reduction"],
                      1-scene["pulse_E_U_final"]/scene["pulse_E_U_stage1"])
    layers = loadmat(data / "figure3_4_plot_values.mat")
    assert layers["stft"].shape == (4, 512, 431)
    assert layers["recovery_residual_amp"].shape == (2, 1800)
    assert layers["first_remove_amp"].shape == (1, 1800)
    assert np.array_equal(layers["stft_limits"].ravel(), [-15, 15])
    assert np.all((layers["window_score"] >= 0) & (layers["window_score"] <= 1.000001))
    candidates = read(data / "m4_candidate_results.csv")
    assert len(candidates) == candidates.case.nunique() == 20
    assert candidates.M.eq(4).all() and candidates.target_delay_bin.between(600, 800).all()
    return scene


def check(root):
    chapter = (root / f"{CHAPTER}.md").read_text(encoding="utf-8-sig")
    assert re.findall(r"^### (4\.\d)\s", chapter, re.MULTILINE) == ["4.1", "4.2", "4.3", "4.4"]
    assert re.findall(r"^#### (4\.\d\.\d)\s", chapter, re.MULTILINE) == [
        "4.3.1", "4.3.2", "4.3.3", "4.4.1", "4.4.2", "4.4.3"
    ]
    assert re.findall(r"^\*\*表 (\d+)", chapter, re.MULTILINE) == list("12345")
    assert re.findall(r"^\*\*图 (\d+)", chapter, re.MULTILINE) == list("345678")
    assert sorted(set(re.findall(r"\[(\d+)\]", chapter))) == ["11", "23", "4", "6", "9"]
    assert not re.search(r"虚警|校准|门限迁移|\bROC\b|吞吐|耗时|WP-|PlainUNet", chapter)
    assert "#### 4.3.3 无目标输入与背景保持" in chapter
    assert "#### 4.4.1 投影、精修与门控的作用" in chapter
    assert "#### 4.4.3 切片宽度与转发次数下的鲁棒性" in chapter
    assert "脉间相位和积累功率" not in chapter and "相位 RMSE" not in chapter
    assert all(unicodedata.category(character) not in ("Cf", "Cs") for character in chapter)
    assert "[[" not in chapter and "\ufffd" not in chapter
    for code in (root / "supplement/analysis").glob("*.py"):
        ast.parse(code.read_text(encoding="utf-8-sig"))
    data = root / "supplement/data"
    check_background_table(chapter, data)
    check_other_tables(chapter, data)
    scene = check_data(data)
    provenance = root / "supplement/provenance"
    bindings = json.loads((provenance / "inference_bindings.json").read_text(encoding="utf-8"))
    assert bindings["runner_sha256"] == sha(root / "supplement/analysis/evaluate_frozen.py")
    assert bindings["fixed_hybrid_backend"] == "B0"
    assert len(bindings["background_parents"]) == 128 and len(bindings["coherence_parents"]) == 16
    images = re.findall(r"^!\[[^]]+\]\(([^)]+)\)", chapter, re.MULTILINE)
    assert len(images) == 6
    assert [int(Path(path).name[3]) for path in images] == list(range(3, 9))
    figures = {}
    for relative in images:
        path = root / relative
        with Image.open(path) as image:
            dpi = image.info.get("dpi", ())
            assert len(dpi) == 2 and all(abs(value - 600) < 0.01 for value in dpi)
            result = dict(pixels=list(image.size), dpi=list(dpi))
        with fitz.open(path.with_suffix(".pdf")) as pdf:
            assert len(pdf) == 1
            page = pdf[0]
            result["vector_objects"] = len(page.get_drawings())
            result["raster_objects"] = len(page.get_images())
            assert result["vector_objects"] > 3 and page.get_text().strip()
            panel_labels = [span for block in page.get_text("dict")["blocks"] if "lines" in block
                            for line in block["lines"] for span in line["spans"]
                            if re.match(r"^\([a-d]\)", span["text"])]
            margin = min(page.rect.height - span["bbox"][3] for span in panel_labels)
            assert margin >= 6.0, (path.name, margin)
            result["minimum_panel_label_bottom_margin_pt"] = round(margin, 2)
            if not path.name.startswith("Fig3"):
                assert result["raster_objects"] == 0
            if path.name.startswith(("Fig6", "Fig7")):
                assert "(a)" in page.get_text() and "(b)" in page.get_text()
                assert "(c)" not in page.get_text() and "(d)" not in page.get_text()
            if path.name.startswith("Fig3"):
                assert all(f"({letter})" in page.get_text() for letter in "abcd")
            if path.name.startswith("Fig8"):
                assert all(f"({letter})" in page.get_text() for letter in "abc")
                assert "(d)" not in page.get_text()
            if path.name.startswith("Fig7"):
                right = fitz.Rect(page.rect.width / 2, 0, page.rect.width, page.rect.height)
                labels = page.get_text(clip=right).split()
                assert all(str(tick) in labels for tick in range(0, 36, 5))
        figures[path.name] = result
    assert not list((root / "figures").glob("Fig6_detection_and_background.*"))
    assert not list((root / "figures").glob("Fig9*"))
    with fitz.open(root / f"{CHAPTER}.pdf") as pdf:
        pages = len(pdf)
        text = "\n".join(page.get_text() for page in pdf)
        assert all(re.search(rf"图\s*{number}", text) for number in range(3, 9))
        assert all(re.search(rf"表\s*{number}", text) for number in range(1, 6))
        assert "\ufffd" not in text
    audit = dict(
        state="VERIFIED",
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        manuscript_sha256=sha(root / f"{CHAPTER}.md"),
        pdf_sha256=sha(root / f"{CHAPTER}.pdf"),
        pdf_pages=pages,
        sections=["4.1", "4.2", "4.3", "4.4"],
        figure_numbers=list(range(3, 9)),
        table_numbers=list(range(1, 6)),
        manuscript_table_values_checked=90,
        waveform_comparison_panels=["a", "b"],
        width_combinations=[[m, width] for m in (2, 4) for width in (0.3, 0.6, 1.2)],
        width_grid_points=66,
        background_section="4.3.3",
        background_display="Table 3, mean and 90th percentile in separate columns",
        background_physical_parents=128,
        background_table_rounding="verified against paired records",
        fixed_detection_threshold=THRESHOLD,
        detection_jsr_points_db=list(range(0, 36, 5)),
        detection_jsr_new_measured_points=15,
        detection_jsr_anchor_rows_reproduced=20,
        selected_case=scene["case"],
        m4_evaluated_candidates=20,
        ridge_continuity_windows=[scene["ridge_windows_at_least_minus6"], scene["ridge_windows"]],
        figures=figures,
    )
    output = provenance / "delivery_audit.json"
    output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("delivery", type=Path)
    check(parser.parse_args().delivery.resolve())
