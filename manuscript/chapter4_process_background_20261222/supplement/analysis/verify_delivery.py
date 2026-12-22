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
CHAPTER = "第四章_处理过程与无目标稳定性修订稿"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def displayed_value(cell):
    text = cell.strip().removeprefix("**").removesuffix("**").strip("$")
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
    block = chapter.split("**表 2 ", 1)[1].split("\n\n", 2)[1]
    rows = [line for line in block.splitlines() if line.startswith("|")][2:]
    assert len(rows) == 5
    for line, method in zip(rows, NAMES):
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        assert len(cells) == 5 and cells[0].strip("*") == method
        columns = (
            ("E_epsilon", "mean"), ("E_epsilon", "q90"),
            ("residual_J_plus_E", "mean"), ("residual_J_plus_E", "q90"),
        )
        for cell, (metric, statistic) in zip(cells[1:], columns):
            value, resolution = displayed_value(cell)
            expected = summary.loc[(method, metric), statistic]
            assert abs(value - expected) <= 0.501 * resolution, (method, metric, statistic)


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
    detection = read(data / "figure6_fixed_pd.csv")
    assert set(detection.method) == set(NAMES) and detection.pd.between(0, 1).all()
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
    assert re.findall(r"^### (4\.\d)\s", chapter, re.MULTILINE) == [
        "4.1", "4.2", "4.3", "4.4", "4.5"
    ]
    assert re.findall(r"^\*\*表 (\d+)", chapter, re.MULTILINE) == list("12345")
    assert not re.search(r"虚警|校准|门限迁移|\bROC\b|吞吐|耗时|WP-|PlainUNet", chapter)
    assert "#### 4.3.3 无目标输入与背景改动" in chapter
    assert "脉间相位和积累功率" not in chapter and "相位 RMSE" not in chapter
    assert all(unicodedata.category(character) not in ("Cf", "Cs") for character in chapter)
    assert "[[" not in chapter and "\ufffd" not in chapter
    for code in (root / "supplement/analysis").glob("*.py"):
        ast.parse(code.read_text(encoding="utf-8-sig"))
    data = root / "supplement/data"
    check_background_table(chapter, data)
    scene = check_data(data)
    provenance = root / "supplement/provenance"
    bindings = json.loads((provenance / "inference_bindings.json").read_text(encoding="utf-8"))
    assert bindings["runner_sha256"] == sha(root / "supplement/analysis/evaluate_frozen.py")
    assert bindings["fixed_hybrid_backend"] == "B0"
    assert len(bindings["background_parents"]) == 128 and len(bindings["coherence_parents"]) == 16
    images = re.findall(r"^!\[[^]]+\]\(([^)]+)\)", chapter, re.MULTILINE)
    assert len(images) == 7
    assert [int(Path(path).name[3]) for path in images] == list(range(3, 10))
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
            if path.name.startswith(("Fig4", "Fig5")):
                assert result["raster_objects"] == 0
            if path.name.startswith(("Fig6", "Fig7")):
                assert "(a)" in page.get_text() and "(b)" in page.get_text()
                assert "(c)" not in page.get_text() and "(d)" not in page.get_text()
            if path.name.startswith("Fig3"):
                assert all(f"({letter})" in page.get_text() for letter in "abcd")
            if path.name.startswith("Fig8"):
                assert all(f"({letter})" in page.get_text() for letter in "abc")
                assert "(d)" not in page.get_text()
        figures[path.name] = result
    assert not list((root / "figures").glob("Fig6_detection_and_background.*"))
    with fitz.open(root / f"{CHAPTER}.pdf") as pdf:
        pages = len(pdf)
        text = "\n".join(page.get_text() for page in pdf)
        assert all(re.search(rf"图\s*{number}", text) for number in range(3, 10))
        assert all(re.search(rf"表\s*{number}", text) for number in range(1, 6))
        assert "\ufffd" not in text
    audit = dict(
        state="VERIFIED",
        verified_at_utc=datetime.now(timezone.utc).isoformat(),
        manuscript_sha256=sha(root / f"{CHAPTER}.md"),
        pdf_sha256=sha(root / f"{CHAPTER}.pdf"),
        pdf_pages=pages,
        figure_numbers=list(range(3, 10)),
        table_numbers=list(range(1, 6)),
        waveform_comparison_panels=["a", "b"],
        width_combinations=[[m, width] for m in (2, 4) for width in (0.3, 0.6, 1.2)],
        width_grid_points=66,
        background_section="4.3.3",
        background_display="Table 2, mean and 90th percentile in separate columns",
        background_physical_parents=128,
        background_table_rounding="verified against paired records",
        fixed_detection_threshold=THRESHOLD,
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
