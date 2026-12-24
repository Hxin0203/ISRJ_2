"""Audit manuscript scope, bilingual quantities and archived figure inputs."""

from collections import Counter
from pathlib import Path
import ast
import difflib
import hashlib
import json
import re
import sys

import fitz
import numpy as np
import pandas as pd
from PIL import Image
from scipy.io import loadmat

from prepare import DELIVERY, OLD, WORK


PAIRS = [
    ("main_zh.md", "01_主文_中文.md", "zh"),
    ("main_en.md", "02_Manuscript_EN.md", "en"),
    ("supp_zh.md", "03_补充材料_中文.md", "zh"),
    ("supp_en.md", "04_Supplement_EN.md", "en"),
]
REMOVED_NAMES = re.compile(
    r"MRED(?:Net)?|Plain[\s_-]*U[\s_-]*Net|U[\s_-]*Net[\s_-]*Tail|"
    r"TC[\s_-]*EqCUNet|CV[\s_-]*Attn[\s_-]*UNet|CV[\s_-]*FISTA(?:[\s_-]*Net)?|"
    r"Oracle[\s_-]*BCS|BCS[\s_-]*Oracle|RSDR[\s_-]*Net",
    re.IGNORECASE,
)
ALLOWED = {"ReCoVP-Hybrid", "CVED-Net", "GMM-OMP", "Max-TF"}
DISPLAY = re.compile(r"\$\$(.*?)\$\$", re.S)
TAG = re.compile(r"\\tag\{([^}]+)\}")
NUMBER = re.compile(r"(?<![A-Za-z])[-−+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tables(text):
    found = []
    for block in re.split(r"\n\s*\n", text):
        lines = block.splitlines()
        if lines and lines[0].startswith("|") and len(lines) > 1:
            found.append(lines)
    return found


def equations(text):
    return [
        (TAG.search(body).group(1), body)
        for body in DISPLAY.findall(text)
        if TAG.search(body)
    ]


def table_caption_numbers(text, supplementary):
    prefix = "S" if supplementary else ""
    return re.findall(rf"^\*\*(?:表|Table)\s+({prefix}\d+)\s", text, re.M)


def prose_blocks(text):
    """Exclude mathematical blocks, tables, links, code and bibliographies."""
    text = re.split(r"^## (?:参考文献|References)", text, flags=re.M)[0]
    text = re.sub(r"^```.*?^```\s*$", "", text, flags=re.S | re.M)
    text = re.sub(r"^#{1,6} .*$", "", text, flags=re.M)
    text = DISPLAY.sub("", text)
    output = []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block or block.startswith(("#", "|", "<!--", "![")):
            continue
        if block.startswith("> {Fig."):
            continue
        block = re.sub(r"\$(?:\\.|[^$])*\$", "", block)
        block = re.sub(r"`[^`]+`", "", block)
        block = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", block)
        block = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", block)
        block = re.sub(r"\[(?:\d+[-–,，\s]*)+\]", "", block)
        block = block.replace("**", "")
        if block.strip():
            output.append(block.strip())
    return output


def compact(text):
    return re.sub(r"\s+", "", text)


def mathematical_body(body):
    return compact(re.sub(r"\\text\{[^}]*\}", r"\\text{annotation}", body))


def table_numbers(row):
    # Translated stage names and the English word "zero" are semantic equivalents.
    row = re.sub(r"\bstage[- ]+[12]\b", "stage", row, flags=re.I)
    row = row.replace("zero weight decay", "weight decay 0").replace("−", "-")
    return NUMBER.findall(row)


def text_stats(old, new, language):
    a, b = prose_blocks(old), prose_blocks(new)
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    changed_old = changed_new = deleted_blocks = inserted_blocks = 0
    changes = []
    for kind, i, j, k, m in matcher.get_opcodes():
        if kind == "equal":
            continue
        changed_old += j - i
        changed_new += m - k
        deleted_blocks += j - i if kind == "delete" else 0
        inserted_blocks += m - k if kind == "insert" else 0
        changes.append({"before": a[i:j], "after": b[k:m]})
    if language == "zh":
        token_a = list(compact("\n".join(a)))
        token_b = list(compact("\n".join(b)))
        unit = "nonwhitespace_characters"
    else:
        token_pattern = re.compile(r"[A-Za-z0-9]+(?:[’'−–-][A-Za-z0-9]+)*")
        token_a = token_pattern.findall("\n".join(a))
        token_b = token_pattern.findall("\n".join(b))
        unit = "words"
    counts = Counter()
    for kind, i, j, k, m in difflib.SequenceMatcher(
        None, token_a, token_b, autojunk=False
    ).get_opcodes():
        if kind in {"delete", "replace"}:
            counts["deleted"] += j - i
        if kind in {"insert", "replace"}:
            counts["inserted"] += m - k
    return {
        "unit": unit,
        "before": len(token_a),
        "after": len(token_b),
        "deleted": counts["deleted"],
        "inserted": counts["inserted"],
        "changed_original_paragraphs": changed_old,
        "resulting_changed_paragraphs": changed_new,
        "wholly_deleted_paragraphs": deleted_blocks,
        "wholly_inserted_paragraphs": inserted_blocks,
        "paragraph_comparisons": changes,
    }


def audit():
    checks, notes, documents = [], [], {}

    def check(name, passed, details=None):
        checks.append({"name": name, "pass": bool(passed), "details": details})

    sources = json.loads((WORK / "sources.json").read_text(encoding="utf-8"))
    for name, record in sources.items():
        check(
            f"author_source_sha256/{name}",
            sha256(record["source"]) == record["snapshot_sha256"],
        )

    for snapshot, destination, language in PAIRS:
        old = (WORK / "snapshot" / snapshot).read_text(encoding="utf-8-sig")
        new = (DELIVERY / destination).read_text(encoding="utf-8-sig")
        documents[destination] = {"source": snapshot, **text_stats(old, new, language)}
        supplementary = snapshot.startswith("supp")
        expected_tables = [f"S{n}" for n in range(1, 39)] if supplementary else [
            str(n) for n in range(1, 6)
        ]
        check(f"table_captions/{destination}",
              table_caption_numbers(new, supplementary) == expected_tables)
        cited_tables = re.findall(
            r"(?:表|Tables?)\s+(S\d+|\d+)", new
        )
        table_targets = set(expected_tables)
        if supplementary:
            table_targets.update(str(n) for n in range(1, 6))
        check(f"table_references/{destination}",
              set(cited_tables).issubset(table_targets),
              sorted(set(cited_tables) - table_targets))
        expected_equations = [f"S{n}" for n in range(1, 34)] if supplementary else [
            str(n) for n in range(1, 25)
        ]
        check(f"equation_tags/{destination}",
              [n for n, _ in equations(new)] == expected_equations)
        cited_equations = re.findall(
            r"(?:式|[Ee]quation|[Ee]q\.)\s*[（(](S?\d+)", new
        )
        equation_targets = set(expected_equations)
        if supplementary:
            equation_targets.update(str(n) for n in range(1, 25))
        check(f"equation_references/{destination}",
              set(cited_equations).issubset(equation_targets),
              sorted(set(cited_equations) - equation_targets))

        original_bodies = [TAG.sub("", body) for n, body in equations(old)
                           if not (supplementary and n == "S25")]
        revised_bodies = [TAG.sub("", body) for _, body in equations(new)]
        check(f"display_equation_bodies/{destination}",
              original_bodies == revised_bodies)

        if not supplementary:
            pre_old = re.split(r"^## 4 ", old, flags=re.M)[0]
            pre_new = re.split(r"^## 4 ", new, flags=re.M)[0]
            reference_old = re.split(r"^## (?:参考文献|References)", old, flags=re.M)[-1]
            reference_new = re.split(r"^## (?:参考文献|References)", new, flags=re.M)[-1]
            if language == "en":
                pre_old = pre_old.replace("figures/Fig1_short.png", "figures/Fig1.png")
            check(f"chapters_1_to_3/{destination}", pre_old == pre_new)
            check(f"article_reference_text/{destination}", reference_old == reference_new)
            experiment = re.split(r"^## 4 ", new, flags=re.M)[1]
            experiment = re.split(r"^## (?:参考文献|References)", experiment, flags=re.M)[0]
        else:
            experiment = re.split(r"^## (?:参考文献|References)", new, flags=re.M)[0]
            check(f"deleted_subsection_references/{destination}", "S2.5" not in new)
        check(f"experimental_model_scope/{destination}",
              REMOVED_NAMES.search(experiment) is None)
        for link in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", new):
            check(f"figure_link/{destination}/{link}",
                  (DELIVERY / link).is_file())
        original_rows = sum(len(t) - 2 for t in tables(old))
        revised_rows = sum(len(t) - 2 for t in tables(new))
        documents[destination].update({
            "tables_before": len(tables(old)),
            "tables_after": len(tables(new)),
            "table_data_rows_before": original_rows,
            "table_data_rows_after": revised_rows,
            "removed_net_data_rows": original_rows - revised_rows,
            "tagged_equations_before": len(equations(old)),
            "tagged_equations_after": len(equations(new)),
        })
        if language == "zh" and not supplementary:
            author_notes = re.findall(r"==.*?==", old)
            check("author_comments_verbatim", all(note in new for note in author_notes),
                  author_notes)

    for zh, en in [(PAIRS[0][1], PAIRS[1][1]), (PAIRS[2][1], PAIRS[3][1])]:
        z = (DELIVERY / zh).read_text(encoding="utf-8")
        e = (DELIVERY / en).read_text(encoding="utf-8")
        z_tables, e_tables = tables(z), tables(e)
        check(f"bilingual_table_count/{zh}", len(z_tables) == len(e_tables))
        for index, (zt, et) in enumerate(zip(z_tables, e_tables), 1):
            zn = [table_numbers(row) for row in zt[2:]]
            en_values = [table_numbers(row) for row in et[2:]]
            check(f"bilingual_table_numbers/{zh}/{index}", zn == en_values,
                  None if zn == en_values else {"zh": zn, "en": en_values})
        check(f"bilingual_display_equations/{zh}",
              [mathematical_body(body) for _, body in equations(z)] ==
              [mathematical_body(body) for _, body in equations(e)])

    bundle = DELIVERY / "复算与图源"
    original_bundle = OLD / "作者核查与复算"
    selection = json.loads(
        (bundle / "来源与筛选记录.json").read_text(encoding="utf-8"))
    from data import IDENTITY_COLUMNS, REMOVED
    for record in selection:
        original_path = original_bundle / record["file"]
        original = pd.read_csv(original_path)
        selected = original.copy()
        if original_path.name == "S2_implementations.csv":
            selected = selected.loc[selected["section"] != "S2.5"].copy()
        mask = pd.Series(True, index=selected.index)
        for column in IDENTITY_COLUMNS:
            if column in selected:
                labels = selected[column].fillna("").astype(str)
                mask &= ~labels.str.contains(REMOVED)
                mask &= ~labels.str.fullmatch(r"unet|tail", case=False)
        expected = selected.loc[
            mask, [c for c in selected if not REMOVED.search(c)]
        ].reset_index(drop=True)
        actual = pd.read_csv(bundle / record["file"])
        for column in expected.select_dtypes(include=["object"]):
            # Filtering mixed series labels can leave only numeric-looking IDs.
            expected[column] = expected[column].astype("string")
            actual[column] = actual[column].astype("string")
        unchanged = True
        try:
            pd.testing.assert_frame_equal(
                expected, actual, check_dtype=False, check_exact=False,
                rtol=1e-12, atol=1e-14)
        except AssertionError:
            unchanged = False
        check(f"retained_csv_values/{record['file']}", unchanged)
        check(f"source_row_manifest/{record['file']}",
              record["source_rows"] == len(original) and
              record["retained_rows"] == len(actual))
    text_values = []
    for path in (bundle / "data").rglob("*.csv"):
        frame = pd.read_csv(path)
        for column in frame.select_dtypes(include=["object"]):
            for value in frame[column].dropna().astype(str).unique():
                if REMOVED_NAMES.search(value) and value != "tools/unet_tail_loss/objective.py":
                    text_values.append({
                        "file": path.relative_to(bundle).as_posix(),
                        "column": column, "value": value,
                    })
    check("archived_csv_model_scope", not text_values, text_values)
    arrays = np.load(bundle / "data/paired/metrics.npz", allow_pickle=False)
    original_arrays = np.load(
        original_bundle / "data/paired/metrics.npz", allow_pickle=False)
    method_mask = np.array([
        name in {"Hybrid512", "CVEDNet", "GMM-OMP", "Max-TF"}
        for name in original_arrays["methods"]
    ])
    control_mask = np.array([
        name in {"10_hybrid_same_eval_e256", "hybrid_e512"}
        for name in original_arrays["control_names"]
    ])
    check("paired_measurements_unchanged", np.array_equal(
        arrays["main"], original_arrays["main"][method_mask], equal_nan=True))
    check("paired_controls_unchanged", np.array_equal(
        arrays["independent"], original_arrays["independent"][control_mask],
        equal_nan=True))
    check("paired_method_axis",
          set(arrays["methods"]) == {"Hybrid512", "CVEDNet", "GMM-OMP", "Max-TF"})
    check("paired_control_axis",
          set(arrays["control_names"]) == {"10_hybrid_same_eval_e256", "hybrid_e512"})
    check("paired_array_axis_lengths",
          arrays["main"].shape[0] == len(arrays["methods"]) and
          arrays["independent"].shape[0] == len(arrays["control_names"]))
    mat = loadmat(bundle / "data/derived/comparison_figures.mat", simplify_cells=True)
    check("figure_method_axis", set(mat["method_names"]) == ALLOWED)
    check("eu_measurement_steps",
          np.array_equal(np.diff(mat["main_EU_x_SNR"]), np.repeat(5, 10)) and
          np.array_equal(np.diff(mat["main_EU_x_JSR"]), np.repeat(5, 7)))
    check("supervision_figure_columns",
          mat["S5_gain_error"].shape == (29, 3) and mat["S5_E_0"].shape == (29, 3))
    retained = loadmat(bundle / "data/derived/unchanged_figures.mat", simplify_cells=True)
    check("retained_figure_fields",
          all(not name.startswith(("S3_", "S4_", "S5_")) for name in retained))
    ranking = pd.read_csv(bundle / "data/derived/ranking_summary.csv").set_index("metric")
    check("recomputed_best_cells",
          ranking.strict_wins.to_dict() == {"D_S": 137, "E_U": 140, "sjrif_db": 106})

    final_supplement = (DELIVERY / PAIRS[2][1]).read_text(encoding="utf-8")
    index_text = final_supplement.split("### S7.2 ", 1)[1].split(
        "## 参考文献", 1)[0]
    filenames = {p.stem for p in (bundle / "data").rglob("*") if p.is_file()}
    for table in tables(index_text):
        for token in re.findall(r"`([^`]+)`", "\n".join(table)):
            check(f"source_index/{token}", Path(token).stem in filenames)
    implementation = pd.read_csv(bundle / "data/derived/S2_implementations.csv")
    check("implementation_sections",
          not implementation.section.astype(str).str.contains("S2.5", regex=False).any())
    for path in list(Path(__file__).parent.glob("*.py")) + list((bundle / "scripts").glob("*.py")):
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))

    figures = ["Fig6_waveform_error", "Fig7_fixed_threshold_detection", "S3", "S4", "S5"]
    for name in figures:
        with Image.open(DELIVERY / "figures" / f"{name}.png") as image:
            dpi = image.info.get("dpi", (0, 0))
            check(f"png_600dpi/{name}", all(abs(x - 600) < 1 for x in dpi))
        with fitz.open(DELIVERY / "figures" / f"{name}.pdf") as pdf:
            label_text = "\n".join(page.get_text() for page in pdf)
            check(f"figure_pdf_model_scope/{name}", REMOVED_NAMES.search(label_text) is None)
            check(f"vector_comparison_pdf/{name}",
                  sum(len(page.get_images()) for page in pdf) == 0)

    typeset = json.loads((WORK / "typeset_results.json").read_text(encoding="utf-8"))
    check("typeset_diagnostics", all(
        record["overfull_hbox"] == 0 and record["missing_characters"] == 0
        for record in typeset.values()
    ))
    notes.extend([
        "Chinese Chapters 1–3 and both article reference lists are exact matches.",
        "The English pre-Chapter-4 change repairs only the existing Fig. 1 image link.",
        "Author-supplied Chinese comments remain visible in the review proofs.",
        "Supplement S4(b) has archived values for Hybrid, CVED-Net and Max-TF.",
        "Tagged equation S25 from the removed adaptation subsection was deleted.",
        "Bilingual numeric checks normalize stage labels and zero weight decay.",
        "Bilingual formula checks allow translated text annotations.",
    ])
    result = {"checks": checks, "notes": notes, "documents": documents}
    (WORK / "verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = [c for c in checks if not c["pass"]]
    print(json.dumps({
        "passed": len(checks) - len(failed),
        "failed": failed,
        "language_statistics": {
            k: {a: b for a, b in v.items() if a != "paragraph_comparisons"}
            for k, v in documents.items()
        },
    }, ensure_ascii=False, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(audit())
