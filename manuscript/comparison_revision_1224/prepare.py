"""Snapshot the author sources and list the archived measurements for revision."""

from pathlib import Path
import hashlib
import json
import shutil

PROJECT = Path("G:/Project Code/ISRJ_222")
WORK = PROJECT / "outputs/rev_supp_local_20261207/_tmp/four_method_revision_20261224"
DELIVERY = Path("G:/Files/Markdown/ISRJ_2/草稿/ReCoVP_三方法对比修订_20261224")
OLD = Path("G:/Files/Markdown/ISRJ_2/草稿/ReCoVP_随稿补充材料_20261224_审稿增补版")
MAIN = Path("G:/Files/Markdown/ReCoVp精简稿1223.md")
ENGLISH = Path(
    "G:/Files/Markdown/ISRJ_2/草稿/ReCoVP_全文叙事重构_20261223/"
    "ReCoVP_Hybrid_全稿_叙事精修_英文.md"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    WORK.mkdir(parents=True, exist_ok=True)
    DELIVERY.mkdir(parents=True, exist_ok=True)
    snapshot = WORK / "snapshot"
    snapshot.mkdir(exist_ok=True)
    inputs = {
        "main_zh.md": MAIN,
        "main_en.md": ENGLISH,
        "supp_zh.md": OLD / "随稿补充材料.md",
        "supp_en.md": OLD / "Supplementary_Material.md",
    }
    manifest = {}
    for name, source in inputs.items():
        target = snapshot / name
        if not target.exists():
            shutil.copy2(source, target)
        manifest[name] = {
            "source": str(source),
            "snapshot_sha256": sha256(target),
            "current_source_sha256": sha256(source),
            "bytes": target.stat().st_size,
        }
    (WORK / "sources.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    prepare()
