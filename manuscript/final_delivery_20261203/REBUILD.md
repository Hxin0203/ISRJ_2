# ReCoVP-Hybrid 256 轮投稿稿源

所有正文使用同一 256 轮报告口径。`submission_en/main.tex` 是可编辑的英文精简稿。解压英文投稿源包，使用 pdfLaTeX 编译两遍即可得到校样。原作者的上一版稿件和冻结评价文件在项目归档中，以 `NUMBERS_PROVENANCE.md` 中的路径及 SHA-256 定位。

## 在原项目目录内重建

1. 编辑最终 Markdown 后，可运行 `python manuscript/final_delivery_20261203/manuscript_sources/render_submission.py` 重建英文精简稿的 TeX、PDF 和 ZIP。直接修改 TeX 时，请从 `submission_en` 运行 `pdflatex main.tex` 两遍。
2. 重新编排作者稿时，运行 `manuscript_sources/assemble_publication.py`。它从当前项目的 v11 中文稿、前期英文方法稿和随包保留的精简底稿读取。`manuscript_sources/inputs` 为构建输入，以交付目录根部四份正式稿为准。
3. 全部主图与附图源在 `figure_sources`。`draw_protocol.py`、`draw_architecture.py`、`draw_registered_grids.py`、`draw_stage_distribution.py` 分别对应图 1、图 2、固定网格与配对曲线、DEV 阶段差值。`draw_typical_scenes.py --scene-pack PATH` 使用冻结评价的临时场景包。`extract_topic_scenes.py` 可从同一批归档恢复绘图输入。`collect_publication_summaries.py` 只输出专题与宽度汇总。原始数组留在私有归档。
4. 在具有原始证据目录的项目副本运行 `manuscript_sources/audit_publication.py` 检查。数字及图件最终记录见 `quality/EDITORIAL_CHECKS.json` 和 `AUDIT_AND_SELF_CHECK.md`。

`server_figures` 为前次工作目录留下的参考图。正文仅引用 `figures` 中的最终图件。
