# 第四章补充材料

正文位于上级目录的《第四章_处理过程与无目标稳定性修订稿》。图 3–9 与表 1–5 的数值保存在 `data/`，身份记录和核查回执保存在 `provenance/`。

## 无目标比较

`data/background_paired.csv` 保存五种方法在同一批 128 个基础场景上的结果。`background_summary.csv` 保存均值、中位数及第 10、90 百分位。正文表 2 使用均值和第 90 百分位。

## 宽度和转发次数

`data/width_J20_M2_M4_selected66.csv` 为本轮主图采用的 66 个实测工况，JSR 为 20 dB，转发次数为 2 或 4，宽度为 0.30、0.60、1.20 μs，SNR 从 −20 至 0 dB，每 2 dB 一点。`support_J20_figure7_110.csv` 保留先前五档宽度的数值归档。

## 复现命令

以下命令在交付根目录运行。`figure3_4_plot_values.mat` 为本地保存的绘图数值层，权重和原始 IQ 保存在实验归档。

```powershell
& 'E:/Program Files/MATLAB R2021a/bin/matlab.exe' -batch "addpath('matlab'); render_chapter4_revision"
python -X utf8 supplement/analysis/build_proof.py 第四章_处理过程与无目标稳定性修订稿.md 第四章_处理过程与无目标稳定性修订稿.tex
xelatex -interaction=nonstopmode -halt-on-error -no-shell-escape 第四章_处理过程与无目标稳定性修订稿.tex
python -X utf8 supplement/analysis/verify_delivery.py .
```

`prepare_tables.py` 的位置参数依次为项目根目录、B 稿归档目录和本包 `data/` 目录，通过 `--server-results` 指定已下载的冻结推理结果。`export_m4_scene.py` 的参数依次为冻结结果缓存和本包 `data/` 目录。

五种前端的冻结推理及二十组候选均已完成，原始执行代码保存在 `analysis/evaluate_frozen.py`，对应结果身份位于 `provenance/inference_bindings.json`。本轮图层整理与统计选择由其余分析脚本完成。
