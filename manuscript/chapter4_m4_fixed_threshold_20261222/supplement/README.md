# 第四章补充材料

## 阅读入口

正文中的图 3–9 与表 1–5 使用 `data/` 中的文件。`provenance/` 保存端点、数据、候选登记和交付核验记录。`analysis/` 保存数值整理、图层导出、排版和复核脚本。MATLAB 绘图入口位于上级目录的 `matlab/render_chapter4_m4.m`。

表 2 由 `data/background_summary.csv` 生成。每方法 128 个配对基础场景的指标在 `data/background_paired.csv` 中，均值、中位数及第 10、90 百分位同时保留于汇总文件。

## 统计范围

| 数据 | 基础场景数 | 本轮用途 |
| --- | ---: | --- |
| 主网格 | 每工况 256 | 波形误差、目标损伤、固定门限检出 |
| 独立评价集 | 2048 | 目标增量损伤及独立集检出读数 |
| 独立集无目标子集 | 128 | 表 2 的背景波形改动 |
| 四工况相参子集 | 16，共用同一批场景 | 脉间幅相及相参功率 |
| 切片宽度实验 | 每工况 128 | JSR 为 20 dB 时的宽度和转发次数响应 |

同一基础场景在不同 SNR、JSR、脉冲和机制间复用。配对区间以基础场景为重采样单位。主网格按 SNR 的分组统计保存在 `data/main145_primary_by_SNR_group.csv`，−20 dB 归入普通 SNR 组。

## 本地重建

以下命令在交付目录运行。图层文件仅包含绘图数值，原始 IQ 与模型权重保存在实验归档中。

```powershell
& 'E:/Program Files/MATLAB R2021a/bin/matlab.exe' -batch "addpath('matlab'); render_chapter4_m4"
python -X utf8 supplement/analysis/build_proof.py 第四章_四次转发修订稿.md 第四章_四次转发修订稿.tex
xelatex -interaction=nonstopmode -halt-on-error -no-shell-escape 第四章_四次转发修订稿.tex
python -X utf8 supplement/analysis/verify_delivery.py .
```

完整数值复算还需 B 稿的数据归档和项目本地缓存。使用 `prepare_tables.py` 的三个位置参数依次指定项目根目录、B 稿目录和本目录的 `data/`，通过 `--server-results` 指定已下载的冻结推理结果目录。`export_m4_scene.py` 的两个位置参数依次为服务器结果缓存和 `data/`。

服务器推理代码为 `analysis/evaluate_frozen.py`，执行依赖其固定的服务器路径、归档数据、已核验权重和已登记的四次转发组件。已完成结果的身份见 `provenance/inference_bindings.json`。本轮绘图和排版直接读取完成结果。
