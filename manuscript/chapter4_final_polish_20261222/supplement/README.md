# 第四章补充材料

正文位于上级目录的《第四章_定稿》。图 3–8 与表 1–5 的数值保存在 `data/`，身份记录和核查回执保存在 `provenance/`。

## 四次转发示例

图 3–5 使用二十组冻结推理中选出的第 20 组，对应场景 `2026112901000034` 的第 2 脉冲。图 3 的 STFT 采用 80 点 Hann 窗、4 点步长、512 点 FFT，显示范围为 11–25 μs，共用 −15 至 15 dB 色标。选例中 142 个目标轨迹内部时频窗均达到相对同噪声参考下降小于 6 dB 的连续性条件，最大下降为 5.21 dB。[场景与读数](data/m4_selected_scene.json) · [完整候选结果](data/m4_candidate_results.csv)

## 恢复误差和目标保真

表 1 使用主网格的 145 个工况。`main145_primary_by_SNR_group.csv` 给出各强度区间的汇总，`main145_by_mechanism_seed.csv` 给出逐 SNR、JSR、机制及训练种子结果。`main145_training_seed_summary.csv` 汇总三个训练种子的均值和标准差。

表 2 使用独立评价集的 2048 个基础场景。`independent_target_fidelity.csv` 保存公共复增益偏差、形状误差和总损伤，`paired_damage_intervals.csv` 保存配对区间。损伤经验分布见 `paired_damage_ECDF.csv`。不同种子的强回波读数见 `figure8_strong_target.csv`，对应第 4.4.1 节。

## 固定 SNR 的 JSR 扫描

`data/figure6_fixed_pd.csv` 提供图 7 的两条截面数据。右图的 JSR 从 0 至 35 dB，每 5 dB 一点，SNR 固定为 −22 dB。`data/jsr5db_measured.csv` 保存 5、15、25 dB 三档补测及 35 dB 复测的逐机制命中数。`provenance/jsr5db_protocol.json` 和 `provenance/jsr5db_done.json` 记录数据集、端点、门限及服务器回执。

## 无目标比较

`data/background_paired.csv` 保存五种方法在同一批 128 个基础场景上的结果。`background_summary.csv` 保存均值、中位数及第 10、90 百分位。正文表 3 使用均值和第 90 百分位。

## 宽度和转发次数

`data/width_J20_M2_M4_selected66.csv` 为本轮主图采用的 66 个实测工况，JSR 为 20 dB，转发次数为 2 或 4，宽度为 0.30、0.60、1.20 μs，SNR 从 −20 至 0 dB，每 2 dB 一点。`support_J20_figure7_110.csv` 保留先前五档宽度的数值归档。

## 结构与监督消融

表 4 对应 `structure512_summary.csv`，同一权重下的两阶段比较和固定权重门控干预分别见 `paired_stage_outputs.csv` 及 `projection_gate_intervention_DEV256.csv`。表 5 的监督对比来自 `supervision256_summary.csv`，`supervision256_by_seed.csv` 保留逐种子结果。

## 复现命令

以下命令在交付根目录运行。`figure3_4_plot_values.mat` 为本地保存的绘图数值层，权重和原始 IQ 保存在实验归档。

```powershell
& 'E:/Program Files/MATLAB R2021a/bin/matlab.exe' -batch "addpath('matlab'); render_chapter4_revision"
python -X utf8 supplement/analysis/build_proof.py 第四章_定稿.md 第四章_定稿.tex
xelatex -interaction=nonstopmode -halt-on-error -no-shell-escape 第四章_定稿.tex
python -X utf8 supplement/analysis/verify_delivery.py .
```

`prepare_tables.py` 的位置参数依次为项目根目录、B 稿归档目录和本包 `data/` 目录，通过 `--server-results` 指定已下载的冻结推理结果。`export_m4_scene.py` 的参数依次为冻结结果缓存和本包 `data/` 目录。

五种前端的冻结推理及二十组候选均已完成，原始执行代码保存在 `analysis/evaluate_frozen.py`，对应结果身份位于 `provenance/inference_bindings.json`。本轮图层整理与统计选择由其余分析脚本完成。

图 7 的补测入口为 `analysis/evaluate_jsr5db_detection.py`，由 `analysis/run_jsr5db_detection.ps1` 在服务器 B 的独立运行目录执行。将两份脚本、`evaluate_frozen.py` 和实验登记放在同一运行目录。完成后取回补测 CSV 和完成回执，再运行 `prepare_tables.py`。仅重画图 7 时可调用 `render_chapter4_revision(true)`。
