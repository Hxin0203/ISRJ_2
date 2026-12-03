# Online Resource 1

## 期刊表号与数据文件 / Journal table and data-file index

| 表号 | 内容 / Coverage | 数据或位置 / Source |
| --- | --- | --- |
| S1 | 网络与训练 / Network and training | 下表及第 3 节 / Below and Section 3 |
| S2a–c | 三机制六方法 / Six methods by family | [ISDRJ](esm_csv/S2a_ISDRJ.csv) · [ISRRJ](esm_csv/S2b_ISRRJ.csv) · [ISCRJ](esm_csv/S2c_ISCRJ.csv) |
| S3 | 密集检测 / Dense detection | [450 family–condition records](esm_csv/S12_dense_grid_by_condition.csv) |
| S4–S5 | 对照身份与参数 / Comparator identity and size | 正文表 1、5及下方历史对照说明 / Main Tables 1, 5 and comparator descriptions below |
| S6 | 训练实例与卷积对照 / Seeds and CNN controls | [Seeds](esm_csv/S3_instances.csv) · [Controls](esm_csv/S6_DEV_controls.csv) |
| S7 | 配对消融与机制留一 / Retraining and holdouts | [576 paired effects](esm_csv/S10_ablation_effects.csv) |

附带 CSV 沿用档案文件名。下方各节以 D 标识归档数据条目。The CSV names retain their archive identifiers. The D numbers below identify archived data tables.

**S1 结构与训练 / Model and training**

| 项目 / Item | 设置 / Setting |
| --- | --- |
| Pulses / samples per pulse / transmit support | 8 / 1,800 / 600 |
| FFT length (pulse compression) / candidates | 4,096 / 16 |
| Learnable real parameters, stage 1 / stage 2 | 28,948 / 28,577 |
| Optimizer / effective batch / updates per epoch | Adam / 32 / 48 |
| Epochs / updates | 256 / 12,288 |
| Peak, epoch 128 and final learning rate | $10^{-3}$, $2\times10^{-5}$, $2\times10^{-6}$ |



## ReCoVP-Hybrid　评价数据与统计说明 / Evaluation data and statistical notes

补充材料覆盖正文中使用的 256 轮研究体系。历史 CVED-Net 为 320 轮冻结实例。各表均由既有结果汇总，记录单位包括训练实例、物理场景和工况。百分数只在表头带 % 时使用；可下载的 CSV 通常以 0 至 1 的比例储存概率。

This supplement covers the epoch-256 study with the historical epoch-320 CVED-Net reference. The archives distinguish trained instances, physical scenes and conditions. Probabilities in the CSV tables are fractions unless the column explicitly specifies percent.

## D1　研究对象 / Study populations

**Table 1  Scene reuse and endpoint identity**

| Population | Physical scenes | Instances or purpose |
| --- | --- | --- |
| Fixed development set | 256 | Hybrid 17, 29, 41, 53, 67 |
| Independent calibration protocol | 1,024 / 2,048 | Calibration, then evaluation |
| Controlled comparison | 128 | 48 conditions, multiple runs |
| Sparse main grid | 256 | 145 conditions, Hybrid 67 |
| Dense grid | 512 | 150 conditions, Hybrid 67 |
| Ablations and holdouts | 256 | 145 conditions, paired with Hybrid 17 |
| Waveform case studies | 16 | Shared across four conditions |

Hybrid 有 57,525 个有效实参数，第一阶段 28,948 个，第二阶段 28,577 个。U-Net 与 U-Net-Tail 各 59,714 个。RSDR-Net 与 CVED-Net 分别为 3.02 M、11.02 M。两种历史模型均为单一冻结权重。主表传统对照为冻结的 Max-TF 与 GMM-OMP。不同训练集与监督目标随方法身份保留。

Hybrid contains 57,525 effective real parameters, 28,948 in the first stage and 28,577 in the second. Plain U-Net and U-Net-Tail each have 59,714. RSDR-Net and CVED-Net have 3.02 M and 11.02 M, respectively. Each historical model uses a single frozen checkpoint. The classical main-grid comparators are frozen Max-TF and GMM-OMP. A historical checkpoint carries its original training population and target definition.

## D2　稀疏和密集网格的分组结果 / Sparse and dense grid strata

主表每个方法有 145 个强度组合，每个组合测三种机制。以下分组表给出固定名义门限和独立 5% 校准门限下的受扰帧虚警及检测概率。各组权重以工况数为准。

The 145 strength combinations include three interference families each. This table reports nominal and calibrated operating points on the same sparse grid. The dense grid is summarized separately.

[CSV](esm_csv/S1_grid_summary.csv)

| Method | Stratum | Conditions | Nominal detection / FA (%) | 5% target, detection / FA (%) |
| --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | extreme | 25 | 31.86 / 8.17 | 31.85 / 8.17 |
| ReCoVP-Hybrid | ordinary | 65 | 99.70 / 8.49 | 99.70 / 8.48 |
| ReCoVP-Hybrid | positive | 55 | 100.00 / 6.17 | 100.00 / 6.16 |
| U-Net | extreme | 25 | 30.62 / 16.34 | 15.65 / 5.99 |
| U-Net | ordinary | 65 | 99.57 / 16.38 | 98.55 / 5.99 |
| U-Net | positive | 55 | 99.99 / 9.57 | 99.97 / 3.56 |
| U-Net-Tail | extreme | 25 | 30.63 / 15.31 | 16.43 / 5.53 |
| U-Net-Tail | ordinary | 65 | 99.56 / 15.12 | 98.65 / 5.35 |
| U-Net-Tail | positive | 55 | 99.99 / 8.83 | 99.97 / 3.08 |
| Max-TF | extreme | 25 | 27.23 / 19.84 | 1.17 / 0.84 |
| Max-TF | ordinary | 65 | 94.57 / 46.32 | 81.73 / 4.53 |
| Max-TF | positive | 55 | 96.80 / 74.95 | 92.17 / 9.33 |
| GMM-OMP | extreme | 25 | 5.16 / 100.00 | 0.03 / 6.74 |
| GMM-OMP | ordinary | 65 | 71.54 / 99.99 | 48.20 / 5.47 |
| GMM-OMP | positive | 55 | 86.88 / 99.39 | 58.15 / 3.95 |
| CVED-Net | extreme | 25 | 7.78 / 99.97 | 0.00 / 4.43 |
| CVED-Net | ordinary | 65 | 61.00 / 90.18 | 51.64 / 5.86 |
| CVED-Net | positive | 55 | 98.88 / 64.78 | 97.23 / 5.30 |

[CSV](esm_csv/S2_dense_summary.csv)

| Dense grid | Conditions | Parents | Detection (%) | Frame FA (%) |
| --- | --- | --- | --- | --- |
| extreme | 100 | 512 | 37.12 | 6.62 |
| ordinary | 50 | 512 | 99.36 | 7.99 |

## D3　五实例与受控工况 / Individual runs and controlled conditions

**Table A1  Individual epoch-256 runs. The last column uses the separate evaluation set, all others use DEV**

| Seed | $E_U$ | $D_S$ | $P_D$ (%) | Frame FA (%) | $E_\epsilon$ |
| --- | --- | --- | --- | --- | --- |
| 17 | 0.04312 | 0.05967 | 87.11 | 5.60 | 1.02e-06 |
| 29 | 0.04588 | 0.06333 | 87.63 | 6.77 | 1.34e-06 |
| 41 | 0.04078 | 0.05499 | 87.37 | 5.08 | 4.44e-07 |
| 53 | 0.04158 | 0.05625 | 87.63 | 5.47 | 1.2e-06 |
| 67 | 0.04289 | 0.05605 | 88.15 | 5.34 | 7.23e-05 |

[CSV](esm_csv/S3_instances.csv)

**Table A2  Target-increment distortion on the 48-condition grid. Scene intervals condition on the trained runs**

| Model | SNR stratum | $D_S$ | Seed SD | Scene 95% interval |
| --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | extreme | 0.0088 | 0.0005 | [0.0072, 0.0106] |
| RSDR-Net | extreme | 0.0326 | — | [0.0286, 0.0368] |
| UNet-Tail | extreme | 0.0058 | 0.0001 | [0.0051, 0.0065] |
| CorrectionNet-Tail | extreme | 0.0069 | 0.0003 | [0.0061, 0.0077] |
| ReCoVP-Hybrid | ordinary | 0.0310 | 0.0014 | [0.0271, 0.0350] |
| RSDR-Net | ordinary | 0.0716 | — | [0.0629, 0.0806] |
| UNet-Tail | ordinary | 0.0243 | 0.0006 | [0.0214, 0.0274] |
| CorrectionNet-Tail | ordinary | 0.0359 | 0.0033 | [0.0316, 0.0404] |

[CSV](esm_csv/S8_regimes48.csv)

## D4　独立校准 / Independent calibration

**Table 3  Independent evaluation on 2,048 scenes. Entries are detection / measured frame false alarms (%)**

| Method (runs) | 1% | 2% | 5% | 10% |
| --- | --- | --- | --- | --- |
| ReCoVP-Hybrid (5) | 56.38 / 0.96 | 73.39 / 1.89 | 88.31 / 5.00 | 91.06 / 10.05 |
| U-Net (3) | 51.04 / 0.82 | 62.34 / 1.89 | 76.51 / 4.40 | 86.13 / 9.08 |
| U-Net-Tail (3) | 52.71 / 0.85 | 64.75 / 1.99 | 77.40 / 4.35 | 86.94 / 9.28 |
| RSDR-Net (1) | 73.50 / 0.93 | 81.25 / 1.90 | 88.72 / 5.09 | 91.06 / 10.04 |
| CVED-Net (1) | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

[CSV](esm_csv/S4_calibration.csv)

目标率指在校准场景中设定的值。各点的实际虚警率均从 2,048 个评价场景另行计算。只有重复训练的方法可以估计种子间标准差；单实例处留空。

Targets are specified at calibration. Achieved false alarms are measured separately on 2,048 evaluation scenes. Seed SD is available only for repeated training runs. Blank SD fields mark single-checkpoint references.

## D5　目标响应与纯噪声 / Target increment and noise-only response

| Stage | Gain error | Shape error | Sum |
| --- | --- | --- | --- |
| ReCoVP-Stage1 | 0.00051 | 0.14030 | 0.14081 |
| ReCoVP-Hybrid | 0.00958 | 0.04845 | 0.05803 |

[CSV](esm_csv/S5_shape_gain.csv)

**Table 4  Noise-only responses on 16 scenes, with energies pooled before division**

| Method | Output / input power | Relative modification energy |
| --- | --- | --- |
| ReCoVP-Hybrid | 0.98634 | 0.00007208 |
| Max-TF | 0.99121 | 0.003492 |
| GMM-OMP | 0.01804 | 0.99879 |
| CVED-Net | 0.00001793 | 0.99994 |

各强度条件的纯噪声输入相同，重复出现的输入只按一个物理场景计入。功率比接近一有赖于输出能量，两波形之间的相位关系则直接影响逐样点改动。

The noise-only inputs repeat across conditions. Each physical scene contributes once. A power ratio near unity depends on output energy, whereas phase also enters samplewise modification.

## D6　初始卷积对照 / Earlier convolutional comparators

以下为固定 DEV 的三实例均值，可与D3 中的五实例作不同训练重复数下的描述性比较。原始方法名保留，以便在归档中定位。

The entries are three-run means on fixed DEV. The Hybrid values in D3 average five runs. Archived names are retained to identify the comparators.

[CSV](esm_csv/S6_DEV_controls.csv)

| Model | Runs | $E_U$ | $D_S$ | Detection (%) | Frame FA (%) |
| --- | --- | --- | --- | --- | --- |
| CorrectionNet | 3 | 0.05989 | 0.06340 | 85.98 | 15.32 |
| CorrectionNet-Ctrl | 3 | 0.05999 | 0.06249 | 86.20 | 15.23 |
| CorrectionNet-Tail | 3 | 0.05821 | 0.06355 | 86.46 | 14.54 |
| CN-NoDechirp | 3 | 0.05087 | 0.04523 | 87.33 | 10.85 |
| CN-NoRMS | 3 | 0.05937 | 0.06398 | 87.20 | 14.58 |
| CN-NoPC | 3 | 0.06265 | 0.05905 | 86.46 | 16.54 |
| CN-NoDamage | 3 | 0.04902 | 0.13032 | 83.64 | 9.11 |
| UNet | 3 | 0.05451 | 0.04814 | 86.81 | 11.11 |
| UNet-Tail | 3 | 0.05364 | 0.04883 | 86.63 | 10.63 |
| UNet-NoiseNorm | 3 | 0.06563 | 0.05956 | 86.28 | 13.67 |
| UNet-Freq | 3 | 0.09969 | 0.13582 | 74.22 | 15.58 |
| UNet-Dilation | 3 | 0.05707 | 0.05050 | 87.11 | 11.46 |

## D7　留出机制与重训练 / Withheld families and retraining

每项重训练均以种子 17、256 轮为基准。留一置信区间依照同一物理场景抽取两个模型结果，比较仅取测试中的留出机制。下表为固定名义门限下帧虚警差，单位为百分点。

Every comparison uses seed 17 at epoch 256 as its paired reference. The interval samples physical scenes jointly across models and restricts each holdout to its withheld family. Differences below are in percentage points at the nominal threshold.

[CSV](esm_csv/S7_withheld_background.csv)

| Withheld | Stratum | Difference (pp) | 95% interval (pp) |
| --- | --- | --- | --- |
| ISDRJ | extreme | 4.09 | [3.08, 5.06] |
| ISDRJ | ordinary | 3.98 | [2.97, 4.99] |
| ISRRJ | extreme | 0.72 | [0.03, 1.47] |
| ISRRJ | ordinary | 6.08 | [4.42, 7.72] |
| ISCRJ | extreme | -0.09 | [-0.62, 0.39] |
| ISCRJ | ordinary | 0.98 | [0.02, 1.98] |

| Archived experiment | Epoch | Paired conditions |
| --- | --- | --- |
| stage1_only | 256 | 145 |
| refiner_only | 256 | 145 |
| alpha_one | 256 | 145 |
| no_damage | 256 | 145 |
| no_pc | 256 | 145 |
| no_tail | 256 | 145 |
| no_aux | 256 | 145 |
| leave_ISDRJ | 256 | 145 |
| leave_ISRRJ | 256 | 145 |
| leave_ISCRJ | 256 | 145 |

## D8　同机计时及报告边界 / Timing and interpretation

**Table 5  Eight-pulse restoration time on the same RTX 4060**

| Method | Effective real parameters | Median (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 17.0 |
| U-Net-Tail | 59,714 | 1.5 |
| RSDR-Net | 3.02 M | 25.5 |
| CVED-Net | 11.02 M | 43.0 |

[CSV](esm_csv/S9_timing.csv)

同机计时使用 RTX 4060。各配置交错执行，报告五轮中位耗时的中位数，恢复前向不含后级检测。实验不提供跨硬件的实时保证。原文模型结构的复杂度、训练实例数量和同机时延分别回答三个问题，不能用其中一个替代另两个。

Configurations were interleaved on one RTX 4060. The statistic is the median of five round-level median times for forward restoration and excludes downstream detection. Parameter count, training replication and latency on one device describe different properties.

## D9　文献与声明 / Bibliography and disclosure

正文列入被引用的工作。作者原稿完整书目保存在[原稿书目索引](v11_reference_index.md)，用于编辑查对。作者原有的中英文生成式工具说明见[投稿说明备注](投稿说明备注.md)。

The main bibliography lists works cited in the article. The [bibliographic index](v11_reference_index.md) preserves the original draft’s list separately for editorial use. The [author’s existing disclosure](投稿说明备注.md) is supplied verbatim.


## D10　成对消融与留一机制的完整区间 / Full paired ablation and holdout intervals

七项结构或损失消融及三项留一机制实验均使用 256 轮训练实例，并与完整 Hybrid seed 17 配对。CSV 按 SNR 组、干扰机制与指标记录变体减完整模型的差值、按物理父场景联合重采样的 95% 区间、物理父场景数和每个场景对应的条件数。概率差以 0–1 比例储存，dB 指标以 dB 储存。

The table contains all seven retrained ablations and all three leave-one-family-out evaluations at epoch 256, paired with full Hybrid seed 17. Each row records the variant-minus-full difference, the parent-joint 95% bootstrap interval, physical-parent count and conditions per parent, stratified by SNR, family and metric. Probability differences are stored as fractions.

[CSV](esm_csv/S10_ablation_effects.csv)

## D11　145 格六方法主表逐条件数据 / Condition-level 145-cell six-method grid

每个 SNR–JSR 组合按三种机制分别列出。记录保留物理父场景数、检测概率、受扰帧虚警率、单元虚警率、SJRIF、恢复误差、目标增量损伤、无干扰改动，以及独立 5% 校准目标下的检测与实测帧虚警率。文件包含2610条评价记录，且不包含训练输入或原始信号数组。

Each SNR–JSR combination is reported separately for the three interference families. The file includes physical-parent counts, detection, frame- and cell-level false alarms, SJRIF, restoration error, target-increment distortion, interference-free modification and the measured operating point at the 5% calibration target. It contains 2610 aggregate evaluation records and no training inputs or raw signal arrays.

[CSV](esm_csv/S11_sparse_main_by_condition.csv)

## D12　150 格高密度检测网格逐条件数据 / Condition-level 150-cell dense detection grid

高密度检测网格的每个条件包含 512 个物理父场景，并按干扰机制列出。文件包含450条评价记录，与稀疏主表分开保存。

Each condition in the dense detection grid contains 512 physical parents and is listed by interference family. The file contains 450 aggregate evaluation records and remains separate from the sparse main grid.

[CSV](esm_csv/S12_dense_grid_by_condition.csv)

这些补充 CSV 是评价指标汇总表，不是训练集或原始波形数据。


## 专题、宽度与计数 / Waveform, width and count tables

[16-parent coherence](esm_csv/S13_topic_coherence.csv) · [55-cell width sweep](esm_csv/S14_reference_widths.csv) · [1,450-cell width summaries](esm_csv/S15_comparison_widths.csv) · [JSR-specific cumulative hits and false alarms](esm_csv/S16_counts_by_jsr.csv)

重复转发专题使用各工况全部 16 个父场景。有目标输出和同背景配对增量以同一纯目标为参考，沿用前期指标计算。相位 RMSE 移除一个公共相位，峰频误差按脉冲重复频率回绕；数值评价统一使用 4,096 点插值慢时间谱。图 3 使用 256 点慢时间插值以绘图，点标记对应八个原生频点。

The waveform summaries average all 16 parents per condition for repetitive retransmission. Output and paired increment share the same target-only reference. Phase RMSE removes a common phase, and Doppler-peak error wraps at the pulse repetition frequency. Numerical evaluation uses a 4,096-point interpolated slow-time spectrum. Figure 3 uses 256 display samples and marks the eight native bins.
