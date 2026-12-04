# 在线资源 1 / Online Resource 1

## 数据表与统计单位 / Data tables and units

正文中的 ReCoVP-Hybrid 指 seed 97、第 512 轮的冻结实例。概率在 CSV 中用 0–1 的比例表示，独立配对差值表例外：其中组内率用百分数，差和区间用百分点。SJRIF 以 dB 表示；同噪声波形误差为无量纲相对误差。

The experimental unit is a physical parent scene. Its pulses, interference families and repeated intensity conditions are dependent. The main and dense grids average over different conditions. The boundary −20 dB belongs to the ordinary stratum: extreme [−30, −20), ordinary [−20, 0], positive > 0 dB.

| 表 / CSV | 内容 | 行数 | Interpretation |
| --- | --- | ---: | --- |
| [MAIN_SIX_METHODS](tables/MAIN_SIX_METHODS.csv) | 主表：六种方法、三种机制、145 格 | 2,610 | Six methods × three families × 145 conditions; 256 parents per cell. |
| [FRESH_CONDITIONS_512](tables/FRESH_CONDITIONS_512.csv) | 主模型主表及密集网格 | 885 | Primary model only; 435 main and 450 dense cells. |
| [MAIN_STRATA](tables/MAIN_STRATA.csv) | 主表分组及历史实例 | 28 | Condition-weighted summaries; the row for seed 67 is historical. |
| [DENSE_STRATA](tables/DENSE_STRATA.csv) | 密集网格分组 | 6 | Different grid and weights from the main comparison. |
| [MAIN_PAIRED](tables/MAIN_PAIRED.csv) | 主表配对差 | 144 | Model minus comparator; probability differences in fractions. |
| [OPERATING_POINTS](tables/OPERATING_POINTS.csv) | 独立工作点 | 24 | Achieved probabilities on 2,048 evaluation parents. |
| [INDEPENDENT_PAIRED_CI](tables/INDEPENDENT_PAIRED_CI.csv) | 独立工作点的配对区间 | 32 | Differences and marginal 95% intervals in percentage points. |
| [TOPIC_COHERENCE](tables/TOPIC_COHERENCE.csv) | 专题四种读数 | 16 | Four conditions × input, same-noise reference, output and paired increment; 16 parents each. |
| [CONTROLLED_48](tables/CONTROLLED_48.csv) | 48 格受控评价 | 48 | 128 physical parents per cell. |
| [WIDTH_ENERGY](tables/WIDTH_ENERGY.csv) | 固定能量口径的宽度扫描 | 55 | 55 cells, 128 parents each; width in samples. |
| [WIDTH_SUPPORT](tables/WIDTH_SUPPORT.csv) | 支撑区强度口径的宽度扫描 | 1,450 | 1,450 cells, 128 parents each; distinct strength convention. |
| [FIGURE_SOURCE_ISRRJ](tables/FIGURE_SOURCE_ISRRJ.csv) | 图 6、7 绘图数值 | 870 | Figure 6 detection and Figure 7 restoration; six methods. |
| [FIGURE_FRAME_FA](tables/FIGURE_FRAME_FA.csv) | 图 8 绘图数值及历史实例 | 1,015 | Frame false alarms; Figure 8 uses six of the seven available instances. |
| [DEV_ENDPOINTS](tables/DEV_ENDPOINTS.csv) | 八个 seed 的逐实例记录 | 24 | Each row is one seed at one of three epochs on the shared DEV256. |
| [DEV_AGGREGATES](tables/DEV_AGGREGATES.csv) | 跨 seed 的均值与样本标准差 | 18 | Across-seed sample SD; not a confidence interval. |
| [DEV_PAIRED](tables/DEV_PAIRED.csv) | 同一 seed 跨轮数的配对差 | 18 | Paired epoch contrasts on the shared development scenes. |
| [HISTORICAL_ABLATION_CI](tables/HISTORICAL_ABLATION_CI.csv) | 历史消融及留一机制 | 576 | Variant minus full seed 17/256 only. Intervals conditional on that training instance. |
| [LATENCY](tables/LATENCY.csv) | 同卡恢复前向耗时 | 14 | Server B, RTX 5060 Ti; missing configurations were not timed. |

## 训练轮数与实例选择 / Checkpoint selection

在同一 256 个开发场景上，按训练实例计算均值与样本标准差。表中检测与帧虚警的标准差为百分点；同一场景在三个轮数反复出现。八个 seed 只用于表征训练离散性，不是主网格的八次重复。

| Epoch | Detection (%), mean ± SD | Frame FA (%), mean ± SD | $E_U$, mean ± SD | $D_S$, mean ± SD |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 87.58 ± 0.39 | 5.78 ± 0.57 | 0.04241 ± 0.00208 | 0.05755 ± 0.00390 |
| 384 | 87.60 ± 0.42 | 5.76 ± 0.57 | 0.04233 ± 0.00208 | 0.05736 ± 0.00385 |
| 512 | 87.63 ± 0.43 | 5.79 ± 0.57 | 0.04226 ± 0.00210 | 0.05714 ± 0.00379 |

## 解读三个比较 / Reading the comparisons

**同一门限与单独校准。** 固定名义门限回答同一检测设置下各方法有何差别；校准评价则先在 1,024 个父场景上为每个方法拟合门限，再在另外 2,048 个父场景上测量实际帧虚警和检测。4,000 次 bootstrap 逐父场景配对抽样，各方法、机制和工作点共用抽样权重。区间以已选权重和已拟合门限为条件，未校正多重比较。没有预设等效界限。

**误差分解。** 独立评价中，公共复增益误差从 0.00053 增至 0.00770，正交形状误差从 0.14367 降至 0.04486。两项分别舍入，表内相加与先相加后舍入的总数可能相差末位。纯噪声上的改动不能代表无干扰但含强目标的改动。

**消融。** 七种消融、三种留一机制均属于原 seed 17／256。区间以同条件重训练的完整模型为参照，不把 512 轮实例与 256 轮变体相减。重复计数的 576 项是指标／分层／机制的区间，不是 576 次独立训练。

**Scope.** These are simulated, single-target, paired observations. The 2,048 parents are disjoint from threshold fitting; the established benchmark was reused. Neither disjoint calibration nor replay establishes prospective external validation. Forward time excludes subsequent radar processing. For the archived oracle-residual diagnostic only 29 of 62 frames had a defined denominator; the remaining 33 were not imputed.

数值来源及文件校验见 [数值溯源](NUMBERS_PROVENANCE.md)。
