# ReCoVP-Hybrid 补充材料 / Supplementary material

## S1　五个原评测实例与八个筛选实例 / Training instances and checkpoint selection

正文表 4、表 6 与附录 B 表 8 保留原五种子（17、29、41、53、67）在256个开发场景和另2,048个评价场景上的既定分析。下表使用全部八个第256轮检查点，检测列来自256个开发场景、独立标定的5%整帧虚警目标。开发集按检测率降序排序，随后依次以目标损伤、恢复误差和种子编号升序破同分。八个种子各计一次，SD 是种子间样本标准差。种子67位列第一，但其波形误差并非最小。种子17是配对消融的参照。种子109的原始预检文件缺失，检查点身份经已记录的精确哈希恢复核对。

Appendix B, Table 8 retains the original five-instance evaluation. Table S1 uses all eight epoch-256 checkpoints on the development set at a 5% calibration target. The predeclared ranking used detection first, then distortion, restoration error and seed number to break ties. SD describes variation across training instances. Selection and performance measurement on these same development scenes do not constitute independent confirmation. Seed 109 used a documented exact-hash recovery check for its missing original preflight record.

**表 S1 / Table S1. 八个检查点的开发集结果 / Results on the development scenes.**

| Seed | 排名 / Rank | $E_U$ | $D_S$ | $P_D$ @5% (%) | 实测 / Achieved FA (%) |
| --- | --- | --- | --- | --- | --- |
| 67 | 1 | 0.04289 | 0.05605 | 88.15 | 5.34 |
| 97 | 2 | 0.04040 | 0.05142 | 87.89 | 5.47 |
| 53 | 3 | 0.04158 | 0.05625 | 87.63 | 5.60 |
| 41 | 4 | 0.04078 | 0.05499 | 87.37 | 5.21 |
| 109 | 5 | 0.04458 | 0.06202 | 87.37 | 5.99 |
| 79 | 6 | 0.04008 | 0.05669 | 87.24 | 5.60 |
| 29 | 7 | 0.04588 | 0.06333 | 86.98 | 6.25 |
| 17 | 8 | 0.04312 | 0.05967 | 86.46 | 4.95 |
| 均值 / Mean | — | 0.04241 | 0.05755 | 87.39 | 5.55 |
| SD | — | 0.00208 | 0.00390 | 0.53 | 0.42 |

排名第1至5的种子为67、97、53、41、109。主检测网格使用其中的67；其余四个的重复网格未纳入本稿。

The top five were 67, 97, 53, 41 and 109. The selected-instance grid uses seed 67. Appendix B, Table 8 keeps its original membership, and seed 17 provides the paired ablation reference. [八实例源表 / Source table](https://github.com/Hxin0203/ISRJ_2/blob/07c74f82d44bee32e1d0ee961a81bdfeed99f5d9/reports/Original_paper_replication_256/SEED_RANKING.csv)

## S2　背景功率与波形改动 / Background power and samplewise fidelity

四个方法在四个已完成的专题条件上复用同一批16个物理场景。每种方法、每个条件都重新检查了场景ID集合、完成回执、模型绑定、输入和恢复输出。三种转发变体中的纯噪声输入完全一致，同一方法的三份输出也在数值容差内一致。因此每个场景只取第一份噪声观测。设各物理场景的纯噪声输入为 $x_i$、输出为 $z_i$，两列分别计算

$$R_{\mathrm{pow}}=\frac{\sum_i\|z_i\|_F^2}{\sum_i\|x_i\|_F^2},\qquad E_{\epsilon,\mathrm{pool}}=\frac{\sum_i\|z_i-x_i\|_F^2}{\sum_i\|x_i\|_F^2}.$$

Table S2 compares the output-to-input power ratio with the energy of the samplewise change. We summed energy across all pulses and samples before dividing. The three copies of the noise-only state contributed once per physical scene. All four nominal conditions gave the displayed values at the precision shown. Repeated scales are not independent replications. The pooled ratio here and the mean of record-level ratios in Appendix B, Table 8 have different weights.

**表 S2 / Table S2. 相同纯噪声输入上的四方法结果 / Four methods on the same noise realizations.**

| 方法 / Method | $R_{\mathrm{pow}}$ | $E_{\epsilon,\mathrm{pool}}$ |
| --- | --- | --- |
| ReCoVP-Hybrid (67, epoch 256) | 0.98634 | 0.00007208 |
| Max-TF | 0.99121 | 0.003492 |
| GMM-OMP | 0.01804 | 0.99879 |
| CVEDNet (epoch 320) | 0.00001793 | 0.99994 |

四个标称 (SNR, JSR) 条件为 (−30, 35)、(−20, 20)、(0, 20)、(0, 35) dB。这些标签描述原专题场景；纯噪声观测本身没有目标或干扰。CVEDNet 使用第一篇数据上封存的单一第320轮检查点。Max-TF 与 GMM-OMP 取已修正的恢复输出。

The four nominal (SNR, JSR) pairs were (−30, 35), (−20, 20), (0, 20) and (0, 35) dB. The noise-only input contained neither a target nor interference. CVEDNet used its frozen epoch-320 checkpoint from the first study. Max-TF and GMM-OMP used the corrected restoration outputs. These 16 scenes describe background preservation. A power ratio near one can coexist with a sizable change in the underlying samples.

## S3　从误差恒等式到测量 / Interpreting the error identities

**条件求解。** 对一个给定的局部字典和正定正则，系数解唯一。写 $A=B\Lambda^{-1/2}$，拟合算子即为 $A(A^HA+I)^{-1}A^H$。对 $A$ 作奇异值分解，每个非零奇异方向的增益都小于1，字典以外的分量不进入该次拟合。这个结论以字典固定为前提。加入目标后再选字典，背景也可能经历不同的算子。正文式（21）保留了这一差分项。

With the dictionary fixed, each nonzero singular direction has gain below one, and components outside its span contribute nothing to the fit. The positive penalty gives a unique coefficient estimate. Adding a target can change the dictionary itself, which accounts for the extra difference term in main-text (21). Uniqueness of the fit leaves the physical origin of an individual coefficient ambiguous.

**目标响应。** 公共复增益 $g=a\exp(\mathrm j\varphi)$ 的误差满足 $|g-1|^2=(a-1)^2+2a(1-\cos\varphi)$。正交形状误差再单独计入 $D_S$。因此在幅度接近1的情况下，公共相位或形状仍可能发生偏移。先计算每条记录的复增益和正交残差，再平均两项。

A gain of unit magnitude can still carry a phase error. We calculated the complex-gain error and the orthogonal shape error for each record before averaging. Squaring a mean amplitude would discard both the phase term and variation across records.

**表 S3 / Table S3. 同一评价集上的误差分解 / Error decomposition on the same 2,048 evaluation scenes.**

| 输出 / Output | 复增益误差 / Gain error | 形状误差 / Shape error | 和 / Sum |
| --- | --- | --- | --- |
| 第一阶段 / Stage 1 | 0.00051 | 0.14030 | 0.14081 |
| 最终输出 / Final | 0.00958 | 0.04845 | 0.05803 |

阶段间对照使用同一组已训练权重。增益和形状在每条记录上分解，因此两列均值可相加。开发集的256个场景另计，见正文表 4。

Both outputs came from the same jointly trained checkpoints. On the 2,048 evaluation scenes, the increase in gain error was smaller than the decrease in orthogonal distortion. Their sum decreased. Main-text Table 4 uses a separate set of 256 development scenes. [五实例评价 / Five-instance evaluation](https://github.com/Hxin0203/ISRJ_2/blob/cf01f5b2b225bc6fecbd9c6cd55e650daa010c30/reports/Hybrid_5seed_20261127/ANALYSIS.json)

**图约束。** 对具有非负对称边权 $w_{kl}$ 的无向图，普通图拉普拉斯 $L=D-W$ 满足 $z^H Lz=\tfrac12\sum_{k,l}w_{kl}|z_k-z_l|^2$。$z$ 表示图项实际约束的系数坐标，实验对原子范数另作了尺度变换。较大的权重偏好相邻系数接近，即便两个原子的波形相似，也还需要证据支持其系数的幅相关系。该项与主模型逐候选的正则具有不同含义。置换与对角对照分别检验连边对应关系和耦合，原模型则检验加入该先验的净效应。

在冻结的种子17检查点上，强图相对置换图降低了平均恢复误差，相对无图主模型却提高了误差。两组比较共同说明连边方式会影响结果，但本次筛查未支持在主模型中加入这一相似性约束。

A graph with nonnegative symmetric weights penalizes differences between connected coefficients. A large weight therefore assumes that two coefficients should be close in both magnitude and phase. Similar waveforms alone do not establish that relation. For the frozen seed-17 screen, the strong graph reduced mean $E_U$ by 0.007472 relative to the permuted graph (paired 95% interval −0.009295 to −0.005715) but increased it by 0.090604 relative to the uncoupled model (0.077568 to 0.104469). Four registered conditions shared 128 physical scenes, resampled jointly 10,000 times. The screen tested ordinary similarity edges. Physical common origin and phase-aware coupling remain separate hypotheses.

[图约束配对差值 / Graph-screen paired comparisons](https://github.com/Hxin0203/ISRJ_2/blob/338c09d867cc9267b3291216718feb10692add5e/reports/RECoVP_graph_extension_20261127/PAIRED_BOOTSTRAP.csv)

**表 S3a / Table S3a. 冻结检查点的图约束比较 / Graph-penalty comparison at the frozen checkpoint.** Four conditions share 128 physical scenes and receive equal weight. The final column reports detection at a 1% frame false-alarm calibration target.

| 正则设置 | 恢复误差 $E_U$ | 目标增量损伤 $D_S$ | 目标幅度比 | 1% 帧虚警校准点的检测概率 |
|---|---:|---:|---:|---:|
| 原模型（无图） | 0.029229 | 0.017046 | 0.975568 | 28.06% |
| 相似性图，弱约束 | 0.104296 | 0.847168 | 0.986987 | 7.16% |
| 相似性图，强约束 | 0.119833 | 0.643723 | 0.989009 | 6.05% |
| 置换图，强约束 | 0.127305 | 1.168300 | 0.719516 | 5.79% |
| 对角对照，强约束 | 0.134648 | 0.616646 | 0.990537 | 5.86% |

## S4　信噪比分组与逐条件结果 / SNR strata and condition-level outcomes

表 S4 先在各训练实例内对每组24个条件等权平均，再给出五次训练的均值与样本标准差。表 S5 逐格列出同一五实例的均值。每格复用128个物理场景，直接、重复和循环转发均在场景内汇总。分组端点 −20 dB 归入普通组。检测和虚警为名义检测设置下的整帧指标。

Table S4 first averages 24 conditions equally within each seed and SNR stratum, then reports the mean and sample SD across the five checkpoints. The −20 dB endpoint belongs to the ordinary stratum. Table S5 gives the five-seed mean for each condition. All 48 conditions reuse the same 128 physical scenes. Detection and false alarms are frame-level outcomes at the nominal setting. Seed SD and a paired interval over scenes describe different sources of uncertainty.

**表 S4 / Table S4. 分组逐种子结果 / Per-seed results in the two SNR strata.**

| SNR (dB) | Seed | $E_U$ | $D_S$ | $P_D$ (%) | FA (%) | SJRIF (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| [−30, −20) | 17 | 0.01864 | 0.00911 | 33.41 | 6.65 | 1.834 |
| [−30, −20) | 29 | 0.01847 | 0.00871 | 33.34 | 6.54 | 1.863 |
| [−30, −20) | 41 | 0.01763 | 0.00820 | 33.41 | 6.28 | 1.942 |
| [−30, −20) | 53 | 0.01690 | 0.00843 | 33.40 | 5.50 | 2.046 |
| [−30, −20) | 67 | 0.01775 | 0.00931 | 33.26 | 6.13 | 1.908 |
| [−30, −20) | Mean | 0.01788 | 0.00875 | 33.36 | 6.22 | 1.919 |
| [−30, −20) | SD | 0.00070 | 0.00046 | 0.07 | 0.45 | 0.083 |
| [−20, 0] | 17 | 0.05168 | 0.03306 | 99.45 | 8.46 | 4.026 |
| [−20, 0] | 29 | 0.05296 | 0.03149 | 99.49 | 8.43 | 4.044 |
| [−20, 0] | 41 | 0.04784 | 0.02958 | 99.48 | 7.43 | 4.087 |
| [−20, 0] | 53 | 0.04981 | 0.03004 | 99.49 | 7.11 | 4.075 |
| [−20, 0] | 67 | 0.04979 | 0.03071 | 99.48 | 7.94 | 4.049 |
| [−20, 0] | Mean | 0.05042 | 0.03098 | 99.48 | 7.88 | 4.056 |
| [−20, 0] | SD | 0.00197 | 0.00137 | 0.02 | 0.60 | 0.024 |

**表 S5 / Table S5. 48个注册条件 / Results across all 48 registered conditions.**

| SNR (dB) | JSR (dB) | $E_U$ | $D_S$ | $P_D$ (%) | FA (%) | SJRIF (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| -30 | 0 | 0.00010 | 0.00004 | 0.52 | 1.41 | 0.005 |
| -30 | 10 | 0.00089 | 0.00004 | 0.52 | 1.41 | 0.005 |
| -30 | 20 | 0.00869 | 0.00006 | 0.36 | 2.76 | 0.039 |
| -30 | 30 | 0.04208 | 0.01405 | 0.26 | 16.98 | 3.255 |
| -28 | 0 | 0.00015 | 0.00004 | 6.25 | 1.41 | 0.004 |
| -28 | 10 | 0.00140 | 0.00004 | 5.73 | 1.35 | 0.004 |
| -28 | 20 | 0.01358 | 0.00015 | 4.69 | 4.58 | 0.102 |
| -28 | 30 | 0.04280 | 0.02032 | 3.91 | 16.04 | 5.191 |
| -26 | 0 | 0.00024 | 0.00004 | 18.65 | 1.41 | 0.002 |
| -26 | 10 | 0.00221 | 0.00005 | 18.65 | 1.46 | 0.004 |
| -26 | 20 | 0.02075 | 0.00039 | 17.40 | 7.29 | 0.268 |
| -26 | 30 | 0.04431 | 0.02569 | 15.99 | 13.59 | 7.172 |
| -25 | 0 | 0.00029 | 0.00005 | 41.67 | 1.41 | 0.001 |
| -25 | 10 | 0.00278 | 0.00005 | 40.57 | 1.46 | 0.003 |
| -25 | 20 | 0.02517 | 0.00077 | 36.04 | 9.32 | 0.435 |
| -25 | 30 | 0.04575 | 0.02960 | 29.64 | 12.03 | 8.095 |
| -24 | 0 | 0.00036 | 0.00005 | 64.32 | 1.41 | 0.001 |
| -24 | 10 | 0.00349 | 0.00005 | 64.48 | 1.46 | 0.004 |
| -24 | 20 | 0.02987 | 0.00168 | 59.22 | 12.34 | 0.688 |
| -24 | 30 | 0.04762 | 0.04792 | 52.50 | 11.30 | 8.946 |
| -22 | 0 | 0.00057 | 0.00006 | 81.51 | 1.41 | -0.000 |
| -22 | 10 | 0.00550 | 0.00007 | 81.72 | 1.72 | 0.005 |
| -22 | 20 | 0.03812 | 0.00531 | 79.17 | 16.09 | 1.524 |
| -22 | 30 | 0.05238 | 0.06353 | 76.98 | 9.69 | 10.293 |
| -20 | 0 | 0.00089 | 0.00009 | 97.66 | 1.41 | -0.002 |
| -20 | 10 | 0.00866 | 0.00011 | 97.66 | 2.76 | 0.008 |
| -20 | 20 | 0.04188 | 0.01155 | 97.34 | 16.98 | 2.459 |
| -20 | 30 | 0.05875 | 0.05326 | 95.36 | 8.91 | 11.142 |
| -18 | 0 | 0.00140 | 0.00014 | 100.00 | 1.35 | -0.002 |
| -18 | 10 | 0.01350 | 0.00024 | 100.00 | 4.58 | 0.010 |
| -18 | 20 | 0.04258 | 0.02163 | 100.00 | 16.04 | 3.112 |
| -18 | 30 | 0.06709 | 0.06773 | 99.43 | 8.12 | 11.679 |
| -15 | 0 | 0.00275 | 0.00031 | 100.00 | 1.46 | -0.004 |
| -15 | 10 | 0.02482 | 0.00117 | 100.00 | 9.32 | 0.021 |
| -15 | 20 | 0.04541 | 0.02992 | 100.00 | 12.03 | 3.716 |
| -15 | 30 | 0.08044 | 0.06436 | 100.00 | 6.98 | 12.293 |
| -10 | 0 | 0.00839 | 0.00087 | 100.00 | 2.76 | -0.004 |
| -10 | 10 | 0.04013 | 0.01412 | 100.00 | 16.98 | 0.027 |
| -10 | 20 | 0.05801 | 0.05140 | 100.00 | 8.91 | 4.199 |
| -10 | 30 | 0.10026 | 0.06237 | 100.00 | 5.05 | 13.030 |
| -5 | 0 | 0.02204 | 0.00239 | 100.00 | 9.32 | -0.004 |
| -5 | 10 | 0.04324 | 0.03526 | 100.00 | 12.03 | 0.037 |
| -5 | 20 | 0.07817 | 0.05405 | 100.00 | 6.98 | 4.425 |
| -5 | 30 | 0.12998 | 0.07049 | 100.00 | 3.28 | 13.269 |
| 0 | 0 | 0.03016 | 0.01342 | 100.00 | 16.98 | -0.006 |
| 0 | 10 | 0.05427 | 0.04843 | 100.00 | 8.91 | 0.048 |
| 0 | 20 | 0.09477 | 0.05750 | 100.00 | 5.05 | 4.589 |
| 0 | 30 | 0.16238 | 0.08262 | 100.00 | 2.81 | 13.308 |

逐条件的种子离散度、对照系统、固定校准后的检测与实测虚警，以及无干扰指标可在源表核对。The source also provides dispersion at each condition and measurements for the comparison systems. [逐条件源数据 / Condition-level source](https://github.com/Hxin0203/ISRJ_2/blob/7c8b401bcd50d2e17885c9b57a2e5d89b4401e00/reports/Hybrid_condition_benchmark_20261127/CONDITION_METRICS.csv)

## S6　12 组同预算对照的逐项配对差 / Paired contrasts by comparison group

每行报告 Hybrid 减对照的开发集差值，95% 区间按物理场景配对，同一场景的重复观测一起抽取。虚警差以百分点表示。CorrectionNet-Ctrl 是复训对照。四项指标的区间分别计算，不表示对全部 48 项提供 95% 联合覆盖率。

Each row gives Hybrid minus comparator on the development set. The 95% intervals resample physical scenes jointly across methods and repeated observations. False-alarm differences are in percentage points. CorrectionNet-Ctrl is a retrained control. Intervals are marginal and have no multiplicity adjustment.

| Comparator | Outcome | Difference | 95% interval |
|---|---|---:|---:|
| CorrectionNet | $E_U$ | -0.0170396 | [-0.0213937, -0.0129996] |
| CorrectionNet | $E_0$ | -0.000107707 | [-0.000109877, -0.000105597] |
| CorrectionNet | SJRIF (dB) | 0.825454 | [0.666825, 0.988988] |
| CorrectionNet | FA (pp) | -9.67014 | [-11.7973, -7.62153] |
| CorrectionNet-Ctrl | $E_U$ | -0.0171466 | [-0.0214958, -0.0130899] |
| CorrectionNet-Ctrl | $E_0$ | -0.00010881 | [-0.000111217, -0.000106557] |
| CorrectionNet-Ctrl | SJRIF (dB) | 0.814348 | [0.656725, 0.97924] |
| CorrectionNet-Ctrl | FA (pp) | -9.58333 | [-11.6753, -7.53451] |
| CorrectionNet-Tail | $E_U$ | -0.015357 | [-0.0195124, -0.0113756] |
| CorrectionNet-Tail | $E_0$ | -0.000110649 | [-0.000113091, -0.000108371] |
| CorrectionNet-Tail | SJRIF (dB) | 0.722077 | [0.575623, 0.87732] |
| CorrectionNet-Tail | FA (pp) | -8.88889 | [-10.8856, -6.95312] |
| CN-NoDechirp | $E_U$ | -0.0080218 | [-0.0113492, -0.00469051] |
| CN-NoDechirp | $E_0$ | -0.000105417 | [-0.000106957, -0.000103767] |
| CN-NoDechirp | SJRIF (dB) | 0.430235 | [0.318111, 0.549796] |
| CN-NoDechirp | FA (pp) | -5.19965 | [-6.90972, -3.61111] |
| CN-NoRMS | $E_U$ | -0.0165224 | [-0.0208823, -0.0122246] |
| CN-NoRMS | $E_0$ | -2.98436e-05 | [-4.2159e-05, -2.00288e-05] |
| CN-NoRMS | SJRIF (dB) | 0.7874 | [0.621285, 0.954296] |
| CN-NoRMS | FA (pp) | -8.93229 | [-11.0503, -6.92665] |
| CN-NoPC | $E_U$ | -0.0198047 | [-0.0244382, -0.0155204] |
| CN-NoPC | $E_0$ | -0.000111276 | [-0.000113146, -0.000109398] |
| CN-NoPC | SJRIF (dB) | 0.905896 | [0.738289, 1.07971] |
| CN-NoPC | FA (pp) | -10.8854 | [-13.0905, -8.71528] |
| CN-NoDamage | $E_U$ | -0.00617354 | [-0.00990572, -0.00233208] |
| CN-NoDamage | $E_0$ | -0.000278434 | [-0.000312803, -0.000252372] |
| CN-NoDamage | SJRIF (dB) | 0.266697 | [0.160573, 0.369417] |
| CN-NoDamage | FA (pp) | -3.46354 | [-5.13889, -1.88368] |
| UNet | $E_U$ | -0.0116628 | [-0.0151001, -0.00810176] |
| UNet | $E_0$ | -5.83645e-05 | [-5.97721e-05, -5.68421e-05] |
| UNet | SJRIF (dB) | 0.521545 | [0.400804, 0.649252] |
| UNet | FA (pp) | -5.46007 | [-7.13542, -3.84549] |
| UNet-Tail | $E_U$ | -0.0107928 | [-0.0142123, -0.00730025] |
| UNet-Tail | $E_0$ | -6.78747e-05 | [-6.95875e-05, -6.61624e-05] |
| UNet-Tail | SJRIF (dB) | 0.45649 | [0.342042, 0.577976] |
| UNet-Tail | FA (pp) | -4.98264 | [-6.64931, -3.3852] |
| UNet-NoiseNorm | $E_U$ | -0.0227806 | [-0.0298491, -0.016767] |
| UNet-NoiseNorm | $E_0$ | -0.000120172 | [-0.00012227, -0.000118174] |
| UNet-NoiseNorm | SJRIF (dB) | 0.782065 | [0.63783, 0.933729] |
| UNet-NoiseNorm | FA (pp) | -8.02083 | [-9.95681, -6.16319] |
| UNet-Freq | $E_U$ | -0.056846 | [-0.0664607, -0.0478378] |
| UNet-Freq | $E_0$ | -0.000208655 | [-0.000210334, -0.000206947] |
| UNet-Freq | SJRIF (dB) | 1.97093 | [1.69402, 2.25995] |
| UNet-Freq | FA (pp) | -9.93056 | [-12.2569, -7.80382] |
| UNet-Dilation | $E_U$ | -0.0142183 | [-0.0182398, -0.0103038] |
| UNet-Dilation | $E_0$ | -5.72948e-05 | [-5.86299e-05, -5.57961e-05] |
| UNet-Dilation | SJRIF (dB) | 0.549733 | [0.427676, 0.678966] |
| UNet-Dilation | FA (pp) | -5.80729 | [-7.53472, -4.11458] |
