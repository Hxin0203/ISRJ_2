# ReCoVP-Hybrid 补充材料 / Supplementary material

## S1　五个原评测实例与八个筛选实例 / Training instances and checkpoint selection

主文表3保留原五种子（17、29、41、53、67）在256个开发场景和另2,048个评价场景上的既定分析。下表使用全部八个第256轮检查点，检测列来自256个开发场景、独立标定的5%整帧虚警目标。开发集按检测率降序排序，随后依次以目标损伤、恢复误差和种子编号升序破同分。八个种子各计一次，SD 是种子间样本标准差。种子67位列第一，但其波形误差并非最小。种子17是配对消融的参照。种子109的原始预检文件缺失，检查点身份经已记录的精确哈希恢复核对。

Main-text Table 3 retains the original five-instance evaluation. Table S1 uses all eight epoch-256 checkpoints on the development set at a 5% calibration target. The predeclared ranking used detection first, then distortion, restoration error and seed number to break ties. SD describes variation across training instances. Selection and performance measurement on these same development scenes do not constitute independent confirmation. Seed 109 used a documented exact-hash recovery check for its missing original preflight record.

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

The top five were 67, 97, 53, 41 and 109. The selected-instance grid uses seed 67. Main-text Table 3 keeps its original membership, and seed 17 provides the paired ablation reference. [八实例源表 / Source table](https://github.com/Hxin0203/ISRJ_2/blob/07c74f82d44bee32e1d0ee961a81bdfeed99f5d9/reports/Original_paper_replication_256/SEED_RANKING.csv)

## S2　背景功率与波形改动 / Background power and samplewise fidelity

四个方法在四个已完成的专题条件上复用同一批16个物理场景。每种方法、每个条件都重新检查了场景ID集合、完成回执、模型绑定、输入和恢复输出。三种转发变体中的纯噪声输入完全一致，同一方法的三份输出也在数值容差内一致。因此每个场景只取第一份噪声观测。设各物理场景的纯噪声输入为 $x_i$、输出为 $z_i$，两列分别计算

$$R_{\mathrm{pow}}=\frac{\sum_i\|z_i\|_F^2}{\sum_i\|x_i\|_F^2},\qquad E_{\epsilon,\mathrm{pool}}=\frac{\sum_i\|z_i-x_i\|_F^2}{\sum_i\|x_i\|_F^2}.$$

Table S2 compares the output-to-input power ratio with the energy of the samplewise change. We summed energy across all pulses and samples before dividing. The three copies of the noise-only state contributed once per physical scene. All four nominal conditions gave the displayed values at the precision shown. Repeated scales are not independent replications. The pooled ratio here and the mean of record-level ratios in main-text Table 3 have different weights.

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

**条件求解。** 对一个给定的局部字典和正定正则，系数解唯一。写 $A=B\Lambda^{-1/2}$，拟合算子即为 $A(A^HA+I)^{-1}A^H$。对 $A$ 作奇异值分解，每个非零奇异方向的增益都小于1，字典以外的分量不进入该次拟合。这个结论以字典固定为前提。加入目标后再选字典，背景也可能经历不同的算子。正文式（6）保留了这一差分项。

With the dictionary fixed, each nonzero singular direction has gain below one, and components outside its span contribute nothing to the fit. The positive penalty gives a unique coefficient estimate. Adding a target can change the dictionary itself, which accounts for the extra difference term in main-text (6). Uniqueness of the fit leaves the physical origin of an individual coefficient ambiguous.

**目标响应。** 公共复增益 $g=a\exp(\mathrm j\varphi)$ 的误差满足 $|g-1|^2=(a-1)^2+2a(1-\cos\varphi)$。正交形状误差再单独计入 $D_S$。因此在幅度接近1的情况下，公共相位或形状仍可能发生偏移。先计算每条记录的复增益和正交残差，再平均两项。

A gain of unit magnitude can still carry a phase error. We calculated the complex-gain error and the orthogonal shape error for each record before averaging. Squaring a mean amplitude would discard both the phase term and variation across records.

**表 S3 / Table S3. 同一评价集上的误差分解 / Error decomposition on the same 2,048 evaluation scenes.**

| 输出 / Output | 复增益误差 / Gain error | 形状误差 / Shape error | 和 / Sum |
| --- | --- | --- | --- |
| 第一阶段 / Stage 1 | 0.00051 | 0.14030 | 0.14081 |
| 最终输出 / Final | 0.00958 | 0.04845 | 0.05803 |

阶段间对照使用同一组已训练权重。增益和形状在每条记录上分解，因此两列均值可相加。开发集的256个场景另计，见正文表1。

Both outputs came from the same jointly trained checkpoints. On the 2,048 evaluation scenes, the increase in gain error was smaller than the decrease in orthogonal distortion. Their sum decreased. Main-text Table 1 uses a separate set of 256 development scenes. [五实例评价 / Five-instance evaluation](https://github.com/Hxin0203/ISRJ_2/blob/cf01f5b2b225bc6fecbd9c6cd55e650daa010c30/reports/Hybrid_5seed_20261127/ANALYSIS.json)

**图约束。** 对具有非负对称边权 $w_{kl}$ 的无向图，普通图拉普拉斯 $L=D-W$ 满足 $z^H Lz=\tfrac12\sum_{k,l}w_{kl}|z_k-z_l|^2$。$z$ 表示图项实际约束的系数坐标，实验对原子范数另作了尺度变换。较大的权重偏好相邻系数接近，即便两个原子的波形相似，也还需要证据支持其系数的幅相关系。该项与主模型逐候选的正则具有不同含义。置换与对角对照分别检验连边对应关系和耦合，原模型则检验加入该先验的净效应。

在冻结的种子17检查点上，强图相对置换图降低了平均恢复误差，相对无图主模型却提高了误差。两组比较共同说明连边方式会影响结果，但本次筛查未支持在主模型中加入这一相似性约束。

A graph with nonnegative symmetric weights penalizes differences between connected coefficients. A large weight therefore assumes that two coefficients should be close in both magnitude and phase. Similar waveforms alone do not establish that relation. For the frozen seed-17 screen, the strong graph reduced mean $E_U$ by 0.007472 relative to the permuted graph (paired 95% interval −0.009295 to −0.005715) but increased it by 0.090604 relative to the uncoupled model (0.077568 to 0.104469). Four registered conditions shared 128 physical scenes, resampled jointly 10,000 times. The screen tested ordinary similarity edges. Physical common origin and phase-aware coupling remain separate hypotheses.

[图约束配对差值 / Graph-screen paired comparisons](https://github.com/Hxin0203/ISRJ_2/blob/338c09d867cc9267b3291216718feb10692add5e/reports/RECoVP_graph_extension_20261127/PAIRED_BOOTSTRAP.csv)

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
