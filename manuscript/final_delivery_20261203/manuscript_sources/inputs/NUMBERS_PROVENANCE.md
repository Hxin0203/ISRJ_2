# 数值来源与复算口径

| 来源 | 正文位置 | 字段及计算 |
| --- | --- | --- |
| A + B | 主表，图 4、6，S2 | stage=main → method → SNR group → arithmetic mean across conditions and families. Verified against comparisons.main to within 1e−9. |
| A | 密集网格，S2 | stage=grid, 450 family–condition rows, 512 parents per row. Extreme/ordinary shown separately. |
| B | 图 8，S7，去保护项结论 | ablations → variant → effects → groups → metric. Contrast is variant minus full. Withheld family indexes both the estimate and the matching two CI bounds. |
| C | 图 3、7，表 3，S4–S6 | equal_pfa → method → curves / diagnostics. Shape and gain use seed_means.mean. The values sum before rounding. |
| C | 无干扰命中率、虚警率和相参性 | dev_aggregate → main__… → seed_means.mean. Output and increment readings use DEV256. |
| C + D | 图 5，表 A1，实例 67 的噪声改动 | PREVIOUS_DEV_SEED_DETAILS: u_nmse / damage / pd / frame_pfa_jammer from DEV, eqset_e0 from separate evaluation. Between-run SD uses n−1. |
| C + H | RSDR-Net | strict_contrast is Hybrid minus RSDR on the 1% target, 2,048 evaluation parents. H supplies fixed-DEV paired differences and intervals. |
| E + J | 48 格工况，表 A2 | metric=damage. Parent intervals and training-seed SD represent different populations. 128 physical parents. |
| F | 表 4，S5 | Supplement.md, Table S2. Exact displayed values retained. 16 physical parents, pooled ratios for noise-only input. |
| G | 表 5，数学命题及数值等变性 | v11 §§3.5, 3.8, 5.2, 5.9, 5.12 and Table 15. Timing values are extraction from the archived manuscript table; no new timing trial. |
| I | 探索性图比较 | PAIRED_BOOTSTRAP: variant=graph_strong, condition=macro_mean, metric=u_nmse. Compare both original and permuted references. |
| B + J + K | 协议规模和完成回执 | Physical and logical counts belong to the named protocol. 145/150/55/1450 refer to different grids. Eight pulses and intra-pulse sample length from G. |

## 冻结输入

| ID | 项目相对路径 | SHA-256 |
| --- | --- | --- |
| A | &#96;evidence/outputs/current_results_20261201/CONDITIONS.csv&#96; | 24c61af82244dd2bf5b38ae200a460dc260545a80440df6d2448a2b453c3f689 |
| B | &#96;evidence/outputs/core_closeout_20261202/SNAPSHOT.json&#96; | 744d975b42dd83dff1fc7c098f1bd90d629b0ebe845a1ea29ec4325be99b0a24 |
| C | &#96;reports/Hybrid_5seed_20261127/ANALYSIS.json&#96; | a53d863560fabf66d905f3660063c7edc938cf8a11c33b2015db6c10d7fb8aba |
| D | &#96;reports/Hybrid_condition_benchmark_20261127/PREVIOUS_DEV_SEED_DETAILS.csv&#96; | 5ac6614b7f41fc09b84fc5ec0a9017c6b02180d6d0eef45ea4fd8fd30251c36f |
| E | &#96;reports/Hybrid_condition_benchmark_20261127/REGIME_SUMMARY.csv&#96; | 555292503da200177ae2386509328345d02b11858bf991d5fff0904823d3ed7a |
| F | &#96;manuscript/recovp_editorial_review_v11/Supplement.md&#96; | 78af97ed5cb428d05d7cbca36033a916aa1384a10b58853edd465a53a9187ce4 |
| G | &#96;manuscript/recovp_editorial_review_v11/ReCoVP_Hybrid_完整原稿_修订.md&#96; | d5d6159165eaef31d0fb12547a73b0d443184319602f3044ed4337c3a5fdd886 |
| H | &#96;reports/Hybrid_5seed_20261127/dev_comparisons.csv&#96; | 4020f1278bf743cf90e56909173adc6cd7442158792b4a1ac07a7fcfcd91e5c6 |
| I | &#96;reports/RECoVP_graph_extension_20261127/PAIRED_BOOTSTRAP.csv&#96; | baab27f61be46b4d1af6e063630fff28a6fba21799dd596ab9ab94fe8aae0110 |
| J | &#96;reports/Hybrid_condition_benchmark_20261127/REPORT.md&#96; | 72cb1de1b09e6546749d24c820c20b035125cccce71bb2b55458e48b99e22379 |
| K | &#96;reports/Hybrid_core_closeout_20261202.md&#96; | 6ab59a043dc731f4cbb6807550da0c44c376de52620302a61cc930627dd774cb |

正文四舍五入仅在显示时进行。同一次观测的物理场景、工况记录、模型实例各有单独分母。聚合结果见 [PAPER2_VERIFIED_DATA.json](PAPER2_VERIFIED_DATA.json)。图和数表中对小数、百分比与百分点各自换算。运行 build_evidence.py 可从项目内证据重新计算。
