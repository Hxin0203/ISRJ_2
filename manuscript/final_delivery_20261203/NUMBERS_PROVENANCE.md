# 数值来源与复核口径

| 位置 | 证据与分母 |
| --- | --- |
| 图 3、S1、S2、四组相参统计 | S13；每组 16 个物理场景，图中按 SJRIF 排序选第 9 个，来源 SHA 随表保存。 |
| 图 4 | S12；ISRRJ，150 个唯一强度组合，每次 512 个父场景，两个面板共用部分坐标。 |
| 图 5、扩展宽度 | S14、S15；55 格按能量 JSR，1450 格按支撑区 JSR。 |
| 表 2、图 6、7、S3–S6 | A 与 B；全表六方法、三机制、145 格，每格 256 个父场景；dB 先按记录计算。 |
| 表 3、4、图 8(a) | B 与 S10；seed 17，各区间取原配对父场景 bootstrap 端点。 |
| 图 8(b)、阶段分解 | C；1,024 校准、2,048 评价；先按场景再按训练实例平均。 |
| 图 S7 | WP6/FIG6_INPUT.npz；先对五实例平均，256 物理父场景的经验分布。 |
| DEV 对照、48 格、零输入、耗时 | C、D、E、F、G、H、I、J；耗时来自 v11 表 15 的同机计时记录。 |

宽度汇总源 `sparse_v2/CORE_METRICS.csv` 的 SHA-256 为 `d32b76e19d0bf3264d16bd7bf9677e9d13b941e50c264bff1a32300a83b72f9f`。阶段分布源 SHA-256 为 `5ccacb1538bf6324c84fa2b249b1f91ecd7126f26e6bca4aa522d7b9ddaa1cbe`。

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
