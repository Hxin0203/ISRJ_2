# 数值溯源 / Provenance

正式主端点为 ReCoVP-Hybrid，seed 97，第 512 轮。服务器 B 的完成回执、主表和编辑摘录使用同一个 SHA-256；没有重训或重选。输入来源的路径相对于第二篇论文仓库。

| 身份 / receipt | SHA-256 |
| --- | --- |
| 冻结主权重 | `432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed` |
| 选种记录 | `ab1e56f317b6916a1d33ccb7bae0c65291a624630fa62f3d8a52e047563b2020` |
| 核心评价回执 | `e6e3b24dec86cdc9bfe033a9b3e0f853b796c04dad74c8d5d72b848588bcf22f` |
| 诊断回执 | `a10fb1fc9cf1f5273378f8a8a39e5c277f5ce75fed5ba3dd5164f51bf6c6ef8e` |
| 服务器核心逐指标汇总 | `a35502e26d9ee0227b8c60154cc6fca126b44285e60e1b83e5618a94ddb3d98c` |
| 校准数据标识 | `5ae29b5af490c5145bfda3c936fa7bfa5cf83331433cae63e1679fd3a3cd525f` |
| 评价数据标识 | `3da7c3b28afb35bedbd9eea4ad1d4bb792089a216472d0930e999128914f15f2` |

| 本地来源 | SHA-256 |
| --- | --- |
| `reports/mainline97_replay_20261203/FINAL_512_TABLES.json` | `f5528e01eb61c01476ac8321795a272716a002bea8d34fff257b0ad745d23db3` |
| `reports/mainline97_replay_20261203/CLOSEOUT_AUDIT.json` | `862da7a59472de9329425d42394371d11cc740a489b6bb2647c209f97db8e9de` |
| `reports/mainline97_replay_20261203/DELIVERY_AUDIT.json` | `39d197e1f8af6f36ea03db85528a189518cdd61db2c26be95666919d72ee0297` |
| `reports/mainline97_replay_20261203/SERVER_SNAPSHOT.json` | `ffc68de41839b161adb692b9ad699c1ecf153a5e0ff9aaa946927e3fe74c0555` |
| `manuscript/PRIMARY_ENDPOINT.json` | `c4c0e0b8c9984582ea0e07190b9f74f73a78a1fda3612134957fa4107b324ed4` |
| `manuscript/v14_seed97_512/tables/EDITORIAL_AGGREGATES.json` | `f43c44f8254b438a46405f8f0d9fa20f763f3369171c559b19f1cec3da039db7` |
| `reports/mainline97_replay_20261203/FRESH_CONDITIONS_512.csv` | `1d5349eeffd924c036b2c922d0163441cf06be1da9ede8b6bb5d9a6444cc0134` |
| `reports/mainline97_replay_20261203/FIGURE_SOURCE_ISRRJ.csv` | `2ca3688b029138fd6ff49a04be5c2d9e4e78c77e001db39354353f7d2880d3f6` |
| `reports/mainline97_replay_20261203/INDEPENDENT_PAIRED_CI.csv` | `77c0c330ccba102e8b3f4df2e22916c76bd37d704932727c9a7af0b32c709a4e` |
| `reports/Hybrid512_final_comparison_20261203/DEV_AGGREGATES.csv` | `43d68048e6b53a901de31cb9e01084671c8bba1d7d4b5195cb9dbba5fdbd3ebc` |
| `reports/Hybrid512_final_comparison_20261203/DEV_ENDPOINTS.csv` | `6ac18bd138f534f0a736f2c516ec3aa6a62f6212f2985f05eaa5787bd358ddb5` |
| `reports/Hybrid512_final_comparison_20261203/DEV_PAIRED.csv` | `ff887c50eee5d0cfea88fc09b1952e7f11f0a4a165becf01b63132d7d84b5b19` |
| `reports/Hybrid512_final_comparison_20261203/MAIN_PAIRED.csv` | `25a01c35ce9efd7cef8278e956b8650c8eac4a5168f4c7c6c1b81b880d81ce7c` |
| `manuscript/final_delivery_20261203/esm_csv/S10_ablation_effects.csv` | `933cc822b5f255f2d655a93785cb88caae9fa4bf9edb43651bcf79b119f75b3b` |

| 论文位置（精简／完整） | 原记录或核对方法 |
| --- | --- |
| 表 1／3：协议及分母 | 主表 145、密集 150、宽度 55 和 1,450、专题 4，共 1,804 个协议内条件；不同协议不共用一个统计分母。 |
| 表 2／5、完整表 7；图 4、6–8 | 六方法主表逐格表、分层表、主模型密集网格；同门限和按 5% 校准后迁移到主表的读数分列。 |
| 表 3／6；图 9 | 独立工作点表及 32 行配对区间；基于 2,048 个共同父场景，不是主网格。 |
| 图 3、S1、S2 和完整表 4 | 四组专题每组 16 个场景的四类读数；单例按登记的排序选取；零填充不增加独立多普勒样本。 |
| 图 5 | 固定能量口径 55 格；不能与支撑区口径 1,450 格直接拼接。 |
| 表 4／8 | 原 576 项区间逐字段复制；只有配对 seed 17／256。 |
| 完整表 9；跨轮数表述 | DEV_ENDPOINTS、DEV_AGGREGATES、DEV_PAIRED；八个训练实例，不是六个。 |
| 表 5／10 | FINAL_512_TABLES.same_device_latency，报告八脉冲，完整计时见 LATENCY。 |
| 阶段误差 | FINAL_512_TABLES.stage1_diagnostics / final_stage_diagnostics；DEV 上逐场景变化来自 EDITORIAL_AGGREGATES.stage_distribution。 |

完整回放有 32 项完成回执。相同端点前后两次回放的 57,648 项工况指标均值逐项相同；此核对不表示独立获取了新的场景，也不要求所有原始文件逐字节相同。
