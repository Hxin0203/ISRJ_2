# Gate 1 | 本机补充实验

本批评测使用本机 RTX 4060。后续训练等待用户确认。

| 工作包 | 状态 | 回执 |
|---|---|---|
| WP-00 | COMPLETED_VERIFIED | `WP00_protocol/DONE.json` |
| WP-23 | PARTIAL_VERIFIED | `WP23_profiling/PARTIAL.json` |
| WP-01 | COMPLETED_VERIFIED | `WP01_roc_contrast/DONE.json` |
| WP-02 | PARTIAL_VERIFIED | `WP02_theory/PARTIAL.json` |
| WP-03 | PARTIAL_VERIFIED | `WP03_equivariance/PARTIAL.json` |
| WP-04 | PARTIAL_VERIFIED | `WP04_delay_match/PARTIAL.json` |
| WP-05 | PARTIAL_VERIFIED | `WP05_interpretability/PARTIAL.json` |
| WP-06 | PARTIAL_VERIFIED | `WP06_noise_cfar/PARTIAL.json` |
| WP-07 | PARTIAL_VERIFIED | `WP07_param_est/PARTIAL.json` |
| WP-08 | PARTIAL_VERIFIED | `WP08_tw_k_sweep/PARTIAL.json` |
| WP-09 | COMPLETED_VERIFIED | `WP09_pos_snr_e0/DONE.json` |
| WP-17 | DEFERRED_FOR_USER | `WP17_repairing_cpi/DEFERRED.json` |
| WP-18 | PARTIAL_VERIFIED | `WP18_multitarget/PARTIAL.json` |
| WP-19 | PARTIAL_VERIFIED | `WP19_receiver_impairments/PARTIAL.json` |
| WP-20 | COMPLETED_VERIFIED | `WP20_clutter/DONE.json` |
| WP-12A | COMPLETED_VERIFIED | `WP12A_hybrid_8seed_eval/DONE.json` |
| WP-02C | COMPLETED_VERIFIED | `WP02C_condition_strata/DONE.json` |
| WP-06C | PARTIAL_VERIFIED | `WP06C_tail_calibration/PARTIAL.json` |
| WP-23C | PARTIAL_VERIFIED | `WP23C_module_profile/PARTIAL.json` |

## WP-23

B1 的 FP64 前向相对误差为 3.29e-15，端到端最大参数梯度相对误差为 3.08e-05。
本机 256 条记录的实测加速比为 1.118×。完整 1,536 条记录的轮次耗时按测量值外推。
Wave 2–4 含多种网络和不同预算，Hybrid 的单次基准无法给出各训练组合的精确总时长。

## WP-08

冻结 DEV256 的 K=16 帧虚警率为 6.38%，K=64 时为 6.12%。
本机缺少已冻结的切片宽度组件。DEV256 使用原始混合工况，因此这两项读数不能回答 0.10 μs 专题。

## WP-09

seed 97 的正 SNR 网格均值中，第一阶段 E10 为 0.61854，第二阶段单独贡献为 0.00272362，交叉项为 0.00295036，总 E10 为 0.624214。
按历史正 SNR 主表协议，seed 97 的本机合并 E0 为 0.128468。其中第一阶段为 0.12093，第二阶段单独贡献为 0.00159526，交叉项为 0.00594244。

## WP-17

欺骗干扰变体的复现子项已延期，本轮无对应实测读数。
