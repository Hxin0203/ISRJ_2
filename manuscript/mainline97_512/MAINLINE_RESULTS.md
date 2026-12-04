# 结果与讨论：seed 97／512 轮主线模型

在共同名义门限的 145 格主表上，ReCoVP-Hybrid 的检测率为 88.13%，与普通 U-Net（87.84%）相近；两者在受扰无目标帧上的实测虚警率分别为 7.48% 和 13.79%。Hybrid 的整体恢复误差由 U-Net 的 0.16846 降至 0.13750，但它对无干扰输入的改动较大（0.04874 对 0.04471）。按条件拆分后，Hybrid 的检测率在极端 SNR 组为 32.14%，在普通组为 99.69%，对应帧虚警率为 8.23% 和 8.14%。因此，该端点在固定门限下最清楚的优势是受扰背景虚警较少；网格总体检测率不能代表极端条件的表现。

同一批 2,048 个独立评价场景还揭示了波形变化的来源。精修使目标增量的正交形状误差从 0.14367 降至 0.04486，同时使公共复增益误差从 0.00053 升至 0.00770。两项之和从 0.14421 降至 0.05257。精修改善了无法由单个复增益解释的形状失真，但没有消除目标幅度与相位的共同偏差。服务器 B 上，以同一块 RTX 5060 Ti 轮流测量八脉冲完整前向，Hybrid、U-Net-Tail 和 RSDR-Net 的中位耗时分别为 28.47、2.42 和 31.46 ms。Hybrid 与卷积对照的参数量接近，并不意味着前向计算代价相同。

On the 145-setting grid at the common nominal threshold, ReCoVP-Hybrid detected 88.13% of target-present frames, compared with 87.84% for plain U-Net. Their measured false-alarm rates on jammed target-absent frames were 7.48% and 13.79%, respectively. Hybrid had lower whole-waveform error (0.13750 versus 0.16846) but modified interference-free inputs more (0.04874 versus 0.04471). Hybrid detection was 32.14% at extreme SNR and 99.69% at ordinary SNR; the corresponding frame false-alarm rates were 8.23% and 8.14%. The clearest gain at this threshold was the reduction in jammed-frame false alarms. The overall detection rate obscures the weaker performance at extreme SNR.

On the separate 2,048-scene evaluation set, refinement reduced the orthogonal shape error of the target increment from 0.14367 to 0.04486, while common complex-gain error increased from 0.00053 to 0.00770. The sum fell from 0.14421 to 0.05257. Refinement thus reduced the part of the distortion that a single complex gain cannot explain, at the cost of greater common amplitude and phase distortion. Timed in rotating order on the same RTX 5060 Ti, eight-pulse restoration took a median of 28.47 ms for Hybrid, 2.42 ms for U-Net-Tail and 31.46 ms for RSDR-Net. Similar parameter counts for the two compact networks did not translate into similar execution times.

[独立校准与配对区间](INDEPENDENT_RESULTS.md) · [最终结果与统计单位](../../reports/mainline97_replay_20261203/CLOSEOUT.md) · [重复转发检测图（PDF）](figures/ISRRJ_detection.pdf) · [恢复误差图（PDF）](figures/ISRRJ_restoration.pdf)。
