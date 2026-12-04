# 结果段落：独立门限校准与检测

在独立的 1,024 个物理场景上分别为各模型拟合门限，随后在另外 2,048 个物理场景上评价。以 1% 为校准目标时，ReCoVP-Hybrid（seed 97，第 512 轮）的检测概率为 58.97%，实测受扰帧虚警率为 1.11%；冻结的 RSDR-Net 分别为 73.50% 和 0.93%。在更严格的工作点，较早的 RSDR-Net 仍保有明显的检测优势。以 5% 为校准目标时，两者的检测概率分别为 88.54% 和 88.72%，实测帧虚警率为 5.06% 和 5.09%。相比之下，同一 5% 校准目标下的 U-Net（seed 17）检测率为 76.37%，实际帧虚警率为 4.44%。因此，检测率差值须与门限在评价集上实际产生的虚警同时解释。

Thresholds were fitted separately for each model on 1,024 physical scenes and evaluated on a separate set of 2,048 scenes. At a 1% calibration target, ReCoVP-Hybrid (seed 97, epoch 512) detected 58.97% of target-present frames at a measured jammed-frame false-alarm rate of 1.11%. Frozen RSDR-Net detected 73.50% at 0.93%. The earlier model thus retained a detection advantage at the stricter operating point. At the 5% calibration target, detection was 88.54% for Hybrid and 88.72% for RSDR-Net, with measured false-alarm rates of 5.06% and 5.09%, respectively. Plain U-Net (seed 17) detected 76.37% at 4.44% measured false alarms under the same calibration target. These contrasts therefore describe achieved operating points rather than differences at exactly matched empirical false-alarm rates.

逐物理父场景计算 Hybrid 减 RSDR-Net 的检测差后，1% 校准目标下的差为 −14.53 个百分点（95% 配对 bootstrap 区间：−15.85 至 −13.35）；5% 目标下为 −0.18 个百分点（−0.55 至 +0.23）。后一区间包含零。由于没有预设等效性界限，该结果仅说明在这一批场景上未分辨出检测差异。在 5% 目标下，相对 U-Net 的检测优势为 12.17 个百分点（10.95 至 13.36），实测帧虚警也增加了 0.62 个百分点（0.05 至 1.17）。区间对物理父场景联合重采样，保留场景内的三种机制，以固定权重和已校准门限为条件。

The paired Hybrid-minus-RSDR-Net detection difference was −14.53 percentage points at the 1% calibration target (95% paired bootstrap interval, −15.85 to −13.35) and −0.18 points at the 5% target (−0.55 to +0.23). The latter interval includes zero; no equivalence margin was specified. Against U-Net at the 5% target, Hybrid gained 12.17 points in detection (10.95 to 13.36), with an increase of 0.62 points in measured frame false alarms (0.05 to 1.17). Intervals resampled physical scenes jointly across the three interference families, conditional on the fitted thresholds and trained weights.

![独立评价工作点：检测率差值与实际帧虚警率差值，区间按物理场景配对。](figures/independent_paired.png)

[四档工作点与主模型完整结果](../../reports/mainline97_replay_20261203/CLOSEOUT.md) · [逐对照配对区间 CSV](../../reports/mainline97_replay_20261203/INDEPENDENT_PAIRED_CI.csv)。
