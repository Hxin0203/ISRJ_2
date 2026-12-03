# 结果段落：独立门限校准与检测

在独立的 1,024 个物理场景上分别为各模型拟合门限，随后在另外 2,048 个物理场景上评价。以 1% 为校准目标时，ReCoVP-Hybrid（seed 97，第 512 轮）的检测概率为 58.97%，实测受扰帧虚警率为 1.11%；冻结的 RSDR-Net 分别为 73.50% 和 0.93%。在更严格的工作点，较早的 RSDR-Net 仍保有明显的检测优势。以 5% 为校准目标时，两者的检测概率分别为 88.54% 和 88.72%，实测帧虚警率为 5.06% 和 5.09%。相比之下，同一 5% 校准目标下的 U-Net（seed 17）检测率为 76.37%，实际帧虚警率为 4.44%。因此，检测率差值须与门限在评价集上实际产生的虚警同时解释。

Thresholds were fitted separately for each model on 1,024 physical scenes and evaluated on a separate set of 2,048 scenes. At a 1% calibration target, ReCoVP-Hybrid (seed 97, epoch 512) detected 58.97% of target-present frames at a measured jammed-frame false-alarm rate of 1.11%. Frozen RSDR-Net detected 73.50% at 0.93%. The earlier model thus retained a detection advantage at the stricter operating point. At the 5% calibration target, detection was 88.54% for Hybrid and 88.72% for RSDR-Net, with measured false-alarm rates of 5.06% and 5.09%, respectively. Plain U-Net (seed 17) detected 76.37% at 4.44% measured false alarms under the same calibration target. These contrasts therefore describe achieved operating points rather than differences at exactly matched empirical false-alarm rates.

[四档工作点、协议与证据 SHA](../../reports/mainline97_replay_20261203/STATUS.md)。
