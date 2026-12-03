from __future__ import annotations

import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = Path(r"G:\Files\Markdown\ISRJ_2\草稿\论文终稿_v12_20261203")
REPO_OUT = ROOT / "manuscript" / "final_delivery_20261203"
V2 = ROOT / "manuscript" / "recovp_draft_v2_20261126"
CURRENT = HERE


ABSTRACT_ZH = """## 摘要

间歇采样转发干扰与目标回波共享由发射波形继承的局部结构。抑制干扰时，处理器可能同时改变目标的幅度、相位和波形形状。本文提出 ReCoVP-Hybrid，一种将正则化变量投影与复值残差精修结合的两阶段波形恢复模型。第一阶段从观测中选取局部时延 LFM 原子并解析估计复系数，第二阶段以初步恢复和已移除分量为条件补偿有限字典的表示残差。训练采用共享目标、干扰和噪声的四状态构造，联合约束波形恢复、脉冲压缩、目标增量和残余尾峰。评价中保留同一干扰与噪声实现，通过目标增量将响应误差分解为公共复增益和正交形状两部分，并同时报告无干扰输入保持和检测工作点。结果表明，精修主要降低正交形状误差，同时增加公共复增益偏差。与参数量相近的 U-Net 相比，Hybrid 在固定名义门限下的总体检测率接近，但受扰帧虚警更低。独立阈值校准显示，冻结的前期 RSDR-Net 在严格低虚警工作点仍保持更高检测率。"""


ABSTRACT_EN = """## Abstract

Interrupted-sampling repeater jamming and the target echo share local structure inherited from the transmitted waveform. Jammer suppression can therefore alter the amplitude, phase and shape of the target response. We propose ReCoVP-Hybrid, a two-stage restorer that combines regularized variable projection with complex-valued residual refinement. The first stage selects local delayed-LFM atoms from the observation and solves their complex coefficients analytically. The second stage uses the preliminary restoration and the removed component to compensate the residual left by the finite dictionary. Training uses four states that share the target, jammer and noise and jointly constrains waveform error, pulse-compression response, target increments and residual tail peaks. Evaluation preserves the same interference and noise realization, decomposes the target response into common complex-gain and orthogonal shape errors, and reports interference-free modification together with detector operating points. Refinement mainly reduces orthogonal shape error while increasing common gain deviation. Compared with a parameter-matched U-Net, Hybrid has similar overall detection at the nominal threshold and fewer false alarms on jammed target-absent frames. Under independent threshold calibration, frozen RSDR-Net retains higher detection at the strict low-false-alarm operating point."""


DISCUSSION_ZH = """## 6 讨论

### 6.1 结构化估计与精修的分工

四状态分解把整体恢复误差与目标响应误差分开。精修后，正交形状误差由 0.14030 降至 0.04845，公共复增益误差由 0.00051 升至 0.00958，两项之和由 0.14081 降至 0.05803。精修主要处理有限字典留下的形状残差，同时改变了沿目标方向的幅相响应。因而，整体波形更接近参考并不意味着目标增益的每个分量都同步改善。

固定字典下的收缩性质只描述一次给定表示上的线性算子。候选时延、窗形和正则强度由当前观测决定，目标加入后这些量也可能变化。因此，命题给出的能量性质不能替代对自适应处理器的直接测量。纯噪声和无干扰目标状态提供了背景保持证据。

### 6.2 与卷积基线和 RSDR-Net 的关系

在稀疏主表中，Hybrid 与普通 U-Net 的有效参数量接近。Hybrid 的检测率为 88.12%，普通 U-Net 为 87.84%，而受扰帧虚警率分别为 7.56% 和 13.79%。这支持 Hybrid 在该固定网格上具有更干净的受扰背景，但两端点使用不同训练 seed，不能用该单行差值估计训练随机性，也不能把收益归因到单一模块。

在独立 1% 校准评价中，Hybrid 的检测率为 56.38%，实测帧虚警率为 0.96%；冻结 RSDR-Net 的对应数值为 73.50% 和 0.93%。配对检测差为 −17.12 个百分点，95% 区间为 [−18.52, −15.76]。RSDR-Net 与 Hybrid 使用不同训练数据、监督目标和训练预算，因此这项结果描述的是任务口径下的工作点差异，不是同预算重训练比较。

### 6.3 消融与未见机制

七项配对重训消融和三项留一机制实验均完成 145 格评价。普通 SNR 组中，移除目标保护项会降低受扰帧虚警率，但同时增加目标增量损伤。留出 ISDRJ 或 ISRRJ 后，虚警上升比检测率下降更明显。留出 ISCRJ 的极端 SNR 区间跨越零，现有场景证据不足以支持稳定的方向判断。区间反映同一训练实例上的物理场景采样差异，不能替代跨 seed 复现。

### 6.4 统计单位、阈值与局限性

稀疏主表包含 145 个强度组合、三种机制和每格 256 个物理父场景。密集检测网格包含 150 个条件和每格 512 个父场景。独立校准使用 1,024 个校准场景和 2,048 个评价场景。区间按物理父场景联合重采样，训练 seed 间标准差单独报告。名义单元级 CFAR 概率为 10^-6，受扰帧实测虚警率另行计算，二者不能互换。

研究仍限于单目标仿真和给定的干扰机制分布。主表和消融使用不同模型实例，历史模型使用不同训练数据和监督目标。当前证据支持结构化校正、目标增量评价和阈值分层比较，尚不足以替代实测数据、跨数据集确认或完整的同预算多模型重训。

## 7 结论

ReCoVP-Hybrid 将局部时延 LFM 结构的正则化变量投影与复值残差精修结合起来，并通过共享背景四状态训练和目标增量评价同时检验恢复质量与目标保真。固定表示下，系数子问题具有唯一解，目标增量损伤可分解为公共复增益误差和正交形状误差。256 轮实验表明，精修降低了形状残差和整体恢复误差，同时增加了公共增益偏差。参数量相近的 U-Net 在部分目标损伤指标上更有利，而 Hybrid 在固定名义门限下保持较低的受扰背景虚警。严格低虚警校准时，冻结的 RSDR-Net 仍保持更高检测率。结果表明，ISRJ 波形恢复应同时报告整段误差、目标增量、背景改动和实际检测工作点。"""


DISCUSSION_EN = """## VI. Discussion

### A. Division of work between structured estimation and refinement

The four-state analysis separates whole-waveform restoration from the target response. Orthogonal shape error decreased from 0.14030 to 0.04845, while common complex-gain error increased from 0.00051 to 0.00958. Their sum decreased from 0.14081 to 0.05803. Refinement therefore corrected shape residuals left by the finite dictionary while changing the response along the target direction. A lower whole-waveform error does not imply that every component of target gain improves.

The contraction result for a fixed dictionary describes one conditional linear operator. Candidate delays, windows and regularization weights are estimated from the observation and can change after the target is added. The fixed-representation result therefore does not replace direct measurement of the adaptive processor. The noise-only and interference-free target states provide that background evidence.

### B. Relation to convolutional baselines and RSDR-Net

Hybrid and the plain U-Net have similar effective parameter counts on the sparse main grid. Hybrid reached 88.12% detection and the U-Net 87.84%, while jammed-frame false alarms were 7.56% and 13.79%, respectively. This supports a cleaner jammed background for Hybrid on the registered grid. The endpoints use different training seeds, so this single-row contrast cannot estimate training variance or attribute the difference to one module.

On the independent 1% calibration evaluation, Hybrid reached 56.38% detection at a measured frame false-alarm rate of 0.96%, whereas frozen RSDR-Net reached 73.50% at 0.93%. The paired detection difference was −17.12 percentage points with a 95% interval of [−18.52, −15.76]. RSDR-Net and Hybrid differ in training data, supervision and budget. This is therefore a task-level operating-point comparison, not an equal-budget retraining result.

### C. Ablation and withheld-family evidence

All seven paired retraining ablations and three leave-one-family-out experiments completed the 145-condition evaluation. In the ordinary SNR stratum, removing the target-preservation term reduced jammed-frame false alarms but increased target-increment distortion. Withholding ISDRJ or ISRRJ increased false alarms more clearly than it reduced detection. The extreme-SNR interval for the ISCRJ holdout crossed zero, so the available scenes do not support a stable directional claim. These intervals describe scene sampling conditional on one trained instance and do not replace replication across seeds.

### D. Statistical units, thresholds and limitations

The sparse main grid contains 145 strength combinations, three interference families and 256 physical parents per cell. The dense detection grid contains 150 conditions and 512 parents per cell. Independent calibration uses 1,024 calibration scenes and 2,048 evaluation scenes. Confidence intervals resample physical parents jointly, while between-seed SD is reported separately. The nominal cell-level CFAR probability is 10^-6 and the measured frame-level false-alarm rate is computed independently.

The study remains limited to single-target simulations and the stated interference distribution. Main-grid and ablation results use different model instances, and historical references use different training populations and supervision. The evidence supports the mechanism, target-increment protocol and threshold-stratified comparisons, but it does not replace measured data, cross-dataset confirmation or a complete equal-budget retraining study.

## VII. Conclusion

ReCoVP-Hybrid combines regularized variable projection on local delayed-LFM atoms with complex residual refinement and shared-background target-increment evaluation. For a fixed representation the coefficient problem is uniquely solvable, and target-increment distortion decomposes into common complex-gain and orthogonal shape terms. The epoch-256 study shows that refinement reduces shape residuals and whole-waveform error while increasing common gain deviation. A parameter-matched U-Net can retain smaller target-increment distortion in some strata, whereas Hybrid produces fewer jammed-frame false alarms at the nominal threshold. At the strict low-false-alarm calibration point, frozen RSDR-Net retains higher detection. These results support a bounded conclusion: waveform restoration should be reported jointly through whole-waveform error, target increment, background modification and the measured detection operating point."""


def replace_symbols(text: str, language: str) -> str:
    for old, new in [
        (r"\mathbb C^T", r"\mathbb C^N"),
        ("T=1800", "N=1800"),
        ("T×K", "N×K"),
        ("T/2", "N/2"),
        ("T/4", "N/4"),
        ("T/8", "N/8"),
        ("T-1", "N-1"),
        ("T\\to", "N\\to"),
        ("T\\,", "N\\,"),
        ("T$点", "N$点"),
        ("$T$点", "$N$点"),
        ("$M$个脉冲", "$P$个脉冲"),
        ("$M$点慢时间FFT", "$P$点慢时间FFT"),
        ("contains $M$ pulses", "contains $P$ pulses"),
        ("contains $M$ pulse", "contains $P$ pulses"),
        ("the $M$ pulses", "the $P$ pulses"),
        ("the $M$-point slow-time FFT", "the $P$-point slow-time FFT"),
        ("an $M$-point slow-time FFT", "a $P$-point slow-time FFT"),
        ("M$-point slow-time FFT", "P$-point slow-time FFT"),
        ("$m=0,\\ldots,M-1$", "$m=0,\\ldots,P-1$"),
        ("m=0,\\ldots,M-1", "m=0,\\ldots,P-1"),
    ]:
        text = text.replace(old, new)
    text = re.sub(r"(?<![A-Za-z0-9_])T(?![A-Za-z0-9_])", "N", text)
    if language == "zh":
        marker = "在窄带、单目标且组内目标参数不变的假设下，第$m$个脉冲的目标回波为"
        addition = "（本文固定相参脉冲数为 $P=8$、单脉冲采样点数为 $N=1800$，模板长度为 600 点，零填充 FFT 长度为 $N_{\\mathrm{fft}}=4096$）"
        jammer_marker = "三种转发方式的区别只体现在集合$\\mathcal R_{m\\ell}$与延迟$d_{m\\ell r}$的排列规则上[1,2]。"
        jammer_addition = "其中 $M_{m\\ell}=|\\mathcal R_{m\\ell}|$ 表示该采样片段的转发副本数。"
    else:
        marker = "Under narrowband, single-target conditions with target parameters constant within the CPI, the echo in the $m$th pulse is"
        addition = " (the experiments use $P=8$ coherent pulses, $N=1800$ samples per pulse, a 600-sample template and $N_{\\mathrm{fft}}=4096$ zero-padding)"
        jammer_marker = "The three forwarding schemes differ only in the arrangement of $\\mathcal R_{m\\ell}$ and $d_{m\\ell r}$ [1,2]."
        jammer_addition = " Here $M_{m\\ell}=|\\mathcal R_{m\\ell}|$ is the number of forwarded copies of that sampled segment."
    if marker in text:
        text = text.replace(marker, marker + addition, 1)
    if jammer_marker in text:
        text = text.replace(jammer_marker, jammer_marker + jammer_addition, 1)
    return text


def clean_placeholders(text: str) -> str:
    text = re.sub(r"(?m)^\s*〔图\d+占位.*?〕\s*$\n?", "", text)
    text = re.sub(r"(?m)^\s*\[Figure \d+ placeholder:.*?\]\s*$\n?", "", text)
    text = text.replace("〔作者填写：代码与配置的公开地址、数据生成方式及访问限制。〕", "")
    text = text.replace("[To be completed by the authors: public address of code and configuration, data generation procedure and access restrictions.]", "")
    return text


def insert_figures(text: str, language: str) -> str:
    if language == "zh":
        image_one = "![图 1　同一物理场景的四种共享背景状态。](figures/Fig1.png)"
        tag = text.find(r"\tag{6}")
        if tag >= 0 and "figures/Fig1.png" not in text:
            end = text.find("\n$$", tag)
            if end >= 0:
                text = text[:end + 3] + "\n\n" + image_one + text[end + 3:]
        text = text.replace("figures/fig2_recovp_hybrid_v2.png", "figures/Fig2.png")
        text = re.sub(
            r"(?m)^图2　ReCoVP-Hybrid总体框架.*$",
            "图 2　ReCoVP-Hybrid 的两阶段结构。第一阶段以结构字典估计可解释的 LFM 分量，产生初步恢复与干扰估计。第二阶段读取二者并生成受门控的复值校正。",
            text,
        )
    else:
        image_one = "![Fig. 1 Four paired states with shared background realizations.](figures/Fig1.png)"
        tag = text.find(r"\tag{6}")
        if tag >= 0 and "figures/Fig1.png" not in text:
            end = text.find("\n$$", tag)
            if end >= 0:
                text = text[:end + 3] + "\n\n" + image_one + text[end + 3:]
        text = text.replace("figures/fig2_recovp_hybrid_v2.png", "figures/Fig2.png")
        text = re.sub(
            r"(?m)^Fig\. 2\. Overall framework of ReCoVP-Hybrid.*$",
            "Fig. 2. Two-stage data flow. Structured variable projection estimates the explainable LFM component and yields a preliminary restoration and jammer estimate. A gated complex-valued refiner reads both and produces the final restoration.",
            text,
        )
    return text


def current_results(language: str) -> str:
    source = CURRENT / ("ReCoVP_Hybrid_完整原稿_中文版.md" if language == "zh" else "ReCoVP_Hybrid_完整原稿_英文版.md")
    text = source.read_text(encoding="utf-8-sig")
    start = "## 4 实验与结果分析" if language == "zh" else "## 4 Experiments and results"
    end = "## 5 结论" if language == "zh" else "## 5 Conclusions"
    i, j = text.index(start), text.index(end, text.index(start))
    block = text[i:j].strip()
    if language == "zh":
        block = block.replace("## 4 实验与结果分析", "## 5 仿真实验与结果分析", 1)
        block = re.sub(r"^### 4\.", "### 5.", block, flags=re.M)
    else:
        block = block.replace("## 4 Experiments and results", "## V. Simulation Results", 1)
        block = re.sub(
            r"^### 4\.([1-6])\s+(.+)$",
            lambda match: f"### {chr(ord('A') + int(match.group(1)) - 1)}. {match.group(2)}",
            block,
            flags=re.M,
        )
    return block


def build_full(language: str) -> str:
    source = V2 / ("ReCoVP_Hybrid_中文_draft.md" if language == "zh" else "ReCoVP_Hybrid_English_draft.md")
    text = clean_placeholders(replace_symbols(source.read_text(encoding="utf-8-sig"), language))
    if language == "zh":
        text = re.sub(r"(?ms)^## 摘要\n.*?(?=^## 1 引言)", ABSTRACT_ZH + "\n\n", text, count=1)
        text = text.replace("# 基于正则化变量投影与复值残差精修的间歇采样转发干扰波形恢复", "# 结构化估计与复值精修下的间歇采样转发干扰波形恢复：ReCoVP-Hybrid", 1)
        i, j = text.index("## 5 仿真实验与结果分析"), text.index("## 6 讨论")
        old_ref = text[text.index("## 参考文献"):text.index("## 附录A 证明")]
        appendix = text[text.index("## 附录A 证明"):text.index("## 数据与代码可用性")]
        text = text[:i] + current_results("zh") + "\n\n" + DISCUSSION_ZH + "\n\n" + old_ref.rstrip() + "\n\n" + appendix.rstrip() + "\n"
        text += "\n## 数据与代码可用性\n\n本文随稿提供汇总指标、机器可读表、绘图源、图件质量检查和数值溯源清单。训练数据、原始数组、模型权重及完整运行日志未作为论文附件公开，访问安排由作者根据投稿期刊和项目条件确认。`paper2` 远端用于保存可审阅的源文件、报告和证据摘要。\n\n## 生成式工具使用声明\n\nOpenAI Codex 辅助整理研究材料、起草与修订文字、核对公式和汇总结果、翻译及排版。作者负责最终科学判断、数据核验、作者信息和投稿声明。\n"
    else:
        text = re.sub(r"(?ms)^## Abstract\n.*?(?=^## I\. Introduction)", ABSTRACT_EN + "\n\n", text, count=1)
        text = text.replace("# Waveform Restoration under Interrupted-Sampling Repeater Jamming via Regularized Variable Projection and Complex-Valued Residual Refinement", "# Waveform Restoration under Interrupted-Sampling Repeater Jamming via Regularized Variable Projection and Complex-Valued Residual Refinement: ReCoVP-Hybrid", 1)
        i, j = text.index("## V. Simulation Results"), text.index("## VI. Discussion")
        old_ref = text[text.index("## References"):text.index("## Appendix A. Proofs")]
        appendix = text[text.index("## Appendix A. Proofs"):text.index("## Data and Code Availability")]
        text = text[:i] + current_results("en") + "\n\n" + DISCUSSION_EN + "\n\n" + old_ref.rstrip() + "\n\n" + appendix.rstrip() + "\n"
        text += "\n## Data and Code Availability\n\nThe submission package contains aggregate metrics, machine-readable tables, figure sources, figure QA records and the numerical provenance ledger. Training data, raw arrays, model weights and complete runtime logs are not included as manuscript supplements. Access to these materials is subject to the authors' project and journal requirements. The `paper2` repository is used for reviewable source files, reports and evidence summaries.\n\n## Generative-tool statement\n\nOpenAI Codex assisted with organizing research materials, drafting and revising the text, checking equations and aggregate results, translation and typesetting. The authors retain responsibility for the scientific decisions, data verification, author information and submission declarations.\n"
    return insert_figures(text.rstrip() + "\n", language)


def build_short(language: str) -> str:
    source = CURRENT / "inputs" / ("ReCoVP_Hybrid_投稿精简稿_中文版.md" if language == "zh" else "ReCoVP_Hybrid_投稿精简稿_英文版.md")
    method_source = CURRENT / ("short_methods_zh.md" if language == "zh" else "short_methods_en.md")
    text = source.read_text(encoding="utf-8-sig")
    method = method_source.read_text(encoding="utf-8-sig").strip()
    start = "## 2 信号模型与目标保真" if language == "zh" else "## 2 Signal model and target fidelity"
    end = "## 4 实验与结果分析" if language == "zh" else "## 4 Experiments and results"
    equation_index = "## 公式索引" if language == "zh" else "## Equation index"
    i, j = text.index(start), text.index(end, text.index(start))
    text = text[:i] + method + "\n\n" + text[j:]
    if language == "zh":
        text = text.replace("按式（3）分解", "按式（8）分解")
        index_rows = [
            "1. LFM 发射脉冲。",
            "2. 单脉冲目标回波。",
            "3. 窗控时延 LFM 转发干扰。",
            "4. 共享背景观测与恢复参考。",
            "5. 四种配对状态。",
            "6. 同背景目标增量。",
            "7. 复增益与正交残差。",
            "8. 目标增量损伤的正交分解。",
            "9. 恢复误差与无干扰保持指标。",
            "10. RMS 归一化与相位不变特征。",
            "11. 局部窗时延 LFM 字典。",
            "12. 正则化系数子问题及闭式解。",
            "13. 第一阶段干扰估计与恢复输出。",
            "14. 结构化估计算子。",
            "15. 第一阶段误差分解。",
            "16. 精修误差变化恒等式。",
            "17. 复数缩放等变性。",
            "18. 波形损失与脉压损失。",
            "19. 目标增量损失。",
            "20. 残余尾峰损失。",
            "21. 联合训练目标。",
        ]
    else:
        text = text.replace("Equation (3) then tests", "Equation (8) then tests")
        index_rows = [
            "1. Transmitted LFM pulse.",
            "2. Single-pulse target echo.",
            "3. Windowed delayed-LFM repeater interference.",
            "4. Shared-background observation and restoration reference.",
            "5. Four paired states.",
            "6. Target increment on the same background.",
            "7. Complex gain and orthogonal remainder.",
            "8. Orthogonal decomposition of target-increment distortion.",
            "9. Restoration and interference-free preservation metrics.",
            "10. RMS normalization and phase-invariant features.",
            "11. Local windowed delayed-LFM dictionary.",
            "12. Regularized coefficient problem and closed-form solution.",
            "13. First-stage jammer estimate and restoration output.",
            "14. Structured-estimation operator.",
            "15. First-stage error decomposition.",
            "16. Identity for the change in refinement error.",
            "17. Complex-scaling equivariance.",
            "18. Waveform and pulse-compression losses.",
            "19. Target-increment loss.",
            "20. Residual-tail loss.",
            "21. Joint training objective.",
        ]
    prefix = text[:text.index(equation_index)]
    return prefix + equation_index + "\n\n" + "\n".join(index_rows) + "\n"


