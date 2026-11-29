# 正则化变量投影与复值残差精修用于间歇采样转发干扰下的波形恢复

**摘要** 间歇采样转发干扰与目标回波含有相似的局部波形。恢复整段含噪波形时，较小的误差仍可能掩盖目标的衰减。本文提出 ReCoVP-Hybrid，先估计可由局部字典解释的分量，再校正初步恢复波形。第一阶段利用发射模板构造局部字典，根据观测对各候选的支持程度约束其复系数。第二阶段同时读取初步恢复波形和已减去的分量，以相位不变的实值门调节复值残差。在单目标仿真中，我们比较同一背景加入目标前后的输出之差。精修后，这一响应的平均形状误差减小，沿原目标方向的平均增益幅值也下降。与参数规模接近的 U-Net-Tail 相比，Hybrid 的整段波形误差和名义检测设置下的受扰帧虚警率较低，目标增量损伤略高。与冻结的 RSDR-Net 相比，Hybrid 的目标增量损伤较低，但在 1% 整帧虚警校准目标下，检测概率也较低。

**关键词** 复值神经网络；间歇采样转发干扰；目标保真；变量投影；波形恢复

## 1. 引言

脉冲压缩能集中目标回波的能量，也会使转发波形的局部片段形成峰值。由于两者来自同一发射波形，压低一个强峰可能同时削弱附近目标 [1,2]。这给波形恢复提出了一个比干扰能量下降更严格的问题：在同一个噪声与干扰背景上加入目标，处理器输出的增量还能保留多少原始回波？

时频滤波利用片段的局部支撑，高斯混合建模与稀疏重构则利用受扰样本与可用样本之间的差异 [3,4]。噪声下的稀疏恢复对候选选择敏感 [5]。学习型方法通过多域联合网络、残差编码器或复值注意力建模更丰富的波形变化 [6–8]。端到端复值恢复、识别与抑制联合建模以及复值自编码器，也为接收端处理提供了不同选择 [9–11]。这些方法中，输出应当是纯净目标还是原目标与背景噪声之和，是一个独立于网络结构的选择。

前期的 RSDR-Net 工作[^rsdr]以保留原噪声实现的波形为参考，用共享背景的配对观测检验目标保真。本文沿用这个问题定义，改变待撤除波形的表示方式。模型驱动学习、优化展开和变量投影为在网络中引入显式计算提供了不同途径 [12–14]。本文在由观测确定的字典中估计复系数，保留初步恢复波形，再对其作残差校正。保留中间输出，使我们可以区分精修带来的两种变化：目标响应整体放大、衰减或移相了多少？扣除这种共同变化后，波形还剩下多少失真？要测量这两者，首先要从恢复波形中分离出加入目标所引起的响应。

[^rsdr]: Huang X, Xiang H, Zhou B, Zeng X. *Reliability-guided selective waveform restoration against interrupted-sampling repeater jamming*. 作者稿，2026。

## 2. 同噪声参考与目标保真

记目标回波、干扰与噪声分别为 $\boldsymbol{S}$、$\boldsymbol{J}$ 和 $\boldsymbol{E}$。对每个物理场景，共享这些分量构造四种观测。第一下标表示目标是否存在，第二下标表示干扰是否存在。训练与评价时可以取得配对样本；推理时，恢复器 $F$ 仅接收单个观测，并使用系统已知的发射模板。

$$\boldsymbol{Y}_{00}=\boldsymbol{E},\quad \boldsymbol{Y}_{10}=\boldsymbol{S}+\boldsymbol{E},\quad \boldsymbol{Y}_{01}=\boldsymbol{J}+\boldsymbol{E},\quad \boldsymbol{Y}_{11}=\boldsymbol{S}+\boldsymbol{J}+\boldsymbol{E}. \tag{1}$$

有目标时，恢复参考为 $\boldsymbol{S}+\boldsymbol{E}$。无目标时，参考为同一噪声实现 $\boldsymbol E$。只要干扰缺席，理想输出就与输入一致。对受扰输入，理想处理中被减去的量恰为 $\boldsymbol{J}$。这一参考避免把去噪和干扰消除混作同一任务，但并不自动保证目标完好：较小的整体误差仍可能掩盖弱目标的幅相变化。为此，在相同的 $\boldsymbol{J}+\boldsymbol{E}$ 上加入目标，定义配对响应 $\boldsymbol{\Delta}_S=F(\boldsymbol{Y}_{11})-F(\boldsymbol{Y}_{01})$。

$$E_U=\frac{\|F(\boldsymbol{Y}_{11})-(\boldsymbol{S}+\boldsymbol{E})\|_F^2}{\|\boldsymbol{S}+\boldsymbol{E}\|_F^2},\qquad D_S=\frac{\|\boldsymbol{\Delta}_S-\boldsymbol{S}\|_F^2}{\|\boldsymbol{S}\|_F^2}. \tag{2}$$

记 $\boldsymbol e_{11}=F(\boldsymbol Y_{11})-(\boldsymbol S+\boldsymbol E)$、$\boldsymbol e_{01}=F(\boldsymbol Y_{01})-\boldsymbol E$。由式（1）直接相减，$\boldsymbol\Delta_S-\boldsymbol S=\boldsymbol e_{11}-\boldsymbol e_{01}$。两个状态共有的残余会抵消；只知道其中一个状态的恢复误差，无法确定目标增量损伤。为区分幅相偏差与形状变化，将响应投影到非零目标矩阵 $\boldsymbol S$ 上。取 $\langle A,B\rangle_F=\operatorname{tr}(A^H B)$，令 $g=\langle\boldsymbol S,\boldsymbol\Delta_S\rangle_F/\|\boldsymbol S\|_F^2$、$\boldsymbol Q=\boldsymbol\Delta_S-g\boldsymbol S$。由 $\langle\boldsymbol S,\boldsymbol Q\rangle_F=0$ 得

$$D_S=|g-1|^2+\frac{\|\boldsymbol Q\|_F^2}{\|\boldsymbol S\|_F^2}. \tag{3}$$

第一项衡量整段目标响应的共同幅相偏差，即使 $|g|=1$，相位偏移也会产生误差。第二项衡量用最佳复增益缩放原目标后仍解释不了的响应能量。下文先逐记录分解，再分别取平均。另记 $E_0$ 为两个无干扰状态的改动能量之和与输入能量之和的比值，$E_\epsilon$ 为纯噪声状态的相对改动。恒等输出的目标增量和背景均无损伤，却会留下全部干扰，因此需要把 $E_U$ 与 $D_S$ 对照起来。下节保留每个阶段的输出，使这两个指标可以在精修前后分别测量。

## 3. 结构化估计与复值精修

### 3.1. 将幅度估计与字典学习分开

变量投影利用可分最小二乘的结构，将给定非线性参数后的线性系数从外层学习问题中消去 [15–17]。在这里，非线性部分决定哪些局部波形有资格解释观测，线性系数决定各自的复幅度。发射模板提供候选形状，但目标与转发片段都能与模板相关；单凭相关峰并不足以决定应该减去多少信号。这里的局部性来自转发片段的有限时间支撑：片段只保留发射波形的一部分。字典因而表征可能出现的局部波形，原子的物理来源仍须由另行测量来判断。

如图1所示，第一阶段根据匹配滤波证据选择候选，细化局部时延与窗，形成随观测而变的复值字典。各候选使用与其证据相关的正则强度，限制支持不足的原子对拟合结果的贡献。投影得到初始干扰估计，再从观测中扣除。其作用在于给校正提供受限的起点：估计可以追溯到字典中哪些局部成分解释了观测。目标与干扰结构重叠时，也可能出现误归属，仍需通过目标增量检验其影响。

令 $\boldsymbol x=\boldsymbol y/r$ 为按脉冲均方根尺度 $r$ 归一化的观测。局部字典 $\boldsymbol B$ 的每列是一条加窗、平移的模板；匹配证据 $\rho_k$ 参与确定逐列正则强度。给定字典和正对角矩阵 $\boldsymbol\Lambda$，系数由下式确定。

$$\widehat{\boldsymbol{c}}=\mathrm{arg\,min}_{\boldsymbol{c}}\left(\|\boldsymbol{x}-\boldsymbol{B}\boldsymbol{c}\|_2^2+\boldsymbol{c}^H\boldsymbol{\Lambda} \boldsymbol{c}\right). \tag{4}$$

对式（4）关于 $\boldsymbol c^*$ 求驻点。对任意非零向量 $\boldsymbol h$，系数矩阵的二次型为 $\|\boldsymbol B\boldsymbol h\|_2^2+\boldsymbol h^H\boldsymbol\Lambda\boldsymbol h>0$，所以即使两列相关，给定表示下仍有唯一的系数解。记其在观测空间中的作用为 $\boldsymbol P$，则

$$(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)\widehat{\boldsymbol c}=\boldsymbol B^H\boldsymbol x,\qquad \boldsymbol P=\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol B^H. \tag{5}$$

令 $\sigma_i$ 为 $\boldsymbol B\boldsymbol\Lambda^{-1/2}$ 的正奇异值。按奇异向量展开，$\boldsymbol P$ 在相应方向的增益为 $\sigma_i^2/(1+\sigma_i^2)$，在列空间外为零。因此，正则拟合会收缩已表示的分量，唯一系数解也不能判定某个原子在物理上属于目标还是干扰。

固定表示的推导还有一个统计前提。若用独立白噪声评价给定的秩不超过 $K$ 的拟合算子，拟合噪声的期望能量与输入期望能量之比至多为 $K/T$。若用同一条记录选择候选并评价拟合，较大的随机峰更容易入选，这个独立噪声界便不再适用。在次序统计量的近似模型中，自适应选择对应约 5.1% 的改动；冻结检查点在改用近零正则后，第一阶段对纯噪声的相对改动实测为 5.6%。前者依赖匹配能量近似独立、原子近似正交，后者是实测值。两者的量级相符，使固定表示与自适应表示的区别可以在数据中检验。

这一限制直接影响配对目标响应。记 $\boldsymbol y_0$ 为无目标背景，$\boldsymbol y_1=\boldsymbol y_0+\boldsymbol s$。对两个观测各自估计 $\boldsymbol P_i$，以 $F_1(\boldsymbol y_i)=(\boldsymbol I-\boldsymbol P_i)\boldsymbol y_i$ 表示单脉冲第一阶段输出。将两式相减得

$$F_1(\boldsymbol y_1)-F_1(\boldsymbol y_0)-\boldsymbol s=-\boldsymbol P_1\boldsymbol s-(\boldsymbol P_1-\boldsymbol P_0)\boldsymbol y_0. \tag{6}$$

右侧第一项描述加入的目标被当前算子撤去的部分，第二项描述同一背景因算子改变而产生的输出差。两项可以抵消。固定字典的收缩性质约束单次拟合，配对输出则测量包含重新选取字典在内的总效应。式（6）刻画的是第一阶段。第二阶段还会改变这份初始估计，因此最终的增益与形状误差需在精修输出上重新测量。

![图1　ReCoVP-Hybrid 的两阶段恢复。上排依次为同一仿真脉冲的受扰输入、信号加噪声参考及模型估计，均显示同相分量；参考与估计共用时间窗和幅度标尺。中间的参考波形只供目视对照。左下为推理时已知的纯净线性调频模板。](figures/overview_zh.png)

### 3.2. 将两路中间估计共同送入精修器

局部字典无法覆盖所有波形失配。初步恢复说明哪些成分仍在观测中，初始干扰估计说明第一阶段已经减去了什么。第二阶段同时利用两者，从而保留第一阶段的分解信息。其编码器与解码器通过同尺度跳跃连接交换特征，继承了 U-Net 与残差学习的思想 [18–20]。复值处理保留同相与正交分量之间的联系；这对区分单一幅度偏差与波形形状变化尤其重要 [21,22]。在其他雷达体制中，先验引导和膨胀卷积也用于干扰恢复 [23,24]。

精修器以四级复值编码–解码网络处理两路归一化输入。无偏置复卷积传播幅相信息，实值支路用特征幅度等相位不变量计算径向门。对公共相位旋转，复值特征随之旋转，而门值保持不变。脉冲级标量门另行控制整条修正提案的幅度。理想齐次归一化、确定的并列候选规则与精确算术下，整个观测乘以非零复数 $c$ 时，输出也乘以 $c$。这一理论性质描述理想算术下的整个映射；实现中的数值容差仍需单独测量。该性质只涉及共同缩放；单独改变目标幅度仍会改变目标与背景的相对关系。网络对各脉冲共享权重，八个脉冲共同进入训练损失和评价。

记 $r$ 为归一化尺度，$\widetilde{\boldsymbol{\delta}}$ 为精修提案，$\alpha$ 为脉冲级门。输出关系为

$$\widehat{\boldsymbol{u}}_1=\boldsymbol{y}-\widehat{\boldsymbol{j}}_1,\qquad \widehat{\boldsymbol{u}}=\widehat{\boldsymbol{u}}_1-r\alpha\widetilde{\boldsymbol{\delta}}. \tag{7}$$

式（7）将精修提案的大小与实际采用量区分开来。只有门与提案的乘积决定最终校正。我们同时监督两阶段的修正量 $C_1$ 和 $C_f$，令

$$\mathcal L=\ell(C_f)+0.25\,\ell(C_1). \tag{8}$$

其中 $\ell$ 依次包含波形、脉压、配对目标增量和距离–多普勒残余尾峰四项，权重分别为 1、0.1、1、0.05。前两项约束整段波形及其相关响应，后两项分别针对加入目标后的输出变化和少数高残余单元。两阶段联合训练，辅助项使第一阶段的输出本身也承担恢复任务。尾峰损失衡量残余峰值的大小。一个无目标帧是否触发虚警还取决于检测门限，第 4 节分别报告名义设置和独立校准后的结果。

## 4. 仿真评价

### 4.1. 比较设计与统计单位

训练集含512个基础场景，常规与极低信噪比各占一半。正文的多实例比较沿用最初完成同一套评价的五个第256轮 Hybrid 实例（17、29、41、53、67）。另一次八种子筛选的排名及成员见补充表 S1。U-Net 系列使用三个第256轮实例（17、29、41）。Hybrid 和 U-Net-Tail 分别有57,525和59,714个有效实参数。前期 RSDR-Net 与 CVEDNet 使用各自冻结的检查点；CVEDNet 为第一篇研究的数据、单次训练、第320轮。两者给出系统层面的参照，各模型的训练参考、容量与预算不同。

评价分三步。先在 256 个开发场景上比较同一检查点的两阶段输出，并比较不同模型的最终输出。再在固定的 128 个物理场景上改变信噪比（SNR）和干信比（JSR），检验开发集上的排序能否跨条件保持。12 个 SNR（−30、−28、−26、−25、−24、−22、−20、−18、−15、−10、−5、0 dB）与 4 个 JSR（0、10、20、30 dB）构成 48 个等权条件。每个场景的直接、重复和循环转发变体共享目标与噪声。条件比较的 95% 区间由 4,000 次配对自助重采样得到，每次以物理场景为单位，一并保留其所有条件与变体 [25]。训练实例间的标准差另计。最后，在独立的 1,024 个场景上分别校准每个检查点的整帧门限，再在另外 2,048 个场景上测量检测概率和实测虚警率。这 2,048 个场景也用于核对式（3）的两项误差。

所有方法共用脉压、慢时间处理与检测定义。检测概率为有目标帧中命中目标的比例；受扰帧虚警率为无目标、含干扰帧中至少出现一次虚警的比例。单元虚警概率以检测单元为统计单位。整帧校准预设一个虚警率，实测值则是评价集中发生虚警的受扰无目标帧所占的比例。脉压信干比改善因子（SJRIF）按处理前后目标距离单元与最强非目标单元的功率比之差计算，以 dB 表示；非目标峰也可能含噪声或旁瓣。

### 4.2. 精修降低整体误差，但改变目标增益

在256个开发场景中，五实例平均 $E_U$ 经精修由0.3958降至0.0428，$D_S$ 由0.1247降至0.0581，SJRIF 由10.467升至11.127 dB。与此相伴，平均 $|g|$ 由0.9861降至0.9217。先在每个场景内平均五个实例，全部 256 个场景的目标增益幅值 $|g|$ 均下降，只有31.6%的场景获得更低的 $D_S$。逐场景计算 $D_S$ 的变化量（精修后减去精修前），中位数为 +0.0055。少数场景改善的幅度较大，足以拉低总体均值。

为判断幅值下降时目标增量损伤为何仍可能减小，我们在另一组 2,048 个场景上按式（3）逐条分解误差。精修前后，复增益误差由 0.00051 升至 0.00958，正交形状误差由 0.14030 降至 0.04845。在这组场景上，两项之和由 0.14081 降至 0.05803（补充表 S3）。这说明平均收益主要来自形状误差的减少。

同一模型的两阶段比较说明了精修的净变化。与其他恢复器比较时，我们改用各模型的最终输出。图 2 展示按 Hybrid 与 U-Net-Tail 目标损伤差选择的三个场景，表 1 则汇总全部 256 个开发场景。相对 U-Net-Tail，Hybrid 的整体恢复误差、无干扰改动和受扰虚警均下降，但目标增量损伤由0.04883升至0.05806。相对 RSDR-Net，目标增量损伤较低，而整体恢复误差较高。两种排序的差别来自参考量的不同：一项比较恢复后的整段含噪波形，另一项只比较在相同背景中加入目标产生的复数响应。

![图2　重复转发下的时域幅度、脉压与距离–多普勒结果。各行依次接近 Hybrid 与 U-Net-Tail 目标损伤差（Hybrid 减 U-Net-Tail）的第10、50、90百分位。选例使用跨实例均值，绘图使用 Hybrid 种子67、U-Net-Tail 种子17和冻结的 RSDR-Net。](figures/waveforms.png)

**表1　256个开发场景的恢复、保真与检测结果。虚警为无目标受扰帧的整帧概率。检测与虚警均采用共同的名义检测设置。**

| 模型 | $E_U$ | $D_S$ | $E_0$ | 检测/% | 虚警/% | SJRIF/dB |
| --- | --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 0.04285 | 0.05806 | 1.77 × 10⁻⁵ | 87.58 | 5.65 | 11.127 |
| U-Net-Tail | 0.05364 | 0.04883 | 8.56 × 10⁻⁵ | 86.63 | 10.63 | 10.670 |
| RSDR-Net | 0.03343 | 0.09470 | 1.35 × 10⁻⁵ | 86.98 | 5.08 | 11.338 |

表 1 选取 U-Net-Tail 说明恢复与保真的权衡。扩展到原研究的 12 组同量级卷积对照（含一组复训对照），Hybrid 的整段误差、无干扰改动及受扰帧虚警率均较低，SJRIF 较高。12 组对照的名义受扰帧虚警率为 9.1%–16.5%，Hybrid 为 5.65%。这四项指标的 48 个逐项配对区间均未跨零，区间未经多重比较校正；逐项数值见补充表 S6。目标增量损伤则随对照而变，表 1 的 U-Net-Tail 在这一项上保留了优势。

### 4.3. 信噪比与转发方式对比较结论的影响

图3显示，普通信噪比下的检测概率接近饱和，而极低信噪比下迅速下降。表2将这两个区间分开，−20 dB 归入普通组。相对 RSDR-Net，Hybrid 在48格中的47格获得较低的目标损伤；极低与普通组的平均配对差分别为 −0.02386（95%区间 −0.02708 至 −0.02072）和 −0.04062（−0.04629 至 −0.03509）。然而，在两个区间，RSDR-Net 均有更低的平均整帧虚警率。因此，即使目标响应保持的差异方向稳定，也不能据此判定虚警或检测排序。

![图3　四个 JSR 下的逐 SNR 检测概率。每格共用128个物理场景。右图展开弱信号范围；Hybrid 的色带为训练实例范围。](figures/conditions.png)

**表2　48个条件的等权宏平均。极低组为 −30 ≤ SNR < −20 dB，普通组为 −20 ≤ SNR ≤ 0 dB，每组24格。检测与虚警沿用表 1 的名义设置。**

| SNR 组 | 模型 | $E_U$ | $D_S$ | 增益幅值 | 检测/% | 虚警/% |
| --- | --- | --- | --- | --- | --- | --- |
| 极低 | ReCoVP-Hybrid | 0.01788 | 0.00875 | 0.9872 | 33.36 | 6.22 |
| 极低 | U-Net-Tail | 0.02808 | 0.00580 | 0.9891 | 32.71 | 11.60 |
| 极低 | RSDR-Net | 0.01421 | 0.03261 | 0.9633 | 33.27 | 3.37 |
| 普通 | ReCoVP-Hybrid | 0.05042 | 0.03098 | 0.9501 | 99.48 | 7.88 |
| 普通 | U-Net-Tail | 0.06257 | 0.02435 | 0.9623 | 99.30 | 15.63 |
| 普通 | RSDR-Net | 0.04778 | 0.07160 | 0.9127 | 99.37 | 5.71 |

在普通组，Hybrid 对直接转发的 $E_U$ 和 $D_S$ 分别约为0.020和0.019，对重复转发则为0.083和0.042。循环转发介于二者之间。虚警呈现不同排序。直接转发的受扰帧虚警率约为9.0%，高于另外两类。三个变体共用基础场景，比较得到的是同一批场景对转发方式的敏感性。分组的逐种子结果见补充表 S4，48 个条件的五种子均值见补充表 S5。

### 4.4. 背景保持与低虚警工作点

表 2 使用共同的名义检测设置，各方法达到的整帧虚警率不同。为比较相近虚警水平下的检测概率，我们转用逐检查点校准的门限。在1%整帧虚警校准点，Hybrid、U-Net、U-Net-Tail 和 RSDR-Net 的检测概率分别为56.38%、51.0%、52.71%和73.50%，实测虚警率分别为0.96%、0.82%、0.85%和0.93%（图4）。Hybrid 相对 U-Net-Tail 的检测概率高3.67个百分点（物理场景配对95%区间3.15至4.21），相对 RSDR-Net 低17.12个百分点（−18.52至−15.76）。在 2% 校准目标下，Hybrid 相对 U-Net-Tail 的检测概率高 8.64 个百分点（配对 95% 区间 7.71 至 9.54）。校准目标放宽至5%和10%时，Hybrid 相对 RSDR-Net 的差值分别为−0.41和0.00个百分点。此处比较使用相同校准目标，各方法在评价集上达到的虚警率略有不同。

![图4　独立校准后各恢复器的检测曲线。左图横轴为校准目标，右图为评价集上的实测整帧虚警率。](figures/calibration.png)

在 1% 整帧虚警校准目标下评价 Max-TF、GMM-OMP 和复值编码解码网络 CVEDNet 时，三者的检测概率分别为18.7%、21.6%和91.8%，实测虚警分别为1.11%、0.98%和0.94%。CVEDNet 的 $E_\epsilon$ 约为1，$D_S$ 为0.646。以纯净目标为参考的系统可以在该工作点具有很高的检测概率，同时显著改写无目标输入。由此不能将高检测率直接解释为同噪声波形恢复更准确；几种模型在训练参考、模型容量和训练方式上也有差别。

将 1% 校准目标对应的固定门限用于第 4.3 节的普通信噪比组，Hybrid 五个实例的平均实测整帧虚警率为 1.83%。这里变化的是受扰无目标帧越过固定门限的频率。无干扰时恢复器是否保持原噪声，还需直接比较输入和输出。表 3 中，种子 67 的纯噪声相对改动能量约为其余四个实例均值的 72 倍。该实例在五者中的检测概率也最高。这两项观测分别来自无目标纯噪声输入和有目标受扰输入，无法据此把较高的检测概率归因于较大的背景改动。

我们又对四个已完成条件中共享的16个物理场景，直接核对纯噪声输入和输出。Hybrid（种子67）的输出与输入平均功率之比为0.98634，Max-TF 为0.99121，更接近1。但相对原噪声实现的合并改动能量分别为0.00007208和0.003492，Hybrid 的波形改动较小。功率接近原值，仍可能伴随较大的逐样点变化。表 3 先求每条记录的相对改动再取平均；此处先对 16 个场景合计能量再求比。不同标称条件复用背景，统计单位仍为16个场景。四种方法的结果和合并口径见补充表 S2。

**表3　五个第256轮实例。前三项指标取自开发集，虚警采用名义检测设置。末两项取自独立评价集。纯噪声改动由波形直接计算，仅末列检测概率使用按 1% 整帧虚警目标校准的门限。SD 为训练实例间标准差。**

| 种子 | $E_U$ | $D_S$ | 虚警/% | $E_\epsilon$ | 检测@1%/% |
| --- | --- | --- | --- | --- | --- |
| 17 | 0.04312 | 0.05967 | 5.60 | 1.02 × 10⁻⁶ | 52.75 |
| 29 | 0.04588 | 0.06333 | 6.77 | 1.34 × 10⁻⁶ | 57.13 |
| 41 | 0.04078 | 0.05499 | 5.08 | 4.44 × 10⁻⁷ | 57.34 |
| 53 | 0.04158 | 0.05625 | 5.47 | 1.20 × 10⁻⁶ | 56.04 |
| 67 | 0.04289 | 0.05605 | 5.34 | 7.23 × 10⁻⁵ | 58.66 |
| 均值 | 0.04285 | 0.05806 | 5.65 | 1.5 × 10⁻⁵ | 56.38 |
| 标准差 | 0.00195 | 0.00343 | 0.65 | 3.2 × 10⁻⁵ | 2.23 |

## 5. 讨论

整段波形恢复得更接近参考时，加入目标所引起的响应可以更接近原来的形状，同时沿目标方向的幅度却更小。式（3）解释了这两个观察如何并存。与 U-Net-Tail 的对照进一步表明，单看整段波形误差甚至会改变对两个模型优劣的判断。解释这些差别需要区分两层证据：同一检查点的前后输出给出精修实际改变了什么，模型间的最终输出给出各系统在同一评价口径下的表现。

第 3.1 节解释了为何字典列相关时仍能确定复系数。图拉普拉斯筛查另问一个问题：把波形相似的原子连边，其系数若也相近，耦合可能改善估计。主模型已有的逐候选正则允许字典列通过拟合项发生关联，图惩罚会另外偏好相邻系数一致。固定种子17、第256轮、四个条件及同一精修器后，强相似性图的 $E_U$ 为0.11983，低于置换图的0.12731和对角对照的0.13465，却高于无图模型的0.02923；弱图为0.10430。在此次冻结比较中，强图优于它的两种对照，无图模型的恢复误差最低（配对区间见补充材料 S3）。这一结果限定了相似性约束在现有检查点上的解释范围。

参数量接近的两个模型，运行时间仍有明显差别。在同一台 RTX 4060 上处理八个脉冲，Hybrid 与 U-Net-Tail 的恢复耗时中位数分别为17.0 ms和1.5 ms。该计时覆盖完整恢复过程，不含检测后处理，也未单独测量线性求解对两者耗时差的贡献。

在固定重复次数的窗宽扫描中，两个窄窗条件的受扰帧虚警率升高。窗宽变化时，每个脉冲内的片段数也随之变化，因此这一扫描给出了联合条件下的观测边界，尚不能把差异归因于字典容量。

所有结果来自单目标仿真。48格宏平均给每个条件相同权重，场景区间以现有检查点和门限为条件。八个检查点按开发集 5% 校准点检测概率排序后，种子67居首。后续单实例网格刻画的是这个经筛选的检查点。两阶段的输出取自同一个联合训练模型，现有对照只能描述追加精修的净变化。模块经配对重训后的独立贡献、对训练中未见转发机制的泛化，分别需要相应的独立证据。

## 6. 结论

在本文的单目标仿真中，ReCoVP-Hybrid 的中间输出使我们能够追踪一次额外校正对目标的影响。按场景平均，精修减小了单一复增益无法解释的形状误差，也压低了目标方向上的增益幅值。开发集上，多数场景的目标增量损伤并未随均值一同下降。最终输出相对 U-Net-Tail 具有较小的整段波形误差，相对冻结的 RSDR-Net 具有较小的目标增量损伤；后一个优势未延伸到 1% 整帧虚警校准目标下的检测概率。因此，判断波形恢复是否保住了目标，需要同时说明哪一部分响应得以保留，以及在哪个虚警工作点检验了检测性能。

**补充材料** 逐实例结果、纯噪声配对审计、逐条件统计与数学说明见[中英文补充材料](Supplement.md)。

## 参考文献
[1] X. Wang, J. Liu, W. Zhang, et al., Mathematic principles of interrupted-sampling repeater jamming (ISRJ), Science in China Series F: Information Sciences 50 (1) (2007) 113–123. https://doi.org/10.1007/s11432-007-2017-y

[2] Y. Zhang, B. Jiu, X. Peng, et al., A new scheme of target detection for pulse Doppler radar in interrupted sampling repeater jamming environment, IET Radar, Sonar & Navigation 16 (11) (2022) 1836–1850. https://doi.org/10.1049/rsn2.12300

[3] J. Chen, W. Wu, S. Xu, et al., Band pass filter design against interrupted‐sampling repeater jamming based on time‐frequency analysis, IET Radar, Sonar & Navigation 13 (10) (2019) 1646–1654. https://doi.org/10.1049/iet-rsn.2018.5658

[4] Z. Liu, W. Liang, N. Fu, et al., Interrupted sampling repeater jamming suppression based on Gaussian mixture model and sparse reconstruction, Digital Signal Processing 161 (2025) 105132. https://doi.org/10.1016/j.dsp.2025.105132

[5] T.T. Cai, L. Wang, Orthogonal Matching Pursuit for Sparse Signal Recovery With Noise, IEEE Transactions on Information Theory 57 (7) (2011) 4680–4688. https://doi.org/10.1109/TIT.2011.2146090

[6] X. He, K. Liao, S. Peng, et al., Interrupted-Sampling Repeater Jamming-Suppression Method Based on a Multi-Stages Multi-Domains Joint Anti-Jamming Depth Network, Remote Sensing 14 (14) (2022) 3445. https://doi.org/10.3390/rs14143445

[7] H. Wang, B. Chen, Q. Ye, et al., MREDNet: A Multi-Residual Encoder-Decoder Network for recovering LFM interfered by intra-pulse retransmission interferences, Signal Processing 217 (2024) 109329. https://doi.org/10.1016/j.sigpro.2023.109329

[8] Y. Wang, Y. Li, Z. Zhou, et al., An Attention-Guided Complex-Valued Transformer for Intra-Pulse Retransmission Interference Suppression, Remote Sensing 16 (11) (2024) 1989. https://doi.org/10.3390/rs16111989

[9] G. Dai, X. Yang, S. Huan, et al., End-to-End Interrupted Sampling Repeater Jamming Countermeasure Network Under Low Signal-to-Noise Ratio, Sensors 25 (13) (2025) 3925. https://doi.org/10.3390/s25133925

[10] Y. Wu, L. Duan, L. Yang, et al., Fine-Grained Recognition and Suppression of ISRJ Based on UNet-A, IEEE Geoscience and Remote Sensing Letters 21 (2024) 1–5. https://doi.org/10.1109/LGRS.2024.3448611

[11] Y. Meng, L. Yu, Y. Wei, Interrupted sampling repeater jamming suppression based on multiple extended complex‐valued convolutional auto‐encoders, IET Radar, Sonar & Navigation 18 (8) (2024) 1274–1290. https://doi.org/10.1049/rsn2.12568

[12] N. Shlezinger, J. Whang, Y.C. Eldar, et al., Model-Based Deep Learning, Proceedings of the IEEE 111 (5) (2023) 465–499. https://doi.org/10.1109/JPROC.2023.3247480

[13] J. Zhang, B. Ghanem, ISTA-Net: Interpretable Optimization-Inspired Deep Network for Image Compressive Sensing, 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition (2018) 1828–1837. https://doi.org/10.1109/CVPR.2018.00196

[14] P. Kovács, G. Bognár, C. Huber, et al., VPNET: Variable Projection Networks, International Journal of Neural Systems 32 (01) (2022) 2150054. https://doi.org/10.1142/S0129065721500544

[15] G.H. Golub, V. Pereyra, The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate, SIAM Journal on Numerical Analysis 10 (2) (1973) 413–432. https://doi.org/10.1137/0710036

[16] G. Golub, V. Pereyra, Separable nonlinear least squares: the variable projection method and its applications, Inverse Problems 19 (2) (2003) R1–R26. https://doi.org/10.1088/0266-5611/19/2/201

[17] D.P. O’Leary, B.W. Rust, Variable projection for nonlinear least squares problems, Computational Optimization and Applications 54 (3) (2013) 579–593. https://doi.org/10.1007/s10589-012-9492-9

[18] O. Ronneberger, P. Fischer, T. Brox, U-Net: Convolutional Networks for Biomedical Image Segmentation, Lecture Notes in Computer Science (2015) 234–241. https://doi.org/10.1007/978-3-319-24574-4_28

[19] K. He, X. Zhang, S. Ren, et al., Deep Residual Learning for Image Recognition, 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (2016) 770–778. https://doi.org/10.1109/CVPR.2016.90

[20] K. Zhang, W. Zuo, Y. Chen, et al., Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising, IEEE Transactions on Image Processing 26 (7) (2017) 3142–3155. https://doi.org/10.1109/TIP.2017.2662206

[21] A. Fuchs, J. Rock, M. Toth, et al., Complex-valued Convolutional Neural Networks for Enhanced Radar Signal Denoising and Interference Mitigation, 2021 IEEE Radar Conference (RadarConf21) (2021) 1–6. https://doi.org/10.1109/RadarConf2147009.2021.9455296

[22] N.C. Ristea, A. Anghel, R.T. Ionescu, Estimating the Magnitude and Phase of Automotive Radar Signals Under Multiple Interference Sources With Fully Convolutional Networks, IEEE Access 9 (2021) 153491–153507. https://doi.org/10.1109/ACCESS.2021.3128151

[23] J. Wang, R. Li, Y. He, et al., Prior-Guided Deep Interference Mitigation for FMCW Radars, IEEE Transactions on Geoscience and Remote Sensing 60 (2022) 1–16. https://doi.org/10.1109/TGRS.2022.3211605

[24] J. Wang, R. Li, X. Zhang, et al., Interference Mitigation for Automotive FMCW Radar Based on Contrastive Learning With Dilated Convolution, IEEE Transactions on Intelligent Transportation Systems 25 (1) (2024) 545–558. https://doi.org/10.1109/TITS.2023.3306576

[25] B. Efron, Bootstrap Methods: Another Look at the Jackknife, The Annals of Statistics 7 (1) (1979) 1–26. https://doi.org/10.1214/aos/1176344552
