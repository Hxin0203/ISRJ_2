# 间歇采样转发干扰下的同噪声波形恢复：证据门控变量投影与复值等变精修

## 摘要

间歇采样转发干扰与目标回波共享发射脉冲的局部调频结构。因而，与发射模板高度相关的成分既可能来自干扰，也可能包含需要保留的目标。本文以目标回波与观测中同一次噪声实现之和为恢复参考，提出两阶段模型 ReCoVP-Hybrid。第一阶段用开窗时移模板表示干扰，由网络估计时延、窗形与逐原子正则强度，再由正则化最小二乘确定复系数。候选原子取自当前观测，即使输入仅含噪声，入选位置也偏向较强的随机起伏。为此，模型以相对于噪声底的匹配证据调节系数收缩。第二阶段的设计来自第一阶段的误差分解：字典内成分会因正则化而欠扣，字典外成分会留在输出中，目标与噪声也可能随干扰一同被扣除。复值精修器同时读取保留与扣除的波形，以相位不变的实值特征调节修正幅度，使输出随输入的整体幅相变化而一致变换。在五个训练实例上，精修使开发集平均恢复误差从 0.3958 降至 0.0428。共享背景的配对分析进一步表明，目标保真的改善主要来自形状误差的下降，同时伴有公共复增益偏差的增加。这一分解说明了结构化估计与残差学习各自承担的任务，也给出了判断两阶段恢复质量的依据。

**关键词：** 间歇采样转发干扰；波形恢复；变量投影；证据门控；复值等变神经网络；目标保真；模型驱动深度学习

---

## 1 引言

线性调频（LFM）脉冲经匹配滤波后，来自真实目标的完整回波可以相参积累，间歇采样转发干扰（ISRJ）的局部片段同样可以形成相关峰[1–4]。两者共享发射模板。接收机因此面对一个归属问题：模板相关性提示某段观测值得解释，却不足以判定这段波形应当从观测中扣除。

对波形恢复而言，归属错误有两种后果。扣除不足会留下干扰，扣除过量则会带走目标或改变接收机的噪声背景。如果训练参考中连原始噪声也被移除，恢复误差便同时奖励去干扰与去噪，两者对后续处理的影响难以区分。本文保留同一次噪声实现，并在相同干扰与噪声上比较加入目标前后的输出，使干扰抑制和目标响应可以分别考察。

围绕上述挑战，现有研究主要沿三条技术路线演进。第一类是发射端波形设计或收发联合优化，如脉内频率捷变、脉间参差与失配滤波器联合设计[5–8]，此类方法能从源头提升目标与干扰的可分性，但依赖发射机波形重构与系统调度配合，难以直接部署于波形固定的既有雷达接收机。第二类是传统接收端信号处理方法，利用干扰的间歇时间支撑、时频聚集性或稀疏可表示性实施分离，包括时频带通滤波[2,9,10]、波形域自适应匹配滤波[11]、高斯混合模型（GMM）辅助的正交匹配追踪（OMP）稀疏重构[12,15]以及基于参数估计与形态成分分析（MCA）的联合滤波[13,14]。此类方法物理机理清晰，但其性能高度依赖切片边界、转发延迟与字典参数的估计精度；在低信噪比或干扰参数剧烈变化时，片段漏检会留下强相干假峰，误判则会直接损伤目标能量[12]。

学习型方法以多域网络[16]、多残差编解码器[17]、复值 Transformer[18]或时域与脉压域联合监督[19]表示非线性映射，也有工作将识别、抑制及检测结合起来[20–23]。在相关的 FMCW 雷达研究中，复卷积、先验信息与膨胀卷积也被用于恢复波形[24–28]。这些方法扩展了可表示的波形范围。对于同噪声参考问题，还需要明确网络可以改变哪些成分，以及如何衡量这种改变对目标的影响。

模型驱动方法[29–31]通过片段分类与重构[32,33]、迭代展开[4,34]或结构先验[35]约束可学习映射。本文利用其中一个可分离的子问题：时延和时间窗一旦给定，各模板的复幅度只以线性形式进入拟合[39–41]。因此可以把学习容量用于确定表示，把线性系数留给解析求解。这里仍有一个统计问题。若候选来自待拟合的观测，那么纯噪声中偶然出现的高相关峰也会优先入选，字典维数小并不足以保证背景改动小。

前期 RSDR-Net 工作[^rsdr]给出了同噪声参考和共享背景四状态评价。本文沿用该问题定义，关注结构上的两个相连的问题：能由发射模板解释的干扰应当扣除多少，解析估计留下的误差又应当如何修正。由此得到以下三项贡献。

1. **以匹配证据约束变量投影。** 网络给出局部模板的位置和形状，复系数在给定字典上联合求解。我们区分固定字典的独立噪声界与同一观测上选峰、拟合引起的选择偏差，并给出适用于自适应字典的逐样本修正能量界。
2. **由第一阶段误差确定复值精修器的接口。** 误差恒等式同时含有未扣尽的干扰和被误扣的参考波形，因而保留第一阶段分解的两侧作为精修输入。复值支路传递波形，实值支路依据相位不变特征决定局部调制强度与整脉冲修正幅度。
3. **将目标保真分解为公共复增益与正交形状误差。** 在相同背景上取配对输出差，提取加入目标后引起的响应变化。正交分解使幅相增益偏移与剩余形状失真可以分别测量，也为解释整体恢复误差下降时目标发生了何种变化提供了尺度。

[^rsdr]: Huang X, Xiang H, Zhou B, Zeng X. *Reliability-guided selective waveform restoration against interrupted-sampling repeater jamming*. 作者稿，2026。

---

## 2 信号模型与目标保真问题描述

发射模板在本文中承担双重角色。它给出了构造干扰表示的先验，也说明了目标回波为何可能进入同一表示空间。下面先写出二者与模板的关系，再定义用来区分残余干扰和目标失真的参考波形。

### 2.1 目标回波与统一 ISRJ 信号模型

设雷达发射基带 LFM 脉冲为

$$
p(t)=\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp(\mathrm{j}\pi\mu t^2),\qquad \mu=\frac{B}{T_p}, \tag{1}
$$

其中 $T_p$ 为脉冲宽度，$B$ 为调频带宽，$\operatorname{rect}(\cdot)$ 为 $[-1/2,1/2)$ 上的单位矩形窗。在一个包含 $M$ 个脉冲、脉冲重复间隔为 $T_r$ 的相参处理间隔（CPI）内，假设窄带单目标参数在 CPI 内恒定，则第 $m$ 个脉冲的基带目标回波可表示为

$$
s_m(t)=a\,p(t-\tau)\exp\{\mathrm{j}2\pi f_D(t+mT_r)\},\qquad m=0,\ldots,M-1, \tag{2}
$$

其中复常量 $a$ 表征目标散射幅度与初始相位，$\tau$ 为目标双程时延，$f_D$ 为目标多普勒频率。

DRFM 干扰机以采样周期 $T_s$、采样窗宽 $T_w$ 间歇截获雷达发射脉冲，记第 $\ell$ 个采样切片窗函数为 $w_\ell(t)$。每个切片按直接转发、重复转发或循环转发规则经一次或多次延迟重放，记其转发次数集合为 $\mathcal{R}_{m\ell}$、第 $r$ 次转发相对采样时刻的延迟为 $d_{\ell r}$，则第 $m$ 个脉冲内接收到的 ISRJ 信号可统一写作[1,2]

$$
j_m(t)=\sum_{\ell}\sum_{r\in\mathcal{R}_{m\ell}}\beta_{m\ell r}\,
w_{m\ell}(t-d_{m\ell r})\,p(t-d_{m\ell r}-\tau_J)\,
\exp\{\mathrm{j}2\pi\nu_{m\ell r}t\}, \tag{3}
$$

其中 $\tau_J$、$\beta_{m\ell r}$ 和 $\nu_{m\ell r}$ 分别表示基准时延、转发复增益和附加频偏。不同转发方式通过转发集合及其时延排列进入式（3）。局部窗与移位模板的乘积给出了三者共有的结构，因此下文以开窗模板为字典原子。有限个原子只能近似表示一般的窗形、时延与频偏组合；接收机在推理时仅使用已知发射模板和当前观测。

### 2.2 离散观测模型与同噪声恢复参考

以采样率 $f_s$ 对单脉冲基带信号采样 $T$ 点，得到复数观测向量 $\boldsymbol{y}\in\mathbb{C}^T$，并定义含噪恢复参考 $\boldsymbol{u}$：

$$
\boldsymbol{y}=\boldsymbol{s}+\boldsymbol{j}+\boldsymbol{\epsilon}\in\mathbb{C}^T,\qquad
\boldsymbol{u}\triangleq \boldsymbol{s}+\boldsymbol{\epsilon}, \tag{4}
$$

其中 $\boldsymbol\epsilon$ 为复高斯接收机噪声。参考 $\boldsymbol u$ 保留观测中的同一次噪声实现，因而扣除真实干扰即可恢复参考波形。无干扰输入应当原样通过处理器，这使背景改动具有明确的零基准。记恢复映射为 $F_\theta$，相应的修正量为 $C_\theta(\boldsymbol y)=\boldsymbol y-F_\theta(\boldsymbol y)$。由式（4）可得

$$
F_\theta(\boldsymbol{y})-\boldsymbol{u}=\boldsymbol{j}-C_\theta(\boldsymbol{y}). \tag{5}
$$

式（5）表明，同噪声参考下的波形恢复误差严格等价于干扰估计误差，且在无干扰输入下理想修正量恒为零。这使得处理器对干净噪声背景的误改写能够被精确、独立地量化。

### 2.3 共享背景四状态与目标响应正交分解

仅凭受扰含目标观测的恢复残差，无法分辨误差究竟来自干扰残留还是目标误伤。为此，在训练与离线评价中，对同一物理场景的同一组实现 $(\boldsymbol{s},\boldsymbol{j},\boldsymbol{\epsilon})$ 构造四种共享背景状态：

$$
\boldsymbol{y}_{00}=\boldsymbol{\epsilon},\quad
\boldsymbol{y}_{10}=\boldsymbol{s}+\boldsymbol{\epsilon},\quad
\boldsymbol{y}_{01}=\boldsymbol{j}+\boldsymbol{\epsilon},\quad
\boldsymbol{y}_{11}=\boldsymbol{s}+\boldsymbol{j}+\boldsymbol{\epsilon}, \tag{6}
$$

下标首位表示目标有无，次位表示干扰有无。在仿真中固定同一次干扰与噪声实现，再切换目标，就能测量目标的加入对输出产生的变化。训练与评价使用这种配对；推理时仅输入一条状态未知的观测。

在受扰背景下，定义加入目标所诱导的配对输出增量 $\boldsymbol{d}$ 及其失真误差 $\boldsymbol{\eta}$：

$$
\boldsymbol{d}\triangleq F_\theta(\boldsymbol{y}_{11})-F_\theta(\boldsymbol{y}_{01}),\qquad
\boldsymbol{\eta}\triangleq \boldsymbol{d}-\boldsymbol{s}=\boldsymbol{e}_{11}-\boldsymbol{e}_{01}, \tag{7}
$$

其中 $\boldsymbol{e}_{11}=F_\theta(\boldsymbol{y}_{11})-\boldsymbol{u}$、$\boldsymbol{e}_{01}=F_\theta(\boldsymbol{y}_{01})-\boldsymbol{\epsilon}$ 分别为两种受扰状态的恢复残差，且满足 $\|\boldsymbol{\eta}\|_2^2=\|\boldsymbol{e}_{11}\|_2^2+\|\boldsymbol{e}_{01}\|_2^2-2\operatorname{Re}(\boldsymbol{e}_{01}^H\boldsymbol{e}_{11})$。可见，两状态共有的干扰残余在取差时相互抵消，单看整体恢复误差无法推断目标响应是否受损。

进一步地，为在目标失真中精确区分“整体幅相变化”与“波形结构畸变”，对任意非零目标 $\boldsymbol{s}$ 将响应 $\boldsymbol{d}$ 正交投影至 $\boldsymbol{s}$ 方向：令 $g\triangleq \frac{\boldsymbol{s}^H\boldsymbol{d}}{\|\boldsymbol{s}\|_2^2}$ 为最佳公共复增益，$\boldsymbol{q}\triangleq \boldsymbol{d}-g\boldsymbol{s}$ 为与之正交的形状残差（$\boldsymbol{s}^H\boldsymbol{q}=0$）。由 $\boldsymbol{\eta}=(g-1)\boldsymbol{s}+\boldsymbol{q}$ 及勾股定理可得目标增量相对损伤的正交分解恒等式：

$$
\frac{\|\boldsymbol{\eta}\|_2^2}{\|\boldsymbol{s}\|_2^2}
=\underbrace{|g-1|^2}_{\text{复增益误差}}
+\underbrace{\frac{\|\boldsymbol{q}\|_2^2}{\|\boldsymbol{s}\|_2^2}}_{\text{正交形状误差}}. \tag{8}
$$

式（8）中，复增益 $g=|g|\mathrm{e}^{\mathrm{j}\varphi}$ 满足 $|g-1|^2=(|g|-1)^2+2|g|(1-\cos\varphi)$，即使幅度比 $|g|=1$，公共相位偏移 $\varphi$ 仍会贡献复增益误差；而第二项衡量经最佳复增益缩放后仍无法由原始目标波形解释的结构失真。在多脉冲 CPI 评价中，将单脉冲向量推广为 $M\times T$ 复矩阵并以 Frobenius 内积 $\langle\boldsymbol{A},\boldsymbol{B}\rangle_F=\operatorname{tr}(\boldsymbol{A}^H\boldsymbol{B})$ 计算式（8），即可分别衡量恢复器对目标幅相增益与相参波形形状的影响。

---

## 3 证据门控变量投影与复值残差精修

### 3.1 从同噪声参考到两次残差估计

式（5）把波形恢复转化为修正量估计：只要估计出应从观测中扣除的部分，剩余量就可以直接作为输出。式（3）进一步表明，干扰的部分结构已由发射模板给定。若令网络重新生成整段复波形，便放弃了这部分已知信息；若把全部修正限定在有限模板的张成空间，又会把表示误差一并留在输出中。

ReCoVP-Hybrid 将这两种误差分别处理。第一阶段估计模板能够解释的部分：网络给出候选的几何参数及其正则强度，线性求解给出各列的复系数。第二阶段接收这次分解的两侧，估计仍需施加的修正。记两阶段映射为 $\mathcal S_1$ 和 $\mathcal S_2$，则

$$
\widehat{\boldsymbol{j}}_1=\mathcal{S}_1(\boldsymbol{y}),\qquad
\widehat{\boldsymbol{u}}_1=\boldsymbol{y}-\widehat{\boldsymbol{j}}_1,\qquad
\boldsymbol{\delta}_2=\mathcal{S}_2(\widehat{\boldsymbol{u}}_1,\widehat{\boldsymbol{j}}_1),\qquad
\widehat{\boldsymbol{u}}=\widehat{\boldsymbol{u}}_1-\boldsymbol{\delta}_2, \tag{9}
$$

由式（9），最后一次相减只改变第一阶段输出中的残差。$\widehat{\boldsymbol j}_1$ 与 $\widehat{\boldsymbol u}_1$ 相加可还原观测，二者分别保留了已扣除和已保留的内容。图 1 中还有一项贯穿两阶段的区分：位置、窗形和门值由实值特征确定，波形及其修正量则保留复数表示。前者应对整体相位旋转保持不变，后者应随输入一起旋转。

![图 1　ReCoVP-Hybrid 的两阶段分解与恢复。输出端分别给出同噪声参考和模型估计。](../recovp_architecture_plate/v9/fig1_recovp_overview_zh.png)

不同方法对未知量的处理可归结为三种选择。片段检测后重构的方法首先确定边界[32,33]；优化展开方法将迭代步骤写成可学习层[4,34]；波形网络直接学习观测到输出的映射[16–19]。本文保留对位置和软窗的学习，但在每次前向中求解给定字典下的系数子问题。这个最优性只涉及复系数，字典本身仍由数据决定。

表 1 给出各结构选择及其对应的数学依据。算法 1 汇总单脉冲计算顺序。

**表 1　结构选择及其依据**

| 面临的核心物理/建模问题 | 既有方法或未处理时的局限 | 本文针对性创新设计 | 理论依据与实验验证 |
|---|---|---|---|
| 背景保持 | 任意修正可能改变原始噪声 | 将第一阶段修正限制在局部模板的列空间 | 式（17） |
| 自适应选峰 | 随机高峰也会入选 | 依据匹配证据调节各列的正则强度 | 式（18）与式（19） |
| 系数估计 | 模板相关时各系数相互影响 | 给定字典后联合求解正定系统 | 式（16）与式（17） |
| 有限字典 | 收缩偏差、表示残差和误扣成分同时存在 | 精修器保留分解的两侧作为输入 | 式（20）与式（21） |
| 幅相一致性 | 非线性修正可能依赖坐标轴方向 | 无偏置复卷积配合相位不变实门 | 式（23）至式（26） |
| 目标保真 | 平均波形误差混合多种失真 | 在共享背景上分解目标增量 | 式（7）与式（8） |

> **算法 1　ReCoVP-Hybrid 单脉冲推理流程**
> **输入：** 受扰复基带脉冲 $\boldsymbol{y}\in\mathbb{C}^T$；已知单位能量 LFM 发射模板 $\widetilde{\boldsymbol{p}}$。
> 1. 按式（10）计算 RMS 尺度 $r$ 与归一化观测 $\boldsymbol{x}=\boldsymbol{y}/r$；
> 2. 按式（11）提取 $4$ 路相位不变特征 $\boldsymbol{\phi}$，经 $1\text{D}$ U-Net 特征编码–解码器得到全局上下文特征 $\boldsymbol{h}\in\mathbb{R}^{13\times T}$；
> 3. 由模板相关幅值经最大池化选出 $K=16$ 个候选峰 $a_k$，按式（12）细化得到有界非整数时延 $\tau_k$；
> 4. 按式（13）在频域生成移位模板 $\boldsymbol{t}_k$，由多尺度匹配窗网络估计实窗 $\boldsymbol{m}_k$，按式（14）构建单位能量字典 $\boldsymbol{B}\in\mathbb{C}^{T\times 16}$；
> 5. 计算稳健噪声底 $\widehat{\sigma}^2$ 与逐原子匹配证据 $\rho_k$，按式（15）由证据门控头输出对角正则矩阵 $\boldsymbol{\Lambda}$，按式（17）在双精度下闭式求解 $\widehat{\boldsymbol{c}}$，得 $\widehat{\boldsymbol{j}}_1=r\boldsymbol{B}\widehat{\boldsymbol{c}}$ 与初步恢复 $\widehat{\boldsymbol{u}}_1=\boldsymbol{y}-\widehat{\boldsymbol{j}}_1$；
> 6. 将归一化双路信号 $(\widehat{\boldsymbol{u}}_1/r,\widehat{\boldsymbol{j}}_1/r)$ 及 $6$ 路相位不变条件特征 $\boldsymbol{\psi}$ 送入四级复值 U-Net 与脉冲级门控 MLP，按式（22）–（24）得到修正提案 $\widetilde{\boldsymbol{\delta}}$ 与标量门 $\alpha$；
> 7. 输出最终恢复波形 $\widehat{\boldsymbol{u}}=\widehat{\boldsymbol{u}}_1-r\alpha\widetilde{\boldsymbol{\delta}}$。

---

### 3.2 第一阶段：匹配滤波引导的局部开窗字典构建

局部字典需要回答两个问题：模板应移到哪里，移位后的哪些样点属于同一段局部响应。前者确定时延，后者确定时间窗。二者共同决定式（14）的列空间，复幅度到下一节再估计。

**尺度归一化与相位不变特征提取。** 雷达回波幅度跨度极大。对非零输入 $\boldsymbol{y}$，先按均方根（RMS）幅度实施齐次归一化（全零输入单独置 $r=1,\;\boldsymbol{x}=\boldsymbol{0}$）：

$$
r(\boldsymbol{y})=\left(\frac{1}{T}\sum_{n=0}^{T-1}|y_n|^2\right)^{1/2},\qquad
\boldsymbol{x}=\frac{\boldsymbol{y}}{r(\boldsymbol{y})}. \tag{10}
$$

所有内部估计均在归一化坐标 $\boldsymbol{x}$ 下完成，最终乘回 $r(\boldsymbol{y})$ 还原物理量纲。随后，利用单位能量发射模板 $\widetilde{\boldsymbol{p}}$ 计算匹配相关幅值 $\boldsymbol{a}=|\boldsymbol{x}\star\widetilde{\boldsymbol{p}}|$，并在每个采样点 $n$ 构造 $4$ 路实值特征：

$$
\boldsymbol{\phi}_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}(\ell_n),\;\operatorname{Im}(\ell_n)\,\big]^\top,\qquad
\ell_n=x_n x_{n-1}^*,\quad \ell_0=0. \tag{11}
$$

$|x_n|$ 描述局部包络，$a_n$ 描述与模板的相关幅值，$\ell_n$ 的相位记录相邻样点的相位差。整体相位旋转在共轭乘积中抵消，因此这四路实值特征可以用于定位和估窗，同时保留相对相位信息。三级一维 U-Net 编码器以 $4\to13\to26\to44$ 个通道、$T\to T/2\to T/4$ 的时间长度提取上下文，采用组归一化[38]和 ReLU。两次上采样与同尺度跳连将上下文对齐至原始采样位置，得到各候选共用的特征 $\boldsymbol h\in\mathbb R^{13\times T}$。

**候选时延选取与有界亚采样细化。** 基于观测与未归一化 LFM 模板的相关幅值，在有效索引 $2\le n\le T-3$ 内通过 $13$ 点最大池化提取局部极大值，按幅值降序选出最小间隔不少于 $6$ 点的前 $K=16$ 个候选整数位置 $a_k$（局部峰不足时按幅值补足，并列时取较小索引）。由于真实转发延迟往往落在非整数采样位置，且附加频偏 $\nu_{m\ell r}$ 会沿距离–多普勒耦合方向引起匹配峰轻微偏移，对每个候选 $a_k$ 拼接其邻域共享特征、全局池化特征、归一化位置与峰值线索构成 $59$ 维向量 $\boldsymbol{h}_k$，经两层感知机（$59\to 64\to 1$）输出有界细化时延：

$$
\tau_k=a_k+2\tanh\!\big(f_\tau(\boldsymbol{h}_k)\big). \tag{12}
$$

有界偏移只修正整数候选附近的定位误差。初始候选未覆盖的片段无法仅凭这一步补回，这一限制在式（20）中体现为字典外残差。

**频域亚采样移位与多尺度局部窗估计。** 为支持非整数时延 $\tau_k$ 的可微梯度反传，在 $N=4096$ 点离散频域对补零后的单位能量模板谱 $\widetilde{\boldsymbol{P}}$ 施加线性相移，再截断回脉宽 $T$：

$$
\boldsymbol{t}_k=\mathcal{T}_T\,\mathcal{F}_N^{-1}\Big[\widetilde{\boldsymbol{P}}\odot\exp(-\mathrm{j}2\pi\boldsymbol{f}\tau_k)\Big], \tag{13}
$$

其中 $\boldsymbol{f}$ 为归一化频率向量，$\mathcal{T}_T$ 表示截取前 $T$ 点。移位模板 $\boldsymbol{t}_k$ 确定了完整的 LFM 轨迹，但按式（3），ISRJ 片段仅占据有限时间支撑。为此，对每个候选将观测与移位模板做逐点去斜共轭乘积 $\boldsymbol{x}\odot\boldsymbol{t}_k^*$——与 $\boldsymbol{t}_k$ 相干的干扰片段经去斜后呈现近似常数的平稳复包络（高幅值、零相邻相位差），不匹配区域则表现为快速旋转相位。分别以 $5$、$15$、$31$ 点三尺度滑动平均提取包络幅值及相邻共轭积实虚部（共 $9$ 路候选专属匹配特征，兼顾窄切片与宽切片），与 $13$ 路共享特征 $\boldsymbol{h}$ 拼接为 $22$ 路输入，经共享逐点卷积网络（$22\to 12\to 1$，接 $\operatorname{sigmoid}$、三点平滑及下限为 $0.05$ 的峰值归一化）输出实值时间窗 $\boldsymbol{m}_k\in[0,1]^T$。最终单位能量字典原子与字典矩阵定义为

$$
\boldsymbol{b}_k=\frac{\boldsymbol{m}_k\odot\boldsymbol{t}_k}{\|\boldsymbol{m}_k\odot\boldsymbol{t}_k\|_2+10^{-12}},\qquad
\boldsymbol{B}=[\boldsymbol{b}_1,\ldots,\boldsymbol{b}_K]\in\mathbb{C}^{T\times K}. \tag{14}
$$

所有候选共享同一窗网络，不同原子因时延位置与去斜匹配特征不同而生成专属时间支撑。需说明的是，字典原子无需与物理干扰片段一一对应：多个原子可协同表征同一复杂片段，单个原子的多峰时间窗亦可覆盖同延迟序列中的相邻重放切片。

---

### 3.3 证据门控闭式变量投影与统计机理分析

候选入选表示该位置与模板的相关幅值相对较高。它是否足以支持从观测中扣除一个复分量，还取决于背景起伏的大小，以及其他候选能否解释同一部分能量。前一问题决定逐列的正则强度，后一问题由所有列的联合拟合处理。

**证据门控正则与闭式正规方程。** 由于相邻候选间距最小仅 $6$ 个采样点，字典列间高度相关，直接最小二乘求解极易出现病态震荡与能量泄漏。为此，引入稳健背景噪声方差估计 $\widehat{\sigma}^2$（对归一化观测经三次反距离加权迭代求复中心，再取到中心距离平方的中位数除以 $\ln 2$），并定义第 $k$ 个原子的归一化匹配证据强度 $\rho_k\triangleq |\boldsymbol{b}_k^H\boldsymbol{x}|^2/\widehat{\sigma}^2$。正则头（$61\to 16\to 1$）结合候选特征输出实数修正量 $v_k$，以物理证据偏置锚定对角正则权重：

$$
z_k=v_k+2\big[\ln 9-\ln(1+\rho_k)\big],\qquad
\lambda_k=10^{-4}+\exp\!\big\{30\tanh(z_k/30)\big\},\qquad
\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_K). \tag{15}
$$

对给定的学习项 $v_k$，式（15）使 $\lambda_k$ 随 $\rho_k$ 的增大而减小。匹配证据弱的列因而承担较大的系数惩罚。这个关系调节的是拟合代价，某一列最终承担多少修正仍取决于它与其他列的相关性。给定 $(\boldsymbol B,\boldsymbol\Lambda)$ 后，复系数由下式联合确定。

$$
\widehat{\boldsymbol{c}}=\arg\min_{\boldsymbol{c}\in\mathbb{C}^K}\;
\|\boldsymbol{x}-\boldsymbol{B}\boldsymbol{c}\|_2^2+\boldsymbol{c}^H\boldsymbol{\Lambda}\boldsymbol{c}. \tag{16}
$$

令目标函数关于 $\boldsymbol{c}^*$ 的 Wirtinger 导数为零，得到正规方程与第一阶段线性投影算子 $\boldsymbol{P}$：

$$
(\boldsymbol{B}^H\boldsymbol{B}+\boldsymbol{\Lambda})\widehat{\boldsymbol{c}}=\boldsymbol{B}^H\boldsymbol{x},\qquad
\widehat{\boldsymbol{j}}_1=r\boldsymbol{B}\widehat{\boldsymbol{c}}=\boldsymbol{P}\boldsymbol{y},\qquad
\boldsymbol{P}\triangleq \boldsymbol{B}(\boldsymbol{B}^H\boldsymbol{B}+\boldsymbol{\Lambda})^{-1}\boldsymbol{B}^H. \tag{17}
$$

对非零 $\boldsymbol v$，正规方程的二次型为 $\|\boldsymbol B\boldsymbol v\|_2^2+\sum_k\lambda_k|v_k|^2>0$，故系数解唯一。实现直接用双精度复数求解线性系统，无须显式形成逆矩阵[31,39]。这里的 $\boldsymbol P$ 是正则化拟合算子，一般不满足正交投影的幂等性。

下列两个界分别回答不同的问题：给定与噪声独立的表示，平均会拟合多少噪声；当表示也由当前观测生成时，还能对这条观测的改动给出什么保证。

**命题 1（固定表示下的谱收缩性质）。** 若字典 $\boldsymbol{B}$ 固定且 $\boldsymbol{\Lambda}\succ 0$，则 $\boldsymbol{P}$ 为 Hermitian 半正定矩阵；记 $\boldsymbol{B}\boldsymbol{\Lambda}^{-1/2}$ 的奇异值为 $\sigma_1\ge\cdots\ge\sigma_K$，则 $\boldsymbol{P}$ 对应正奇异值的非零特征值为 $\mu_k=\sigma_k^2/(1+\sigma_k^2)\in(0,1)$，且有效自由度满足 $\operatorname{tr}(\boldsymbol{P})=\sum_{k=1}^K \sigma_k^2/(1+\sigma_k^2)<K$。从而对任意非零输入 $\boldsymbol{y}$ 有 $\|\boldsymbol{P}\boldsymbol{y}\|_2<\|\boldsymbol{y}\|_2$，且残差算子 $\boldsymbol{I}-\boldsymbol{P}$ 在固定表示下非扩张。

**推论 1（固定字典的独立噪声界与自适应选峰的选择偏差）。** 若固定 $(\boldsymbol{B},\boldsymbol{\Lambda})$ 并以与之独立的复高斯白噪声 $\boldsymbol{\epsilon}\sim\mathcal{CN}(\boldsymbol{0},\sigma^2\boldsymbol{I}_T)$ 评估，由 $\mathbb{E}\|\boldsymbol{P}\boldsymbol{\epsilon}\|_2^2=\sigma^2\operatorname{tr}(\boldsymbol{P}^2)$ 与 $\mu_k^2\le \mu_k$ 立得

$$
\frac{\mathbb{E}\|\boldsymbol{P}\boldsymbol{\epsilon}\|_2^2}{\mathbb{E}\|\boldsymbol{\epsilon}\|_2^2}
=\frac{\operatorname{tr}(\boldsymbol{P}^2)}{T}\le \frac{\operatorname{tr}(\boldsymbol{P})}{T}<\frac{K}{T}. \tag{18}
$$

当 $K=16,T=1800$ 时，固定字典的参照值为 $K/T=0.89\%$。实际字典与待拟合观测共享同一噪声实现，选峰会偏向较大的随机起伏。作为量级估计，若各位置的匹配能量是独立单位均值指数变量、所选原子近似正交，则前 $K$ 大能量的期望之和为 $K(1+H_T-H_K)$，其中 $H_n$ 为调和数。相对于平均总能量 $T$，该比值约为 $5.1\%$。冻结模型将正则换成近零常数后测得的第一阶段纯噪声改动为 $5.6\%$（表 7）。前者来自理想化近似，后者来自实际自适应字典；两者说明了选择偏差的量级，式（18）仍只适用于独立情形。

**推论 2（证据门控下的逐样本能量界）。** 对任意非零观测 $\boldsymbol{y}$ 及各列范数不超过 1的观测自适应字典 $\boldsymbol{B}$，设 $\lambda_{\min}=\min_k \lambda_k>0$，则无须独立性假设，逐样本恒有

$$
\frac{\|\widehat{\boldsymbol{j}}_1\|_2^2}{\|\boldsymbol{y}\|_2^2}
\le \frac{K\,\widehat{\sigma}^2}{T\,\lambda_{\min}^2}\sum_{k=1}^K \rho_k. \tag{19}
$$

*证明：* 记 $\boldsymbol{G}=\boldsymbol{B}^H\boldsymbol{B}$，$\boldsymbol{v}=(\boldsymbol{G}+\boldsymbol{\Lambda})^{-1}\boldsymbol{B}^H\boldsymbol{x}$。由式（14）的列归一化，有 $\|\boldsymbol{G}\|_2\le\operatorname{tr}(\boldsymbol{G})\le K$，故 $\|\boldsymbol{B}\boldsymbol{v}\|_2^2=\boldsymbol{v}^H\boldsymbol{G}\boldsymbol{v}\le K\|\boldsymbol{v}\|_2^2$；又 $\boldsymbol{G}\succeq 0$ 使 $\boldsymbol{G}+\boldsymbol{\Lambda}$ 的最小特征值不小于 $\lambda_{\min}$，故 $\|\boldsymbol{v}\|_2\le \|\boldsymbol{B}^H\boldsymbol{x}\|_2/\lambda_{\min}$。结合 $\|\boldsymbol{B}^H\boldsymbol{x}\|_2^2=\widehat{\sigma}^2\sum_{k=1}^K \rho_k$ 与 $\|\boldsymbol{y}\|_2^2=r^2\|\boldsymbol{x}\|_2^2=r^2 T$ 即证式（19）。$\square$

式（19）把背景保持与可观测的匹配强度联系起来。在证据总量有限、各列均受到较强收缩时，该样本的修正能量随之受限。纯噪声也可能偶然产生强证据，因而这个界不能单凭输入类别给出固定的小改动值。第 4.4 节在同一检查点上直接测量这种改动。

在理清背景保护机理后，进一步考察第一阶段为何不能单独胜任完整恢复。将真实干扰正交分解为字典列空间内外两部分：$\boldsymbol{j}=\boldsymbol{B}\boldsymbol{c}^\star+\boldsymbol{j}_\perp$，其中 $\boldsymbol{c}^\star$ 为 $\boldsymbol{j}$ 在 $\operatorname{span}(\boldsymbol{B})$ 上的最小二乘系数且 $\boldsymbol{B}^H\boldsymbol{j}_\perp=\boldsymbol{0}$。

**命题 2（第一阶段误差三项分解）。** 在命题 1 条件下，第一阶段初步恢复误差精确满足

$$
\widehat{\boldsymbol{u}}_1-\boldsymbol{u}
=\underbrace{\boldsymbol{B}(\boldsymbol{B}^H\boldsymbol{B}+\boldsymbol{\Lambda})^{-1}\boldsymbol{\Lambda}\boldsymbol{c}^\star}_{\text{正则收缩偏差}}
+\underbrace{\boldsymbol{j}_\perp}_{\text{字典外表示残差}}
-\underbrace{\boldsymbol{P}(\boldsymbol{s}+\boldsymbol{\epsilon})}_{\text{目标与噪声泄漏}}. \tag{20}
$$

与此同时，由于 $\boldsymbol{B}$ 与 $\boldsymbol{\Lambda}$ 均由观测自适应生成，在无目标受扰背景 $\boldsymbol{y}_0=\boldsymbol{j}+\boldsymbol{\epsilon}$ 上叠加目标 $\boldsymbol{s}$ 时，算子会从 $\boldsymbol{P}_0=\boldsymbol{P}(\boldsymbol{y}_0)$ 切换为 $\boldsymbol{P}_1=\boldsymbol{P}(\boldsymbol{y}_0+\boldsymbol{s})$。第一阶段单脉冲输出 $F_1(\boldsymbol{y})=(\boldsymbol{I}-\boldsymbol{P}(\boldsymbol{y}))\boldsymbol{y}$ 的目标增量误差满足

$$
\boldsymbol{\eta}_1=F_1(\boldsymbol{y}_0+\boldsymbol{s})-F_1(\boldsymbol{y}_0)-\boldsymbol{s}
=-\boldsymbol{P}_1\boldsymbol{s}-(\boldsymbol{P}_1-\boldsymbol{P}_0)\boldsymbol{y}_0, \qquad
\|\boldsymbol{\eta}_1\|_2\le \|\boldsymbol{P}_1\boldsymbol{s}\|_2+\|\boldsymbol{P}_1-\boldsymbol{P}_0\|_2\|\boldsymbol{y}_0\|_2. \tag{21}
$$

式（20）的前两项解释为何第一阶段会少扣：字典内的成分受正则收缩，字典外的分量则完全不进入系数解。第三项带负号，表示参考波形中被一同扣去的部分。式（21）又表明，加入目标还可能改变算子，使同一背景受到不同处理。这些项在单次观测中无法分别读出，误差恒等式也没有给它们分配实测占比；它决定的是下一阶段应当看到哪些信息。

---

### 3.4 保留幅相关系的双流残差精修

若只传递初步恢复，精修器可以观察剩余波形，却无法直接对照哪些结构刚被第一阶段扣除。由式（20），剩余干扰和误扣目标需要方向不同的补偿，因此精修器同时保留分解的两侧。

**双路输入。** 令 $\boldsymbol r_1=\widehat{\boldsymbol u}_1/r$、$\boldsymbol j_1=\widehat{\boldsymbol j}_1/r$。两者相加仍是归一化观测，双路表示并未增加测量信息。它显式提供了第一阶段作出的分配，使精修器能在对应时间位置比较保留量与扣除量的包络及相对相位。这里的两个输入与下文的实、复双流含义不同：前者指波形来源，后者指计算分工。

网络主干采用无偏置复值一维卷积（bias-free complex convolution）[42]：对复权重 $\boldsymbol{W}=\boldsymbol{W}_R+\mathrm{j}\boldsymbol{W}_I$ 与复特征 $\boldsymbol{z}=\boldsymbol{z}_R+\mathrm{j}\boldsymbol{z}_I$，卷积展开为

$$
\boldsymbol{W}*\boldsymbol{z}=(\boldsymbol{W}_R*\boldsymbol{z}_R-\boldsymbol{W}_I*\boldsymbol{z}_I)+\mathrm{j}(\boldsymbol{W}_R*\boldsymbol{z}_I+\boldsymbol{W}_I*\boldsymbol{z}_R). \tag{22}
$$

显式移除所有复卷积层的加性偏置项，使每一线性层均严格满足齐次性 $\boldsymbol{W}*(c\boldsymbol{z})=c(\boldsymbol{W}*\boldsymbol{z})$，确保复信号经全局复缩放时不引入相移畸变。

**相位不变实值径向门与四级多膨胀率复值 U-Net。** 复值深度网络的设计痛点在于非线性激活：若对实部和虚部分别施加 ReLU 或 tanh，相位旋转会改变实虚部符号，从而破坏等变性。如图 2(b) 所示，本文将全部非线性集中到相位不变的实值控制支路中，构造仅调制模长而不改变相位的**逐点实值径向门**。对每层无偏置复卷积的输出 $\boldsymbol{v}$，门控调制定义为

$$
\boldsymbol{v}_{\mathrm{gate}}=\boldsymbol{g}\odot\boldsymbol{v},\qquad
\boldsymbol{g}=\operatorname{sigmoid}\!\Big(\operatorname{SiLU}\big(\mathcal{K}[\log(|\boldsymbol{v}|_\varepsilon+10^{-3}),\,\boldsymbol{\psi}]\big)\Big),\qquad
|v|_\varepsilon=\sqrt{|v|^2+10^{-14}}, \tag{23}
$$

其中 $\mathcal K$ 为实值卷积。条件特征 $\boldsymbol\psi$ 包含六个通道：两路输入各自的逐点对数幅值，$\boldsymbol r_1$ 相邻共轭积的实、虚部，以及 $\boldsymbol r_1\odot\boldsymbol j_1^*$ 的实、虚部。最后两项保留两路信号在同一位置的相对幅相；各层通过平均池化对齐条件特征。与带加性偏移的调制[37]相比，式（23）以正实数逐点乘复特征，只改变该特征的模长。$\operatorname{sigmoid}(\operatorname{SiLU}(\cdot))$ 的下界约为 0.431，因此这种层内门本身不会将特征压到零。在图 2(b) 含恒等跳连的块中，式（23）给出的门控分量还需与输入相加。 这里以 $\boldsymbol v_{\mathrm{gate}}$ 表示门控分量。

如图 2(a) 所示，精修主干为四级对称复值 U-Net：复通道数随层级递增为 $9\to 13\to 17\to 21$，时间长度经复数平均池化（$\downarrow 2$）依次缩减为 $T\to T/2\to T/4\to T/8$；每级采用图 2(b) 所示的相位等变复值残差块[36]；在 $T/8\times 21$ 瓶颈处串联膨胀率为 $d=1,2,4$ 的三个复值残差块，在不牺牲分辨率的前提下大幅拓展时间感受野，以覆盖重复与循环转发形成的跨数十样点周期残余；解码端经复数线性插值上采样（$\uparrow 2$）与同尺度跳跃连接恢复至全长，末层由无偏置 $1\times 1$ 复卷积输出单通道精修提案 $\widetilde{\boldsymbol{\delta}}\in\mathbb{C}^T$。

![图 2　第二阶段复值精修网络微观结构。(a) 四级复值 U-Net，采用平均池化下采样、线性插值上采样、同尺度跳连与三联膨胀瓶颈（$d=1,2,4$）；(b) 相位等变复值残差块内部双流结构，主路以无偏置复卷积传递幅相，实值控制路以特征对数模长与条件特征 $\boldsymbol{\psi}$ 生成正实值径向门 $\boldsymbol{g}$，仅缩放模长而不改变相位。](../recovp_architecture_plate/v8/fig2_complex_refiner.png)

**整条脉冲的修正幅度。** 层内门 $\boldsymbol g$ 调节各时间位置与通道的特征；输出端还需要决定本条脉冲采用多少修正提案。为此，对六路条件特征分别取均值、标准差与第 95 百分位数，再加入第一阶段干扰估计与观测的能量比、初步恢复经匹配滤波后的峰均功率比。所得 20 维实值统计量 $\boldsymbol h_\alpha$ 经 $20\to4\to1$ 的感知机产生标量门 $\alpha$。

$$
\alpha=\operatorname{sigmoid}\!\big(f_\alpha(\boldsymbol{h}_\alpha)\big)\in(0,1),\qquad
\boldsymbol{\delta}_2=r\,\alpha\,\widetilde{\boldsymbol{\delta}}. \tag{24}
$$

记第一阶段误差为 $\boldsymbol{e}_1=\widehat{\boldsymbol{u}}_1-\boldsymbol{u}$。由 $\widehat{\boldsymbol{u}}-\boldsymbol{u}=\boldsymbol{e}_1-\boldsymbol{\delta}_2$ 直接展开，可得单脉冲精修有效性的精确充要恒等式：

$$
\|\widehat{\boldsymbol{u}}-\boldsymbol{u}\|_2^2-\|\boldsymbol{e}_1\|_2^2
=\|\boldsymbol{\delta}_2\|_2^2-2\operatorname{Re}(\boldsymbol{e}_1^H\boldsymbol{\delta}_2). \tag{25}
$$

式（25）无需独立性或线性化近似，对任意单条脉冲精确成立：精修降低恢复误差当且仅当修正量与真实误差方向足够一致且步长满足 $\|\boldsymbol{\delta}_2\|_2^2<2\operatorname{Re}(\boldsymbol{e}_1^H\boldsymbol{\delta}_2)$。给定非零提案 $\widetilde{\boldsymbol{\delta}}$ 时，使该二次式最小的事后最优标量参照为 $\alpha^\star=\operatorname{clip}_{[0,1]}\!\big(\operatorname{Re}(\boldsymbol{e}_1^H\widetilde{\boldsymbol{\delta}})/(r\|\widetilde{\boldsymbol{\delta}}\|_2^2)\big)$（其中真实误差 $\boldsymbol{e}_1$ 仅作理论分析参照；实际盲推理中的 $\operatorname{sigmoid}$ 门在开区间 $(0,1)$ 内由数据驱动调节）。式（25）也说明，方向合适的提案仍可能因幅度过大而增加误差，脉冲门调节的正是这一幅度。

**全模型复数缩放等变性与复杂度分析。** 综合第一阶段的相位不变字典与第二阶段的双流结构，ReCoVP-Hybrid 具备如下群等变性质[43]（完整证明见附录 A）：

**命题 3（理想映射的 $\mathbb{C}^*$-复数缩放等变性）。** 固定已知发射模板 $\widetilde{\boldsymbol{p}}$，对任意非零观测 $\boldsymbol{y}\in\mathbb{C}^T\setminus\{\boldsymbol{0}\}$ 及任意非零复缩放因子 $c=|c|\mathrm{e}^{\mathrm{j}\varphi}\in\mathbb{C}^*$，在式（10）齐次归一化、一致的峰值并列处理规则与精确算术下，ReCoVP-Hybrid 满足

$$
F_\theta(c\boldsymbol{y})=c\,F_\theta(\boldsymbol{y}). \tag{26}
$$

命题 3 讨论对整条观测共同施加的复数缩放。归一化吸收尺度变化，实值门保持不变，复值支路保留相位变化，最后乘回尺度即可恢复幅度关系。仅改变目标相对于背景的强度会改变输入的相对结构，不在此命题的条件内。

表 2 汇总了 ReCoVP-Hybrid 各模块的输入输出维度与参数分布。全模型总有效实参数仅 **$57{,}525$ 个**（每个复数参数计为 $2$ 个实参数），其中第一阶段特征/时延/窗/正则头占 $28{,}948$ 个，第二阶段复值精修网络与脉冲门占 $28{,}577$ 个，字典频域移位与 FP64 闭式线性求解本身零可训练参数。计算复杂度方面，模板相关与频域移位为 $\mathcal{O}(KN\log N)$，构建 Gram 矩阵 $\boldsymbol{B}^H\boldsymbol{B}$ 为 $\mathcal{O}(TK^2)$，求解 $K\times K$ 正定系统为 $\mathcal{O}(K^3)$，两阶段卷积网络均与脉长 $T$ 成线性关系。

**表 2　ReCoVP-Hybrid 各模块接口、结构与有效实参数构成（单脉冲，省略批量维）**

| 阶段 | 模块名称 | 输入 $\to$ 输出尺寸 | 核心结构与实现 | 主要作用 |
|---|---|---|---|---|
| Stage 1 | RMS 归一化 | $\mathbb{C}^{1800}\to\mathbb{C}^{1800}$，标量 $r$ | 式（10）齐次缩放 | 统一动态范围并保留物理输出尺度 |
| Stage 1 | 特征编码–解码器 | $\mathbb{R}^{4\times 1800}\to\mathbb{R}^{13\times 1800}$ | $1\text{D}$ U-Net（宽 $13/26/44$，GN+ReLU） | 融合局域能量、匹配度与全局重复上下文 |
| Stage 1 | 候选选取与时延细化 | 相关幅值 $\to 16$ 个实数时延 $\tau_k$ | $13$ 点最大池化（间隔 $\ge 6$）；$59\to 64\to 1$ MLP | 定位主峰并吸收 $\pm 2$ 点内亚采样与频偏偏移 |
| Stage 1 | 多尺度窗与字典组装 | $\mathbb{R}^{22\times 1800}\to\mathbb{C}^{1800\times 16}$ | $5/15/31$ 点去斜平滑；$22\to 12\to 1$ 逐点卷积 | 生成逐候选自适应局部开窗 LFM 原子 $\boldsymbol{B}$ |
| Stage 1 | 证据门控与变量投影 | $\boldsymbol{B},\boldsymbol{x}\to\widehat{\boldsymbol{j}}_1,\widehat{\boldsymbol{u}}_1\in\mathbb{C}^{1800}$ | $61\to 16\to 1$ 正则头；FP64 $16\times 16$ 闭式求解 | 依据 $\rho_k$ 压制无证据原子，解析求解复系数 |
| Stage 2 | 复值编码器与膨胀瓶颈 | $\mathbb{C}^{2\times 1800}\to\mathbb{C}^{21\times 225}$ | 无偏置复卷积 + 径向门 $\boldsymbol{g}$；宽 $9/13/17/21$；瓶颈 $d=1,2,4$ | 在严格相位等变下聚合跨切片多尺度残余 |
| Stage 2 | 复值解码器与输出头 | $\mathbb{C}^{21\times 225}\to\mathbb{C}^{1800}$ | 三次线性上采样 + 跳连；$1\times 1$ 无偏置复卷积 | 重建全分辨率复数残差精修提案 $\widetilde{\boldsymbol{\delta}}$ |
| Stage 2 | 脉冲级标量门 | $\mathbb{R}^{20}\to \alpha\in(0,1)$ | $20\to 4\to 1$ MLP + $\operatorname{sigmoid}$ | 按脉冲全局证据调控精修采用比例，守护干净背景 |
| 合计 | **ReCoVP-Hybrid** | $\mathbb{C}^{1800}\to\mathbb{C}^{1800}$ | **Stage 1: $28{,}948$；Stage 2: $28{,}577$** | **总有效实参数 $57{,}525$** |

图 3 给出同一脉冲的相关响应及其字典。保留原子编号可以把每一列的局部支撑与该列的证据条对应起来。证据条表示输入与原子的匹配程度，具体重构贡献还取决于联合求得的复系数。

![图 3　同一仿真脉冲的匹配滤波幅值与局部字典。左图各行使用输入峰值为共同参考，两个阶段输出的峰值位于同一延迟单元，分别为 −14.78 dB 与 −20.20 dB。右图按原始字典列号排列，横条为同编号原子的相对证据。](../recovp_architecture_plate/v8/fig3_single_pulse_mechanism.png)

---

### 3.5 与两阶段分解对应的四状态监督

结构给出了允许的修正形式，训练参考进一步规定每次修正应保留什么。无干扰输入的理想修正为零；对共享同一干扰的两条输入，加入目标也不应改变理想修正量。前一要求可以逐条监督，后一要求则须显式比较一对输出。基于式（6）的共享背景四状态，令状态 $ab\in\{00,10,01,11\}$ 的理想修正量为 $\boldsymbol{j}^\star_{ab}=b\,\boldsymbol{j}$、含噪参考为 $\boldsymbol{u}_{ab}=\boldsymbol{\epsilon}+a\boldsymbol{s}$，记 $\langle\cdot\rangle$ 为训练样本、脉冲与状态上的算术平均。对任一阶段修正量 $C$，首先定义时域波形损失、脉冲压缩损失与共享背景目标增量损失：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{wav}}(C)&=\left\langle\frac{\|C(\boldsymbol{y}_{ab})-\boldsymbol{j}^\star_{ab}\|_2^2}{\max(\|\boldsymbol{u}_{ab}\|_2^2,10^{-12})}\right\rangle, \qquad
\mathcal{L}_{\mathrm{pc}}(C)=\left\langle\frac{\|\mathcal{H}[C(\boldsymbol{y}_{ab})-\boldsymbol{j}^\star_{ab}]\|_2^2}{\max(\|\mathcal{H}\boldsymbol{u}_{ab}\|_2^2,10^{-12})}\right\rangle, \\
\mathcal{L}_{\mathrm{tar}}(C)&=\left\langle\frac{\|C(\boldsymbol{y}_{11})-C(\boldsymbol{y}_{01})\|_2^2}{\max(\|\boldsymbol{s}\|_2^2,10^{-12})}\right\rangle,
\end{aligned} \tag{27}
$$

其中 $\mathcal{H}$ 为已知发射模板的零填充匹配滤波算子。三项损失协同作用：$\mathcal{L}_{\mathrm{wav}}$ 在无干扰状态 $00,10$ 上直接以零修正监督背景透明性，并以参考能量归一化使不同信噪比样本贡献均衡；$\mathcal{L}_{\mathrm{pc}}$ 参照 CVEDNet[19]在脉压域对齐相干响应；由 $F(\boldsymbol{y}_{11})-F(\boldsymbol{y}_{01})-\boldsymbol{s}=-[C(\boldsymbol{y}_{11})-C(\boldsymbol{y}_{01})]$ 可知，$\mathcal{L}_{\mathrm{tar}}$ 直接惩罚式（21）中“直接投影泄漏 + 算子切换漂移”的总目标损伤。

进一步针对雷达虚警主要源自无目标受扰帧中**少数极端相干残余峰值**（其在全时域均方误差中占比极小、对 $\mathcal{L}_{\mathrm{wav}}$ 不敏感）的特点，构造距离–多普勒残余尾峰损失。对无目标受扰状态 $\boldsymbol{y}_{01}$，取纯干扰残余 $\boldsymbol{v}=\boldsymbol{j}-C(\boldsymbol{y}_{01})$，对 CPI 内 $M$ 个脉冲执行匹配滤波与 $M$ 点慢时间 FFT 得到 RD 功率图；以同次噪声在全 RD 单元上的平均功率归一化，选取有效检测距离区间 $[36,1165)$ 内前 $8$ 个最大残余功率比 $q_l$（单位 $\text{dB}$，$l=1,\ldots,8$）。以理想二维 CA-CFAR 门限因子 $\gamma=N_r(p_0^{-1/N_r}-1)$ 定义参考水平 $q_0=10\log_{10}\gamma$（$N_r=436,p_0=10^{-6}$），定义分段光滑的尾峰惩罚及两阶段联合总目标：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{tail}}(C)&=\frac{1}{q_0}\left\langle\Big[3\ln\!\big(1+\mathrm{e}^{(q_l-q_0)/3}\big)-3\ln 2\Big]_+\right\rangle_{l=1,\ldots,8}, \\
\mathcal{L}_{\mathrm{stage}}(C)&=\mathcal{L}_{\mathrm{wav}}(C)+0.1\,\mathcal{L}_{\mathrm{pc}}(C)+\mathcal{L}_{\mathrm{tar}}(C)+0.05\,\mathcal{L}_{\mathrm{tail}}(C), \\
\mathcal{L}&=\mathcal{L}_{\mathrm{stage}}(C_{\mathrm{final}})+0.25\,\mathcal{L}_{\mathrm{stage}}(C_1),
\end{aligned} \tag{28}
$$

其中 $[x]_+=\max(x,0)$，$C_1=\widehat{\boldsymbol{j}}_1$，$C_{\mathrm{final}}=\widehat{\boldsymbol{j}}_1+\boldsymbol{\delta}_2$。$\mathcal{L}_{\mathrm{tail}}$ 对超过参考电平的入选峰值施加惩罚，低于或等于参考电平时该项为零。辅助项使第一阶段在联合训练中直接受到监督，两个阶段的参数同时更新。优化采用 Adam[44]（$\beta_1=0.9,\;\beta_2=0.999,\;\varepsilon=10^{-8}$，无权重衰减），学习率第 $1$ 轮线性预热至 $10^{-3}$，随后按余弦退火于第 $128$ 轮降至 $2\times 10^{-5}$、第 $256$ 轮降至 $2\times 10^{-6}$；有效批量为 $32$ 条记录（$4$ 个微批次累积，梯度范数裁剪为 $5$），共训练 $256$ 轮（$12{,}288$ 次更新），统一取末轮权重，不依据开发集挑选检查点。

---

## 4 仿真实验与机理分析

式（19）给出背景改动的上界，式（20）解释第一阶段的剩余误差，式（8）则区分目标增益和形状变化。以下分别考察这些量在同一检查点的两个输出之间如何变化，以及它们能否解释与同预算模型之间的差异。

### 4.1 仿真设置、评价指标与统一统计口径

每个 CPI 包含 $M=8$ 个脉冲，组内目标时延、幅度与多普勒恒定并按式（2）演化慢时间相位，噪声按脉冲独立生成。每组受扰脉冲数随机取自 $\{1,2,4,6,8\}$，各受扰脉冲的切片与转发参数独立抽取。同一物理场景共享目标与噪声，分别生成直接、重复和循环三种转发变体。$\mathrm{SNR}$ 严格定义为目标有效支撑内平均功率与噪声功率之比，$\mathrm{JSR}$ 定义为干扰非零支撑内平均功率与目标有效支撑内平均功率之比（全篇统一采用原生 $\mathrm{SNR}$ 与 $\mathrm{JSR}$ 口径）。主要仿真参数与互不重叠的多用途数据集划分见表 3。

**表 3　雷达与 ISRJ 仿真参数及多阶段实验数据集划分**

| 类别 | 参数/数据集项 | 取值与配置说明 |
|---|---|---|
| 雷达波形 | 采样率 / 带宽 / 脉宽 | $60\text{ MHz}$ / $30\text{ MHz}$ / $10\;\mu\text{s}$ |
| 信号维度 | 单脉冲长度 $T$ / 模板长 / 脉冲数 $M$ / PRI | $1800$ 点 / $600$ 点 / $8$ 脉冲 / $30\;\mu\text{s}$ |
| 目标参数 | 幅度 / 延迟单元 / 多普勒频率 | $0.15\text{–}2.0$ / $[64,1136)$ / $[-200,200]\text{ kHz}$（慢时间折叠至最近单元） |
| ISRJ 参数 | 转发方式 / 窗宽 $w$ / 周期 $T_s$ / 延迟 / 次数 / 频偏 | 直接、重复、循环 / $6\text{–}72$ 点 / $36\text{–}260$ 点 / $1\text{–}96$ 点 / $1\text{–}10$ 次 / $[-200,200]\text{ kHz}$ |
| 训练集 | $512$ 个基础场景（常规与极低各 $256$ 个） | 常规 $\mathrm{SNR}\in[-20,15]\text{ dB},\;\mathrm{JSR}\in[-12,35]\text{ dB}$；极低 $\mathrm{SNR}\in[-30,-20)\text{ dB},\;\mathrm{JSR}\in[-12,45]\text{ dB}$ |
| 开发集 | $256$ 个基础场景（$768$ 条记录） | $\mathrm{SNR}\in[-30,15]\text{ dB},\;\mathrm{JSR}\in[-12,45]\text{ dB}$；用于两阶段与 $12$ 组同预算对照 |
| 独立校准 / 评价集 | $1{,}024$ 校准场景 / $2{,}048$ 评价场景 | 逐检查点独立标定整帧门限，测量等虚警检测及式（8）逐记录增益/形状分解 |
| 受控工况集 | $128$ 个共享物理场景 $\times 48$ 条件 | $12$ 档 $\mathrm{SNR}\in[-30,0]\text{ dB}\times 4$ 档 $\mathrm{JSR}\in\{0,10,20,30\}\text{ dB}$，每格含三种转发 |

**评价指标。** 在 $8$ 脉冲 CPI 复矩阵上，定义整段恢复误差 $E_U$、配对目标增量损伤 $D_S$、无干扰合并改动 $E_0$ 及纯噪声相对改动 $E_\epsilon$（分母均设下限 $10^{-24}$）：

$$
\begin{aligned}
E_U&=\frac{\|\widehat{\boldsymbol{U}}_{11}-(\boldsymbol{S}+\boldsymbol{E})\|_F^2}{\|\boldsymbol{S}+\boldsymbol{E}\|_F^2},\qquad
D_S=\frac{\|\widehat{\boldsymbol{U}}_{11}-\widehat{\boldsymbol{U}}_{01}-\boldsymbol{S}\|_F^2}{\|\boldsymbol{S}\|_F^2}, \\
E_0&=\frac{\|\widehat{\boldsymbol{U}}_{00}-\boldsymbol{E}\|_F^2+\|\widehat{\boldsymbol{U}}_{10}-(\boldsymbol{S}+\boldsymbol{E})\|_F^2}{\|\boldsymbol{E}\|_F^2+\|\boldsymbol{S}+\boldsymbol{E}\|_F^2},\qquad
E_\epsilon=\frac{\|\widehat{\boldsymbol{U}}_{00}-\boldsymbol{E}\|_F^2}{\|\boldsymbol{E}\|_F^2},
\end{aligned} \tag{29}
$$

并按式（8）在 $8$ 脉冲矩阵上计算目标复增益幅值 $\lvert g\rvert$ 及正交误差两分量。脉冲压缩采用 $600$ 点已知模板（保留 $0\text{–}1200$ 有效延迟单元），记脉冲平均距离功率为 $P_v[k]$、目标真单元为 $k_\star$，定义信干比改善因子（度量目标峰与最强非目标单元的对比度变化）：

$$
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat{\boldsymbol{U}}}[k_\star]}{\max_{k\neq k_\star}P_{\widehat{\boldsymbol{U}}}[k]}
-10\log_{10}\frac{P_{\boldsymbol{Y}}[k_\star]}{\max_{k\neq k_\star}P_{\boldsymbol{Y}}[k]}. \tag{30}
$$

后级检测采用 $8$ 点慢时间 FFT 与标准二维 CA-CFAR（距离保护/参考半宽 $12/24$，多普勒保护/参考半宽 $1/2$ 且周期延拓，共 $436$ 个参考单元、$9{,}032$ 个有效检测单元，名义单元虚警 $p_0=10^{-6}$）。目标最近混叠多普勒单元及其距离单元左右各 $1$ 单元内检出即记为命中（$P_d$）；无目标受扰帧中至少出现一次虚警的帧占比记为受扰整帧虚警率（FA），虚警单元占全部有效单元之比记为单元虚警率。

**对比方法与统一统计边界。** 对照体系覆盖四类方法：（1）**同模型阶段对照**（Stage 1 初步输出 vs. Final 最终输出）；（2）**同参数预算学习型恢复网络**（仅含第一阶段的 ReCoVP-Base、移除去斜处理的 P0-NoDechirp-Tail，以及包含 CorrectionNet 及其 $6$ 种对照/消融、实值 I/Q U-Net 及其 $4$ 种变体在内的 $12$ 组卷积恢复网络，有效实参数 $58{,}943\text{–}59{,}714$，与 ReCoVP-Hybrid 的 $57{,}525$ 处于同一量级；CorrectionNet 系列旧骨干登记参数 $112{,}756$ 中有 $53{,}042$ 个闲置参数不参与前向/反传，实际有效参数同为 $59{,}714$）；（3）**无需训练的传统接收端算法**（时频滤波 Max-TF[9] 两套窗参数均值、GMM-OMP[12] 稀疏度 $8$）；（4）**大规模冻结系统参照**（前期 $3.02\text{M}$ 参数的 RSDR-Net[^rsdr] 与 $11.02\text{M}$ 参数的纯净目标监督网络 CVEDNet[19]，沿用各自原数据集冻结检查点，CVEDNet 为第一篇研究的单实例第 320 轮权重，旨在提供跨容量与跨监督范式的系统级参照，而非同预算训练对照）。

所有正文多实例汇总均采用完成全套评测的 $5$ 个 ReCoVP-Hybrid 第 $256$ 轮检查点（随机种子 $17,29,41,53,67$；另行登记的 $8$ 种子开发集筛选见补充表 S1）与 $3$ 个同预算基线实例（种子 $17,29,41$）。由于同一物理场景下的三种转发变体及 $48$ 格工况共享底层目标与噪声，除图约束筛查另有说明外，配对置信区间均以**物理场景**为独立重采样单位，经 $4{,}000$ 次百分位自助重采样（bootstrap）[45]获得 $95\%$ 区间（以既定检查点与标定门限为条件，多指标区间分别报告、未作多重比较校正），跨训练实例波动另以样本标准差（SD）单独报告。

---

### 4.2 两阶段净效应与目标响应的复增益–形状正交分解

首先在同一组已训练权重上对比第一阶段输出 $\widehat{\boldsymbol{u}}_1$ 与最终输出 $\widehat{\boldsymbol{u}}$，直接检验第二阶段等变复值精修的净作用。表 4 汇总了 $256$ 个开发场景上 $5$ 个实例的均值与标准差，以及实例 $17$ 的逐场景配对差值与 $95\%$ 置信区间。

**表 4　第一阶段初步输出与第二阶段最终输出的同检查点比较（$256$ 开发场景）**

| 评价指标 | Stage 1（$5$ 实例均值 $\pm$ SD） | Final（$5$ 实例均值 $\pm$ SD） | 实例 $17$ 配对差值 $[95\%\text{ CI}]$ |
|---|---:|---:|---|
| 整段恢复误差 $E_U$ $\downarrow$ | $0.3958\pm 0.0038$ | $\mathbf{0.0428}\pm 0.0020$ | $-0.35873\;[-0.46821,\;-0.26552]$ |
| 目标增量损伤 $D_S$ $\downarrow$ | $0.1247\pm 0.0079$ | $\mathbf{0.0581}\pm 0.0034$ | $-0.06591\;[-0.13931,\;-0.01359]$ |
| 脉压信干比改善 $\mathrm{SJRIF}\;(\text{dB})$ $\uparrow$ | $10.467\pm 0.060$ | $\mathbf{11.127}\pm 0.044$ | $+0.6801\;[+0.5301,\;+0.8342]$ |
| 名义受扰整帧虚警率 $\mathrm{FA}\;(\%)$ $\downarrow$ | $7.19\pm 0.76$ | $\mathbf{5.65}\pm 0.65$ | $-1.823\;[-3.125,\;-0.521]$ |
| 名义检测概率 $P_d\;(\%)$ $\uparrow$ | $85.37\pm 0.15$ | $\mathbf{87.58}\pm 0.39$ | $+1.693\;[-0.130,\;+3.646]$ |
| 目标复增益幅值 $\lvert g\rvert$（理想为 $1$） | $\mathbf{0.9861}\pm 0.0006$ | $0.9217\pm 0.0040$ | $-0.07064\;[-0.07636,\;-0.06482]$ |
| 无干扰合并改动 $E_0$ $\downarrow$ | $2.0\times 10^{-6}$ | $1.8\times 10^{-5}$（中位实例 $3.8\times 10^{-6}$） | $+2.016\times 10^{-6}\;[1.248\times 10^{-6},\;3.265\times 10^{-6}]$ |
| 受扰单元虚警率 $\downarrow$ | $5.44\times 10^{-5}$ | $5.56\times 10^{-5}$ | $+2.451\times 10^{-6}\;[-5.767\times 10^{-6},\;1.283\times 10^{-5}]$ |

五个实例中，第二阶段使平均整段误差下降约 89%，平均目标损伤下降约 53%（表 4）。与此同时，平均目标增益幅值从 0.9861 降至 0.9217。总损伤变小与目标幅值进一步偏离 1 同时发生，需要借助式（8）解释。

在 2,048 个独立评价场景上，正交形状误差从 0.14030 降至 0.04845，复增益误差从 0.00051 升至 0.00958。前一项的降幅超过后一项的增幅，两项之和由 0.14081 降至 0.05803。均值还掩盖了场景差异：在图 4 的 256 个开发场景中，96.5% 的场景整段误差下降，但只有 31.6% 的场景目标总损伤下降。平均保真的收益主要来自部分场景中较大的形状改善。

![图 4　开发集 $256$ 个物理场景的阶段差值分布（$5$ 实例场景均值，最终输出减第一阶段输出）。(a) 恢复误差差值 $\Delta E_U$；(b) 目标损伤差值 $\Delta D_S$；(c) 目标复增益幅值差 $\Delta|g|$ 与 $\Delta D_S$ 的联合散点（对称对数刻度，图中 $E_S$ 对应正文 $D_S$）。](figures/fig6_stage_delta.png)

图 5 按两种方法的目标损伤差选取三个重复转发场景。第三行展示了整体均值难以反映的残余峰。

![图 5　重复转发干扰下按 Hybrid 减 U-Net-Tail 目标损伤差第 $10$、$50$、$90$ 百分位选取的典型场景对比。(a) 目标支撑区受扰脉冲幅度；(b) 脉冲压缩结果；(c) 观测及三种方法的距离–多普勒功率图（每行同一域共享同噪声参考底噪）。](figures/waveforms.png)

---

### 4.3 同参数预算对照与独立等虚警检测性能

在同等约 $58\text{k}$ 有效实参数预算下，ReCoVP-Hybrid 能否在整段恢复、背景保持与虚警抑制上稳定超越纯数据驱动卷积架构？表 5 汇总了开发集上主要模型的横向对比，并一并概括了与全部 $12$ 组同量级卷积/U-Net 对照的逐场景配对检验结果（全部 $48$ 项逐对区间详见补充表 S6）。

**表 5　$256$ 开发场景上与同预算基线及大规模参照的综合性能对比（名义 CA-CFAR 设置）**

| 模型 | 有效实参数 | 训练实例 | $E_U$ $\downarrow$ | $D_S$ $\downarrow$ | $E_0$ $\downarrow$ | $P_d\;(\%)$ $\uparrow$ | 受扰帧 FA $(\%)$ $\downarrow$ | $\mathrm{SJRIF}\;(\text{dB})$ $\uparrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReCoVP-Base（仅 Stage 1） | $58{,}943$ | $1$ | $0.49665$ | $0.07162$ | $1.94\times 10^{-6}$ | $84.90$ | $6.90$ | $10.244$ |
| P0-NoDechirp-Tail | $59{,}714$ | $1$ | $0.04866$ | $\mathbf{0.04479}$ | $9.19\times 10^{-5}$ | $87.63$ | $10.29$ | $10.807$ |
| CorrectionNet-Tail | $59{,}714$ | $3$ | $0.05820$ | $0.06360$ | $1.28\times 10^{-4}$ | $86.46$ | $14.54$ | $10.400$ |
| U-Net | $59{,}714$ | $3$ | $0.05450$ | $0.04810$ | $7.61\times 10^{-5}$ | $86.81$ | $11.11$ | $10.610$ |
| U-Net-Tail | $59{,}714$ | $3$ | $0.05364$ | $0.04883$ | $8.56\times 10^{-5}$ | $86.63$ | $10.63$ | $10.670$ |
| $12$ 组同预算卷积网络范围 | $59{,}714$ | 各 $3$ | $0.0490\text{–}0.0997$ | $0.0452\text{–}0.1358$ | $4.75\times 10^{-5}\text{–}2.96\times 10^{-4}$ | $74.22\text{–}87.33$ | $9.11\text{–}16.54$ | $9.16\text{–}10.86$ |
| **ReCoVP-Hybrid（本文）** | **$57{,}525$** | **$5$** | **$\mathbf{0.04285}$** | $0.05806$ | **$1.77\times 10^{-5}$** | **$\mathbf{87.58}$** | **$\mathbf{5.65}$** | **$\mathbf{11.127}$** |
| RSDR-Net（跨容量冻结参照） | $3{,}017{,}877$ | $1$ | $0.03343$ | $0.09470$ | $1.35\times 10^{-5}$ | $86.98$ | $5.08$ | $11.338$ |

*注：ReCoVP-Hybrid 其余 $4$ 个实例的 $E_0$ 介于 $1.7\times 10^{-6}$ 至 $4.6\times 10^{-6}$，均值为实例 $67$（$7.5\times 10^{-5}$）拉高，详见 §4.4。*

在相近参数预算下，Hybrid 的平均整段恢复误差、无干扰改动和名义受扰帧虚警率均低于 12 组卷积对照，SJRIF 高于这些对照（表 5）。目标保真的排序有所不同，U-Net-Tail 的 $D_S$ 为 0.04883，低于 Hybrid 的 0.05806。这一差异与表 4 的阶段比较一致，说明整段误差的改善不能直接解释为更准确的目标增量。

由于不同处理器输出的背景尾部分布不同，名义门限下的检测概率受实测虚警差异干扰。为此，我们在 $1{,}024$ 个独立校准场景上按受扰无目标帧的 CA-CFAR 帧内最大检验统计量，为每个检查点独立标定 $1\%$ 与 $2\%$ 目标整帧虚警率门限，再于 $2{,}048$ 个独立评价场景上评测真实检测性能，结果见表 6 与图 6。

**表 6　独立门限校准（$1\%$ 与 $2\%$ 目标整帧虚警率）下的检测与保真对比（$2{,}048$ 独立评价场景）**

| 方法 | 有效参数 | 实例 | $P_d@1\%\;(\%)$ | 实测 FA $@1\%\;(\%)$ | $P_d@2\%\;(\%)$ | 实测 FA $@2\%\;(\%)$ | $E_\epsilon$ | $D_S$ | $\Delta P_d@1\%$（百分点） | $\Delta P_d@2\%$（百分点） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **ReCoVP-Hybrid** | $57{,}525$ | $5$ | **$\mathbf{56.4}\pm 2.2$** | $0.96$ | **$\mathbf{73.4}\pm 1.8$** | $1.89$ | $1.5\times 10^{-5}$ | $0.058$ | — | — |
| Stage 1（同检查点） | — | $5$ | $54.3\pm 3.5$ | $0.99$ | $70.4\pm 2.1$ | $1.92$ | $4.9\times 10^{-7}$ | $0.141$ | $+2.05\;[+1.43,+2.65]$ | $+2.98\;[+2.40,+3.54]$ |
| CN-NoDamage | $59{,}714$ | $3$ | $54.7\pm 0.8$ | $1.00$ | $65.4\pm 3.8$ | $1.82$ | $2.5\times 10^{-4}$ | $0.125$ | $+1.73\;[+1.16,+2.29]$ | $+8.03\;[+7.19,+8.87]$ |
| U-Net-Tail | $59{,}714$ | $3$ | $52.7\pm 0.2$ | $0.85$ | $64.7\pm 1.0$ | $1.99$ | $8.2\times 10^{-5}$ | $0.047$ | $+3.67\;[+3.15,+4.21]$ | $+8.64\;[+7.71,+9.54]$ |
| U-Net | $59{,}714$ | $3$ | $51.0\pm 1.0$ | $0.82$ | $62.3\pm 0.2$ | $1.89$ | $7.3\times 10^{-5}$ | $0.046$ | $+5.35\;[+4.73,+5.99]$ | $+11.05\;[+9.97,+12.10]$ |
| CorrectionNet-Tail | $59{,}714$ | $3$ | $47.9\pm 1.2$ | $0.75$ | $58.9\pm 2.1$ | $2.00$ | $1.2\times 10^{-4}$ | $0.061$ | $+8.50\;[+7.67,+9.40]$ | $+14.51\;[+13.29,+15.74]$ |
| Max-TF [9] | — | — | $18.7$ | $1.11$ | $21.0$ | $2.12$ | $3.9\times 10^{-3}$ | $19.4$ | $+37.65\;[+35.91,+39.45]$ | $+52.38\;[+50.57,+54.20]$ |
| GMM-OMP [12] | — | — | $21.6$ | $0.98$ | $25.3$ | $2.10$ | $1.00$ | $8.78$ | $+34.80\;[+32.71,+36.92]$ | $+48.10\;[+46.15,+50.04]$ |
| RSDR-Net（冻结参照） | $3.02\text{M}$ | $1$ | $73.5$ | $0.93$ | $81.3$ | $1.90$ | $1.1\times 10^{-5}$ | $0.091$ | $-17.12\;[-18.52,-15.76]$ | $-7.86\;[-8.71,-7.06]$ |
| CVEDNet [19]（去噪参照） | $11.02\text{M}$ | $1$ | $91.8$ | $0.94$ | $93.0$ | $1.81$ | $1.00$ | $0.646$ | $-35.40\;[-37.34,-33.34]$ | $-19.60\;[-21.39,-17.76]$ |

*注：$\Delta P_d$ 为 ReCoVP-Hybrid 减对应基线的配对差及 $95\%$ bootstrap 区间。全部 $12$ 组同预算卷积对照在 $1\%$ 点的检测概率介于 $32.2\%\text{–}54.7\%$、$2\%$ 点介于 $41.0\%\text{–}65.4\%$，均低于 Hybrid 均值（$1\%$ 点 Hybrid 单种子 $52.75\%\text{–}58.66\%$ 与 CN-NoDamage 均值 $54.7\%$ 存在交叠）。*

在 1% 和 2% 校准工作点，Hybrid 相对 U-Net-Tail 的平均检测概率分别高 3.67 和 8.64 个百分点，配对区间见表 6。严格工作点也区分了两种容量的模型：在 1% 校准门限下，大容量 RSDR-Net 的检测概率为 73.5%，Hybrid 为 56.4%。图 6(a) 给出门限变化时的检测曲线，图 6(b) 单独显示无目标受扰帧的残余峰值尾部。

![图 6(a)　独立校准门限下的检测曲线。横坐标分别采用校准目标和评价集实测帧虚警率。](figures/calibration.png)

![图 6(b)　受扰无目标帧残余距离–多普勒峰值相对平均噪声功率之比的超越概率（CCDF）。](figures/fig_residual_coherence_ccdf.png)

---

### 4.4 内部机理诊断、训练稳定性与复数等变检验

表 7 在冻结的实例 17 上分别改变候选数、以近零常数替换逐列正则、或将脉冲门固定为 1，比较同一组权重对这些干预的响应。缩减候选数时取原字典相应列及其 Gram 子矩阵，其他干预保持候选集合不变。该比较描述已训练模型如何使用各组件。

**表 7　推理期结构机制诊断（实例 $17$，$256$ 开发场景）**

| 推理期结构变体 | $E_0$ | 纯噪声改动 $E_\epsilon$ | $K/T$ 参照 | $E_U$ | $D_S$ | $\lvert g\rvert$ | $P_d\;(\%)$ | 受扰帧 FA $(\%)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 完整模型（$K=16$） | $4.6\times 10^{-6}$ | $9.7\times 10^{-7}$ | $0.0089$ | $\mathbf{0.043}$ | $\mathbf{0.060}$ | $0.915$ | $\mathbf{87.1}$ | $5.60$ |
| 完整模型，$K=8$ | $4.5\times 10^{-6}$ | $8.7\times 10^{-7}$ | $0.0044$ | $0.065$ | $0.063$ | $0.916$ | $86.2$ | $6.25$ |
| 完整模型，$K=4$ | $4.3\times 10^{-6}$ | $7.6\times 10^{-7}$ | $0.0022$ | $0.208$ | $0.131$ | $0.920$ | $85.8$ | $10.29$ |
| 完整模型，$\boldsymbol{\Lambda}=10^{-6}\boldsymbol{I}$（去证据门） | $6.4\times 10^{-2}$ | $5.9\times 10^{-2}$ | $0.0089$ | $0.090$ | $1.13$ | $0.460$ | $39.5$ | $0.78$ |
| 完整模型，$\alpha=1$（强制全开精修门） | $3.57$ | $3.48$ | $0.0089$ | $26.2$ | $24.5$ | $1.67$ | $62.4$ | $10.03$ |
| 仅第一阶段（$K=16$） | $2.6\times 10^{-6}$ | $1.5\times 10^{-7}$ | $0.0089$ | $0.402$ | $0.126$ | $0.986$ | $85.4$ | $7.42$ |
| 仅第一阶段，$K=4$ | $2.4\times 10^{-6}$ | $5.2\times 10^{-8}$ | $0.0022$ | $1.78$ | $0.162$ | $0.990$ | $83.3$ | $14.32$ |
| 仅第一阶段，$\boldsymbol{\Lambda}=10^{-6}\boldsymbol{I}$（去证据门） | $6.0\times 10^{-2}$ | $5.6\times 10^{-2}$ | $0.0089$ | $0.438$ | $1.33$ | $0.531$ | $38.3$ | $2.34$ |

*注：仅第一阶段且 $\boldsymbol{\Lambda}=10^{-6}\boldsymbol{I}$ 时，$K=4,8,12,16$ 的实测纯噪声改动依次为 $1.9\%,3.3\%,4.5\%,5.6\%$，分别为 $K/T$ 的 $8.6,7.5,6.8,6.3$ 倍，与 §3.3 次序统计量估计 $1.6\%,2.8\%,4.0\%,5.1\%$ 同量级且趋势一致。*

第一阶段保留 16 列时，以近零常数替换逐列正则，纯噪声改动由 $1.5\times10^{-7}$ 升至 0.056。两次推理使用相同候选，因而这一差异定位在系数收缩环节。保留证据门后，扩大候选集合改善了整段恢复，背景改动仍较小。把第二阶段脉冲门固定为 1 则使整段误差升至 26.2；在该检查点上，修正提案的幅度依赖脉冲门共同确定。

**复数缩放等变性的数值检验。** 对每个开发场景抽取随机复缩放因子（幅度 $[0.2,5.0]$、相位 $[-\pi,\pi]$）验证命题 3：小规模单测最大相对误差为 $2.54\times 10^{-7}$，候选列置换误差严格为 $0$；在全部 $256$ 个开发场景上，输出相对 $L_2$ 偏差均值为 $2.33\times 10^{-5}$、第 $95$ 百分位数为 $8.72\times 10^{-5}$（略高于小规模单测，可能源于单精度相关幅值舍入引起的个别候选切换），且全部检测概率与虚警率汇总指标的绝对变化严格为 $0$。

逐实例结果见附录 B 表 8。实例 67 的纯噪声改动为 $7.23\times10^{-5}$，而第一阶段为 $1.3\times10^{-6}$。差异主要出现在精修阶段。其受扰与纯噪声输入的平均脉冲门值之比为 5.6，其余四个实例为 44 至 317。依式（24），实际修正还取决于提案幅度，因此门值本身不能量化某一采样点被改变了多少。

---

### 4.5 跨工况泛化、采样窗宽边界与计算开销

**$48$ 受控 $\mathrm{SNR}\times\mathrm{JSR}$ 工况分层比较。** 为在固定物理场景上剥离参数耦合效应，附录 B 表 9 汇总了 $128$ 个独立场景在 $48$ 个受控条件上的极低信噪比组（$-30\le\mathrm{SNR}<-20\text{ dB}$）与普通信噪比组（$-20\le\mathrm{SNR}\le 0\text{ dB}$，各 $24$ 格）宏平均结果及配对差值（逐种子与全部 $48$ 格明细见补充表 S4–S5），图 7 展示检测概率随 $\mathrm{SNR}$ 与 $\mathrm{JSR}$ 的变化曲线。

两组信噪比下的结论高度一致：相对同预算卷积网络，Hybrid 在极低与普通组将名义受扰帧虚警率分别压低 $5.4\text{–}6.6$ 与 $7.8\text{–}11.2$ 个百分点，且 $E_U$ 与 SJRIF 全面更优；相对 $52.5$ 倍参数的冻结 RSDR-Net，Hybrid 在 $48$ 格中的 **$47$ 格** 取得更低的目标增量损伤（极低组降低 **$73\%$**、普通组降低 **$57\%$**），在每个 $\mathrm{SNR}$ 节点上的目标幅度比均更接近 $1$，但在 $1\%$ 校准门限下的弱目标区间（$\mathrm{SNR}\in[-24,-18]\text{ dB}$）检测概率介于 U-Net-Tail 与 RSDR-Net 之间。按转发类型拆分，普通组中重复转发的波形与目标误差最高（$E_U=0.083,D_S=0.042$）、直接转发最低（$0.020,0.019$），而受扰帧虚警率在直接转发上最高（普通组 $9.0\%$，重复与循环为 $5.0\%\text{–}8.3\%$）。

![图 7　$48$ 个受控工况下检测概率随 $\mathrm{SNR}$ 与 $\mathrm{JSR}$ 的变化曲线（每格共用 $128$ 个配对物理场景，右图放大弱信号区间，浅色带为 Hybrid 五个训练实例范围）。](figures/conditions.png)

**采样窗宽度与未受扰比例扫描（适用边界）。** 固定 $\mathrm{SNR}=-10\text{ dB}$、$\mathrm{JSR}=20\text{ dB}$ 与重复转发次数 $M=2$，按采样窗宽 $w\in\{6,18,36,54,72\}$ 点（周期 $(M+1)w+1$，其中 $w=6$ 对应周期 $19$ 低于训练集下限 $36$ 属外推点）及未受扰比例 $0.52,0.64$（$w=36$，周期 $145,217$）进行 $64$ 场景配对扫描，结果见附录 B 表 10。

在 $w=54$ 和 $72$ 两个条件下，Hybrid 的受扰帧虚警率位于 4.1% 至 5.0% 之间，U-Net-Tail 分别为 22.9% 和 42.7%。当窗宽降至 18 和 6 时，Hybrid 的虚警率分别升至 63.7% 和 95.3%。窗宽缩短也伴随片段数增加，因此该扫描刻画了两者共同变化时的适用范围，无法单独估计窗宽或字典容量的因果效应。

**参数效率与实测推理延迟。** 在同一台 NVIDIA GeForce RTX 4060（主干 FP32、Hybrid 线性求解 FP64、关闭 TF32）上经 $5$ 轮随机交错测量（每轮预热 $5$ 次、测 $40$ 次，不含检测后处理），结果见附录 B 表 11。尽管 ReCoVP-Hybrid 与 U-Net-Tail 的有效实参数量相近（$57.5\text{k}$ vs. $59.7\text{k}$），但处理 $8$ 脉冲 CPI 的中位耗时分别为 $17.0\text{ ms}$ 与 $1.5\text{ ms}$（其中 Stage 1 占 $11.5\text{ ms}$、Stage 2 仅占 $5.6\text{ ms}$），较 $3.02\text{M}$ 的 RSDR-Net（$25.5\text{ ms}$）与 $11.02\text{M}$ 的 CVEDNet（$43.0\text{ ms}$）更快，却显著慢于纯卷积网络且超出仿真 $240\;\mu\text{s}$ 的 CPI 时长。这说明参数量与实际延迟应当分开报告：Stage 1 的多候选频域移位、多尺度平滑与双精度线性求解构成了当前实现的主要耗时开销。

---

## 5 讨论

### 5.1 背景透明、目标保真与低虚警工作点的内在权衡

波形保真与低虚警检测对误差分布的不同部分敏感。目标增量度量在共享背景上取差，两个状态共有的残余可以抵消；无目标帧中的残余却仍可能影响检测门限。因此，同一方法可以在目标损伤上占优，同时在严格虚警约束下取得较低的检测概率。图 8 将这两种性质与纯噪声改动并列显示。

![图 8　独立评价集上各方法的工作点分布。(a) 纯噪声改动 $E_\epsilon$（对数轴，图内沿用原程序 $E_0$ 轴标）与目标损伤 $D_S$；(b) 目标损伤 $D_S$ 与 $2\%$ 校准虚警下的检测概率。误差线为实例极值，小圆点为 Hybrid 五个实例（最右点为实例 $67$）。](figures/fig11_operating_point.png)

严格低虚警工作点受少数残余较强的帧影响。对最高 1% 残余帧作离线归类时，按整帧合并能量计算与先逐脉冲计算再平均会得到不同的类别占比。因此，这组诊断可以描述极端帧的误差构成，尚不足以把检测差距归于单一机制。

### 5.2 波形相似性与系数共享

式（16）的正则项按列收缩，列间相关性仍通过 Gram 矩阵进入拟合。还可以问，相似原子是否应该具有相近的系数。为检验这一假设，冻结实例 17，在共享 128 个物理场景的四个受控条件下比较相似性图拉普拉斯惩罚、置换图、对角对照与无图模型（补充表 S3a）。强约束时，相似性图的平均恢复误差为 0.11983，低于置换图的 0.12731，却高于无图模型的 0.02923。原子之间的波形相似性含有信息；把这种相似性进一步解释为复系数应当一致，在这组数据上缺乏支持。主模型因此保留逐列证据正则。

### 5.3 局限性与未来工作

当前证据来自单目标窄带仿真。冻结权重的干预衡量模型对既有组件的依赖，重新训练后的替代结构可能给出不同结果。不同实例的纯噪声改动也表明，解释脉冲门时应同时考察修正提案与门值的乘积。表 11 的耗时包含双精度线性求解，小参数量与低推理延迟应分别评价。多目标重叠和实测回波上的保真表现仍需独立验证。

---

## 6 结论

本文从干扰与目标共用发射模板这一事实出发，把同噪声波形恢复写成两次有明确含义的修正。第一次修正限定在局部模板的列空间内，用逐原子证据调节自适应选峰后的拟合强度；第二次修正读取已保留与已扣除的两路波形，在整体幅相一致的约束下补偿第一阶段误差。共享背景配对使这两次修正对目标的影响可以单独测量。独立评价表明，精修带来的平均目标保真收益主要来自正交形状误差的下降，同时伴有公共复增益偏差的增加。由此，模型的优势可以定位到具体的误差分量，背景保持、目标形状与低虚警检测之间的差异也有了共同的解释基础。

---

## 附录 A　核心命题的数学证明

**命题 1 的证明。** 令 $\boldsymbol{A}=\boldsymbol{B}\boldsymbol{\Lambda}^{-1/2}$，则 $\boldsymbol{B}^H\boldsymbol{B}+\boldsymbol{\Lambda}=\boldsymbol{\Lambda}^{1/2}(\boldsymbol{A}^H\boldsymbol{A}+\boldsymbol{I})\boldsymbol{\Lambda}^{1/2}$，于是

$$
\boldsymbol{P}=\boldsymbol{A}(\boldsymbol{A}^H\boldsymbol{A}+\boldsymbol{I})^{-1}\boldsymbol{A}^H.
$$

对 $\boldsymbol{A}$ 作奇异值分解 $\boldsymbol{A}=\boldsymbol{U}\boldsymbol{\Sigma}\boldsymbol{V}^H$，代入得 $\boldsymbol{P}=\boldsymbol{U}\boldsymbol{\Sigma}(\boldsymbol{\Sigma}^H\boldsymbol{\Sigma}+\boldsymbol{I})^{-1}\boldsymbol{\Sigma}^H\boldsymbol{U}^H$。由此可见 $\boldsymbol{P}$ 为 Hermitian 半正定矩阵，其特征值由对应正奇异值的 $\mu_k=\sigma_k^2/(1+\sigma_k^2)\in(0,1)$ 及至少 $T-K$ 个零组成，迹为 $\operatorname{tr}(\boldsymbol{P})=\sum_{k=1}^K \sigma_k^2/(1+\sigma_k^2)<K$。因所有特征值严格小于 $1$，对非零 $\boldsymbol{y}$ 有 $\|\boldsymbol{P}\boldsymbol{y}\|_2\le \frac{\sigma_1^2}{1+\sigma_1^2}\|\boldsymbol{y}\|_2<\|\boldsymbol{y}\|_2$；残差算子 $\boldsymbol{I}-\boldsymbol{P}$ 特征值均落于 $(0,1]$，故为非扩张算子。$\square$

**命题 2 的证明。** 由 $\widehat{\boldsymbol{u}}_1=(\boldsymbol{I}-\boldsymbol{P})\boldsymbol{y}$、$\boldsymbol{y}=\boldsymbol{u}+\boldsymbol{j}$ 与 $\boldsymbol{u}=\boldsymbol{s}+\boldsymbol{\epsilon}$，直接展开得

$$
\widehat{\boldsymbol{u}}_1-\boldsymbol{u}=(\boldsymbol{I}-\boldsymbol{P})\boldsymbol{j}-\boldsymbol{P}(\boldsymbol{s}+\boldsymbol{\epsilon}).
$$

记 $\boldsymbol{c}^\star$ 为 $\boldsymbol{j}$ 在 $\operatorname{span}(\boldsymbol{B})$ 上的最小二乘系数（列不满秩时取最小范数解），则正交残差 $\boldsymbol{j}_\perp=\boldsymbol{j}-\boldsymbol{B}\boldsymbol{c}^\star$ 满足 $\boldsymbol{B}^H\boldsymbol{j}_\perp=\boldsymbol{0}$，从而 $\boldsymbol{P}\boldsymbol{j}_\perp=\boldsymbol{0}$、$(\boldsymbol{I}-\boldsymbol{P})\boldsymbol{j}_\perp=\boldsymbol{j}_\perp$。又由矩阵恒等式

$$
(\boldsymbol{I}-\boldsymbol{P})\boldsymbol{B}
=\boldsymbol{B}-\boldsymbol{B}(\boldsymbol{B}^H\boldsymbol{B}+\boldsymbol{\Lambda})^{-1}\boldsymbol{B}^H\boldsymbol{B}
=\boldsymbol{B}(\boldsymbol{B}^H\boldsymbol{B}+\boldsymbol{\Lambda})^{-1}\big[(\boldsymbol{B}^H\boldsymbol{B}+\boldsymbol{\Lambda})-\boldsymbol{B}^H\boldsymbol{B}\big]
=\boldsymbol{B}(\boldsymbol{B}^H\boldsymbol{B}+\boldsymbol{\Lambda})^{-1}\boldsymbol{\Lambda},
$$

代回即得式（20）。$\square$

**命题 3 的证明。** 设 $c=|c|\mathrm{e}^{\mathrm{j}\varphi}\neq 0$，$\boldsymbol{y}'=c\boldsymbol{y}$。
（i）由式（10）齐次归一化得 $r(\boldsymbol{y}')=|c|r(\boldsymbol{y})$，从而 $\boldsymbol{x}'=\mathrm{e}^{\mathrm{j}\varphi}\boldsymbol{x}$。
（ii）在式（11）中，$|x_n'|=|x_n|$，$a_n'=|(\mathrm{e}^{\mathrm{j}\varphi}\boldsymbol{x})\star\widetilde{\boldsymbol{p}}|_n=a_n$，$\ell_n'=(\mathrm{e}^{\mathrm{j}\varphi}x_n)(\mathrm{e}^{\mathrm{j}\varphi}x_{n-1})^*=\ell_n$，故 $\boldsymbol{\phi}'=\boldsymbol{\phi}$、$\boldsymbol{h}'=\boldsymbol{h}$。在一致的并列处理规则下，候选峰 $a_k$、细化时延 $\tau_k$ 与移位模板 $\boldsymbol{t}_k$ 均不变；去斜乘积 $\boldsymbol{x}'\odot\boldsymbol{t}_k^*=\mathrm{e}^{\mathrm{j}\varphi}(\boldsymbol{x}\odot\boldsymbol{t}_k^*)$ 经平滑后的幅值及相邻共轭积仍不变，故实窗 $\boldsymbol{m}_k$ 与字典 $\boldsymbol{B}$ 严格不变。稳健离差估计仅依赖复平面欧氏距离，在旋转下满足 $\widehat{\sigma}'^2=\widehat{\sigma}^2$，从而 $\rho_k'=|\boldsymbol{b}_k^H\mathrm{e}^{\mathrm{j}\varphi}\boldsymbol{x}|^2/\widehat{\sigma}^2=\rho_k$、$\boldsymbol{\Lambda}'=\boldsymbol{\Lambda}$。
（iii）正规方程（17）左端不变、右端乘以 $\mathrm{e}^{\mathrm{j}\varphi}$，故 $\widehat{\boldsymbol{c}}'=\mathrm{e}^{\mathrm{j}\varphi}\widehat{\boldsymbol{c}}$，还原尺度后得 $\widehat{\boldsymbol{j}}_1'=|c|r\boldsymbol{B}\mathrm{e}^{\mathrm{j}\varphi}\widehat{\boldsymbol{c}}=c\widehat{\boldsymbol{j}}_1$ 及 $\widehat{\boldsymbol{u}}_1'=c\widehat{\boldsymbol{u}}_1$。
（iv）第二阶段归一化输入满足 $\boldsymbol{r}_1'=\mathrm{e}^{\mathrm{j}\varphi}\boldsymbol{r}_1$、$\boldsymbol{j}_1'=\mathrm{e}^{\mathrm{j}\varphi}\boldsymbol{j}_1$。易验证 $6$ 路条件特征 $\boldsymbol{\psi}$ 中的对数幅值、相邻共轭积及逐点互相关 $\boldsymbol{r}_1'\odot\boldsymbol{j}_1'^*=\boldsymbol{r}_1\odot\boldsymbol{j}_1^*$ 均严格不变；无偏置复卷积、平均池化与线性插值均与复数标量乘法交换，且式（23）中径向门仅依赖 $|\boldsymbol{v}'|=|\boldsymbol{v}|$ 与 $\boldsymbol{\psi}$ 而保持 $\boldsymbol{g}'=\boldsymbol{g}$，故各层输出与最终提案均满足 $\widetilde{\boldsymbol{\delta}}'=\mathrm{e}^{\mathrm{j}\varphi}\widetilde{\boldsymbol{\delta}}$。同理，脉冲级标量门输入的统计量、能量比与脉压峰均比在相位旋转下均不变，故 $\alpha'=\alpha$。于是 $\boldsymbol{\delta}_2'=|c|r\alpha\mathrm{e}^{\mathrm{j}\varphi}\widetilde{\boldsymbol{\delta}}=c\boldsymbol{\delta}_2$，最终 $F_\theta(c\boldsymbol{y})=c\widehat{\boldsymbol{u}}_1-c\boldsymbol{\delta}_2=cF_\theta(\boldsymbol{y})$。$\square$

---

## 附录 B　训练实例、工况与计算开销

**表 8　五个训练实例的开发集表现及独立评价集上的校准检测结果**

| 随机种子 | $E_U$ | $D_S$ | $\lvert g\rvert$ | 名义 FA $(\%)$ | 名义 $P_d\;(\%)$ | $\mathrm{SJRIF}\;(\text{dB})$ | $E_\epsilon$ | $P_d@1\%\;(\%)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $17$ | $0.04312$ | $0.05967$ | $0.9152$ | $5.60$ | $87.11$ | $11.097$ | $1.02\times 10^{-6}$ | $52.75$ |
| $29$ | $0.04588$ | $0.06333$ | $0.9217$ | $6.77$ | $87.63$ | $11.066$ | $1.34\times 10^{-6}$ | $57.13$ |
| $41$ | $0.04078$ | $0.05499$ | $0.9217$ | $5.08$ | $87.37$ | $11.158$ | $4.44\times 10^{-7}$ | $57.34$ |
| $53$ | $0.04158$ | $0.05625$ | $0.9251$ | $5.47$ | $87.63$ | $11.145$ | $1.20\times 10^{-6}$ | $56.04$ |
| $67$ | $0.04289$ | $0.05605$ | $0.9249$ | $5.34$ | $88.15$ | $11.168$ | $7.23\times 10^{-5}$ | $58.66$ |
| **均值** | **$0.04285$** | **$0.05806$** | **$0.9217$** | **$5.65$** | **$87.58$** | **$11.127$** | **$1.5\times 10^{-5}$** | **$56.38$** |
| **标准差** | **$0.00195$** | **$0.00343$** | **$0.0040$** | **$0.65$** | **$0.39$** | **$0.044$** | **$3.2\times 10^{-5}$** | **$2.23$** |

**表 9　$48$ 受控工况下极低与普通信噪比分组的等权宏平均性能及配对差值**

| 分组 | 方法 | $E_U$ | $D_S$ | $\lvert g\rvert$ | 名义 $P_d\;(\%)$ | 名义 FA $(\%)$ | $\mathrm{SJRIF}\;(\text{dB})$ | $P_d@1\%$（实测 FA） | Hybrid 减该模型配对差 $[95\%\text{ CI}]$（$D_S$ / 名义 FA 百分点） |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 极低 | **ReCoVP-Hybrid** | $0.0179$ | $0.0088$ | $0.987$ | $33.36$ | $6.22$ | $1.92$ | $2.55\%\;(0.97\%)$ | — |
| 极低 | U-Net-Tail | $0.0281$ | $0.0058$ | $0.989$ | $32.71$ | $11.60$ | $1.04$ | $1.83\%\;(0.58\%)$ | $+0.0030\;[+0.0017,+0.0044]$ / $-5.38\;[-6.37,-4.44]$ |
| 极低 | CorrectionNet-Tail | $0.0329$ | $0.0069$ | $0.985$ | $32.47$ | $12.83$ | $0.85$ | $1.12\%\;(0.45\%)$ | $+0.0019\;[+0.0007,+0.0033]$ / $-6.61\;[-7.68,-5.57]$ |
| 极低 | RSDR-Net | $0.0142$ | $0.0326$ | $0.963$ | $33.27$ | $3.37$ | $2.36$ | $13.22\%\;(0.10\%)$ | $-0.0239\;[-0.0271,-0.0207]$ / $+2.85\;[+2.08,+3.65]$ |
| 普通 | **ReCoVP-Hybrid** | $0.0504$ | $0.0310$ | $0.950$ | $99.48$ | $7.88$ | $4.06$ | $91.30\%\;(1.83\%)$ | — |
| 普通 | U-Net-Tail | $0.0626$ | $0.0243$ | $0.962$ | $99.30$ | $15.63$ | $3.83$ | $88.89\%\;(0.95\%)$ | $+0.0066\;[+0.0050,+0.0086]$ / $-7.76\;[-9.29,-6.40]$ |
| 普通 | CorrectionNet-Tail | $0.0741$ | $0.0359$ | $0.949$ | $99.18$ | $19.12$ | $3.69$ | $86.13\%\;(1.04\%)$ | $-0.0049\;[-0.0069,-0.0028]$ / $-11.25\;[-13.08,-9.52]$ |
| 普通 | RSDR-Net | $0.0478$ | $0.0716$ | $0.913$ | $99.37$ | $5.71$ | $4.33$ | $96.09\%\;(1.14\%)$ | $-0.0406\;[-0.0463,-0.0351]$ / $+2.17\;[+0.87,+3.55]$ |

**表 10　采样窗宽度与未受扰比例扫描结果（重复转发，$M=2$，$64$ 配对场景，$5$ 实例均值）**

| 工况条件 | 估算回放片段 / 脉冲 | Hybrid $E_U$ | Hybrid $D_S$ | Hybrid FA $(\%)$ | Stage 1 FA $(\%)$ | U-Net-Tail FA $(\%)$ | RSDR-Net FA $(\%)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| $w=6$（外推） | $64$ | $0.229$ | $0.723$ | $95.3$ | $99.7$ | $78.6$ | $29.7$ |
| $w=18$ | $22$ | $0.109$ | $0.247$ | $63.7$ | $75.9$ | $13.5$ | $3.1$ |
| $w=36$ | $12$ | $0.056$ | $0.083$ | $4.7$ | $8.4$ | $3.1$ | $1.6$ |
| $w=54$ | $8$ | $0.042$ | $0.049$ | $5.0$ | $5.6$ | $22.9$ | $3.1$ |
| $w=72$ | $6$ | $0.036$ | $0.044$ | $4.1$ | $9.4$ | $42.7$ | $3.1$ |
| 未受扰比例 $0.52$ | $8$ | $0.043$ | $0.054$ | $3.8$ | $4.7$ | $1.6$ | $1.6$ |
| 未受扰比例 $0.64$ | $6$ | $0.078$ | $0.116$ | $3.4$ | $3.8$ | $2.6$ | $3.1$ |

**表 11　同机端到端波形恢复推理耗时中位数对比（RTX 4060，单位 $\text{ms}$，括号为 $5$ 轮中位数极值）**

| 方法 | 有效实参数 | $1$ 脉冲 | $8$ 脉冲（$1$ 个 CPI） | $64$ 脉冲 |
|---|---:|---:|---:|---:|
| **ReCoVP-Hybrid** | **$57{,}525$** | $14.4\;[13.4,\;14.7]$ | $17.0\;[14.7,\;17.1]$ | $55.5\;[49.6,\;56.7]$ |
| 　其中：Stage 1（字典与 FP64 求解） | $28{,}948$ | $8.2$ | $11.5$ | $46.2$ |
| 　其中：Stage 2（复值等变精修） | $28{,}577$ | $6.1$ | $5.6$ | $8.4$ |
| U-Net-Tail | $59{,}714$ | $1.3\;[1.1,\;1.4]$ | $1.5\;[1.3,\;1.6]$ | $7.3\;[7.1,\;8.7]$ |
| CorrectionNet-Tail | $59{,}714$ | $2.2\;[1.9,\;2.6]$ | $2.3\;[2.1,\;2.6]$ | $7.8\;[7.7,\;8.3]$ |
| RSDR-Net | $3.02\text{M}$ | — | $25.5\;[25.1,\;28.5]$ | $172.8\;[171,\;188]$ |
| CVEDNet [19] | $11.02\text{M}$ | $28.3\;[27.1,\;29.5]$ | $43.0\;[42.7,\;49.2]$ | $567.5\;[559,\;568]$ |

补充表 S1 至 S6 及 S3a 见[补充材料](Supplement_v3.md)。

## 参考文献

[1] Wang X, Liu J, Zhang W, Fu Q, Liu Z, Xie X. Mathematic principles of interrupted-sampling repeater jamming (ISRJ). *Science in China Series F: Information Sciences*, 2007, 50(1): 113–123. https://doi.org/10.1007/s11432-007-2017-y

[2] Zhou C, Liu Q, Hu C. Time-frequency analysis techniques for recognition and suppression of interrupted sampling repeater jamming. *Journal of Radars*, 2019, 8(1): 100–106. https://doi.org/10.12000/JR18080

[3] Zhang Y, Jiu B, Peng X, Liu H, Jiang W. A new scheme of target detection for pulse Doppler radar in interrupted sampling repeater jamming environment. *IET Radar, Sonar & Navigation*, 2022, 16(11): 1836–1850. https://doi.org/10.1049/rsn2.12300

[4] Huang Q, Zhang L. Interrupted sampling repeater jamming suppression using complex-valued FISTA-Net. *IEEE Transactions on Aerospace and Electronic Systems*, 2026, 62: 3270–3286. https://doi.org/10.1109/TAES.2025.3646182

[5] Guo T, Zhan H, Su X, Wang T. Anti-interrupted sampling repeater jamming method for random pulse repetition interval and intra-pulse frequency agile radar. *IET Radar, Sonar & Navigation*, 2023, 17(12): 1796–1811. https://doi.org/10.1049/rsn2.12465

[6] Zhou Y, Zhou Z, Shi Q, Cui G, Fan P. Complementary ISAC waveform and filter design based on minimized AF sidelobes against interrupted sampling repeater jamming. *Signal Processing*, 2026, 245: 110574. https://doi.org/10.1016/j.sigpro.2026.110574

[7] Liu Y, Yu L, Wei Y. Parameter estimation and suppression of nonperiodic interrupted sampling repeater jamming based on joint transmit-receive design. *Signal Processing*, 2027, 253: 110998. https://doi.org/10.1016/j.sigpro.2026.110998

[8] Li J, Liu H, Wang W. An anti-interrupted sampling repeater jamming method based on SSFA-MCPC waveform design combined with segmented mismatched filtering. *Progress In Electromagnetics Research C*, 2026, 167: 254–264. https://doi.org/10.2528/PIERC26012303

[9] Chen J, Wu W, Xu S, Chen Z, Zou J. Band pass filter design against interrupted-sampling repeater jamming based on time-frequency analysis. *IET Radar, Sonar & Navigation*, 2019, 13(10): 1646–1654. https://doi.org/10.1049/iet-rsn.2018.5658

[10] Li J-M, Li B-Z. Anti-interrupted sampling repeater jamming via linear canonical Wigner distribution lightweight LFM detection. *Signal Processing*, 2026, 239: 110230. https://doi.org/10.1016/j.sigpro.2025.110230

[11] Su H, Bao Q, Pan J, Guo F, Hu W. Waveform domain adaptive matched filtering for suppressing interrupted sampling repeater jamming. *IEEE Transactions on Aerospace and Electronic Systems*, 2024, 60(6): 9247–9260. https://doi.org/10.1109/TAES.2024.3439493

[12] Liu Z, Liang W, Fu N, Qiao L, Zhang J. Interrupted sampling repeater jamming suppression based on Gaussian mixture model and sparse reconstruction. *Digital Signal Processing*, 2025, 161: 105132. https://doi.org/10.1016/j.dsp.2025.105132

[13] Wei S, Han H, Wei S, Zhang L, Zhou Y. ISRJ suppression using joint morphological component analysis and signal reconstruction based on jamming parameters estimation. *IEEE Transactions on Aerospace and Electronic Systems*, 2026, 62: 3773–3797. https://doi.org/10.1109/TAES.2025.3648973

[14] Wei S, Zhang H, Zhou Y, Zhang L. Multiple models fusion filtering for interrupted sampling repeated jamming suppression. *Digital Signal Processing*, 2026, 168: 105487. https://doi.org/10.1016/j.dsp.2025.105487

[15] Cai T T, Wang L. Orthogonal matching pursuit for sparse signal recovery with noise. *IEEE Transactions on Information Theory*, 2011, 57(7): 4680–4688. https://doi.org/10.1109/TIT.2011.2146090

[16] He X, Liao K, Peng S, Tian Z, Huang J. Interrupted-sampling repeater jamming-suppression method based on a multi-stages multi-domains joint anti-jamming depth network. *Remote Sensing*, 2022, 14(14): 3445. https://doi.org/10.3390/rs14143445

[17] Wang H, Chen B, Ye Q, Huang F. MREDNet: A multi-residual encoder-decoder network for recovering LFM interfered by intra-pulse retransmission interferences. *Signal Processing*, 2024, 217: 109329. https://doi.org/10.1016/j.sigpro.2023.109329

[18] Wang Y, Li Y, Zhou Z, Yu G, Li Y. An attention-guided complex-valued transformer for intra-pulse retransmission interference suppression. *Remote Sensing*, 2024, 16(11): 1989. https://doi.org/10.3390/rs16111989

[19] Dai G, Yang X, Huan S, Chen Z, Peng C, Xu Y. End-to-end interrupted sampling repeater jamming countermeasure network under low signal-to-noise ratio. *Sensors*, 2025, 25(13): 3925. https://doi.org/10.3390/s25133925

[20] Wu Y, Duan L, Yang L, Liu Z, Xing M, Quan Y. Fine-grained recognition and suppression of ISRJ based on UNet-A. *IEEE Geoscience and Remote Sensing Letters*, 2024, 21: 1–5. https://doi.org/10.1109/LGRS.2024.3448611

[21] Wang G, Lv Q, Liu L, Yang R, Bie B, Wu Y, Quan Y. An end-to-end deep learning framework for separation and parameter measurement of composite intermittent sampling repeater jamming. *Aerospace Science and Technology*, 2026, 168: 111218. https://doi.org/10.1016/j.ast.2025.111218

[22] Wu Z, Ji T, Cao Y, Zhang L, Zhou C, Yang L. Suppression of radar compound interrupted sampling and repeating jamming based on self-supervised learning method. *IEEE Transactions on Aerospace and Electronic Systems*, 2025, 61(4): 9374–9391. https://doi.org/10.1109/TAES.2025.3555247

[23] Zhang H, Wei S, Wei S, Zhang L, Ren P, Zhou Y. Intensive interrupted sampling repeater jamming detection based on Transformer–CFAR fusion detection model. *IEEE Transactions on Radar Systems*, 2024, 2: 936–949. https://doi.org/10.1109/TRS.2024.3465017

[24] Fuchs A, Rock J, Tóth M, Meissner P, Pernkopf F. Complex-valued convolutional neural networks for enhanced radar signal denoising and interference mitigation. In: *Proc. IEEE Radar Conference (RadarConf21)*, 2021: 1–6. https://doi.org/10.1109/RadarConf2147009.2021.9455296

[25] Ristea N-C, Anghel A, Ionescu R T. Estimating the magnitude and phase of automotive radar signals under multiple interference sources with fully convolutional networks. *IEEE Access*, 2021, 9: 153491–153507. https://doi.org/10.1109/ACCESS.2021.3128151

[26] Wang J, Li R, He Y, Yang Y. Prior-guided deep interference mitigation for FMCW radars. *IEEE Transactions on Geoscience and Remote Sensing*, 2022, 60: 5118316. https://doi.org/10.1109/TGRS.2022.3211605

[27] Wang J, Li R, Zhang X, He Y. Interference mitigation for automotive FMCW radar based on contrastive learning with dilated convolution. *IEEE Transactions on Intelligent Transportation Systems*, 2024, 25(1): 545–558. https://doi.org/10.1109/TITS.2023.3306576

[28] Rameez M, Javadi S, Dahl M, Pettersson M I. Evaluating deep learning approaches for mitigating interference in automotive radar systems. *Computers and Electrical Engineering*, 2026, 140: 111496. https://doi.org/10.1016/j.compeleceng.2026.111496

[29] Shlezinger N, Whang J, Eldar Y C, Dimakis A G. Model-based deep learning. *Proceedings of the IEEE*, 2023, 111(5): 465–499. https://doi.org/10.1109/JPROC.2023.3247480

[30] Zhang J, Ghanem B. ISTA-Net: Interpretable optimization-inspired deep network for image compressive sensing. In: *Proc. IEEE/CVF CVPR*, 2018: 1828–1837. https://doi.org/10.1109/CVPR.2018.00196

[31] Kovács P, Bognár G, Huber C, Huemer M. VPNET: Variable projection networks. *International Journal of Neural Systems*, 2022, 32(1): 2150054. https://doi.org/10.1142/S0129065721500544

[32] Meng Y, Yu L, Wei Y. Interrupted sampling repeater jamming suppression based on multiple extended complex-valued convolutional auto-encoders. *IET Radar, Sonar & Navigation*, 2024, 18(8): 1274–1290. https://doi.org/10.1049/rsn2.12568

[33] Lei C, Ke W, Xiaoyi P, Zhaoyu G, Shunping X. Interrupted sampling repeater jamming suppression based on point-wise temporal classification and sparse signal reconstruction. *IET Radar, Sonar & Navigation*, 2026, 20(1): e70251. https://doi.org/10.1049/rsn2.70251

[34] Wei S, Han H, Zhang H, Wei S, Zhou Y, Zhang L. Interrupted sampling repeater jamming suppression for wideband radar with MCA-ADMM-Net. *IEEE Transactions on Neural Networks and Learning Systems*, 2026: 1–15. https://doi.org/10.1109/TNNLS.2026.3736439

[35] Liu M, Gao X, Qiu X, Zhao Y. Structure-informed deep filtering for radar HRRP ISRJ mitigation. *IEEE Signal Processing Letters*, 2026, 33: 3601–3605. https://doi.org/10.1109/LSP.2026.3726844

[36] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: *Proc. IEEE CVPR*, 2016: 770–778. https://doi.org/10.1109/CVPR.2016.90

[37] Wang X, Yu K, Dong C, Loy C C. Recovering realistic texture in image super-resolution by deep spatial feature transform. In: *Proc. IEEE/CVF CVPR*, 2018: 606–615.

[38] Wu Y, He K. Group normalization. In: *Proc. ECCV*, 2018: 3–19.

[39] Golub G H, Pereyra V. The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. *SIAM Journal on Numerical Analysis*, 1973, 10(2): 413–432. https://doi.org/10.1137/0710036

[40] Golub G, Pereyra V. Separable nonlinear least squares: the variable projection method and its applications. *Inverse Problems*, 2003, 19(2): R1–R26. https://doi.org/10.1088/0266-5611/19/2/201

[41] O'Leary D P, Rust B W. Variable projection for nonlinear least squares problems. *Computational Optimization and Applications*, 2013, 54(3): 579–593. https://doi.org/10.1007/s10589-012-9492-9

[42] Trabelsi C, Bilaniuk O, Zhang Y, et al. Deep complex networks. In: *Proc. ICLR*, 2018.

[43] Cohen T, Welling M. Group equivariant convolutional networks. In: *Proc. ICML*, PMLR 48, 2016: 2990–2999.

[44] Kingma D P, Ba J. Adam: A method for stochastic optimization. In: *Proc. ICLR*, 2015.

[45] Efron B. Bootstrap methods: Another look at the jackknife. *The Annals of Statistics*, 1979, 7(1): 1–26. https://doi.org/10.1214/aos/1176344552
