# 同噪声参考下的间歇采样转发干扰波形恢复：正则化变量投影与复值残差精修

Xin Huang<sup>1</sup>，Houhong Xiang<sup>1,*</sup>，Bilei Zhou<sup>2</sup>，Xiaolu Zeng<sup>3</sup>

<sup>1</sup> 合肥工业大学计算机与信息学院，中国安徽省合肥市，230601

<sup>2</sup> 空军预警学院，中国湖北省武汉市，430019

<sup>3</sup> 北京理工大学信息与电子学院，中国北京市，100081

\* 通信作者：Houhong Xiang（注：署名、作者顺序与资助信息沿用第一篇论文格式，投稿前由作者最终核定）。

电子邮箱：<2025170718@mail.hfut.edu.cn> (Xin Huang); <hhxiang@hfut.edu.cn> (Houhong Xiang); <zhoubilei666888@sina.com> (Bilei Zhou); <xlzeng@bit.edu.cn> (Xiaolu Zeng)。

## 摘要

间歇采样转发干扰和目标回波含有相同的局部调频结构。去除与发射波形匹配的分量，可能同时改变目标回波的幅相。本文提出两阶段波形恢复模型 ReCoVP-Hybrid，以无干扰时同一次噪声实现下的接收波形为参考。第一阶段依据观测构造局部时延字典，用正则化变量投影估计复系数；第二阶段根据初步恢复波形及已移除的分量，估计字典未能表示的残差。为区分干扰抑制与目标保真，我们在相同干扰和噪声中加入目标，将输出增量的失真分解为公共复增益偏差和正交形状误差。单目标仿真显示，精修主要减少了形状误差，同时增加了公共复增益偏差。与参数量相近的卷积网络相比，该模型在共同名义门限下产生较少的受扰帧虚警，检测率相近；与前期较大模型相比，检测差距取决于所要求的虚警水平。

**关键词：** 间歇采样转发干扰；波形恢复；变量投影；复值残差精修；目标保真度

## 1 引言

脉冲压缩将与发射模板匹配的能量集中到少数距离单元。真实目标能从中获得处理增益，截取并转发脉冲片段的干扰也能如此：一段在时域中并不起眼的残余，可能在压缩后形成强峰[1,2,3,4]。反过来，剔除模板匹配成分又可能削弱与干扰重叠的回波。评价一个恢复器，首先要明确两件事：哪些成分应该移除，以及应以什么波形判断目标是否保留。

发射端和收发联合方法可通过改变波形或脉冲时序降低转发信号的相干性[5,6,7,8]。在发射模板固定时，接收端只能利用观测区分二者。时频滤波和稀疏重构利用干扰的局部支撑[2,9,10,11,12,13,14,15]；端到端网络则从训练样本学习接收波形与参考信号之间的映射[16,17,18,19,20,21,22,23]。两者对“恢复”的定义也可能不同。例如，以无噪回波为标签时，去除热噪声是正确的；若后续检测器依赖该噪声的统计特性，同样的操作会改变其实际工作点。

已有模型驱动方法把分量分解、迭代求解或目标结构约束引入恢复器[4,32,33,34,35]。Wei 等在宽带波形域分离回波与干扰，Liu 等在高分辨距离像中处理目标结构。二者提醒我们区分输出域：图像或距离像的恢复质量，不能直接等同于脉压前复波形的目标保真度。

在前期 RSDR-Net 研究中，我们将参考定义为含有原噪声实现的无干扰波形[^rsdr]。本文沿用该定义，考察另一种结构：先将初始修正限制在发射模板构成的局部字典中，再允许网络从残差中补偿字典失配。第二阶段放宽了表示限制，却也可能引入第一阶段没有的目标幅相偏差。这一取舍可以在同一组权重的两个输出之间直接测量。

在图像恢复中，Zhang 等用残差学习改变网络的预测对象，Zamir 等用分阶段恢复研究中间表示的作用[48,49]。本文保留其区分“预测什么”与“如何判断下一阶段有用”的思路，但噪声在本任务中是参考的一部分。本文将变量投影[29,30,31,40,41,42]与复值残差学习[36,37,38,39,43,44]结合。已知字典时，复系数由正定线性系统确定；只让网络估计难以预先指定的结构量和剩余修正。对目标保真的分析采用同背景差分：先保持噪声和干扰不变，再加入目标，分别测量输出增量沿目标方向和垂直于该方向的误差。最后在相同场景上同时报告检测概率与实测帧虚警率，检验波形域收益是否延续到不同检测工作点。

在其他雷达干扰校正任务中，恢复后的背景和输出域同样决定了方法能否直接比较[24,25,26,27,28]。本文用参数量相近的 U-Net 评价结构选择，用冻结的前期 RSDR-Net 检验低虚警工作点，并将改变目标函数后重新训练的实验与同一实例内的阶段差分开。

[^rsdr]: Huang X, Xiang H, Zhou B, Zeng X. *Reliability-guided selective waveform restoration against interrupted-sampling repeater jamming*. 作者稿，2026。

## 2 信号模型与选择性恢复问题

### 2.1 同一物理场景中的观测

发射脉宽为 $T_p$，带宽为 $B$，$\mu=B/T_p$ 为调频斜率。已知的复基带发射波形为

<a id="E001"></a>

$$
x(t)=A_t\,\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp\!\left[j\pi\mu\left(t-\frac{T_p}{2}\right)^2\right], \tag{1}
$$

这里矩形窗的支撑为 $0\le t<T_p$。一组脉冲共享同一运动目标，$a_0$、$\tau_q$、$f_d$ 分别为其复幅度、往返时延和多普勒频率，$T_r$ 为脉冲重复间隔。

<a id="E002"></a>

$$
s_p(t)=a_0\,x(t-\tau_q)\exp\!\big[j2\pi f_d(pT_r+t)\big],\qquad p=0,1,\dots,P-1. \tag{2}
$$

仿真分别保留直接、重复和循环转发三类工况（ISDRJ、ISRRJ、ISCRJ）。它们在波形上均只占据部分脉冲支撑，但一次观测中目标、干扰和噪声相加，接收器无法分别读出这些分量。为界定可供评价的参考，记第 $p$ 个脉冲的目标、干扰和噪声为 $s_p$、$j_p$ 和 $e_p$。同场景无干扰观测为

<a id="E003"></a>

$$
u_p(t)=s_p(t)+e_p(t). \tag{3}
$$

参考中保留这一次噪声实现。固定同一场景并加入干扰后，两次观测之差恰为干扰：

<a id="E004"></a>

$$
y_p(t)-u_p(t)=j_p(t). \tag{4}
$$

不含目标的配对观测允许独立核对这一约定。下标的第一位表示目标存在，第二位表示干扰存在；同一父场景的两项差应相同：

<a id="E005"></a>

$$
y_{11,p}(t)-y_{10,p}(t)=y_{01,p}(t)-y_{00,p}(t)=j_p(t). \tag{5}
$$

![图 1　同一物理父场景的四种观测。行内只改变目标，列内只改变干扰，四个状态复用同一次噪声实现。](figures/Fig1.png)

图 1. 同一物理父场景的四种观测。行内只改变目标，列内只改变干扰，四个状态复用同一次噪声实现。

图 1 中的配对仅用于监督和评价。推理时每次只给一个观测；同一接收器也可能对同背景的两个输入作出不同修正。干扰可随脉冲改变，不假设它在脉间必然相参或非相参。

### 2.2 含噪参考观测模型与选择性修正

以采样率 $f_s$ 对每个脉冲离散采样 $N$ 点并按行排列，多脉冲接收矩阵表示为

<a id="E006"></a>

$$
\mathbf Y=\mathbf S+\mathbf J+\mathbf E=\mathbf U+\mathbf J\in\mathbb C^{P\times N},\qquad \mathbf U=\mathbf S+\mathbf E, \tag{6}
$$

其中 $\mathbf E$ 为复高斯接收机噪声矩阵，$\mathbf U$ 为同一次噪声实现下的无干扰含噪波形（下称含噪参考）。单脉冲复基带向量相应记为 $\mathbf y=\mathbf s+\mathbf j+\boldsymbol\epsilon\in\mathbb C^N$ 与 $\mathbf u\triangleq\mathbf s+\boldsymbol\epsilon$。本文实验中取 $P=8$、$N=1800$（发射脉冲支撑占 600 点）。记单脉冲恢复处理器为 $F_\theta:\mathbb C^N\to\mathbb C^N$，其施加的修正量为 $C_\theta(\mathbf y)\triangleq\mathbf y-F_\theta(\mathbf y)$，则相对含噪参考的恢复残差精确等于干扰估计误差：

<a id="E007"></a>

$$
F_\theta(\mathbf y)-\mathbf u=\mathbf j-C_\theta(\mathbf y). \tag{7}
$$

以同噪声实现 $\mathbf U$ 而非无噪目标 $\mathbf S$ 作为监督参考，具备四方面结构优势：第一，在平方损失下最优映射 $\mathbb E[\mathbf U\mid\mathbf Y]=\mathbf Y-\mathbb E[\mathbf J\mid\mathbf Y]$ 直接对应加性干扰估计，避免前端在低 SNR 下兼任全窗去噪器与隐式目标判决器；第二，未受扰采样点上的理想修正严格为零，整帧无干扰时恒等通过即达最优；第三，接收机原有噪声实现完整保留，使后级 600 点匹配滤波、8 脉冲相参积累（约 $36.8\text{ dB}$ 名义处理增益）与二维 CA-CFAR 的背景噪声统计假设保持一致；第四，将采样点划分为未受扰集合 $\Omega_{\mathrm{clean}}$ 与受扰集合 $\Omega_{\mathrm{jam}}$ 后，总平方误差正交拆分为未受扰区的多余改写与受扰区的残余干扰两项，误差来源可精确定位。同时需要说明，式（7）确立了清晰的监督目标，但在目标与干扰时域强重叠区域，单次观测下的可辨识性仍存在固有模糊，因此需要结合目标增量指标独立评估目标保真。

### 2.3 共享背景四状态、目标增量正交分解与评价指标

仅度量受扰有目标状态下的总体恢复误差，无法区分误差来自残余干扰还是微弱目标损伤。为此，沿用同背景四状态范式，对同一物理场景的 $(\mathbf s,\mathbf j,\boldsymbol\epsilon)$ 构造四种配对观测：

<a id="E008"></a>

$$
\mathbf y_{00}=\boldsymbol\epsilon,\qquad \mathbf y_{10}=\mathbf s+\boldsymbol\epsilon,\qquad \mathbf y_{01}=\mathbf j+\boldsymbol\epsilon,\qquad \mathbf y_{11}=\mathbf s+\mathbf j+\boldsymbol\epsilon, \tag{8}
$$

下标依次表示目标与干扰的有无。在物理上，干扰机截获并转发的是雷达发射信号而非目标散射回波，因此保持干扰与噪声完全固定、单独切换目标存在状态是一种合理的离线干预手段。在受扰背景下，定义目标加入前后的输出增量 $\mathbf d$ 与目标增量误差 $\boldsymbol\eta$：

<a id="E009"></a>

$$
\mathbf d\triangleq F_\theta(\mathbf y_{11})-F_\theta(\mathbf y_{01}),\qquad \boldsymbol\eta\triangleq\mathbf d-\mathbf s=\mathbf e_{11}-\mathbf e_{01}, \tag{9}
$$

其中 $\mathbf e_{11}=F_\theta(\mathbf y_{11})-\mathbf u$、$\mathbf e_{01}=F_\theta(\mathbf y_{01})-\boldsymbol\epsilon$ 分别为两种受扰状态的恢复残差，因而满足 $\|\boldsymbol\eta\|_2^2=\|\mathbf e_{11}\|_2^2+\|\mathbf e_{01}\|_2^2-2\operatorname{Re}(\mathbf e_{01}^H\mathbf e_{11})$。可见，相同残余在取差时相消，单靠有目标状态误差 $\mathbf e_{11}$ 并不足以推出目标增量误差。

进一步，为区分目标失真的物理类型，在 8 脉冲矩阵上记 $\mathbf D=\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01}$，对非零目标 $\mathbf S$ 将 $\mathbf D$ 正交投影至目标方向：

<a id="E010"></a>

$$
g\triangleq\frac{\langle\mathbf S,\mathbf D\rangle}{\|\mathbf S\|_F^2},\qquad \mathbf Q\triangleq\mathbf D-g\mathbf S\ (\langle\mathbf S,\mathbf Q\rangle=0),\qquad
D_S\triangleq\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2}=\underbrace{|g-1|^2}_{\text{复增益偏差}}+\underbrace{\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2}}_{\text{正交形状误差}}. \tag{10}
$$

其中 $\langle\mathbf A,\mathbf B\rangle=\operatorname{tr}(\mathbf A^H\mathbf B)$。记公共复增益 $g=|g|e^{j\vartheta}$，则 $|g-1|^2=(|g|-1)^2+2|g|(1-\cos\vartheta)$，即使幅值 $|g|=1$，全局相位偏移也会贡献正的复增益偏差；第二项 $\|\mathbf Q\|_F^2/\|\mathbf S\|_F^2$ 则严格度量单一公共复缩放无法解释的波形结构畸变。

结合四状态处理输出 $\widehat{\mathbf U}_{ab}$，统一定义总体恢复误差 $E_U$、合并无干扰修改误差 $E_0$、纯噪声相对改动 $E_\epsilon$（各分母下限 $10^{-24}$），以及基于 600 点模板脉压（有效单元 $0\le k\le 1200$、8 脉冲平均距离功率 $P_v[k]$、目标真峰位置 $k_\star$）的信干比改善因子（SJRIF）[12,32]：

<a id="E011"></a>

$$
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\|\mathbf U\|_F^2},\quad
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2}{\|\mathbf E\|_F^2+\|\mathbf U\|_F^2},\quad
E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\|\mathbf E\|_F^2},\quad
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat{\mathbf U}}[k_\star]}{\max_{k\ne k_\star}P_{\widehat{\mathbf U}}[k]}-10\log_{10}\frac{P_{\mathbf Y}[k_\star]}{\max_{k\ne k_\star}P_{\mathbf Y}[k]}. \tag{11}
$$

SJRIF 的分母包含目标之外的全部有效距离单元，其中既可能有残留干扰，也可能有主瓣相邻样点、目标旁瓣或噪声。因此该量表示峰值对比度改善，不能直接换算为残余干扰能量的衰减比例。

## 3 ReCoVP-Hybrid 波形恢复方法与理论分析

### 3.1 两阶段总体框架、设计动机与算法流程

ReCoVP-Hybrid 对每个脉冲独立处理，输入与输出均为长度 $N=1800$ 的复基带向量。第一阶段将观测中的干扰近似表示为有限个“局部时间窗 $\times$ 时延 LFM”原子的线性组合。若网络仅需完成定位候选时延与估计局部时间窗两类非线性判断，干扰复幅度即可在字典列空间内通过正则化最小二乘闭式求出，无须由黑盒卷积层回归。另一方面，受限于有限字典原子数 $K=16$、频偏未逐原子建模及正则收缩偏差，第一阶段可能在输出中留下可刻画的相干残余（命题 2）。因此，第二阶段解除字典列空间限制，以无偏置复值卷积网络同时读取初步恢复结果 $\widehat{\mathbf u}_1$（反映残余结构）与第一阶段干扰估计 $\widehat{\mathbf j}_1$（反映已撤除分量），估计补充精修残差 $\boldsymbol\delta_2$：

<a id="E012"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\qquad
\widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\qquad
\widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2, \tag{12}
$$

总修正量 $C_\theta(\mathbf y)=\widehat{\mathbf j}_1+\boldsymbol\delta_2$。推理阶段仅需原始观测与已知发射模板，不依赖任何目标或干扰真值先验。实值与复值运算遵循明确分工：凡应在全局相位旋转下保持不变的判断（候选定位、窗形、正则强度、幅度门与脉冲级标量门）均由相位不变实值特征驱动；凡需严格维护复相位结构的运算（时延模板、复系数求解与复残差合成）均在无偏置复数域内完成。

表 1 给出各结构假设的检验方式，图 2 给出两阶段的数据流。

**表 1. 模型的结构假设与对应检验**

| 设计选择 | 检验方式 |
| --- | --- |
| 初步修正受字典约束 | 固定表示的收缩界与纯噪声改动 |
| 正则强度随候选证据而变 | 保持权重不动，比较第一阶段有无正则时的改动 |
| 复值残差精修 | 比较相同场景的形状误差与公共复增益误差 |
| 同背景目标增量 | 比较加入目标前后的两个自适应输出 |
| 复数缩放等变 | 理想映射的推导以及有限精度下的缩放检验 |

![图 2　结构化估计与复值精修的数据流。初步恢复与已移除分量共同决定最终修正。](figures/Fig2.png)

图 2. 结构化估计与复值精修的数据流。初步恢复与已移除分量共同决定最终修正。

> **算法 1 ReCoVP-Hybrid 单脉冲推理流程**
> **输入：** 单脉冲复基带观测 $\mathbf y\in\mathbb C^N$（$N=1800$）；已知单位能量 LFM 模板 $\widetilde{\mathbf p}$。
> 1. 按式（13）计算 RMS 尺度 $r(\mathbf y)$ 与归一化输入 $\mathbf x=\mathbf y/r$；
> 2. 按式（14）提取四路相位不变特征 $\boldsymbol\phi$，经一维 U-Net 特征编码—解码器输出共享特征 $\mathbf h\in\mathbb R^{13\times N}$；
> 3. 对模板相关幅值 $\mathbf a=|\mathbf x\star\widetilde{\mathbf p}|$ 执行 13 点最大池化选出间距不小于 6 点的前 $K=16$ 个局部峰 $a_k$，按式（15）细化得到非整数时延 $\tau_k$；
> 4. 按式（16）在 $N_{\mathrm{fft}}=4096$ 点频域生成非整数时延模板 $\mathbf t_k$，经共享窗网络得到实值时间窗 $\mathbf m_k$，按式（17）归一化构成字典 $\mathbf B\in\mathbb C^{N\times K}$；
> 5. 计算稳健噪声底 $\widehat\sigma^2$ 与各候选匹配证据比 $\rho_k$，按式（18）生成对角正则矩阵 $\boldsymbol\Lambda$，双精度求解式（19）得到 $\widehat{\mathbf j}_1=\mathbf P\mathbf y$ 与初步恢复 $\widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1$；
> 6. 将 $(\widehat{\mathbf u}_1/r,\widehat{\mathbf j}_1/r)$ 送入四级无偏置复值精修网络，按式（23）–（25）计算逐层幅度门、精修提案 $\widetilde{\boldsymbol\delta}$ 与脉冲级标量门 $\alpha$；
> 7. **输出：** $\widehat{\mathbf u}=\widehat{\mathbf u}_1-r\alpha\widetilde{\boldsymbol\delta}$。

### 3.2 尺度归一化、相位不变特征与候选时延细化

为消除目标距离和干扰功率跨数量级变化的影响，对非零输入执行 RMS 归一化（全零输入定义 $r=1,\mathbf x=\mathbf 0$）：

<a id="E013"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad \mathbf x=\frac{\mathbf y}{r(\mathbf y)}. \tag{13}
$$

所有内部估计均在归一化坐标中完成，最终乘回 $r(\mathbf y)$ 还原物理单位。记模板相关幅值 $\mathbf a=|\mathbf x\star\widetilde{\mathbf p}|$，对每个采样点构造四路相位不变特征：

<a id="E014"></a>

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad \ell_n=x_nx_{n-1}^{*}\ (\ell_0=0). \tag{14}
$$

三类特征各司其职：$|x_n|$ 反映局部包络能量与切片边界跳变；$a_n$ 刻画与已知发射 LFM 模板的匹配程度；相邻共轭积 $\ell_n$ 的相位等于局部瞬时频率与采样间隔之积，在 LFM 回波上线性演变而在切片边缘与附加频偏处产生突变。输入乘以任意单位模复数 $e^{j\varphi}$ 时四路特征严格不变。特征编码器采用一维 U-Net[38]（通道宽度 $4\to 13\to 26\to 44$，空间长度 $N\to N/2\to N/4$，每级接组归一化[39]与 ReLU），解码端经两次上采样与跳跃连接输出 $13\times N$ 的共享特征 $\mathbf h$。

在索引 $2\le n\le N-3$ 内对未归一化模板相关幅值执行 13 点最大池化，按幅值降序选出两两间隔不小于 6 点的前 $K=16$ 个局部峰 $a_k$（局部峰不足时按幅值顺位补足，幅值并列取较小索引）。对每个候选汇总其邻域共享特征、全局池化特征、归一化位置与峰值信息组成 59 维向量 $\mathbf h_k$，由 $59\to 64\to 1$ 的多层感知机输出有界时延细化：

<a id="E015"></a>

$$
\tau_k=a_k+2\tanh\big(f_\tau(\mathbf h_k)\big). \tag{15}
$$

$\pm 2$ 采样点的限制把微调约束在候选附近。它不能保证局部峰对应真实分量；后续精修也不保证恢复每个遗漏片段。

### 3.3 局部开窗 LFM 字典

为精确表达非整数时延 $\tau_k$，在 $N_{\mathrm{fft}}=4096$ 点频域对零填充单位能量模板谱 $\widetilde{\mathbf P}$ 施加线性相移，逆变换后截取前 $N=1800$ 点（算子记为 $\mathcal T_N$）：

<a id="E016"></a>

$$
\mathbf t_k=\mathcal T_N\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\!\Big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\Big], \tag{16}
$$

其中 $\mathbf f$ 为与离散傅里叶变换排列一致的归一化频率向量。随后将去斜共轭乘积 $\mathbf x\odot\mathbf t_k^*$ 分别作 5、15、31 点滑动平均，提取三个尺度上的幅值与相邻共轭积实虚部共 9 路候选专属匹配特征（与 $\mathbf t_k$ 同源的切片去斜后表现为高幅值、零相位差的准恒定复包络，非匹配部分则高速旋转），与 13 路共享特征 $\mathbf h$ 拼接形成 22 路输入，经所有候选共享的 $22\to 12\to 1$ 逐点卷积、Sigmoid、3 点均值平滑与峰值归一化（分母下限 0.05），生成实值局部时间窗 $\mathbf m_k\in[0,1]^N$。将每个开窗时延原子归一化为单位能量，组成局部字典：

<a id="E017"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+10^{-12}},\qquad
\mathbf B=[\mathbf b_1,\dots,\mathbf b_K]\in\mathbb C^{N\times K}. \tag{17}
$$

需要强调，原子与物理转发切片并不要求严格一一对应：单个宽切片可由多个相邻原子联合张成，单个原子的多峰时间窗亦可同时覆盖同延迟规则下的多个重复片段。

### 3.4 证据门控正则化变量投影与理论性质

**证据门控正则项与闭式变量投影。** 由于相邻候选可能间隔仅数个采样点，直接无正则投影容易引发 $\mathbf B^H\mathbf B$ 病态震荡；更重要的是，自适应选峰会在纯噪声上引入显著选择偏差。为此，先对归一化输入 $\mathbf x$ 执行三次反距离加权迭代估计稳健中心，取各点到中心距离平方的中位数除以 $\ln 2$ 作为稳健噪声方差估计 $\widehat\sigma^2$，计算候选匹配证据比 $\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$，再由 $61\to 16\to 1$ 的正则头输出微调实数 $v_k$，构造对角正定正则矩阵：

<a id="E018"></a>

$$
z_k=v_k+2\big[\ln 9-\ln(1+\rho_k)\big],\qquad
\lambda_k=10^{-4}+\exp\!\big\{30\tanh(z_k/30)\big\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_K). \tag{18}
$$

内置偏置 $-2\ln(1+\rho_k)$ 确立了清晰的物理证据门控机制：缺乏匹配证据（$\rho_k$ 极小）时 $\lambda_k$ 极大、系数被压向零；强干扰片段存在（$\rho_k$ 很大）时 $\lambda_k$ 自动衰减。限幅 $\tanh$ 与正下限确保 $\lambda_k\in(10^{-4},10^{-4}+e^{30})$。给定 $\mathbf B$ 与 $\boldsymbol\Lambda\succ 0$，复系数子问题

<a id="E019"></a>

$$
\widehat{\mathbf c}=\arg\min_{\mathbf c\in\mathbb C^K}\!\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2+\mathbf c^H\boldsymbol\Lambda\mathbf c\right)=(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\qquad
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\quad \mathbf P\triangleq\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H \tag{19}
$$

存在唯一闭式解（系数矩阵 $\mathbf B^H\mathbf B+\boldsymbol\Lambda$ 严格正定）。与展开固定步数的迭代优化网络[4,30,34]不同，变量投影[31,40,41,42]直接解析消去线性复系数，网络仅需专注学习非线性物理支撑参数，且误差梯度通过双精度线性方程求解精确反传。

**命题 1（固定表示下的收缩性质）。** 若 $\mathbf B$ 固定且 $\boldsymbol\Lambda\succ 0$，则 $\mathbf P$ 为 Hermitian 半正定矩阵，其特征值严格位于 $[0,1)$；记 $\mathbf A=\mathbf B\boldsymbol\Lambda^{-1/2}$ 的奇异值为 $\sigma_1\ge\cdots\ge\sigma_K$，则 $\mathbf P$ 的非零特征值为 $\sigma_k^2/(1+\sigma_k^2)$，且 $\operatorname{tr}\mathbf P=\sum_{k=1}^K\sigma_k^2/(1+\sigma_k^2)<K$。（证明见附录 A。）

对给定 $(\mathbf B,\boldsymbol\Lambda)$，对非零观测，命题 1 保证了 $\|\mathbf P\mathbf y\|_2<\|\mathbf y\|_2$ 且残余算子 $\mathbf I-\mathbf P$ 为非扩张算子；同时由于不同观测会生成不同字典，命题 1 描述的是固定表示下的局部算子性质，而非整网的全局 Lipschitz 常数。

**推论 1（固定字典自由度与观测自适应选择偏差）。** 固定 $\mathbf B,\boldsymbol\Lambda$，对与二者统计独立的噪声 $\boldsymbol\epsilon\sim\mathcal{CN}(\mathbf 0,\sigma^2\mathbf I_N)$ 取期望，有

<a id="E019a"></a>

$$
\frac{\mathbb E\|\mathbf P\boldsymbol\epsilon\|_2^2}{\mathbb E\|\boldsymbol\epsilon\|_2^2}=\frac{\operatorname{tr}(\mathbf P^2)}{N}\le\frac{\operatorname{tr}\mathbf P}{N}<\frac{K}{N}. \tag{19a}
$$

（证明：$\mathbb E\|\mathbf P\boldsymbol\epsilon\|_2^2=\sigma^2\operatorname{tr}(\mathbf P^2)$，结合特征值 $\mu_k\in[0,1)$ 时 $\mu_k^2\le\mu_k$ 即得。）在 $K=16,N=1800$ 时，式（19a）右端仅 0.89%。然而，实际字典依据同一观测的相关峰自适应选出，最强的 $K$ 个随机噪声峰更容易入选：若近似将各位置匹配能量视作独立单位均值指数变量且原子近似正交，选出前 $K$ 大值之和的期望为 $K(1+H_N-H_K)\approx K[1+\ln(N/K)]\approx 91$（$H_n$ 为第 $n$ 调和数），对应无正则最小二乘的纯噪声误修正能量占比约 **5.1%**（约为 $K/N$ 的 6 倍）。这是独立指数近似，不是对自适应字典的确定性保证。

**推论 2（证据门控下的逐样本修正能量上界）。** 对任意非零观测 $\mathbf y$ 及列为单位范数的字典 $\mathbf B$（允许任意依赖于 $\mathbf y$），记 $\lambda_{\min}=\min_k\lambda_k>0$，则

<a id="E019b"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19b}
$$

（证明：令 $\mathbf G=\mathbf B^H\mathbf B$、$\mathbf v=(\mathbf G+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x$，则 $\|\mathbf B\mathbf v\|_2^2\le\|\mathbf G\|_2\|\mathbf v\|_2^2\le K\|\mathbf B^H\mathbf x\|_2^2/\lambda_{\min}^2$，代入 $\|\mathbf B^H\mathbf x\|_2^2=\widehat\sigma^2\sum_k\rho_k$ 与 $\|\mathbf x\|_2^2=N$ 即得。）对给定输入，上界同时受匹配能量和最小正则强度控制。对所有干净背景是否有足够大的正则，仍需实测。

**命题 2（第一阶段恢复误差分解）。** 将真实干扰分解为字典列空间内外两部分 $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$（其中 $\mathbf c^\star$ 为最小二乘系数，$\mathbf B^H\mathbf j_\perp=\mathbf 0$），在命题 1 条件下有

<a id="E020"></a>

$$
\widehat{\mathbf u}_1-\mathbf u=\underbrace{\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\mathbf c^\star}_{\text{正则收缩偏差}}+\underbrace{\mathbf j_\perp}_{\text{表示残差}}-\underbrace{\mathbf P(\mathbf s+\boldsymbol\epsilon)}_{\text{目标与噪声泄漏}}. \tag{20}
$$

（证明见附录 A。）式（20）阐明了引入第二阶段精修的理论根源：受限于 $K=16$ 原子容量与 $\boldsymbol\Lambda\succ 0$ 的系数收缩，第一阶段不可避免地留下空间内收缩偏差与空间外表示残差；此外，式（19）采用对角正则，字典列相关性仍通过 $\mathbf B^H\mathbf B$ 参与联合求解。

### 3.5 自适应字典对目标响应的影响

由于 $\mathbf B$ 与 $\boldsymbol\Lambda$ 随输入自适应估计，加入目标 $\mathbf s$ 会同时改变算子本身。记 $\mathbf P_0=\mathbf P(\mathbf y_{01})$、$\mathbf P_1=\mathbf P(\mathbf y_{11})$，第一阶段输出 $F_1(\mathbf y)=(\mathbf I-\mathbf P(\mathbf y))\mathbf y$ 的目标增量误差满足

<a id="E021"></a>

$$
\boldsymbol\eta_1=F_1(\mathbf y_{01}+\mathbf s)-F_1(\mathbf y_{01})-\mathbf s=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}, \tag{21}
$$

由三角不等式即得范数上界

<a id="E022"></a>

$$
\|\boldsymbol\eta_1\|_2\le\|\mathbf P_1\mathbf s\|_2+\|\mathbf P_1-\mathbf P_0\|_2\,\|\mathbf y_{01}\|_2. \tag{22}
$$

式（21）区分了“当前投影算子对目标的直接削减”与“目标加入引发候选/窗/正则算子切换带来的背景差值”两类失真来源。因此，在本文全部四状态训练与评测中，均分别对 $\mathbf y_{11}$ 与 $\mathbf y_{01}$ 独立重估完整字典与精修网络，确保统计量完整覆盖两项合计效应。

### 3.6 复值等变残差精修网络

第二阶段在归一化坐标下以双路复信号 $(\mathbf r_1,\mathbf j_1)=(\widehat{\mathbf u}_1/r,\widehat{\mathbf j}_1/r)$ 为输入。主干由无偏置复值卷积构成[43]，复卷积核 $\mathbf W=\mathbf W_R+j\mathbf W_I$ 与复特征 $\mathbf z=\mathbf z_R+j\mathbf z_I$ 运算展开为

<a id="E023"></a>

$$
\mathbf W*\mathbf z=(\mathbf W_R*\mathbf z_R-\mathbf W_I*\mathbf z_I)+j(\mathbf W_R*\mathbf z_I+\mathbf W_I*\mathbf z_R). \tag{23}
$$

去掉加性偏置保证线性卷积层与任意复缩放严格交换。为解决逐实虚部激活破坏相位等变性的问题，每层复卷积输出 $\mathbf v=\mathbf W*\mathbf z$ 经由纯实值、相位不变的乘性幅度门 $\mathbf g$ 调制（类似条件特征调制[37]但仅保留保相乘性项）：

<a id="E024"></a>

$$
\mathbf z^+=\mathbf g\odot\mathbf v,\qquad
\mathbf g=\operatorname{sigmoid}\!\Big(\operatorname{SiLU}\big(\mathcal K[\log(|\mathbf v|_\varepsilon+10^{-3}),\,\boldsymbol\psi]\big)\Big),\qquad
|v|_\varepsilon=\sqrt{|v|^2+10^{-14}}, \tag{24}
$$

其中 $\mathcal K$ 为实值卷积，6 路相位不变条件特征 $\boldsymbol\psi$ 由 $\mathbf r_1,\mathbf j_1$ 的逐点对数幅值、$\mathbf r_1$ 相邻共轭积的实虚部以及交叉共轭积 $\mathbf r_1\odot\mathbf j_1^*$ 的实虚部构成（低分辨率层通过平均池化获得）。幅度门 $\mathbf g\in(0.431,1)$ 仅缩放复特征模长而不改变相位。网络主干为四级复值残差 U-Net[36,38]（通道宽度 9/13/17/21，尺度 $N,N/2,N/4,N/8$），最低分辨率瓶颈串接膨胀率为 1、2、4 的三个复值卷积块以覆盖重复/循环转发形成的跨切片长程相关，解码端经三次复数线性插值上采样与跳跃连接输出单通道修正提案 $\widetilde{\boldsymbol\delta}$。

为在无干扰脉冲上关闭精修输出，设置独立的脉冲级标量门：汇总 6 路条件特征的全脉冲均值、标准差与第 95 百分位数（18 维），再拼接第一阶段干扰能量占比 $\|\widehat{\mathbf j}_1\|_2^2/\|\mathbf y\|_2^2$ 与 $\widehat{\mathbf u}_1$ 的脉压峰均功率比（共 20 维 $\mathbf h_\alpha$），经 $20\to 4\to 1$ 的多层感知机输出

<a id="E025"></a>

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\mathbf h_\alpha)\big)\in(0,1),\qquad \boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta}. \tag{25}
$$

记第一阶段误差 $\mathbf e_1=\widehat{\mathbf u}_1-\mathbf u$，由 $\widehat{\mathbf u}-\mathbf u=\mathbf e_1-\boldsymbol\delta_2$ 得单样本精确误差变化：

<a id="E026"></a>

$$
\|\widehat{\mathbf u}-\mathbf u\|_2^2-\|\mathbf e_1\|_2^2=\|\boldsymbol\delta_2\|_2^2-2\operatorname{Re}(\mathbf e_1^H\boldsymbol\delta_2). \tag{26}
$$

式（26）表明，单样本恢复误差下降当且仅当 $2\operatorname{Re}(\mathbf e_1^H\boldsymbol\delta_2)>\|\boldsymbol\delta_2\|_2^2$；在给定提案方向时，标量门 $\alpha$ 起着控制修正步长的关键作用，避免在低信噪比或无干扰输入上过修正。表 2 总结了 ReCoVP-Hybrid 全部模块的张量接口与规模。

**表 2 ReCoVP-Hybrid 各模块结构与张量接口（省略批量维，总有效实参数 57,525 个）。**

| 模块 | 输入 → 输出 | 核心结构 | 物理与功能作用 |
| --- | --- | --- | --- |
| RMS 归一化 | $\mathbb C^{1800}\to\mathbb C^{1800}$，标量 $r$ | 式（13） | 统一输入动态范围，还原物理尺度 |
| 特征编码—解码 | 实 $4\times 1800\to 13\times 1800$ | 1D U-Net 宽度 13/26/44，两次下采样，GN+ReLU，跳连 | 融合包络、模板匹配与瞬时频偏线索 |
| 候选峰选择 | 相关幅值 → 16 整数位置 | 13 点最大池化，最小间距 6 点 | 粗定位高能量延迟切片 |
| 时延细化头 | 实 $59\to 64\to 1$（逐候选） | MLP，$\pm 2$ 采样点有界 $\tanh$ | 吸收非整数时延与频偏峰移 |
| 局部窗网络 | 实 $22\times 1800\to 1\times 1800$（逐候选） | $22\to 12\to 1$ 逐点卷积，Sigmoid，3 点平滑，峰归一 | 估计各原子的局部时间支撑 |
| 字典与证据正则头 | $\mathbb C^{1800\times 16}$；实 $61\to 16\to 1$ | 式（17）–（18），内置 $-2\ln(1+\rho_k)$ 偏置 | 构原子并以匹配证据门控逐原子正则 |
| 闭式变量投影求解 | $16\times 16$ 正定线性方程 | 式（19），双精度复数直接求解 | 闭式解析估计主干扰 $\widehat{\mathbf j}_1$ |
| 复值编码器 | 2 路复信号 → 复 $9/13/17/21$ 通道 | 四级无偏置复卷积残差块 + 相位不变实门 $\mathbf g$ | 提取多尺度残余与已撤干扰关联特征 |
| 膨胀瓶颈 | 复 $21\times 225$ | 膨胀率 1 / 2 / 4 三级复卷积块 | 扩大感受野以覆盖跨切片重复残余 |
| 复值解码器 | 复 $21\times 225\to 1\times 1800$ | 三次复数线性插值上采样 + 跳连 + 无偏置复卷积 | 输出全分辨率精修提案 $\widetilde{\boldsymbol\delta}$ |
| 脉冲级标量门 | 实 20 维 → 标量 $\alpha\in(0,1)$ | $20\to 4\to 1$ MLP，Sigmoid | 按全脉冲干扰线索调节提案采用比例 |

### 3.7 复数缩放等变性与计算复杂度

**命题 3（理想映射的全局复数缩放等变性）。** 固定发射模板，设 $\mathbf y\ne\mathbf 0$，采用式（13）齐次归一化、精确算术及对相同幅值序列一致的并列处理规则，则对任意非零复常数 $c\in\mathbb C\setminus\{0\}$ 有

<a id="E027"></a>

$$
F_\theta(c\,\mathbf y)=c\,F_\theta(\mathbf y). \tag{27}
$$

（完整分步证明见附录 A。）整体乘以 $c=|c|e^{j\varphi}$ 在归一化后仅保留公共相位旋转 $e^{j\varphi}$；实值特征、候选位置、时延、窗形、正则矩阵与各实值门控均严格不变，而变量投影求解与无偏置复卷积链路与相位旋转交换，从而在结构上内置了复缩放对称性[44]。实际 FP32 实现中的微小数值舍入偏差将在第 5.6 节实测报告。

**计算复杂度分析。** 记脉冲长度 $N=1800$、频域零填充长度 $N_{\mathrm{fft}}=4096$、候选原子数 $K=16$。模板相关与 $K$ 个非整数时延模板生成借助 FFT 的复杂度为 $O(KN_{\mathrm{fft}}\log N_{\mathrm{fft}})$；构造 Gram 矩阵 $\mathbf B^H\mathbf B$ 的复杂度为 $O(NK^2)$；双精度求解 $K\times K$ 正定线性方程组的复杂度为 $O(K^3)$；两阶段卷积网络的复杂度与 $N$ 呈线性关系。在 $N=1800,K=16$ 时，字典构造/求解与轻量化卷积主干处于同一计算量级，实测硬件耗时见第 5.6 节。

## 4 四状态联合训练目标与优化策略

### 4.1 波形与脉压域约束

对式（8）的四种状态 $ab\in\{00,10,01,11\}$，记理想修正量 $\mathbf j^\star_{ab}=b\,\mathbf j$、对应含噪参考 $\mathbf u_{ab}=\boldsymbol\epsilon+a\mathbf s$，记 $\langle\cdot\rangle$ 为对训练记录、脉冲及相应状态的算术均值。对任一阶段修正量 $C$，时域波形损失与脉压域损失[19]定义为

<a id="E028"></a>

$$
\mathcal L_{\mathrm{wav}}(C)=\left\langle\frac{\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_2^2}{\max(\|\mathbf u_{ab}\|_2^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=\left\langle\frac{\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\mathbf u_{ab}\|_2^2,10^{-12})}\right\rangle, \tag{28}
$$

其中 $\mathcal H$ 为 600 点发射模板的零填充脉压相关算子。在两个无干扰状态（$b=0$）上 $\mathbf j^\star_{a0}=\mathbf 0$，因而 $\mathcal L_{\mathrm{wav}}$ 与 $\mathcal L_{\mathrm{pc}}$ 直接惩罚对干净输入的任何改动；以参考能量归一化则均衡了不同 SNR 场景的梯度尺度。

### 4.2 共享背景目标增量约束

由 $F(\mathbf y)=\mathbf y-C(\mathbf y)$ 与式（8）直接得出，受扰背景下的目标增量误差恰好等于两种受扰状态修正量之差的相反数：

<a id="E029"></a>

$$
F(\mathbf y_{11})-F(\mathbf y_{01})-\mathbf s=-\big[C(\mathbf y_{11})-C(\mathbf y_{01})\big]. \tag{29}
$$

据此构造直接约束微弱目标保真度的目标增量损失：

<a id="E030"></a>

$$
\mathcal L_{\mathrm{tar}}(C)=\left\langle\frac{\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_2^2}{\max(\|\mathbf s\|_2^2,10^{-12})}\right\rangle. \tag{30}
$$

式（30）同时抑制了式（21）中的直接目标削减与字典算子切换两项误差，仅在离线训练阶段使用四状态配对数据。

### 4.3 距离—多普勒残余尾峰约束

后级二维 CA-CFAR 的整帧虚警主要由无目标受扰帧中的极少数相干尖峰触发，而这类局部尖峰在总能量损失中占比极小。为此，对无目标受扰状态提取纯干扰残余 $\mathbf v=\mathbf j-C(\mathbf y_{01})$，对同组 $P=8$ 个脉冲做脉压与 8 点慢时间 FFT 得到距离—多普勒功率图；以同次噪声全图平均功率归一化后，在距离索引 $[36,1165)$ 内取前 8 个最大分贝值 $q_1,\dots,q_8$，以理想 CA-CFAR 门限因子 $\gamma=N_r(p_0^{-1/N_r}-1)$（$N_r=436,p_0=10^{-6}$）设定基准水平 $q_0=10\log_{10}\gamma$，构造分段光滑的尾峰惩罚：

<a id="E031"></a>

$$
\mathcal L_{\mathrm{tail}}(C)=\frac{1}{q_0}\left\langle\Big[3\ln\!\big(1+e^{(q_l-q_0)/3}\big)-3\ln 2\Big]_+\right\rangle_{l=1,\dots,8}, \tag{31}
$$

其中 $[x]_+=\max(x,0)$。该项仅对逼近或超出检测门限的强相干残余尾峰施加平滑梯度，避免对门限以下普通残余过度施压。

### 4.4 两阶段联合目标与优化设置

单阶段组合损失与全网联合训练目标为

<a id="E032"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+0.1\,\mathcal L_{\mathrm{pc}}(C)+\mathcal L_{\mathrm{tar}}(C)+0.05\,\mathcal L_{\mathrm{tail}}(C),\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+0.25\,\mathcal L_{\mathrm{stage}}(C_1), \tag{32}
$$

单阶段损失同时监督最终修正和第一阶段修正，中间输出的系数为 0.25。各项权重在整个训练过程中固定，不使用动态损失加权[45]。两阶段采用同一目标函数。Adam[46] 的有效批量为 32 条记录，每轮更新 48 次。首轮学习率线性预热至 $10^{-3}$，按余弦计划在第 128 轮降至 $2\times10^{-5}$、第 256 轮降至 $2\times10^{-6}$。八个训练实例（17、29、41、53、67、79、97、109）从各自第 256 轮的权重、优化器状态和随机数状态接续，以恒定学习率 $2\times10^{-6}$ 训练至第 512 轮，每个实例累计更新 24,576 次。轮数事先固定；随后由开发集在八个末轮实例中选出一个用于主评价，不依据下游测试结果改选。

## 5 仿真实验与结果分析

### 5.1 评价设计与冻结实例

同一组仿真用于回答三个不同的问题。主表在固定名义门限下比较接收机的输出；独立门限评价检验每个模型在给定校准目标下的实际表现；同一实例的阶段比较检验修正发生在波形的哪个分量。三项评价分别保留场景、门限和模型的身份。

**表 3. 评价数据及其用途**

| 评价 | 物理父场景数 | 条件或用途 |
| --- | --- | --- |
| 开发集 | 256 | 八个末轮实例的选择与离散性 |
| 独立校准 / 评价 | 1,024 / 2,048 | 按方法拟合门限，再测实际检测与虚警 |
| 主表 / 密集检测 | 256 / 512 | 每种机制 145 / 150 个强度组合 |
| 参考 / 扩展宽度扫描 | 128 | 55 / 1,450 个组合，JSR 定义不同 |
| 专题 / 配对受控网格 | 16 / 128 | 4 组场景 / 48 格 |

发射带宽为 30 MHz，采样率为 60 MHz；一个相参处理间隔包含 8 个脉冲。固定名义门限采用二维 CA-CFAR，名义单元虚警概率为 $10^{-6}$。有目标帧在目标容许范围内命中即计一次检出；受扰无目标帧只要有效区域内出现一个或多个报警，即计一次帧虚警。主表按强度组合及三种机制等权平均。极端 SNR 为 $[-30,-20)$ dB，普通 SNR 为 $[-20,0]$ dB；主表另含正 SNR。

主模型是第 512 轮的 seed 97。选择时按原生开发集的 SNR 中位数分成两层，与三种机制交叉；在六个组内按检测、帧虚警、SJRIF 及三类波形误差对八个实例排名。保留平均名次较好的半数，再选最差组名次的 bootstrap 第 95 百分位最小者。该规则在端点评价前固定，不使用本文测试网格。开发集没有极端 SNR 物理场景，因此选种结果不能单独说明极端条件的表现。除另行标注外，下文 Hybrid 指该单一冻结实例。

配对区间共同重采样物理父场景[47]。同一父场景的机制、脉冲及条件不拆开；跨训练 seed 的标准差另报。独立评价的 95% 区间基于 4,000 次配对重采样，以已选权重和已拟合门限为条件。各区间单独报告，未作多重比较校正。所有结果限于单目标仿真。

### 5.2 典型波形与跨脉冲响应

先考察相同的目标距离上实际保留了什么。图 3 取重复转发、SNR 为 0 dB、JSR 为 20 dB 的一个例子。将全部 16 个物理场景按 SJRIF 升序排列后取第 9 个，不按曲线的视觉效果选图。目标位置由无噪目标的脉压峰确定，另在受扰输入的强非目标峰处观察局部响应。多普勒曲线中的圆点是八个原生频点，平滑线只显示同一有限长序列的零填充插值。

![图 3　重复转发下同一场景的脉压距离像和两处距离的多普勒响应。各面板内三条曲线使用同一参考。](figures/Fig3.png)

图 3. 重复转发下同一场景的脉压距离像和两处距离的多普勒响应。各面板内三条曲线使用同一参考。

单例之外，四个专题分别复用 16 个父场景。在 0/35 dB（SNR/JSR）条件下，直接读取受扰波形时，脉间相位 RMSE 和多普勒峰频绝对误差的场景均值为 16.06° 和 202.4 Hz；处理后为 5.48° 和 61.5 Hz。弱目标时这一改善并不普遍：在 −30/35 dB，输出峰频误差仍约 3.63 kHz，而同背景配对目标增量的误差为 8.65 Hz。后者衡量加入目标引起的响应，不能作为单帧接收信号的频率估计精度。

**表 4. 四组重复转发专题的相参统计；纯目标为共同参考**

| SNR / JSR (dB) | 读数 | RMSE (°) | 峰频误差 (Hz) | 功率变化 (dB) |
| --- | --- | --- | --- | --- |
| -20 / 20 | input | 19.53 | 194.80 | -0.07 |
| -20 / 20 | reference | 18.96 | 186.16 | -0.04 |
| -20 / 20 | output | 19.48 | 192.26 | -0.29 |
| -20 / 20 | increment | 0.23 | 2.54 | -0.22 |
| -30 / 35 | input | 62.96 | 3266.40 | -0.21 |
| -30 / 35 | reference | 61.02 | 3647.36 | -0.11 |
| -30 / 35 | output | 62.89 | 3630.57 | -0.91 |
| -30 / 35 | increment | 0.59 | 8.65 | -0.61 |
| 0 / 20 | input | 3.86 | 38.15 | -0.03 |
| 0 / 20 | reference | 1.83 | 19.33 | -0.00 |
| 0 / 20 | output | 2.61 | 34.08 | -1.31 |
| 0 / 20 | increment | 1.42 | 17.80 | -1.29 |
| 0 / 35 | input | 16.06 | 202.43 | -0.11 |
| 0 / 35 | reference | 1.83 | 19.33 | -0.00 |
| 0 / 35 | output | 5.48 | 61.54 | -2.15 |
| 0 / 35 | increment | 2.46 | 31.53 | -2.09 |

![图 S1　三个强度组合下的输入与输出距离–多普勒幅度，同一行共用归一化参考和色标。](figures/FigS1.png)

图 S1. 三个强度组合下的输入与输出距离–多普勒幅度，同一行共用归一化参考和色标。

![图 S2　图 3 场景首脉冲的同相及正交分量。](figures/FigS2.png)

图 S2. 图 3 场景首脉冲的同相及正交分量。

### 5.3 跨强度与切片宽度的检测

图 4 将重复转发的弱信号过渡区单独展开。热图两个面板共享部分实测格点，不重复计入均值。密集网格三机制等权后，极端组的检测率为 37.29%，普通组为 99.35%，对应帧虚警率为 6.90% 与 7.95%。两组实际虚警相近，但检测相差很大；接近饱和的普通组不能代表最弱信号。

![图 4　重复转发的实测检测概率：全范围与弱信号过渡区共享色标。](figures/Fig4.png)

图 4. 重复转发的实测检测概率：全范围与弱信号过渡区共享色标。

另一组试验固定重复次数为 2、能量口径 JSR 为 20 dB，只改变切片宽度和 SNR（图 5）。在 −20 dB SNR 下，0.1 μs 和 1.2 μs 两个端点宽度的检测率为 53.91% 和 95.31%，SJRIF 为 5.01 和 11.50 dB。两端点的差距不能推广为检测随宽度严格单调：同一 SNR 下 0.9 μs 的检测率为 96.09%。

![图 5　固定能量 JSR 的 55 格宽度扫描。左：检测概率；右：脉压峰值对比度改善。](figures/Fig5.png)

图 5. 固定能量 JSR 的 55 格宽度扫描。左：检测概率；右：脉压峰值对比度改善。

扩展扫描采用支撑区 JSR，包含 1,450 个强度、宽度和重复次数组合，每格 128 个父场景。当前端点的总体检测率为 82.92%，帧虚警率为 17.84%，SJRIF 为 5.94 dB。相比之下，55 格能量 JSR 扫描的对应值为 95.85%、30.70% 和 10.70 dB。两套试验改变了 JSR 定义和工况权重，不能用它们的总体差值估计单个因素的效果。独立的 48 格配对受控网格中，极端与普通组的检测率分别为 33.50% 与 99.46%，对应帧虚警率为 6.78% 与 8.12%。

### 5.4 同一门限与独立校准下的横向比较

表 5 给出六种方法在同一 145 个强度组合上的结果，每格均包含三种机制。共同名义门限下，Hybrid 与 U-Net 的检测率只差 0.29 个百分点，受扰无目标帧的虚警率却低 6.31 个百分点。整体波形恢复误差也较低，但无干扰输入的改动略高。图 6–8 分别展示重复转发下的检测、整体误差与实际帧虚警；同一图中的方法面板共用纵轴。

**表 5. 145 个强度组合的主表；检测 / 受扰帧虚警以 % 表示**

| 方法 | 名义门限 | 5% 校准目标 | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 88.13 / 7.48 | 88.01 / 7.03 | 6.50 | 0.13750 | 0.08459 | 0.04874 |
| U-Net | 87.84 / 13.79 | 84.79 / 5.07 | 6.25 | 0.16846 | 0.08702 | 0.04471 |
| U-Net-Tail | 87.84 / 12.77 | 84.98 / 4.52 | 6.30 | 0.16766 | 0.08865 | 0.04454 |
| Max-TF | 83.80 / 52.61 | 71.80 / 5.72 | 3.64 | 2.06898 | 8.95669 | 0.16992 |
| GMM-OMP | 65.91 / 99.77 | 43.67 / 5.11 | -2.10 | 2.06619 | 5.97705 | 0.97017 |
| CVED-Net | 66.19 / 82.23 | 60.03 / 5.40 | 1.63 | 2.07891 | 0.62481 | 0.79103 |

![图 6　六种方法的检测概率，重复转发干扰。](figures/Fig6.png)

图 6. 六种方法的检测概率，重复转发干扰。

![图 7　与图 6 相同工况下的整体恢复误差；纵轴为对数刻度。](figures/Fig7.png)

图 7. 与图 6 相同工况下的整体恢复误差；纵轴为对数刻度。

![图 8　同批受扰无目标帧上的实际帧虚警率。](figures/Fig8.png)

图 8. 同批受扰无目标帧上的实际帧虚警率。

门限策略改变了比较的含义。将按 5% 帧虚警目标校准的门限迁移至主表后，Hybrid 的检测率为 88.01%，U-Net 为 84.79%，但实际帧虚警率分别为 7.03% 与 5.07%。因此，前者在固定名义门限下的虚警优势，不能直接转述为同一实测虚警水平下的检测优势。仅看重复转发，固定名义门限下 Hybrid 与 U-Net 的平均帧虚警率为 8.07% 和 17.92%。逐格比较，Hybrid 在 145 格中有 92 格虚警较低、21 格持平、32 格较高；平均改善并不意味着每个工况都获益。

**表 6. 独立 2,048 场景：检测率 / 实测受扰帧虚警率（%）**

| 模型 | 1% | 2% | 5% | 10% |
| --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 58.97 / 1.11 | 75.11 / 1.84 | 88.54 / 5.06 | 91.26 / 10.07 |
| 第一阶段 | 54.85 / 0.99 | 71.91 / 1.92 | 84.34 / 4.74 | 88.57 / 9.75 |
| RSDR-Net | 73.50 / 0.93 | 81.25 / 1.90 | 88.72 / 5.09 | 91.06 / 10.04 |
| U-Net | 50.41 / 0.76 | 62.52 / 1.87 | 76.37 / 4.44 | 85.90 / 9.18 |
| U-Net-Tail | 52.62 / 0.91 | 65.22 / 2.07 | 77.20 / 4.31 | 86.90 / 9.44 |
| CVED-Net | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

在独立评价集上，1% 校准目标下 Hybrid 比 RSDR-Net 的检测率低 14.53 个百分点（配对 95% 区间：−15.85 至 −13.35）。5% 目标下，两者检测率为 88.54% 和 88.72%，实测虚警率为 5.06% 和 5.09%；检测差为 −0.18 个百分点（−0.55 至 +0.23）。这一工作点的区间跨零，不能据此宣称两种模型等效。相对普通 U-Net，同一校准目标下 Hybrid 的检测差为 +12.17 个百分点（+10.95 至 +13.36），帧虚警差也为 +0.62 个百分点（+0.05 至 +1.17）。

![图 9　独立评价的检测与帧虚警配对差值。横线为基于物理父场景的 95% 区间，正值表示 Hybrid 的读数较大。](figures/Fig9.png)

图 9. 独立评价的检测与帧虚警配对差值。横线为基于物理父场景的 95% 区间，正值表示 Hybrid 的读数较大。

历史 CVED-Net 的监督参考为无噪目标，权重来自前期数据上的 320 轮训练。它在独立 1% 校准目标处取得 91.78% 的检测率及 0.94% 的帧虚警；在共同名义门限的主表上，帧虚警却达 82.23%。这两项结果分别描述按方法设定门限后的检测和经处理背景对固定门限的影响。其同噪声波形误差还包含去噪本身引起的差异，不能用来推断架构在相同监督下的优劣。

**表 7. 主模型在稀疏主表的 SNR 分层**

| SNR (dB) | 检测 / 帧虚警 (%) | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | --- | --- | --- | --- |
| [−30, −20) | 32.14 / 8.23 | 3.850 | 0.02740 | 0.02197 | $2.23\times 10^{-6}$ |
| [−20, 0] | 99.69 / 8.14 | 6.954 | 0.07418 | 0.04354 | 0.00002 |
| > 0 | 99.93 / 6.35 | 7.158 | 0.26237 | 0.16156 | 0.12847 |

在相同主表上，旧 Hybrid 实例（seed 67，第 256 轮）的检测率和帧虚警为 88.12% 与 7.56%，目标损伤和无干扰改动分别为 0.06763 和 0.01373。当前实例的检测率接近，但两项失真较高，尤其在正 SNR 组。两个端点既换了轮次又换了 seed，故续训效果另用下一节的同 seed 配对比较。

### 5.5 精修的作用与历史配对消融

在同一组权重、同一批 2,048 个场景上，正交形状误差从第一阶段的 0.14367 降至最终输出的 0.04486；公共复增益误差则从 0.00053 升至 0.00770。两项之和从 0.14421 降至 0.05257。精修带来的主要变化，是单一公共复增益不能解释的波形形状更接近参考；它仍改变了沿目标方向的响应。

平均改善不表示每个目标都改善。在另一个固定 DEV256 上，先对每个父场景的三种机制取均值，加入精修后有 97.27% 的父场景整体误差下降，但仅有 33.20% 的父场景目标增量损伤下降。后一指标的平均差为 −0.06803，中位差却为 +0.00346。这一区别来自成对差值的分布，不是两次评价相互矛盾。

历史配对重训练使用 seed 17、第 256 轮的完整模型作为基准。七项消融和三项留一机制实验均保持其原训练预算。在普通 SNR 组去掉目标保护后，三种机制的帧虚警均下降，目标增量损伤均增加。对照说明训练目标中的这两项要求可以冲突；它不能替代对第 512 轮主模型重新训练的消融。

**表 8. 原训练预算下的代表性配对差（变体减完整 seed 17／256）**

| 训练变体 | 评价机制 | 普通组 Δ帧虚警 (pp) | 普通组 Δ目标损伤 |
| --- | --- | --- | --- |
| stage1 only | ISRRJ | +1.71 [+0.32, +3.07] | +0.0389 [+0.0251, +0.0544] |
| refiner only | ISRRJ | +20.83 [+17.85, +23.93] | +0.0103 [+0.0055, +0.0145] |
| alpha one | ISRRJ | +0.97 [-0.13, +2.10] | -0.0042 [-0.0085, -0.0006] |
| no damage | ISRRJ | -6.08 [-7.88, -4.34] | +0.0985 [+0.0910, +0.1056] |
| no pc | ISRRJ | -0.22 [-1.29, +0.82] | -0.0058 [-0.0094, -0.0029] |
| no tail | ISRRJ | +0.52 [-0.23, +1.27] | -0.0062 [-0.0099, -0.0032] |
| no aux | ISRRJ | +1.83 [+0.49, +3.14] | +0.0012 [-0.0025, +0.0043] |
| leave ISDRJ | ISDRJ | +3.98 [+2.97, +4.99] | +0.0223 [+0.0127, +0.0346] |
| leave ISRRJ | ISRRJ | +6.08 [+4.42, +7.72] | +0.0074 [+0.0020, +0.0138] |
| leave ISCRJ | ISCRJ | +0.98 [+0.02, +1.98] | +0.0014 [-0.0005, +0.0032] |

留一机制的差值只使用训练和门限拟合中均未出现的那种机制。极端组留出循环转发时，帧虚警差的区间跨零；不能把未见机制的结果归结为统一的泛化能力。各变体、分层及指标的全部配对区间见在线资源 1。

### 5.6 无干扰输入、训练离散性与耗时

无干扰保持取决于测试对象。在固定 DEV256 上，主模型的纯噪声相对改动为 $2.12\times10^{-6}$，纯噪声帧虚警率为 0.39%。当无干扰输入还含有目标时，主表的合并误差 $E_0$ 在正 SNR 组为 0.12847，在普通组仅为 0.00002。纯噪声上的小改动不足以证明对高信噪比的干净目标同样透明。

八个实例在同一 DEV 上续训后，整体恢复误差和目标增量损伤均略降。第 512 轮的跨实例检测率为 87.63%（样本 SD：0.43 个百分点），帧虚警率为 5.79%（0.57 个百分点）。从 256 到 512 轮，八实例平均检测率仅增加 0.049 个百分点，帧虚警率增加 0.016 个百分点；两者的场景配对区间都包含零。因此采用选定末轮模型不意味着加倍训练预算带来了同等幅度的检测改善。

**表 9. 同一 DEV 上的八个 512 轮端点**

| Seed | $E_U$ | $D_S$ | $P_D$ (%) | 帧虚警 (%) | SJRIF (dB) |
| --- | --- | --- | --- | --- | --- |
| 17 | 0.04299 | 0.05917 | 87.11 | 5.47 | 11.102 |
| 29 | 0.04570 | 0.06265 | 87.76 | 6.77 | 11.072 |
| 41 | 0.04065 | 0.05464 | 87.37 | 5.08 | 11.163 |
| 53 | 0.04141 | 0.05594 | 87.76 | 5.60 | 11.148 |
| 67 | 0.04272 | 0.05560 | 88.15 | 5.47 | 11.170 |
| 79 | 0.03991 | 0.05644 | 87.24 | 5.47 | 11.172 |
| 97 | 0.04020 | 0.05112 | 88.28 | 6.38 | 11.191 |
| 109 | 0.04451 | 0.06156 | 87.37 | 6.12 | 11.101 |

在冻结权重的推理干预中，将第一阶段近似去正则后，纯噪声改动为 0.06343；保留所学正则时为 $1.50\times10^{-7}$（均为 $K=16$）。无干扰的纯噪声与含目标状态下，脉冲门的平均值分别为 0.00078 和 0.00081；受扰无目标与含目标时分别为 0.02543 和 0.02395。门是提案的乘数，它的均值不等于实际改动能量。复数缩放检验中，输出相对误差的均值为 $9.23\times10^{-7}$，第 95 百分位为 $2.84\times10^{-6}$。

**表 10. 同一 RTX 5060 Ti 上八脉冲恢复前向耗时**

| 模型 | 有效实参数 | 中位耗时 (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 28.47 |
| U-Net-Tail | 59,714 | 2.42 |
| RSDR-Net | 3.02 M | 31.46 |
| CVED-Net | 11.02 M | 62.06 |

各模型在同一设备上以随机顺序轮流执行，共五轮，每个配置每轮预热 5 次、计时 40 次，表中列出轮中位数的中位数。Hybrid 和 U-Net-Tail 的参数量接近，但 Hybrid 的八脉冲耗时为 28.47 ms，U-Net-Tail 为 2.42 ms；RSDR-Net 为 31.46 ms。结构化求解的代价不能从参数数目直接推断，恢复前向计时也不等于整机雷达处理时延。

## 6 讨论

同一实例的两阶段比较说明，形状保真与增益保真是两种不同的结果。误差恒等式解释了这两部分如何相加，但不能预言学习到的精修一定对所有场景有利。平均形状误差下降、开发集上中位目标损伤差却为正，恰好限定了这一主张：精修纠正了一部分较大的失真，其收益并未平均分布到每个目标。

检测结论也以工作点为条件。在相同名义门限下，较少的受扰帧触发报警，是面对同一后级检测设置时可以复现的结果。经过独立校准后，各方法的门限不同，实际帧虚警未必等于校准目标。前期 RSDR-Net 在严格低虚警区域的优势与本方法在 5% 目标附近的接近可以同时成立。CVED-Net 的独立检测表现则说明，设计给下游检测的低噪输出与同噪声波形恢复并非相同任务。

这些试验覆盖三种转发机制和单目标仿真；选种、跨工况表征与独立门限评价各有不同作用。场景独立的校准及评价可以避免在同批场景拟合和打分，却不能把反复使用的仿真基准变成一次前瞻性的确认。对真实接收数据、多目标相互遮挡和不同波形的外推仍需单独验证。

## 7 结论

ReCoVP-Hybrid 用已知发射模板约束第一阶段可移除的波形成分，再用复值网络估计剩余修正。同背景测量显示，精修降低了正交形状失真，同时引入公共复增益偏差。对冻结的 512 轮主模型，在共同名义门限的六方法比较中，相对普通 U-Net 最清楚的优势是受扰帧虚警更低，代价是无干扰改动略高；与参数量相近的 U-Net-Tail 相比，前向计算较慢。独立校准后，严格低虚警条件下 RSDR-Net 的检测率仍较高，两者在 5% 校准目标附近更接近。因而，对选择性恢复的判断应同时给出目标增量、原背景改动和实测检测工作点。

## 补充材料

[在线资源 1](Online_Resource_1.md) 提供逐工况主表、校准工作点及配对区间、专题相参性、跨 seed 训练离散性、历史配对重训消融及留一结果。

## 声明

**作者贡献、致谢、资助及利益冲突。** 拟用署名和通信信息列于标题页；本篇论文的 CRediT 分工、资助归属、致谢和利益冲突由全体作者在投稿前核定。

**数据与代码可用性。** 随稿提供汇总数值和绘图用表。原始训练数据、模型权重不作为公开附件，其访问方式由通信作者确认。

**生成式工具声明。** OpenAI Codex 辅助整理作者材料、修订文字、翻译和核查表图。作者对科学内容与最终出版文本负责。

## 参考文献

[1] Wang X, Liu J, Zhang W, Fu Q, Liu Z, Xie X. Mathematic principles of interrupted-sampling repeater jamming (ISRJ). Science in China Series F: Information Sciences, 2007, 50(1): 113–123. <https://doi.org/10.1007/s11432-007-2017-y>

[2] Zhou C, Liu Q, Hu C. Time-frequency analysis techniques for recognition and suppression of interrupted sampling repeater jamming. Journal of Radars, 2019, 8(1): 100–106. <https://doi.org/10.12000/JR18080>

[3] Zhang Y, Jiu B, Peng X, Liu H, Jiang W. A new scheme of target detection for pulse Doppler radar in interrupted sampling repeater jamming environment. IET Radar, Sonar & Navigation, 2022, 16(11): 1836–1850. <https://doi.org/10.1049/rsn2.12300>

[4] Huang Q, Zhang L. Interrupted sampling repeater jamming suppression using complex-valued FISTA-Net. IEEE Transactions on Aerospace and Electronic Systems, 2026, 62: 3270–3286. <https://doi.org/10.1109/TAES.2025.3646182>

[5] Guo T, Zhan H, Su X, Wang T. Anti-interrupted sampling repeater jamming method for random pulse repetition interval and intra-pulse frequency agile radar. IET Radar, Sonar & Navigation, 2023, 17(12): 1796–1811. <https://doi.org/10.1049/rsn2.12465>

[6] Zhou Y, Zhou Z, Shi Q, Cui G, Fan P. Complementary ISAC waveform and filter design based on minimized AF sidelobes against interrupted sampling repeater jamming. Signal Processing, 2026, 245: 110574. <https://doi.org/10.1016/j.sigpro.2026.110574>

[7] Liu Y, Yu L, Wei Y. Parameter estimation and suppression of nonperiodic interrupted sampling repeater jamming based on joint transmit-receive design. Signal Processing, 2027, 253: 110998. <https://doi.org/10.1016/j.sigpro.2026.110998>

[8] Li J, Liu H, Wang W. An anti-interrupted sampling repeater jamming method based on SSFA-MCPC waveform design combined with segmented mismatched filtering. Progress In Electromagnetics Research C, 2026, 167: 254–264. <https://doi.org/10.2528/PIERC26012303>

[9] Chen J, Wu W, Xu S, Chen Z, Zou J. Band pass filter design against interrupted-sampling repeater jamming based on time-frequency analysis. IET Radar, Sonar & Navigation, 2019, 13(10): 1646–1654. <https://doi.org/10.1049/iet-rsn.2018.5658>

[10] Li J-M, Li B-Z. Anti-interrupted sampling repeater jamming via linear canonical Wigner distribution lightweight LFM detection. Signal Processing, 2026, 239: 110230. <https://doi.org/10.1016/j.sigpro.2025.110230>

[11] Su H, Bao Q, Pan J, Guo F, Hu W. Waveform domain adaptive matched filtering for suppressing interrupted sampling repeater jamming. IEEE Transactions on Aerospace and Electronic Systems, 2024, 60(6): 9247–9260. <https://doi.org/10.1109/TAES.2024.3439493>

[12] Liu Z, Liang W, Fu N, Qiao L, Zhang J. Interrupted sampling repeater jamming suppression based on Gaussian mixture model and sparse reconstruction. Digital Signal Processing, 2025, 161: 105132. <https://doi.org/10.1016/j.dsp.2025.105132>

[13] Wei S, Han H, Wei S, Zhang L, Zhou Y. ISRJ suppression using joint morphological component analysis and signal reconstruction based on jamming parameters estimation. IEEE Transactions on Aerospace and Electronic Systems, 2026, 62: 3773–3797. <https://doi.org/10.1109/TAES.2025.3648973>

[14] Wei S, Zhang H, Zhou Y, Zhang L. Multiple models fusion filtering for interrupted sampling repeated jamming suppression. Digital Signal Processing, 2026, 168: 105487. <https://doi.org/10.1016/j.dsp.2025.105487>

[15] Cai T T, Wang L. Orthogonal matching pursuit for sparse signal recovery with noise. IEEE Transactions on Information Theory, 2011, 57(7): 4680–4688. <https://doi.org/10.1109/TIT.2011.2146090>

[16] He X, Liao K, Peng S, Tian Z, Huang J. Interrupted-sampling repeater jamming-suppression method based on a multi-stages multi-domains joint anti-jamming depth network. Remote Sensing, 2022, 14(14): 3445. <https://doi.org/10.3390/rs14143445>

[17] Wang H, Chen B, Ye Q, Huang F. MREDNet: A multi-residual encoder-decoder network for recovering LFM interfered by intra-pulse retransmission interferences. Signal Processing, 2024, 217: 109329. <https://doi.org/10.1016/j.sigpro.2023.109329>

[18] Wang Y, Li Y, Zhou Z, Yu G, Li Y. An attention-guided complex-valued transformer for intra-pulse retransmission interference suppression. Remote Sensing, 2024, 16(11): 1989. <https://doi.org/10.3390/rs16111989>

[19] Dai G, Yang X, Huan S, Chen Z, Peng C, Xu Y. End-to-end interrupted sampling repeater jamming countermeasure network under low signal-to-noise ratio. Sensors, 2025, 25(13): 3925. <https://doi.org/10.3390/s25133925>

[20] Wu Y, Duan L, Yang L, Liu Z, Xing M, Quan Y. Fine-grained recognition and suppression of ISRJ based on UNet-A. IEEE Geoscience and Remote Sensing Letters, 2024, 21: 1–5. <https://doi.org/10.1109/LGRS.2024.3448611>

[21] Wang G, Lv Q, Liu L, Yang R, Bie B, Wu Y, Quan Y. An end-to-end deep learning framework for separation and parameter measurement of composite intermittent sampling repeater jamming. Aerospace Science and Technology, 2026, 168: 111218. <https://doi.org/10.1016/j.ast.2025.111218>

[22] Wu Z, Ji T, Cao Y, Zhang L, Zhou C, Yang L. Suppression of radar compound interrupted sampling and repeating jamming based on self-supervised learning method. IEEE Transactions on Aerospace and Electronic Systems, 2025, 61(4): 9374–9391. <https://doi.org/10.1109/TAES.2025.3555247>

[23] Zhang H, Wei S, Wei S, Zhang L, Ren P, Zhou Y. Intensive interrupted sampling repeater jamming detection based on Transformer–CFAR fusion detection model. IEEE Transactions on Radar Systems, 2024, 2: 936–949. <https://doi.org/10.1109/TRS.2024.3465017>

[24] Fuchs A, Rock J, Tóth M, Meissner P, Pernkopf F. Complex-valued convolutional neural networks for enhanced radar signal denoising and interference mitigation. In: Proc. IEEE Radar Conference (RadarConf21), 2021: 1–6. <https://doi.org/10.1109/RadarConf2147009.2021.9455296>

[25] Ristea N-C, Anghel A, Ionescu R T. Estimating the magnitude and phase of automotive radar signals under multiple interference sources with fully convolutional networks. IEEE Access, 2021, 9: 153491–153507. <https://doi.org/10.1109/ACCESS.2021.3128151>

[26] Wang J, Li R, He Y, Yang Y. Prior-guided deep interference mitigation for FMCW radars. IEEE Transactions on Geoscience and Remote Sensing, 2022, 60: 5118316. <https://doi.org/10.1109/TGRS.2022.3211605>

[27] Wang J, Li R, Zhang X, He Y. Interference mitigation for automotive FMCW radar based on contrastive learning with dilated convolution. IEEE Transactions on Intelligent Transportation Systems, 2024, 25(1): 545–558. <https://doi.org/10.1109/TITS.2023.3306576>

[28] Rameez M, Javadi S, Dahl M, Pettersson M I. Evaluating deep learning approaches for mitigating interference in automotive radar systems. Computers and Electrical Engineering, 2026, 140: 111496. <https://doi.org/10.1016/j.compeleceng.2026.111496>

[29] Shlezinger N, Whang J, Eldar Y C, Dimakis A G. Model-based deep learning. Proceedings of the IEEE, 2023, 111(5): 465–499. <https://doi.org/10.1109/JPROC.2023.3247480>

[30] Zhang J, Ghanem B. ISTA-Net: Interpretable optimization-inspired deep network for image compressive sensing. In: Proc. IEEE/CVF CVPR, 2018: 1828–1837. <https://doi.org/10.1109/CVPR.2018.00196>

[31] Kovács P, Bognár G, Huber C, Huemer M. VPNET: Variable projection networks. International Journal of Neural Systems, 2022, 32(1): 2150054. <https://doi.org/10.1142/S0129065721500544>

[32] Meng Y, Yu L, Wei Y. Interrupted sampling repeater jamming suppression based on multiple extended complex-valued convolutional auto-encoders. IET Radar, Sonar & Navigation, 2024, 18(8): 1274–1290. <https://doi.org/10.1049/rsn2.12568>

[33] Lei C, Ke W, Xiaoyi P, Zhaoyu G, Shunping X. Interrupted sampling repeater jamming suppression based on point-wise temporal classification and sparse signal reconstruction. IET Radar, Sonar & Navigation, 2026, 20(1): e70251. <https://doi.org/10.1049/rsn2.70251>

[34] Wei S, Han H, Zhang H, Wei S, Zhou Y, Zhang L. Interrupted sampling repeater jamming suppression for wideband radar with MCA-ADMM-Net. IEEE Transactions on Neural Networks and Learning Systems, 2026: 1–15. <https://doi.org/10.1109/TNNLS.2026.3736439>

[35] Liu M, Gao X, Qiu X, Zhao Y. Structure-informed deep filtering for radar HRRP ISRJ mitigation. IEEE Signal Processing Letters, 2026, 33: 3601–3605. <https://doi.org/10.1109/LSP.2026.3726844>

[36] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: Proc. IEEE CVPR, 2016: 770–778. <https://doi.org/10.1109/CVPR.2016.90>

[37] Wang X, Yu K, Dong C, Loy C C. Recovering realistic texture in image super-resolution by deep spatial feature transform. In: Proc. IEEE/CVF CVPR, 2018: 606–615.

[38] Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. In: Proc. MICCAI, 2015: 234–241. <https://doi.org/10.1007/978-3-319-24574-4_28>

[39] Wu Y, He K. Group normalization. In: Proc. ECCV, 2018: 3–19.

[40] Golub G H, Pereyra V. The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. SIAM Journal on Numerical Analysis, 1973, 10(2): 413–432. <https://doi.org/10.1137/0710036>

[41] Golub G, Pereyra V. Separable nonlinear least squares: the variable projection method and its applications. Inverse Problems, 2003, 19(2): R1–R26. <https://doi.org/10.1088/0266-5611/19/2/201>

[42] O'Leary D P, Rust B W. Variable projection for nonlinear least squares problems. Computational Optimization and Applications, 2013, 54(3): 579–593. <https://doi.org/10.1007/s10589-012-9492-9>

[43] Trabelsi C, Bilaniuk O, Zhang Y, et al. Deep complex networks. In: Proc. ICLR, 2018.

[44] Cohen T, Welling M. Group equivariant convolutional networks. In: Proc. ICML, PMLR 48, 2016: 2990–2999.

[45] Chen Z, Badrinarayanan V, Lee C-Y, Rabinovich A. GradNorm: Gradient normalization for adaptive loss balancing in deep multitask networks. In: Proc. ICML, PMLR 80, 2018: 794–803.

[46] Kingma D P, Ba J. Adam: A method for stochastic optimization. In: Proc. ICLR, 2015.

[47] Efron B. Bootstrap methods: Another look at the jackknife. The Annals of Statistics, 1979, 7(1): 1–26. <https://doi.org/10.1214/aos/1176344552>

[48] Zhang K, Zuo W, Chen Y, Meng D, Zhang L (2017) Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising. IEEE Transactions on Image Processing 26:3142–3155. https://doi.org/10.1109/TIP.2017.2662206

[49] Zamir SW, Arora A, Khan S, Hayat M, Khan FS, Yang M-H, Shao L (2021) Multi-Stage Progressive Image Restoration. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp 14821–14831. https://openaccess.thecvf.com/content/CVPR2021/html/Zamir_Multi-Stage_Progressive_Image_Restoration_CVPR_2021_paper.html

## 附录 A 命题 1–3 的数学证明

**命题 1 的证明。** 令 $\mathbf A=\mathbf B\boldsymbol\Lambda^{-1/2}$，则 $\mathbf B^H\mathbf B+\boldsymbol\Lambda=\boldsymbol\Lambda^{1/2}(\mathbf A^H\mathbf A+\mathbf I_K)\boldsymbol\Lambda^{1/2}$，于是

$$
\mathbf P=\mathbf A(\mathbf A^H\mathbf A+\mathbf I_K)^{-1}\mathbf A^H.
$$

设 $\mathbf A=\mathbf U\boldsymbol\Sigma\mathbf V^H$ 为奇异值分解，则 $\mathbf P=\mathbf U\boldsymbol\Sigma(\boldsymbol\Sigma^H\boldsymbol\Sigma+\mathbf I_K)^{-1}\boldsymbol\Sigma^H\mathbf U^H$，其特征值为 $\sigma_k^2/(1+\sigma_k^2)\in[0,1)$ ；零特征值的重数为 $N-\operatorname{rank}(\mathbf A)$，若前述 $K$ 项含零奇异值，则这些零值已部分计入。因此 $\mathbf P$ 为 Hermitian 半正定矩阵，迹等于全部非零特征值之和 $\sum_{k=1}^K\sigma_k^2/(1+\sigma_k^2)<K$。由于所有特征值严格小于 1，有 $\|\mathbf P\mathbf y\|_2\le\frac{\sigma_1^2}{1+\sigma_1^2}\|\mathbf y\|_2<\|\mathbf y\|_2$（对任意 $\mathbf y\ne\mathbf 0$），且 $\mathbf I_N-\mathbf P$ 的特征值位于 $(0,1]$，故为非扩张算子。若存在 $\sigma_k\in(0,\infty)$，则 $\sigma_k^2/(1+\sigma_k^2)\ne\{\sigma_k^2/(1+\sigma_k^2)\}^2$，故 $\mathbf P^2\ne\mathbf P$（正则化后的算子为收缩平滑算子而非幂等正交投影）。证毕。

**命题 2 的证明。** 由 $\widehat{\mathbf u}_1=(\mathbf I_N-\mathbf P)\mathbf y$ 及 $\mathbf y=\mathbf u+\mathbf j$ 得

$$
\widehat{\mathbf u}_1-\mathbf u=(\mathbf I_N-\mathbf P)\mathbf j-\mathbf P(\mathbf s+\boldsymbol\epsilon).
$$

记 $\mathbf c^\star$ 为 $\mathbf j$ 在 $\operatorname{span}(\mathbf B)$ 上的最小二乘系数（若 $\mathbf B$ 列不满秩则取最小范数解），则 $\mathbf j_\perp=\mathbf j-\mathbf B\mathbf c^\star$ 满足 $\mathbf B^H\mathbf j_\perp=\mathbf 0$，从而 $\mathbf P\mathbf j_\perp=\mathbf 0$ 且 $(\mathbf I_N-\mathbf P)\mathbf j_\perp=\mathbf j_\perp$。同时

$$
(\mathbf I_N-\mathbf P)\mathbf B=\mathbf B-\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf B=\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda.
$$

代入 $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$ 即得式（20）。证毕。

**命题 3 的证明。** 记 $c=|c|e^{j\varphi}\ne 0$。(i) 由式（13），$r(c\mathbf y)=|c|r(\mathbf y)$，$\mathbf x'=e^{j\varphi}\mathbf x$。(ii) 在式（14）中，$|x_n'|=|x_n|$，$a_n'=|e^{j\varphi}\mathbf x\star\widetilde{\mathbf p}|=a_n$，$\ell_n'=x_n'x_{n-1}'^*=\ell_n$，故共享特征 $\mathbf h$、候选位置（在相同并列规则下）、细化时延 $\tau_k$、模板 $\mathbf t_k$、时间窗 $\mathbf m_k$ 与字典 $\mathbf B$ 全部不变；由于稳健中心与距离平方中位数在相位旋转下不变，有 $\widehat\sigma'^2=\widehat\sigma^2$ 与 $\rho_k'=|\mathbf b_k^He^{j\varphi}\mathbf x|^2/\widehat\sigma'^2=\rho_k$，故 $\boldsymbol\Lambda$ 不变。(iii) 正规方程右端 $\mathbf B^H\mathbf x'=e^{j\varphi}\mathbf B^H\mathbf x$，解得 $\widehat{\mathbf c}'=e^{j\varphi}\widehat{\mathbf c}$，于是 $\widehat{\mathbf j}_1'=|c|r\mathbf B e^{j\varphi}\widehat{\mathbf c}=c\widehat{\mathbf j}_1$，$\widehat{\mathbf u}_1'=c\widehat{\mathbf u}_1$。(iv) 第二阶段归一化输入满足 $\mathbf r_1'=e^{j\varphi}\mathbf r_1$、$\mathbf j_1'=e^{j\varphi}\mathbf j_1$；6 路条件特征 $\boldsymbol\psi$ 中的对数幅值、相邻共轭积及交叉共轭积 $\mathbf r_1'\odot\mathbf j_1'^*=\mathbf r_1\odot\mathbf j_1^*$ 均严格不变；无偏置复卷积、平均池化与复数线性插值均与相位旋转交换，幅度门输入 $|\mathbf v'|=|\mathbf v|$ 不变，故每层输出均乘以 $e^{j\varphi}$，得 $\widetilde{\boldsymbol\delta}'=e^{j\varphi}\widetilde{\boldsymbol\delta}$。脉冲级标量门输入中的 18 维条件统计量、第一阶段能量比与脉压峰均比均不变，故 $\alpha'=\alpha$。综上，$\boldsymbol\delta_2'=|c|r\alpha e^{j\varphi}\widetilde{\boldsymbol\delta}=c\boldsymbol\delta_2$，从而 $F_\theta(c\mathbf y)=c\widehat{\mathbf u}_1-c\boldsymbol\delta_2=cF_\theta(\mathbf y)$。证毕。

## 公式索引

[1](#E001) · [2](#E002) · [3](#E003) · [4](#E004) · [5](#E005) · [6](#E006) · [7](#E007) · [8](#E008) · [9](#E009) · [10](#E010) · [11](#E011) · [12](#E012) · [13](#E013) · [14](#E014) · [15](#E015) · [16](#E016) · [17](#E017) · [18](#E018) · [19](#E019) · [19a](#E019a) · [19b](#E019b) · [20](#E020) · [21](#E021) · [22](#E022) · [23](#E023) · [24](#E024) · [25](#E025) · [26](#E026) · [27](#E027) · [28](#E028) · [29](#E029) · [30](#E030) · [31](#E031) · [32](#E032)
