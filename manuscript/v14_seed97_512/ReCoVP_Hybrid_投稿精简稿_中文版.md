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

脉冲压缩将与发射模板匹配的能量集中到少数距离单元。真实目标能从中获得处理增益，截取并转发脉冲片段的干扰也能如此：一段在时域中并不起眼的残余，可能在压缩后形成强峰[2,23,28,29]。反过来，剔除模板匹配成分又可能削弱与干扰重叠的回波。评价一个恢复器，首先要明确两件事：哪些成分应该移除，以及应以什么波形判断目标是否保留。

发射端和收发联合方法可通过改变波形或脉冲时序降低转发信号的相干性[8]。在发射模板固定时，接收端只能利用观测区分二者。时频滤波和稀疏重构利用干扰的局部支撑[1,2,16,20,29]；端到端网络则从训练样本学习接收波形与参考信号之间的映射[4,10,22,24,27]。两者对“恢复”的定义也可能不同。例如，以无噪回波为标签时，去除热噪声是正确的；若后续检测器依赖该噪声的统计特性，同样的操作会改变其实际工作点。

已有模型驱动方法把分量分解、迭代求解或目标结构约束引入恢复器[11,14,15,17,25]。Wei 等在宽带波形域分离回波与干扰，Liu 等在高分辨距离像中处理目标结构。二者提醒我们区分输出域：图像或距离像的恢复质量，不能直接等同于脉压前复波形的目标保真度。

在前期 RSDR-Net 研究中，我们将参考定义为含有原噪声实现的无干扰波形[^rsdr]。本文沿用该定义，考察另一种结构：先将初始修正限制在发射模板构成的局部字典中，再允许网络从残差中补偿字典失配。第二阶段放宽了表示限制，却也可能引入第一阶段没有的目标幅相偏差。这一取舍可以在同一组权重的两个输出之间直接测量。

在图像恢复中，Zhang 等用残差学习改变网络的预测对象，Zamir 等用分阶段恢复研究中间表示的作用[30,31]。本文保留其区分“预测什么”与“如何判断下一阶段有用”的思路，但噪声在本任务中是参考的一部分。本文将变量投影[6,7,13,19]与复值残差学习[3,9,18,21,26]结合。已知字典时，复系数由正定线性系统确定；只让网络估计难以预先指定的结构量和剩余修正。对目标保真的分析采用同背景差分：先保持噪声和干扰不变，再加入目标，分别测量输出增量沿目标方向和垂直于该方向的误差。最后在相同场景上同时报告检测概率与实测帧虚警率，检验波形域收益是否延续到不同检测工作点。

[^rsdr]: Huang X, Xiang H, Zhou B, Zeng X. *Reliability-guided selective waveform restoration against interrupted-sampling repeater jamming*. 作者稿，2026。

## 2 信号模型与选择性恢复

### 2.1 同一物理场景中的观测

发射脉宽为 $T_p$，带宽为 $B$，$\mu=B/T_p$ 为调频斜率。已知的复基带发射波形为

<a id="E001"></a>

$$
x(t)=A_t\,\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp\!\left[j\pi\mu\left(t-\frac{T_p}{2}\right)^2\right], \tag{1}
$$

这里矩形窗的支撑为 $0\le t<T_p$。一组脉冲共享同一运动目标，$a_0$、$\tau_q$、$f_d$ 分别为其复幅度、往返时延和多普勒频率，$T_r$ 为脉冲重复间隔。

仿真分别保留直接、重复和循环转发三类工况（ISDRJ、ISRRJ、ISCRJ）。它们在波形上均只占据部分脉冲支撑，但一次观测中目标、干扰和噪声相加，接收器无法分别读出这些分量。为界定可供评价的参考，记第 $p$ 个脉冲的目标、干扰和噪声为 $s_p$、$j_p$ 和 $e_p$。同场景无干扰观测为

<a id="E002"></a>

$$
u_p(t)=s_p(t)+e_p(t). \tag{2}
$$

参考中保留这一次噪声实现。固定同一场景并加入干扰后，两次观测之差恰为干扰：

<a id="E003"></a>

$$
y_p(t)-u_p(t)=j_p(t). \tag{3}
$$

![图 1　同一物理父场景的四种观测。行内只改变目标，列内只改变干扰，四个状态复用同一次噪声实现。](figures/Fig1.png)

图 1. 同一物理父场景的四种观测。行内只改变目标，列内只改变干扰，四个状态复用同一次噪声实现。

图 1 中的配对仅用于监督和评价。推理时每次只给一个观测；同一接收器也可能对同背景的两个输入作出不同修正。干扰可随脉冲改变，不假设它在脉间必然相参或非相参。

将三项合并，第 $p$ 个脉冲的观测为

<a id="E004"></a>

$$
y_p(t)=\underbrace{a_0\,x(t-\tau_q)e^{j2\pi f_d(pT_r+t)}}_{s_p(t)}+j_p(t)+e_p(t),\qquad p=0,\dots,P-1, \tag{4}
$$

其中 $e_p(t)$ 为复高斯接收机噪声，$j_p(t)$ 为第 $p$ 个脉冲的转发干扰（含随机切片宽度、周期、延迟、次数、通道初相与附加频偏，且组内允许仅部分脉冲受扰）。组内目标按同一多普勒演化。以采样率 $f_s$ 对每个脉冲离散采样 $N$ 点并按行排布，得到

<a id="E005"></a>

$$
\mathbf Y=\mathbf S+\mathbf J+\mathbf E=\mathbf U+\mathbf J\in\mathbb C^{P\times N},\qquad \mathbf U=\mathbf S+\mathbf E,\qquad F_\theta(\mathbf y)-\mathbf u=\mathbf j-C_\theta(\mathbf y), \tag{5}
$$

其中 $\mathbf U$ 为同一次噪声实现下的无干扰含噪波形（下称含噪参考），单脉冲向量记为 $\mathbf y,\mathbf s,\mathbf j,\boldsymbol\epsilon,\mathbf u\in\mathbb C^N$，处理器 $F_\theta:\mathbb C^N\to\mathbb C^N$ 的修正量定义为 $C_\theta(\mathbf y)\triangleq\mathbf y-F_\theta(\mathbf y)$。本文实验中取 $P=8$、$N=1800$（发射脉冲支撑占 600 点）。

### 2.2 含噪参考下的选择性恢复与四状态目标分解

式（5）表明，以含噪参考 $\mathbf U=\mathbf S+\mathbf E$ 为监督目标时，相对参考的恢复误差精确等于干扰估计误差 $\mathbf j-C_\theta(\mathbf y)$。相较以无噪目标 $\mathbf S$ 为参考，这一设定具有四重结构优势：第一，平方损失下的最优映射为 $\mathbb E[\mathbf U\mid\mathbf Y]=\mathbf Y-\mathbb E[\mathbf J\mid\mathbf Y]$，前端网络只需估计并抵消加性干扰，无需在极低 SNR 下充当全窗去噪器与隐式检测器；第二，未受扰采样点上的理想修正恒为零，整帧无干扰时恒等通过即为最优；第三，接收机原有噪声实现得以保留，使后级 600 点匹配滤波、8 脉冲相参积累（约 $36.8\text{ dB}$ 名义处理增益）与二维 CA-CFAR 检测器的统计基准不被破坏；第四，未受扰区域的多余修改与受扰区域的残余干扰在样本维正交分离，便于定位误差来源。

然而，总体恢复误差受背景噪声和强干扰能量主导，较低的整体误差并不保证与干扰重叠的微弱目标免遭削弱。为此，沿用同背景四状态评价与监督范式，对同一物理场景的 $(\mathbf s,\mathbf j,\boldsymbol\epsilon)$ 构造四种配对观测：

<a id="E006"></a>

$$
\mathbf y_{00}=\boldsymbol\epsilon,\qquad \mathbf y_{10}=\mathbf s+\boldsymbol\epsilon,\qquad \mathbf y_{01}=\mathbf j+\boldsymbol\epsilon,\qquad \mathbf y_{11}=\mathbf s+\mathbf j+\boldsymbol\epsilon, \tag{6}
$$

下标依次表示目标与干扰的有无。在受扰背景下，定义目标加入前后的输出增量 $\mathbf d$、目标增量误差 $\boldsymbol\eta$，并将 $\mathbf d$ 正交投影至真实目标方向（$\mathbf s\ne\mathbf 0$）：

<a id="E007"></a>

$$
\mathbf d\triangleq F_\theta(\mathbf y_{11})-F_\theta(\mathbf y_{01}),\qquad \boldsymbol\eta\triangleq\mathbf d-\mathbf s,\qquad g\triangleq\frac{\mathbf s^H\mathbf d}{\|\mathbf s\|_2^2},\qquad \mathbf q\triangleq\mathbf d-g\mathbf s\ (\mathbf s^H\mathbf q=0). \tag{7}
$$

将该定义推广至 8 脉冲矩阵（记 $\mathbf D=\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01}$、$\mathbf Q=\mathbf D-g\mathbf S$，其中 $g=\langle\mathbf S,\mathbf D\rangle/\|\mathbf S\|_F^2$），由正交性直接得到目标增量损伤 $D_S$ 的精确分解：

<a id="E008"></a>

$$
D_S\triangleq\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2}=\underbrace{|g-1|^2}_{\text{复增益偏差}}+\underbrace{\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2}}_{\text{正交形状误差}}. \tag{8}
$$

式（8）将目标保真度拆分为全局复增益偏差 $|g-1|^2$（包含幅度缩放与公共相位偏移）以及单一复数缩放无法解释的正交形状误差 $\|\mathbf Q\|_F^2/\|\mathbf S\|_F^2$。这一分解至关重要：若处理器仅轻微缩放了目标幅度（$|g|<1$）而大幅修复了局部波形畸变，正交形状误差会剧烈下降而整体 $D_S$ 依然保持极低水平。

结合四状态输出 $\widehat{\mathbf U}_{ab}$，统一定义总体恢复误差 $E_U$、合并无干扰修改误差 $E_0$ 及纯噪声相对改动 $E_\epsilon$：

<a id="E009"></a>

$$
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\|\mathbf U\|_F^2},\qquad
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2}{\|\mathbf E\|_F^2+\|\mathbf U\|_F^2},\qquad
E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\|\mathbf E\|_F^2}, \tag{9}
$$

各分母均设数值下限 $10^{-24}$。在脉压层面，采用 600 点模板计算 8 脉冲平均距离功率 $P_v[k]$（有效延迟单元 $0\le k\le1200$），记无干扰目标峰值位置为 $k_\star$，定义信干比改善因子（SJRIF）[16,17]：

<a id="E010"></a>

$$
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat{\mathbf U}}[k_\star]}{\max_{k\ne k_\star}P_{\widehat{\mathbf U}}[k]}-10\log_{10}\frac{P_{\mathbf Y}[k_\star]}{\max_{k\ne k_\star}P_{\mathbf Y}[k]}. \tag{10}
$$

SJRIF 表示目标峰与最强非目标单元之间的对比度改善。分母还可包含目标旁瓣和噪声，故该量并不直接度量消除的干扰能量。

## 3 ReCoVP-Hybrid 的结构与训练

### 3.1 两阶段总体框架

为估计式（3）中的干扰，第一阶段用有限个“局部窗 $\times$ 时延 LFM”原子的线性组合近似表示它；接收端已知发射 LFM 模板。ReCoVP-Hybrid 据此将单脉冲波形恢复分解为物理可解释的“结构化变量投影 + 复值等变残差精修”两阶段串行结构（图 2）：

<a id="E011"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\qquad
\widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\qquad
\widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2, \tag{11}
$$

总修正量为 $C_\theta(\mathbf y)=\widehat{\mathbf j}_1+\boldsymbol\delta_2$。其中第一阶段 $\mathcal S_1$ 负责从观测中定位候选时延、估计局部窗形与逐原子正则强度，并在字典列空间内闭式求解复幅度，撤除绝大多数结构化转发干扰；第二阶段 $\mathcal S_2$ 同时读取初步恢复波形 $\widehat{\mathbf u}_1$（反映残余结构）与第一阶段干扰估计 $\widehat{\mathbf j}_1$（反映已撤销成分），在不受字典列空间限制的复数域内补偿有限字典漏检、频偏失配与正则收缩留下的相干残余。推理阶段仅以原始接收信号与已知发射模板为输入，不依赖任何目标位置或干扰支撑先验。全网总计仅 57,525 个有效实参数（第一阶段 28,948 个、第二阶段 28,577 个；复参数按 2 个实参数计）。

实值与复值分支的分工遵循严格对称性原则：凡应在全局相位旋转下保持不变的定位、窗形、正则强度与门控决策，均由相位不变的实值特征驱动；凡需严格保持复相位关系的原子生成、系数求解与残差波形合成，均在无偏置复数域内完成。

![图 2　结构化估计与复值精修的数据流。初步恢复与已移除分量共同决定最终修正。](figures/Fig2.png)

图 2. 结构化估计与复值精修的数据流。初步恢复与已移除分量共同决定最终修正。

### 3.2 第一阶段：匹配引导字典与证据门控变量投影

**尺度归一化与相位不变特征。** 为适应大动态范围的目标与干扰功率，对非零脉冲 $\mathbf y$ 执行均方根（RMS）归一化（全零输入单独置 $r=1,\mathbf x=\mathbf 0$）：

<a id="E012"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad \mathbf x=\frac{\mathbf y}{r(\mathbf y)}. \tag{12}
$$

所有内部估计均在归一化坐标中完成，输出时乘回 $r(\mathbf y)$ 以恢复物理量纲。记单位能量发射模板为 $\widetilde{\mathbf p}$，匹配相关幅值为 $\mathbf a=|\mathbf x\star\widetilde{\mathbf p}|$，对每个采样点构造四路相位不变实值特征：

<a id="E013"></a>

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad \ell_n=x_nx_{n-1}^{*}\ (\ell_0=0). \tag{13}
$$

其中 $|x_n|$ 指示局部能量跃变与切片边缘，$a_n$ 给出与已知 LFM 模板的匹配强度，相邻共轭积 $\ell_n$ 编码局部瞬时频率（LFM 信号上相位线性变化，转发延迟与频偏处产生跳变）。三类特征对输入乘以任意单位模复数 $e^{j\varphi}$ 均严格不变。特征编码—解码器采用三级一维 U-Net[18]（通道宽度 $4\to 13\to 26\to 44$，空间尺度 $N\to N/2\to N/4$，每级接组归一化[26]与 ReLU），经跳跃连接输出 $13\times N$ 的共享特征 $\mathbf h$。

**候选定位、时延细化与局部窗字典。** 在索引 $2\le n\le N-3$ 内对相关幅值 $\mathbf a$ 执行 13 点最大池化，按幅值降序选出两两间距不小于 6 点的前 $K=16$ 个局部峰作为整数候选 $a_k$（局部峰不足时按幅值顺序补足，并列时取较小索引）。为吸收非整数时延与附加频偏引起的峰位偏移，汇聚候选邻域特征、全局池化特征、归一化位置与峰值信息构成 59 维向量 $\mathbf h_k$，经 $59\to 64\to 1$ 的多层感知机产生有界微调：

<a id="E014"></a>

$$
\tau_k=a_k+2\tanh\big(f_\tau(\mathbf h_k)\big). \tag{14}
$$

将细化范围限定在 $\pm 2$ 个采样点内，防止候选跳变至其他无关峰位。随后在 $N_{\mathrm{fft}}=4096$ 点频域对零填充模板谱 $\widetilde{\mathbf P}$ 施加线性相移并截取前 $N$ 点，生成非整数时延模板：

<a id="E015"></a>

$$
\mathbf t_k=\mathcal T_N\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\!\Big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\Big]. \tag{15}
$$

为估计每个候选的实际转发时间窗，将共轭去斜乘积 $\mathbf x\odot\mathbf t_k^*$ 分别作 5、15、31 点滑动平均，提取各尺度的幅值及相邻共轭积实虚部共 9 路专属匹配特征（与 $\mathbf t_k$ 同源的切片去斜后呈近似常包络、零相位差，非匹配区则快速旋转），与 13 路共享特征 $\mathbf h$ 拼接形成 22 路输入，经 $22\to 12\to 1$ 逐点卷积、Sigmoid、3 点均值平滑与峰值归一化（分母下限 0.05）得到实值时间窗 $\mathbf m_k\in[0,1]^N$。将每个开窗原子归一化为单位能量，组成局部字典：

<a id="E016"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+10^{-12}},\qquad
\mathbf B=[\mathbf b_1,\dots,\mathbf b_K]\in\mathbb C^{N\times K}. \tag{16}
$$

**证据门控正则化变量投影与误差机理。** 相邻候选原子间距较小，直接无正则投影易导致 $\mathbf B^H\mathbf B$ 病态，更关键的是，候选原子由观测相关峰自适应选出，若在纯噪声输入上执行无正则投影，极值选择偏差会使修正能量大幅超出固定字典的理论自由度 $K/N$（在 $K=16,N=1800$ 时，$K/N=0.89\%$，而近似独立的 $K$ 个最大匹配峰能量占比达 $K[1+\ln(N/K)]/N\approx 5.1\%$；该数值仅为独立峰近似）。为此，先通过三次反距离加权迭代估计归一化输入的稳健中心并取到中心距离平方中位数除以 $\ln 2$ 作为稳健噪声方差估计 $\widehat\sigma^2$，计算第 $k$ 个原子的匹配证据比 $\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$，再由正则头（$61\to 16\to 1$）输出微调量 $v_k$ 构造逐原子对角正则项：

<a id="E017"></a>

$$
z_k=v_k+2\big[\ln 9-\ln(1+\rho_k)\big],\qquad
\lambda_k=10^{-4}+\exp\!\big\{30\tanh(z_k/30)\big\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_K). \tag{17}
$$

式（17）内置的物理偏置项 $-2\ln(1+\rho_k)$ 具有明确的自适应门控特性：当输入无干扰或某候选缺乏匹配证据（$\rho_k$ 很小）时，$\lambda_k$ 自动保持极大值，强力抑制该原子系数趋零；当强干扰切片出现（$\rho_k$ 很大）时，$\lambda_k$ 迅速回落，允许系数逼近最小二乘解。给定字典 $\mathbf B$ 与正定正则 $\boldsymbol\Lambda\succ 0$，复系数子问题存在唯一闭式解[6,7,13]：

<a id="E018"></a>

$$
\widehat{\mathbf c}=\arg\min_{\mathbf c\in\mathbb C^K}\!\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2+\mathbf c^H\boldsymbol\Lambda\mathbf c\right)=(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\qquad
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\quad \mathbf P\triangleq\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H. \tag{18}
$$

线性方程组在双精度复数下直接求解，无需显式求逆，误差梯度沿变量投影闭式解解析反向传播至时延、窗网络与正则头。与固定步数算法展开[11,25]相比，网络无需拟合迭代收敛过程，可将全部有限参数集中于非线性物理支撑估计。

记 $\mathbf G=\mathbf B^H\mathbf B$、$\lambda_{\min}=\min_k\lambda_k>0$。由于字典列均为单位范数（$\|\mathbf G\|_2\le\operatorname{tr}\mathbf G=K$）且 $\|\mathbf B^H\mathbf x\|_2^2=\widehat\sigma^2\sum_{k=1}^K\rho_k$，对任意非零观测（无论字典如何自适应选取），第一阶段相对修正能量恒满足逐样本上界：

<a id="E019"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19}
$$

该上界无需字典独立于噪声的假设：在纯噪声输入下，所有候选的 $\rho_k$ 较小且 $\lambda_{\min}$ 极大，右端自动趋零，从机理上保障了无干扰背景的透明通过。进一步，将真实干扰正交分解为字典内与字典外两部分 $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$（$\mathbf B^H\mathbf j_\perp=\mathbf 0$），可得第一阶段恢复误差与自适应目标增量误差的精确表达式：

<a id="E020"></a>

$$
\widehat{\mathbf u}_1-\mathbf u=\underbrace{\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\mathbf c^\star}_{\text{正则收缩偏差}}+\underbrace{\mathbf j_\perp}_{\text{表示残差}}-\underbrace{\mathbf P(\mathbf s+\boldsymbol\epsilon)}_{\text{目标与噪声泄漏}},\qquad
\boldsymbol\eta_1=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}, \tag{20}
$$

其中 $\mathbf P_0=\mathbf P(\mathbf y_{01})$、$\mathbf P_1=\mathbf P(\mathbf y_{11})$。式（20）揭示了两个核心机理：其一，受限于有限原子数 $K=16$、频偏未逐原子建模及 $\boldsymbol\Lambda$ 引起的系数收缩，第一阶段可能留下正则收缩偏差与字典外表示残差，这构成了引入第二阶段精修网络的直接理论动机；其二，由于字典随观测自适应变化，加入目标既引起算子直接作用于目标的 $-\mathbf P_1\mathbf s$，也引起算子切换项 $-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}$，因此必须在训练与评价中显式引入共享背景目标增量约束。

### 3.3 第二阶段：复值等变残差精修网络

第二阶段在归一化坐标下以两路复数波形 $(\mathbf r_1,\mathbf j_1)=(\widehat{\mathbf u}_1/r,\widehat{\mathbf j}_1/r)$ 为输入，主干采用四级无偏置复值残差 U-Net[9,18,21]（通道宽度 9/13/17/21，尺度 $N\to N/2\to N/4\to N/8$），并在最低分辨率瓶颈处串联膨胀率为 1、2、4 的三个复值卷积块以扩大时域感受野，捕获重复与循环转发形成的跨切片相干残余。上采样采用对实部与虚部分别线性插值，下采样采用平均池化。

为严格保持复数相位结构，第二阶段所有卷积层均去掉加性偏置，并将全部非线性置于相位不变的实值门控分支中。记复数卷积核 $\mathbf W=\mathbf W_R+j\mathbf W_I$ 与复特征 $\mathbf z=\mathbf z_R+j\mathbf z_I$，每层复卷积输出 $\mathbf v=\mathbf W*\mathbf z$ 经实值乘性幅度门 $\mathbf g$ 调制为 $\mathbf z^+$：

<a id="E021"></a>

$$
\mathbf W*\mathbf z=(\mathbf W_R*\mathbf z_R-\mathbf W_I*\mathbf z_I)+j(\mathbf W_R*\mathbf z_I+\mathbf W_I*\mathbf z_R),\qquad
\mathbf z^+=\mathbf g\odot\mathbf v,\quad \mathbf g=\operatorname{sigmoid}\!\Big(\operatorname{SiLU}\big(\mathcal K[\log(|\mathbf v|_\varepsilon+10^{-3}),\,\boldsymbol\psi]\big)\Big), \tag{21}
$$

其中 $|v|_\varepsilon=\sqrt{|v|^2+10^{-14}}$，$\mathcal K$ 为实值卷积，条件特征 $\boldsymbol\psi$ 由 6 路相位不变实值量构成：$\mathbf r_1$ 与 $\mathbf j_1$ 的逐点对数幅值、$\mathbf r_1$ 相邻共轭积的实虚部，以及交叉共轭积 $\mathbf r_1\odot\mathbf j_1^*$ 的实虚部（低尺度通过平均池化下采样）。乘性门 $\mathbf g$ 仅调节复特征幅值而不改变其相位，使每一层复残差块均与全局相位旋转可交换。

为防止第二阶段在无干扰脉冲上产生多余扰动，在解码端输出单通道修正提案 $\widetilde{\boldsymbol\delta}$ 后，额外设置一个脉冲级标量门 $\alpha$：汇聚 6 路条件特征的全脉冲均值、标准差与第 95 百分位数（18 维），再拼接第一阶段干扰估计能量占比 $\|\widehat{\mathbf j}_1\|_2^2/\|\mathbf y\|_2^2$ 与初步恢复结果 $\widehat{\mathbf u}_1$ 的脉压峰均功率比（共 20 维向量 $\mathbf h_\alpha$），经 $20\to 4\to 1$ 的轻量多层感知机输出：

<a id="E022"></a>

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\mathbf h_\alpha)\big)\in(0,1),\qquad
\boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta},\qquad
F_\theta(c\,\mathbf y)=c\,F_\theta(\mathbf y)\quad (\forall\, c\in\mathbb C\setminus\{0\}). \tag{22}
$$

由于所有实值条件特征、稳健噪声底、脉冲级统计量对非零复缩放 $c=|c|e^{j\varphi}$ 均严格不变，而变量投影闭式解、无偏置复卷积、平均池化与线性插值均与复缩放交换，理想算术与一致并列规则下的完整 ReCoVP-Hybrid 映射满足式（22）右端所示的全局复数缩放等变性[3]。这一内置对称性使 57,525 参数的轻量化网络无需耗费模型容量去重复拟合任意目标初相与接收幅度缩放。

### 3.4 四状态联合损失与训练策略

基于式（6）的同背景四状态配对观测，记各状态应撤销的理想干扰为 $\mathbf j^\star_{ab}=b\,\mathbf j$、对应含噪参考为 $\mathbf u_{ab}=\boldsymbol\epsilon+a\mathbf s$（$ab\in\{00,10,01,11\}$），对任一阶段的修正量 $C$ 构造四项互补约束：

<a id="E023"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{wav}}(C)&=\left\langle\frac{\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_2^2}{\max(\|\mathbf u_{ab}\|_2^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=\left\langle\frac{\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\mathbf u_{ab}\|_2^2,10^{-12})}\right\rangle,\\
\mathcal L_{\mathrm{tar}}(C)&=\left\langle\frac{\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_2^2}{\max(\|\mathbf s\|_2^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{tail}}(C)=\frac{1}{q_0}\left\langle\Big[3\ln\!\big(1+e^{(q_l-q_0)/3}\big)-3\ln 2\Big]_+\right\rangle_{l=1,\dots,8},
\end{aligned} \tag{23}
$$

其中 $\langle\cdot\rangle$ 表示对训练记录、脉冲及相应状态取均值；$\mathcal H$ 为已知发射模板的零填充脉压相关算子；$\mathcal L_{\mathrm{wav}}$ 在无干扰状态（$\mathbf j^\star_{a0}=\mathbf 0$）上直接约束透明通过，在受扰状态上约束时域对消；$\mathcal L_{\mathrm{pc}}$ 参照 CVEDNet[4] 强化脉压域峰群压制；$\mathcal L_{\mathrm{tar}}$ 利用 $F(\mathbf y_{11})-F(\mathbf y_{01})-\mathbf s=-[C(\mathbf y_{11})-C(\mathbf y_{01})]$ 直接保护受扰重叠区的微弱目标响应；$\mathcal L_{\mathrm{tail}}$ 专门针对无目标受扰残余 $\mathbf v=\mathbf j-C(\mathbf y_{01})$ 的距离—多普勒功率图（距离索引 $[36,1165)$ 内取前 8 个峰值相对噪声均值的分贝比 $q_l$），仅对超过理想 CA-CFAR 门限水平 $q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)]$（$N_r=436,p_0=10^{-6}$）的相干残余尾峰施加平滑惩罚（$[x]_+=\max(x,0)$）。

单阶段组合损失与两阶段联合训练目标定义为

<a id="E024"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+0.1\,\mathcal L_{\mathrm{pc}}(C)+\mathcal L_{\mathrm{tar}}(C)+0.05\,\mathcal L_{\mathrm{tail}}(C),\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+0.25\,\mathcal L_{\mathrm{stage}}(C_1). \tag{24}
$$

第一阶段修正的辅助监督权重为 0.25。两阶段采用同一目标函数。Adam[12] 的有效批量为 32 条记录，每轮更新 48 次。首轮学习率线性预热至 $10^{-3}$，按余弦计划在第 128 轮降至 $2\times10^{-5}$、第 256 轮降至 $2\times10^{-6}$。八个训练实例（17、29、41、53、67、79、97、109）从各自第 256 轮的权重、优化器状态和随机数状态接续，以恒定学习率 $2\times10^{-6}$ 训练至第 512 轮，每个实例累计更新 24,576 次。轮数事先固定；随后由开发集在八个末轮实例中选出一个用于主评价，不依据下游测试结果改选。

## 4 仿真实验与结果分析

### 4.1 评价设计与冻结实例

同一组仿真用于回答三个不同的问题。主表在固定名义门限下比较接收机的输出；独立门限评价检验每个模型在给定校准目标下的实际表现；同一实例的阶段比较检验修正发生在波形的哪个分量。三项评价分别保留场景、门限和模型的身份。

**表 1. 评价数据及其用途**

| 评价 | 物理父场景数 | 条件或用途 |
| --- | --- | --- |
| 开发集 | 256 | 八个末轮实例的选择与离散性 |
| 独立校准 / 评价 | 1,024 / 2,048 | 按方法拟合门限，再测实际检测与虚警 |
| 主表 / 密集检测 | 256 / 512 | 每种机制 145 / 150 个强度组合 |
| 参考 / 扩展宽度扫描 | 128 | 55 / 1,450 个组合，JSR 定义不同 |
| 专题 / 配对受控网格 | 16 / 128 | 4 组场景 / 48 格 |

发射带宽为 30 MHz，采样率为 60 MHz；一个相参处理间隔包含 8 个脉冲。固定名义门限采用二维 CA-CFAR，名义单元虚警概率为 $10^{-6}$。有目标帧在目标容许范围内命中即计一次检出；受扰无目标帧只要有效区域内出现一个或多个报警，即计一次帧虚警。主表按强度组合及三种机制等权平均。极端 SNR 为 $[-30,-20)$ dB，普通 SNR 为 $[-20,0]$ dB；主表另含正 SNR。

主模型是第 512 轮的 seed 97。选择时按原生开发集的 SNR 中位数分成两层，与三种机制交叉；在六个组内按检测、帧虚警、SJRIF 及三类波形误差对八个实例排名。保留平均名次较好的半数，再选最差组名次的 bootstrap 第 95 百分位最小者。该规则在端点评价前固定，不使用本文测试网格。开发集没有极端 SNR 物理场景，因此选种结果不能单独说明极端条件的表现。除另行标注外，下文 Hybrid 指该单一冻结实例。

配对区间共同重采样物理父场景[5]。同一父场景的机制、脉冲及条件不拆开；跨训练 seed 的标准差另报。独立评价的 95% 区间基于 4,000 次配对重采样，以已选权重和已拟合门限为条件。各区间单独报告，未作多重比较校正。所有结果限于单目标仿真。

### 4.2 典型波形与跨脉冲响应

先考察相同的目标距离上实际保留了什么。图 3 取重复转发、SNR 为 0 dB、JSR 为 20 dB 的一个例子。将全部 16 个物理场景按 SJRIF 升序排列后取第 9 个，不按曲线的视觉效果选图。目标位置由无噪目标的脉压峰确定，另在受扰输入的强非目标峰处观察局部响应。多普勒曲线中的圆点是八个原生频点，平滑线只显示同一有限长序列的零填充插值。

![图 3　重复转发下同一场景的脉压距离像和两处距离的多普勒响应。各面板内三条曲线使用同一参考。](figures/Fig3.png)

图 3. 重复转发下同一场景的脉压距离像和两处距离的多普勒响应。各面板内三条曲线使用同一参考。

单例之外，四个专题分别复用 16 个父场景。在 0/35 dB（SNR/JSR）条件下，直接读取受扰波形时，脉间相位 RMSE 和多普勒峰频绝对误差的场景均值为 16.06° 和 202.4 Hz；处理后为 5.48° 和 61.5 Hz。弱目标时这一改善并不普遍：在 −30/35 dB，输出峰频误差仍约 3.63 kHz，而同背景配对目标增量的误差为 8.65 Hz。后者衡量加入目标引起的响应，不能作为单帧接收信号的频率估计精度。

### 4.3 跨强度与切片宽度的检测

图 4 将重复转发的弱信号过渡区单独展开。热图两个面板共享部分实测格点，不重复计入均值。密集网格三机制等权后，极端组的检测率为 37.29%，普通组为 99.35%，对应帧虚警率为 6.90% 与 7.95%。两组实际虚警相近，但检测相差很大；接近饱和的普通组不能代表最弱信号。

![图 4　重复转发的实测检测概率：全范围与弱信号过渡区共享色标。](figures/Fig4.png)

图 4. 重复转发的实测检测概率：全范围与弱信号过渡区共享色标。

另一组试验固定重复次数为 2、能量口径 JSR 为 20 dB，只改变切片宽度和 SNR（图 5）。在 −20 dB SNR 下，0.1 μs 和 1.2 μs 两个端点宽度的检测率为 53.91% 和 95.31%，SJRIF 为 5.01 和 11.50 dB。两端点的差距不能推广为检测随宽度严格单调：同一 SNR 下 0.9 μs 的检测率为 96.09%。

![图 5　固定能量 JSR 的 55 格宽度扫描。左：检测概率；右：脉压峰值对比度改善。](figures/Fig5.png)

图 5. 固定能量 JSR 的 55 格宽度扫描。左：检测概率；右：脉压峰值对比度改善。

### 4.4 同一门限与独立校准下的横向比较

表 2 给出六种方法在同一 145 个强度组合上的结果，每格均包含三种机制。共同名义门限下，Hybrid 与 U-Net 的检测率只差 0.29 个百分点，受扰无目标帧的虚警率却低 6.31 个百分点。整体波形恢复误差也较低，但无干扰输入的改动略高。图 6–8 分别展示重复转发下的检测、整体误差与实际帧虚警；同一图中的方法面板共用纵轴。

**表 2. 145 个强度组合的主表；检测 / 受扰帧虚警以 % 表示**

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

**表 3. 独立 2,048 场景：检测率 / 实测受扰帧虚警率（%）**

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

### 4.5 精修的作用与历史配对消融

在同一组权重、同一批 2,048 个场景上，正交形状误差从第一阶段的 0.14367 降至最终输出的 0.04486；公共复增益误差则从 0.00053 升至 0.00770。两项之和从 0.14421 降至 0.05257。精修带来的主要变化，是单一公共复增益不能解释的波形形状更接近参考；它仍改变了沿目标方向的响应。

平均改善不表示每个目标都改善。在另一个固定 DEV256 上，先对每个父场景的三种机制取均值，加入精修后有 97.27% 的父场景整体误差下降，但仅有 33.20% 的父场景目标增量损伤下降。后一指标的平均差为 −0.06803，中位差却为 +0.00346。这一区别来自成对差值的分布，不是两次评价相互矛盾。

历史配对重训练使用 seed 17、第 256 轮的完整模型作为基准。七项消融和三项留一机制实验均保持其原训练预算。在普通 SNR 组去掉目标保护后，三种机制的帧虚警均下降，目标增量损伤均增加。对照说明训练目标中的这两项要求可以冲突；它不能替代对第 512 轮主模型重新训练的消融。

**表 4. 原训练预算下的代表性配对差（变体减完整 seed 17／256）**

| 训练变体 | 评价机制 | 普通组 Δ帧虚警 (pp) | 普通组 Δ目标损伤 |
| --- | --- | --- | --- |
| no damage | ISRRJ | -6.08 [-7.88, -4.34] | +0.0985 [+0.0910, +0.1056] |
| leave ISDRJ | ISDRJ | +3.98 [+2.97, +4.99] | +0.0223 [+0.0127, +0.0346] |
| leave ISRRJ | ISRRJ | +6.08 [+4.42, +7.72] | +0.0074 [+0.0020, +0.0138] |
| leave ISCRJ | ISCRJ | +0.98 [+0.02, +1.98] | +0.0014 [-0.0005, +0.0032] |

留一机制的差值只使用训练和门限拟合中均未出现的那种机制。极端组留出循环转发时，帧虚警差的区间跨零；不能把未见机制的结果归结为统一的泛化能力。各变体、分层及指标的全部配对区间见在线资源 1。

### 4.6 无干扰输入、训练离散性与耗时

无干扰保持取决于测试对象。在固定 DEV256 上，主模型的纯噪声相对改动为 $2.12\times10^{-6}$，纯噪声帧虚警率为 0.39%。当无干扰输入还含有目标时，主表的合并误差 $E_0$ 在正 SNR 组为 0.12847，在普通组仅为 0.00002。纯噪声上的小改动不足以证明对高信噪比的干净目标同样透明。

八个实例在同一 DEV 上续训后，整体恢复误差和目标增量损伤均略降。第 512 轮的跨实例检测率为 87.63%（样本 SD：0.43 个百分点），帧虚警率为 5.79%（0.57 个百分点）。从 256 到 512 轮，八实例平均检测率仅增加 0.049 个百分点，帧虚警率增加 0.016 个百分点；两者的场景配对区间都包含零。因此采用选定末轮模型不意味着加倍训练预算带来了同等幅度的检测改善。

**表 5. 同一 RTX 5060 Ti 上八脉冲恢复前向耗时**

| 模型 | 有效实参数 | 中位耗时 (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 28.47 |
| U-Net-Tail | 59,714 | 2.42 |
| RSDR-Net | 3.02 M | 31.46 |
| CVED-Net | 11.02 M | 62.06 |

各模型在同一设备上以随机顺序轮流执行，共五轮，每个配置每轮预热 5 次、计时 40 次，表中列出轮中位数的中位数。Hybrid 和 U-Net-Tail 的参数量接近，但 Hybrid 的八脉冲耗时为 28.47 ms，U-Net-Tail 为 2.42 ms；RSDR-Net 为 31.46 ms。结构化求解的代价不能从参数数目直接推断，恢复前向计时也不等于整机雷达处理时延。

## 5 结论

ReCoVP-Hybrid 用已知发射模板约束第一阶段可移除的波形成分，再用复值网络估计剩余修正。同背景测量显示，精修降低了正交形状失真，同时引入公共复增益偏差。对冻结的 512 轮主模型，在共同名义门限的六方法比较中，相对普通 U-Net 最清楚的优势是受扰帧虚警更低，代价是无干扰改动略高；与参数量相近的 U-Net-Tail 相比，前向计算较慢。独立校准后，严格低虚警条件下 RSDR-Net 的检测率仍较高，两者在 5% 校准目标附近更接近。因而，对选择性恢复的判断应同时给出目标增量、原背景改动和实测检测工作点。

## 补充材料

[在线资源 1](Online_Resource_1.md) 提供逐工况主表、校准工作点及配对区间、专题相参性、跨 seed 训练离散性、历史配对重训消融及留一结果。

## 声明

**作者贡献、致谢、资助及利益冲突。** 拟用署名和通信信息列于标题页；本篇论文的 CRediT 分工、资助归属、致谢和利益冲突由全体作者在投稿前核定。

**数据与代码可用性。** 随稿提供汇总数值和绘图用表。原始训练数据、模型权重不作为公开附件，其访问方式由通信作者确认。

**生成式工具声明。** OpenAI Codex 辅助整理作者材料、修订文字、翻译和核查表图。作者对科学内容与最终出版文本负责。

## 参考文献

[1] Cai TT, Wang L (2011) Orthogonal matching pursuit for sparse signal recovery with noise. IEEE Transactions on Information Theory 57(7):4680--4688. <https://doi.org/10.1109/TIT.2011.2146090>

[2] Chen J, Wu W, Xu S, et al (2019) Band pass filter design against interrupted-sampling repeater jamming based on time-frequency analysis. IET Radar, Sonar & Navigation 13(10):1646--1654. <https://doi.org/10.1049/iet-rsn.2018.5658>

[3] Cohen T, Welling M (2016) Group equivariant convolutional networks. In: Proceedings of the 33rd International Conference on Machine Learning, PMLR 48, pp 2990--2999

[4] Dai G, Yang X, Huan S, et al (2025) End-to-End Interrupted Sampling Repeater Jamming Countermeasure Network Under Low Signal-to-Noise Ratio. Sensors 25(13):3925. <https://doi.org/10.3390/s25133925>

[5] Efron B (1979) Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics 7(1):1--26. <https://doi.org/10.1214/aos/1176344552>

[6] Golub GH, Pereyra V (1973) The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. SIAM Journal on Numerical Analysis 10(2):413--432. <https://doi.org/10.1137/0710036>

[7] Golub G, Pereyra V (2003) Separable nonlinear least squares: the variable projection method and its applications. Inverse Problems 19(2):R1--R26. <https://doi.org/10.1088/0266-5611/19/2/201>

[8] Guo T, Zhan H, Su X, Wang T (2023) Anti-interrupted sampling repeater jamming method for random pulse repetition interval and intra-pulse frequency agile radar. IET Radar, Sonar & Navigation 17(12):1796--1811. <https://doi.org/10.1049/rsn2.12465>

[9] He K, Zhang X, Ren S, Sun J (2016) Deep Residual Learning for Image Recognition. In: Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pp 770--778. <https://doi.org/10.1109/CVPR.2016.90>

[10] He X, Liao K, Peng S, et al (2022) Interrupted-Sampling Repeater Jamming-Suppression Method Based on a Multi-Stages Multi-Domains Joint Anti-Jamming Depth Network. Remote Sensing 14(14):3445. <https://doi.org/10.3390/rs14143445>

[11] Huang Q, Zhang L (2026) Interrupted Sampling Repeater Jamming Suppression Using Complex-Valued FISTA-Net. IEEE Transactions on Aerospace and Electronic Systems 62:3270--3286. <https://doi.org/10.1109/TAES.2025.3646182>

[12] Kingma DP, Ba J (2015) Adam: A Method for Stochastic Optimization. In: Proceedings of the 3rd International Conference on Learning Representations, <https://arxiv.org/abs/1412.6980>

[13] Kovács P, Bognár G, Huber C, Huemer M (2022) VPNET: Variable projection networks. International Journal of Neural Systems 32(1):2150054. <https://doi.org/10.1142/S0129065721500544>

[14] Lei C, Ke W, Xiaoyi P, et al (2026) Interrupted sampling repeater jamming suppression based on point-wise temporal classification and sparse signal reconstruction. IET Radar, Sonar & Navigation 20(1):e70251. <https://doi.org/10.1049/rsn2.70251>

[15] Liu M, Gao X, Qiu X, Zhao Y (2026) Structure-informed deep filtering for radar HRRP ISRJ mitigation. IEEE Signal Processing Letters 33:3601--3605. <https://doi.org/10.1109/LSP.2026.3726844>

[16] Liu Z, Liang W, Fu N, et al (2025) Interrupted sampling repeater jamming suppression based on Gaussian mixture model and sparse reconstruction. Digital Signal Processing 161:105132. <https://doi.org/10.1016/j.dsp.2025.105132>

[17] Meng Y, Yu L, Wei Y (2024) Interrupted sampling repeater jamming suppression based on multiple extended complex-valued convolutional auto-encoders. IET Radar, Sonar & Navigation 18(8):1274--1290. <https://doi.org/10.1049/rsn2.12568>

[18] Ronneberger O, Fischer P, Brox T (2015) U-Net: Convolutional Networks for Biomedical Image Segmentation. In: Medical Image Computing and Computer-Assisted Intervention -- MICCAI 2015, pp 234--241. <https://doi.org/10.1007/978-3-319-24574-4_28>

[19] Shlezinger N, Whang J, Eldar YC, Dimakis AG (2023) Model-based deep learning. Proceedings of the IEEE 111(5):465--499. <https://doi.org/10.1109/JPROC.2023.3247480>

[20] Su H, Bao Q, Pan J, et al (2024) Waveform domain adaptive matched filtering for suppressing interrupted sampling repeater jamming. IEEE Transactions on Aerospace and Electronic Systems 60(6):9247--9260. <https://doi.org/10.1109/TAES.2024.3439493>

[21] Trabelsi C, Bilaniuk O, Zhang Y, et al (2018) Deep complex networks. In: Proceedings of the 6th International Conference on Learning Representations

[22] Wang H, Chen B, Ye Q, Huang F (2024) MREDNet: A Multi-Residual Encoder-Decoder Network for recovering LFM interfered by intra-pulse retransmission interferences. Signal Processing 217:109329. <https://doi.org/10.1016/j.sigpro.2023.109329>

[23] Wang X, Liu J, Zhang W, et al (2007) Mathematic principles of interrupted-sampling repeater jamming (ISRJ). Science in China Series F: Information Sciences 50(1):113--123. <https://doi.org/10.1007/s11432-007-2017-y>

[24] Wang Y, Li Y, Zhou Z, et al (2024) An Attention-Guided Complex-Valued Transformer for Intra-Pulse Retransmission Interference Suppression. Remote Sensing 16(11):1989. <https://doi.org/10.3390/rs16111989>

[25] Wei S, Han H, Zhang H, et al (2026) Interrupted Sampling Repeater Jamming Suppression for Wideband Radar With MCA-ADMM-Net. IEEE Transactions on Neural Networks and Learning Systems pp 1--15. <https://doi.org/10.1109/TNNLS.2026.3736439>, Early Access

[26] Wu Y, He K (2018) Group normalization. In: Proceedings of the European Conference on Computer Vision (ECCV), pp 3--19

[27] Zhang H, Wei S, Wei S, et al (2024) Intensive Interrupted Sampling Repeater Jamming Detection Based on Transformer-CFAR Fusion Detection Model. IEEE Transactions on Radar Systems 2:936--949. <https://doi.org/10.1109/TRS.2024.3465017>

[28] Zhang Y, Jiu B, Peng X, et al (2022) A new scheme of target detection for pulse Doppler radar in interrupted sampling repeater jamming environment. IET Radar, Sonar & Navigation 16(11):1836--1850. <https://doi.org/10.1049/rsn2.12300>

[29] Zhou C, Liu Q, Hu C (2019) Time-frequency analysis techniques for recognition and suppression of interrupted sampling repeater jamming. Journal of Radars 8(1):100--106. <https://doi.org/10.12000/JR18080>

[30] Zhang K, Zuo W, Chen Y, Meng D, Zhang L (2017) Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising. IEEE Transactions on Image Processing 26:3142–3155. https://doi.org/10.1109/TIP.2017.2662206

[31] Zamir SW, Arora A, Khan S, Hayat M, Khan FS, Yang M-H, Shao L (2021) Multi-Stage Progressive Image Restoration. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp 14821–14831. https://openaccess.thecvf.com/content/CVPR2021/html/Zamir_Multi-Stage_Progressive_Image_Restoration_CVPR_2021_paper.html

## 公式索引

[1](#E001) · [2](#E002) · [3](#E003) · [4](#E004) · [5](#E005) · [6](#E006) · [7](#E007) · [8](#E008) · [9](#E009) · [10](#E010) · [11](#E011) · [12](#E012) · [13](#E013) · [14](#E014) · [15](#E015) · [16](#E016) · [17](#E017) · [18](#E018) · [19](#E019) · [20](#E020) · [21](#E021) · [22](#E022) · [23](#E023) · [24](#E024)
