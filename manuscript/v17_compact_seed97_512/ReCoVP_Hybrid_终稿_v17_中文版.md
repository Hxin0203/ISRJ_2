# 基于正则化变量投影与复值等变残差精修的间歇采样转发干扰选择性波形恢复

Xin Huang<sup>1</sup>，Houhong Xiang<sup>1,*</sup>，Bilei Zhou<sup>2</sup>，Xiaolu Zeng<sup>3</sup>

<sup>1</sup> 合肥工业大学计算机与信息学院，合肥 230601，中国；<sup>2</sup> 空军预警学院，武汉 430019，中国；<sup>3</sup> 北京理工大学信息与电子学院，北京 100081，中国。

通信作者：Houhong Xiang（hhxiang@hfut.edu.cn）。署名次序与作者信息待全体作者投稿前核定。

## 摘要

现有间歇采样转发干扰（ISRJ）深度学习抑制方法多以无噪目标监督或重写整个接收窗，将对消与去噪捆绑；因转发切片与真实调频回波结构相似，易畸变重叠弱目标并改变恒虚警率（CFAR）背景统计。本文以共享同次噪声的无干扰观测为参考，提出轻量化两阶段复值选择性恢复网络 ReCoVP-Hybrid，把积累与判决交还标准雷达后级。第一阶段依托已知发射模板与相位不变特征自适应构造开窗时延字典，基于稳健噪声底以证据门控正则化变量投影一次闭式求解干扰复系数，相比黑盒卷积与固定步数展开将主体对消限定于可检视子空间并抑制选峰偏差，具备严格收缩性、逐样本能量界与误差恒等式。第二阶段联合读取初步恢复波形与已移除分量，经无偏置复残差网络、相位不变幅度门与脉冲级标量门补偿字典外残余，保持全局复数缩放等变性。基于同背景四状态配对，将目标失真正交分解为增益偏差与形状误差并联合监督。仿真表明，模型显著降低形状误差，虚警远低于同规模卷积网络，校准检测率更高，且以更少参数与更高批吞吐兼容标准 CFAR。

**关键词：** 间歇采样转发干扰；选择性波形恢复；正则化变量投影；证据门控；复值等变网络；目标保真度

## 1 引言

数字射频存储（DRFM）干扰机可在单脉冲内高速截获并相干重放信号切片，使间歇采样转发干扰（ISRJ）成为相参脉冲压缩雷达的典型威胁[1,2]。在直接、重复或循环调度下，重放切片保留线性调频（LFM）局部轨迹，经匹配滤波形成密集假目标峰群，遮蔽弱目标并抬高虚警[1,2]。在脉压前复基带同相/正交（I/Q）域，弱目标常与强干扰在未知时延处重叠，盲目剔除易损伤目标幅相。

发射端波形捷变（如脉冲重复间隔随机化与脉内跳频）可削弱干扰相干性[3]，但不适用于发射波形固定的雷达。接收端传统方法包括时频带通滤波（Max-TF）[4,5]、高斯混合模型与稀疏重构（GMM-OMP）[6]及波形域自适应匹配滤波[7]；在低信噪比（SNR）、强干扰或窄切片下，分辨率折中与模型失配易残留假峰或削弱目标[4,6]。深度学习路线涵盖数据驱动网络（多阶段多域网络[8]、多残差编解码网络[9]、复值 Transformer[10]、CVED-Net[11]）与嵌入物理先验的模型驱动网络（CV-FISTA-Net[12]、宽带 MCA-ADMM-Net[13]、逐点时域分类串联稀疏重构[14]、结构先验高分辨距离像（HRRP）滤波[15]）。然而，脉压前复波形恢复仍存在三项缺口：

1. **干扰对消与全窗去噪耦合。** 以无噪目标监督或重写整个接收窗[6,9,11]会改写未受扰噪声，畸变弱目标并引起固定名义门限下的 CFAR 虚警漂移。
2. **物理可解释性、选峰偏差与闭式求解难以兼得。** 纯卷积网络缺少显式发射模板约束，紧凑参数下虚警残留高；算法展开网络仍依赖固定步数迭代近似[12,13]。若直接在观测相关峰上作无正则投影，又会在纯噪声上产生极值选峰偏差，误删随机噪声峰。
3. **指标耦合且工作点未对齐。** 总体误差与峰值对比度难以在低 SNR 下区分干扰抑制与目标衰减；仅报单一名义门限检测率亦会掩盖实测整帧虚警（FA）变化。

针对上述缺口，本文提出 **ReCoVP-Hybrid**，将前端严格限定为面向同噪声无干扰参考的选择性加性干扰对消，融合变量投影[16,17]与等变复值残差精修。主要贡献有三：

1. **同噪声选择性恢复与正交目标增量分解。** 明确未加权平方误差下同噪声参考对应选择性减法对消（区分于实际加权多损失训练）。基于同背景四状态配对建立总体与目标残差的精确耦合式，将目标增量损伤正交拆分为公共增益偏差与形状误差，构建波形、脉压、目标增量与距离—多普勒尾峰四项联合损失。
2. **证据门控变量投影与自适应理论界（第一阶段）。** 依托已知 LFM 模板与相位不变实特征构造自适应开窗时延字典，按匹配能量与稳健噪声底设定逐原子正对角正则项，一次闭式求解复系数[16,17]。给出固定表示严格收缩性、无需字典与输入独立假设的逐样本能量上界，以及刻画收缩、字典外残差与算子切换的互补误差恒等式。
3. **双路复值等变精修与渐进式验证（第二阶段）。** 联合读取初步恢复波形与已移除分量，利用无偏置复卷积、相位不变幅度门与脉冲级标量门保持精确全局复数缩放等变性。两阶段共享同一实例，可在机理检验、分层网格、宽度扫描、名义/独立校准对比、配对消融及同卡耗时评测中直接观测误差转移。

后文安排：第 2 节建立信号模型与四状态指标，第 3 节阐述 ReCoVP-Hybrid 与理论性质，第 4 节集中给出具体参数与仿真验证，第 5 节总结权衡与局限。

## 2 信号模型与选择性恢复问题

本节在纯符号层面建立多脉冲 ISRJ 模型、同噪声选择性目标与四状态保真度指标；所有具体雷达、数据与数值参数见第 4.1 节。

### 2.1 多脉冲目标回波与 ISRJ 信号模型

设雷达发射脉宽 $T_p$、带宽 $B$、调频斜率 $\mu=B/T_p$、幅度 $A_t>0$ 的 LFM 基带脉冲：

<a id="E001"></a>

$$
x(t)=A_t\,\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp\!\left[j\pi\mu\left(t-\frac{T_p}{2}\right)^2\right], \tag{1}
$$

其中半开矩形窗 $\operatorname{rect}(u)$ 在 $0\le u<1$ 时取 $1$（余为 $0$），避免相邻切片边界重叠。对截获参考 $v(t)=x(t-\tau_j)e^{j\phi_j}$（时延 $\tau_j$、初相 $\phi_j$），DRFM 干扰机以宽度 $T_w$、周期 $T_s$（$0<T_w<T_s$，占空比 $D_s=T_w/T_s$）截取 $N_s$ 个切片。记采样门 $w_{n_s}(t)\triangleq\operatorname{rect}\!\big((t-\tau_j-n_sT_s)/T_w\big)$，切片信号与重复转发干扰（ISRRJ）为[1,6]

<a id="E002"></a>

$$
x_s(t)=\sum_{n_s=0}^{N_s-1}w_{n_s}(t)\,v(t),\qquad
j_{\mathrm{RRJ}}(t)=A_j\,e^{j2\pi\nu_j t}\sum_{m=1}^{M}x_s(t-d_m), \tag{2}
$$

其中 $A_j$ 为转发幅度，$\nu_j$ 为频偏，$M\ge 1$ 为重放次数，$d_m=T_w+\tau_f+(m-1)(T_w+T_g)$（处理延迟 $\tau_f$、保护间隔 $T_g$）。$M=1$ 退化为直接转发（ISDRJ）。循环转发（ISCRJ）在采得第 $n_s$ 切片后按最新切片优先重放 $n_s-r$（$r=0,\dots,\min(n_s,M-1)$），相对各自采样起点延迟 $d_{n_s,r}=T_w+\tau_f+r(T_s+T_w+T_g)$。三类体制在脉冲 $p$ 内统一为

<a id="E003"></a>

$$
j_p(t)=\sum_{\ell}\sum_{r\in\mathcal R_{p\ell}}\beta_{p\ell r}\,w_{p\ell}(t-d_{p\ell r})\,x(t-d_{p\ell r}-\tau_{j,p})\,e^{j2\pi\nu_{p\ell r}t}, \tag{3}
$$

由调度决定的 $(\mathcal R_{p\ell},d_{p\ell r})$、复增益 $\beta_{p\ell r}$ 与频偏 $\nu_{p\ell r}$ 表明，所有 ISRJ 均为开窗、时延、频移发射模板的线性叠加（图 1）。

![图 1](figures/Fig1_isrj_timing.png)

**图 1.** ISDRJ、ISRRJ 与 ISCRJ 等时隙转发时序示意（$T_s=4T_w$，$\tau_f=T_g=0$）。切片 $S_1,S_2,S_3$（区别于目标矩阵 $\mathbf S$）在 ISCRJ 下按最新优先重放。

将周期采样脉冲串 $p_\infty(t)=\sum_{n_s=-\infty}^{\infty}\operatorname{rect}\!\big((t-n_sT_s)/T_w\big)=\sum_{k=-\infty}^{\infty}H_k e^{j2\pi k t/T_s}$ 作傅里叶展开，得谐波系数 $H_k=D_s\operatorname{sinc}(kD_s)e^{-j\pi kD_s}$，其中 $\operatorname{sinc}(u)=\sin(\pi u)/(\pi u)$（$\operatorname{sinc}(0)=1$）。LFM 距离—多普勒耦合将频移 $k/T_s$ 映射为脉压时延偏移 $\Delta\tau_k=-k/(\mu T_s)$（附加频偏 $\nu$ 另移 $-\nu/\mu$）。在 ISRRJ 中，$k=0$ 形成间隔 $c(T_w+T_g)/2$ 的主假目标，$k\ne 0$ 谐波间隔 $c/(2|\mu|T_s)$（$c$ 为光速）[1,2]。各频谱项按相位相干叠加，等能量残余亦可能形成悬殊距离峰；因此脉压前在 I/Q 域抑制可保持时域支撑紧凑并直接利用发射模板。

在含 $P$ 个脉冲的相参处理间隔（CPI，周期 $T_r$）内，窄带单运动目标（速度 $\ll c$，忽略跨距离走动；复幅度 $a_0$、时延 $\tau_q$、多普勒 $f_d$）的第 $p$ 个复基带接收脉冲为

<a id="E004"></a>

$$
y_p(t)=\underbrace{a_0\,x(t-\tau_q)e^{j2\pi f_d(pT_r+t)}}_{s_p(t)}+j_p(t)+e_p(t),\qquad p=0,\dots,P-1, \tag{4}
$$

其中 $e_p(t)$ 为复高斯噪声。干扰参数可逐脉冲变化（含部分脉冲受扰）；逐脉冲处理不预设脉间相参或非相参，模式标签仅用于分层评价。

### 2.2 同噪声参考与选择性恢复表述

以采样率 $f_s$ 在 $t_n=n/f_s$（$n=0,\dots,N-1$，模板长 $N_p<N$）采样并按行堆叠，定义观测矩阵与**同噪声无干扰参考** $\mathbf U$：

<a id="E005"></a>

$$
\mathbf Y=\mathbf S+\mathbf J+\mathbf E=\mathbf U+\mathbf J\in\mathbb C^{P\times N},\qquad
\mathbf U\triangleq\mathbf S+\mathbf E,\qquad
F_\theta(\mathbf y)-\mathbf u=\mathbf j-C_\theta(\mathbf y), \tag{5}
$$

其中 $E_{p,n}\stackrel{\text{i.i.d.}}{\sim}\mathcal{CN}(0,\sigma_e^2)$，单脉冲向量为 $\mathbf y,\mathbf s,\mathbf j,\boldsymbol\epsilon,\mathbf u\in\mathbb C^N$，恢复器 $F_\theta:\mathbb C^N\to\mathbb C^N$ 的减法修正为 $C_\theta(\mathbf y)\triangleq\mathbf y-F_\theta(\mathbf y)$。在有限二阶矩与未加权平方风险 $\mathbb E[\|\widehat{\mathbf U}-\mathbf U\|_F^2]$ 下，条件期望给出 $\mathbb E[\mathbf U\mid\mathbf Y]=\mathbf Y-\mathbb E[\mathbf J\mid\mathbf Y]$（选择性对消）；而无噪目标 $\mathbf S$ 与独立噪声参考 $\mathbf S+\mathbf E'$（$\mathbf E'$ 零均值且独立于 $\mathbf Y$）均退化为 $\mathbb E[\mathbf S\mid\mathbf Y]$，迫使前端执行全窗去噪与隐式目标判决。因实际训练含样本归一化与附加损失（第 3.4 节），式（5）界定的是未加权理想目标，并不保证训练网络精确达到该条件均值或使噪声统计严格不变。按 $\Omega_{\mathrm{clean}}=\{(p,n):J_{p,n}=0\}$ 与 $\Omega_{\mathrm{jam}}=\{(p,n):J_{p,n}\ne 0\}$ 拆分，平方误差正交分解为 $\|\widehat{\mathbf U}-\mathbf U\|_F^2=\sum_{\Omega_{\mathrm{clean}}}|C_\theta(\mathbf Y)_{p,n}|^2+\sum_{\Omega_{\mathrm{jam}}}|J_{p,n}-C_\theta(\mathbf Y)_{p,n}|^2$：理想修正 $\mathbf J$ 在 $\Omega_{\mathrm{clean}}$ 上恒为零，保留原始接收噪声供后级处理。

### 2.3 同背景四状态目标增量分解与评价指标

低 SNR 与高干信比（JSR）下，总体误差 $\|\widehat{\mathbf U}-\mathbf U\|_F^2$ 被噪声与残余干扰主导，掩盖弱目标保留质量。因 DRFM 转发发射脉冲而非目标散射，固定每父场景 $(\mathbf S,\mathbf J,\mathbf E)$ 可构造离线四状态配对（$a,b\in\{0,1\}$ 示目标与干扰有无）：

<a id="E006"></a>

$$
\mathbf Y_{ab}=a\mathbf S+b\mathbf J+\mathbf E,\qquad
\mathbf U_{ab}=a\mathbf S+\mathbf E,\qquad
(a,b)\in\{0,1\}^2. \tag{6}
$$

单脉冲记为 $\mathbf y_{00}=\boldsymbol\epsilon$、$\mathbf y_{10}=\mathbf s+\boldsymbol\epsilon$、$\mathbf y_{01}=\mathbf j+\boldsymbol\epsilon$、$\mathbf y_{11}=\mathbf s+\mathbf j+\boldsymbol\epsilon$。在线推理仍逐脉冲运行，需分别作用于 $\mathbf Y_{11}$ 与 $\mathbf Y_{01}$。

令 $\widehat{\mathbf U}_{ab}=F_\theta(\mathbf Y_{ab})$，定义**目标输出增量** $\mathbf D\triangleq\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01}$（单脉冲 $\mathbf d\triangleq F_\theta(\mathbf y_{11})-F_\theta(\mathbf y_{01})$）、残差 $\mathbf E_{01}\triangleq\widehat{\mathbf U}_{01}-\mathbf E$ 与 $\mathbf E_{11}\triangleq\widehat{\mathbf U}_{11}-\mathbf U_{11}$，以及复内积 $\langle\mathbf U_1,\mathbf U_2\rangle\triangleq\operatorname{tr}(\mathbf U_1^H\mathbf U_2)$（第一变元共轭线性）。由 $\mathbf E_{11}=\mathbf E_{01}+(\mathbf D-\mathbf S)$ 与 $\boldsymbol\eta\triangleq\mathbf d-\mathbf s=-[C_\theta(\mathbf y_{11})-C_\theta(\mathbf y_{01})]$ 得

<a id="E007"></a>

$$
\boldsymbol\eta=\mathbf d-\mathbf s=\mathbf e_{11}-\mathbf e_{01},\qquad
\|\mathbf E_{11}\|_F^2=\|\mathbf E_{01}\|_F^2+\|\mathbf D-\mathbf S\|_F^2+2\operatorname{Re}\langle\mathbf E_{01},\mathbf D-\mathbf S\rangle. \tag{7}
$$

因交叉项 $2\operatorname{Re}\langle\mathbf E_{01},\mathbf D-\mathbf S\rangle$ 可为负，小 $\|\mathbf E_{11}\|_F^2$ 不代表小 $\|\mathbf D-\mathbf S\|_F^2$。将 $\mathbf D$ 正交投影至非零 $\mathbf S$，取公共复增益 $g\triangleq\langle\mathbf S,\mathbf D\rangle/\|\mathbf S\|_F^2=r_g e^{j\vartheta}$（$r_g=|g|\ge 0$）与正交残差 $\mathbf Q\triangleq\mathbf D-g\mathbf S$（$\langle\mathbf S,\mathbf Q\rangle=0$），得归一化**目标增量损伤** $D_S$ 的精确正交分解：

<a id="E008"></a>

$$
D_S\triangleq\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2}
=\underbrace{|g-1|^2}_{\text{公共复增益偏差}}+\underbrace{\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2}}_{\text{正交形状误差}},\qquad
|g-1|^2=(r_g-1)^2+2r_g(1-\cos\vartheta). \tag{8}
$$

增益项拆分为幅度缩放 $(r_g-1)^2$ 与相位偏移 $2r_g(1-\cos\vartheta)$（$g=0$ 处按连续性取值），$\|\mathbf Q\|_F^2/\|\mathbf S\|_F^2$ 刻画单一复标量无法解释的局部畸变；两者精修前后可反向变化。总体误差 $E_U$、合并无干扰误差 $E_0$ 及纯噪声改动 $E_\epsilon$ 定义为（数值下限 $\varepsilon_0>0$）：

<a id="E009"></a>

$$
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\max(\|\mathbf U\|_F^2,\varepsilon_0)},\qquad
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2}{\max(\|\mathbf E\|_F^2+\|\mathbf U\|_F^2,\varepsilon_0)},\qquad
E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\max(\|\mathbf E\|_F^2,\varepsilon_0)}. \tag{9}
$$

以 $N_p$ 点模板作有效延迟 $0\le k\le N-N_p$ 匹配滤波，记 $P_{\mathbf V}[k]$ 为 $P$ 脉冲平均距离功率、$k_\star$ 为纯目标峰值位置，沿用[18]定义信干比改善因子（SJRIF）：

<a id="E010"></a>

$$
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat{\mathbf U}_{11}}[k_\star]}{\max_{k\ne k_\star}P_{\widehat{\mathbf U}_{11}}[k]}-10\log_{10}\frac{P_{\mathbf Y_{11}}[k_\star]}{\max_{k\ne k_\star}P_{\mathbf Y_{11}}[k]}. \tag{10}
$$

过采样（$\rho_{\mathrm{os}}=f_s/B>1$）下紧邻 $k_\star$ 的主瓣肩部幅值较高，故 SJRIF 衡量净峰-强非目标对比度改善而非单纯干扰能量比。

## 3 ReCoVP-Hybrid 两阶段波形恢复方法

本节仅以符号形式给出模型结构与理论界；具体通道宽、原子数、正则常数、损失权重与训练调度集中列于第 4.1 节表 2。

### 3.1 两阶段框架与对称性分工

依托式（3），ReCoVP-Hybrid 将选择性对消（5）拆分为**结构化变量投影**（$\mathcal S_1$）与**复值等变残差精修**（$\mathcal S_2$），同时规避无约束黑盒重写与固定步数迭代截断[12,13]（图 2）：

<a id="E011"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\qquad
\widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\qquad
\widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2, \tag{11}
$$

总修正 $C_\theta(\mathbf y)=\widehat{\mathbf j}_1+\boldsymbol\delta_2$。第一阶段自适应构造开窗时延 LFM 字典并一次闭式求解复系数，将主体对消限定在可检视物理子空间内；第二阶段在字典列空间外联合读取初步恢复 $\widehat{\mathbf u}_1$ 与已移除分量 $\widehat{\mathbf j}_1$，补偿漏检切片、未建模频偏及正则收缩残余。推理仅输入原始脉冲与已知发射模板。

实复分支严格分工：相位不变决策（选峰、时延微调、窗形、正则与门控）仅由实值不变特征驱动；相位相干运算（原子合成、线性求解与残差重构）均采用无偏置复数算术。

![图 2](figures/Fig2_overview_zh.png)

**图 2.** ReCoVP-Hybrid 两阶段框架。阶段一经证据门控变量投影输出 $\widehat{\mathbf u}_1$ 与 $\widehat{\mathbf j}_1$；阶段二联合处理 $(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1)$ 估计字典外残余 $\boldsymbol\delta_2$ 并输出 $\widehat{\mathbf u}$。上排为单脉冲同相波形（同窗同标尺），左下角为模板 $\mathbf p$。*注*：原矢量图中 $T$ 对应正文脉长 $N$（列数见表 2）；“四级，见图 2”为早期跨图索引，对应第 3.3 节四级复值 U-Net。

### 3.2 第一阶段：自适应局部字典与证据门控变量投影

非零脉冲 $\mathbf y$ 先作均方根（RMS）归一化（零输入置 $r=1,\mathbf x=\mathbf 0$），内部均在归一化坐标计算，输出乘回 $r(\mathbf y)$：

<a id="E012"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad \mathbf x=\frac{\mathbf y}{r(\mathbf y)}. \tag{12}
$$

记单位能量模板 $\widetilde{\mathbf p}$、相关幅值 $\mathbf a=|\mathbf x\star\widetilde{\mathbf p}|$，构造四路代数相位不变通道送入多尺度实值一维 U-Net[19]（组归一化[20]、ReLU），提取共享特征 $\mathbf h\in\mathbb R^{C_s\times N}$：

<a id="E013"></a>

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad \ell_n=x_nx_{n-1}^{*}\ \ (\ell_0=0). \tag{13}
$$

三类分量分别编码切片边缘、模板相关与瞬时频率，任意全局相移 $e^{j\varphi}$ 精确抵消。

**自适应开窗字典。** 在 $\mathbf a$ 内部索引上作局部极大值池化，取间距 $\ge\Delta_{\min}$ 的前 $K$ 峰为整数索引 $n_k$（不足按幅值降序补足，并列取较小索引）。汇聚局部/全局特征、归一化位置与峰高构成描述符 $\widetilde{\mathbf h}_k$，由轻量 MLP $f_\tau$ 生成有界亚采样微调以吸收非整数时延与轻度频偏漂移并防止跳峰：

<a id="E014"></a>

$$
\tau_k=n_k+\Delta_\tau\tanh\big(f_\tau(\widetilde{\mathbf h}_k)\big). \tag{14}
$$

对零填充模板谱 $\widetilde{\mathbf P}$ 沿 $N_{\mathrm{fft}}$ 点 DFT 频率网格 $\mathbf f$（周/样点）施加线性相移，逆 FFT 并截断 $\mathcal T_N$ 得非整数时延模板：

<a id="E015"></a>

$$
\mathbf t_k=\mathcal T_N\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\!\Big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\Big]. \tag{15}
$$

共轭去斜 $\mathbf x\odot\mathbf t_k^*$ 经 $S_w$ 尺度滑动平均提取 $3S_w$ 路候选特征（每尺度含幅值与相邻共轭积实虚部）：同源切片近似平滑且零相位差，非匹配区被平滑抑制。与 $\mathbf h$ 拼接后经共享窗头（逐点卷积、Sigmoid、局部平滑、峰值归一，下限 $\epsilon_m>0$）得 $\mathbf m_k\in[0,1]^N$，列归一（$\varepsilon_b>0$）构成字典 $\mathbf B$：

<a id="E016"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+\varepsilon_b},\qquad
\mathbf B=[\mathbf b_1,\dots,\mathbf b_K]\in\mathbb C^{N\times K}. \tag{16}
$$

原子无需与物理切片一一对应，但极窄切片重放数超出 $K$ 时，未覆盖能量转入式（20）的 $\mathbf j_\perp$。

**证据门控变量投影。** 无正则投影易导致 $\mathbf G=\mathbf B^H\mathbf B$ 病态及**自适应选峰偏差**。对 $\mathbf x$ 执行 $I_{\mathrm{rob}}$ 次反距离加权中心迭代，取距中心平方中位数除以 $\ln 2$（圆对称复高斯 $|\cdot|^2$ 精确中位数常数）得稳健噪声方差 $\widehat\sigma^2$。由证据比 $\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$ 与学习偏置 $v_k$ 定义正对角正则项：

<a id="E017"></a>

$$
z_k=v_k+\kappa_r\big[\ln(1+\rho_0)-\ln(1+\rho_k)\big],\qquad
\lambda_k=\lambda_0+\exp\!\big\{z_{\max}\tanh(z_k/z_{\max})\big\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_K), \tag{17}
$$

其中 $\kappa_r>0$ 为斜率、$\rho_0>0$ 为枢轴、$z_{\max}>0$ 为饱和上限、$\lambda_0>0$ 为下限。$v_k=0$ 时，无证据（$\rho_k=0$）施加强收缩，$\rho_k=\rho_0$ 得 $\lambda_k=\lambda_0+1$，$\rho_k\gg\rho_0$ 迅速放宽惩罚。因 $\boldsymbol\Lambda\succ 0$，条件复岭回归具唯一闭式变量投影解[16,17]：

<a id="E018"></a>

$$
\widehat{\mathbf c}=\arg\min_{\mathbf c\in\mathbb C^K}\!\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2+\mathbf c^H\boldsymbol\Lambda\mathbf c\right)=(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\qquad
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\quad \mathbf P\triangleq\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H. \tag{18}
$$

线性系统以双精度复数直接求解（不显式求逆），梯度沿解析解反传，使参数集中于低维非线性支撑估计而非固定步数展开[12,13]。

**解析性质。** 记 $\lambda_{\min}=\min_k\lambda_k>0$，第一阶段满足三项性质。第一，*固定表示下的严格收缩*：令 $\mathbf A=\mathbf B\boldsymbol\Lambda^{-1/2}$（奇异值 $\gamma_k>0$），则 $\mathbf P=\mathbf A(\mathbf A^H\mathbf A+\mathbf I_K)^{-1}\mathbf A^H\succeq 0$ 的非零特征值为 $\gamma_k^2/(1+\gamma_k^2)\in(0,1)$，故 $\mathbf P$ 严格收缩且 $\mathbf I_N-\mathbf P$ 非扩张。对独立于 $(\mathbf B,\boldsymbol\Lambda)$ 的白噪声，条件期望修正能量比满足 $\operatorname{tr}(\mathbf P^2)/N<K/N$；而挑选独立指数能量前 $K$ 峰的量级约为 $K[1+\ln(N/K)]/N$（真实峰相关，仅作量级参照）。

第二，*自适应字典的逐样本能量界*：无需独立性假设，由 $\|\mathbf b_k\|_2<1$ 得 $\|\mathbf G\|_2\le\operatorname{tr}\mathbf G\le K$ 及 $\|(\mathbf G+\boldsymbol\Lambda)^{-1}\|_2\le 1/\lambda_{\min}$，结合 $\|\mathbf B^H\mathbf x\|_2^2=\widehat\sigma^2\sum_k\rho_k$ 与 $\|\mathbf y\|_2^2=r^2N$ 得

<a id="E019"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19}
$$

高 $\lambda_{\min}$ 与低 $\rho_k$ 共同收紧纯噪声改动上界。第三，设 $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$（$\mathbf B^H\mathbf j_\perp=\mathbf 0$），$\mathbf P_0=\mathbf P(\mathbf y_{01})$、$\mathbf P_1=\mathbf P(\mathbf y_{11})$，得*互补误差恒等式*：

<a id="E020"></a>

$$
\widehat{\mathbf u}_1-\mathbf u=\underbrace{\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\mathbf c^\star}_{\text{正则收缩偏差}}+\underbrace{\mathbf j_\perp}_{\text{表示残差}}-\underbrace{\mathbf P(\mathbf s+\boldsymbol\epsilon)}_{\text{目标与噪声泄漏}},\qquad
\boldsymbol\eta_1=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}. \tag{20}
$$

第一式直接引出第二阶段（收缩与 $\mathbf j_\perp$ 无法由第一阶段独自消除）；第二式揭示除直接削减 $-\mathbf P_1\mathbf s$ 外还存在自适应算子切换 $-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}$，须分别作用于 $\mathbf y_{11},\mathbf y_{01}$ 并施加配对目标监督。

### 3.3 第二阶段：双路复值等变残差精修网络

第二阶段输入两路归一化复通道 $(\mathbf r_1,\mathbf j_1)=(\widehat{\mathbf u}_1/r,\widehat{\mathbf j}_1/r)$（剩余结构与已移除干扰），便于分辨同源相干残余与孤立目标。主干为多尺度无偏置复值残差 U-Net[19,21]，采用平均池化、实虚部分别线性插值上采样及瓶颈多膨胀率复卷积块以覆盖跨切片相关。

为与全局相移 $e^{j\varphi}$ 可交换，全部复卷积去除偏置，非线性仅由实值相位不变乘性幅度门 $\mathbf g$ 提供：

<a id="E021"></a>

$$
\mathbf W*\mathbf z=(\mathbf W_R*\mathbf z_R-\mathbf W_I*\mathbf z_I)+j(\mathbf W_R*\mathbf z_I+\mathbf W_I*\mathbf z_R),\qquad
\mathbf z^+=\mathbf g\odot\mathbf v,\quad \mathbf g=\operatorname{sigmoid}\!\Big(\operatorname{SiLU}\big(\mathcal K[\ln(|\mathbf v|_\varepsilon+\varepsilon_l),\,\boldsymbol\psi]\big)\Big), \tag{21}
$$

其中 $\mathbf W=\mathbf W_R+j\mathbf W_I$，$\mathbf v=\mathbf W*\mathbf z$，$|v|_\varepsilon=\sqrt{|v|^2+\varepsilon_v}$（$\varepsilon_v,\varepsilon_l>0$），$\mathcal K$ 为实卷积。六路不变条件特征 $\boldsymbol\psi$ 含 $\mathbf r_1,\mathbf j_1$ 对数幅值、$\mathbf r_1$ 相邻共轭积实虚部及交叉共轭积 $\mathbf r_1\odot\mathbf j_1^*$ 实虚部（粗尺度经平均池化获得），使 $\mathbf g$ 仅缩模长而不改相位。

因 $\operatorname{SiLU}(u)=u/(1+e^{-u})$ 全局最小值约 $-0.27846$，层内门恒满足 $\mathbf g\in[0.4308,1)$（精确下界约 $0.43083$），**无法单独关断无干扰脉冲上的精修分支**。故将解码提案 $\widetilde{\boldsymbol\delta}$ 乘以脉冲级标量门 $\alpha$，由不变统计 $\widetilde{\mathbf h}_\alpha$（$\boldsymbol\psi$ 各通道均值/标准差/高分位数、阶段一能量比 $\|\widehat{\mathbf j}_1\|_2^2/\|\mathbf y\|_2^2$ 与 $\widehat{\mathbf u}_1$ 脉压峰均比）驱动：

<a id="E022"></a>

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\widetilde{\mathbf h}_\alpha)\big)\in(0,1),\qquad
\boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta},\qquad
F_\theta(c\,\mathbf y)=c\,F_\theta(\mathbf y)\quad (\forall\, c\in\mathbb C\setminus\{0\}). \tag{22}
$$

**等变性与边界。** 输入乘以 $c=|c|e^{j\varphi}$ 时，式（12）消去 $|c|$；$\boldsymbol\phi_n,\boldsymbol\psi,\widehat\sigma^2,\mathbf B,\boldsymbol\Lambda,\mathbf g,\alpha$ 严格不变，式（18）、（21）、池化与插值与 $e^{j\varphi}$ 可交换。乘回 $|c|r$ 即在齐次归一化、精确算术及一致并列规则下成立全局复数缩放等变性（22），避免参数消耗于任意初相与增益。两项边界并存：第二阶段跳出 $\operatorname{span}(\mathbf B)$，故式（19）仅约束第一阶段；强正 SNR 目标亦高度匹配 $\widetilde{\mathbf p}$，匹配证据本身无法单独保证强目标透明。

### 3.4 四状态联合监督与计算复杂度

在配对状态（6）上记 $\mathbf j^\star_{ab}=b\,\mathbf j$、$\mathbf u_{ab}=a\mathbf s+\boldsymbol\epsilon$。对修正量 $C$ 施加四项损失（下限 $\varepsilon_L>0$、脉压算子 $\mathcal H$、$[x]_+=\max(x,0)$）：

<a id="E023"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{wav}}(C)&=\left\langle\frac{\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_2^2}{\max(\|\mathbf u_{ab}\|_2^2,\varepsilon_L)}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=\left\langle\frac{\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\mathbf u_{ab}\|_2^2,\varepsilon_L)}\right\rangle,\\
\mathcal L_{\mathrm{tar}}(C)&=\left\langle\frac{\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_2^2}{\max(\|\mathbf s\|_2^2,\varepsilon_L)}\right\rangle,\qquad
\mathcal L_{\mathrm{tail}}(C)=\frac{1}{q_0}\left\langle\Big[\tau_q\ln\!\big(1+e^{(q_l-q_0)/\tau_q}\big)-\tau_q\ln 2\Big]_+\right\rangle_{l=1,\dots,L_t},
\end{aligned} \tag{23}
$$

$\langle\cdot\rangle$ 对记录、脉冲与适用状态取均值。其中 $\mathcal L_{\mathrm{wav}}$ 驱动受扰对消（$b=1$）与无扰透明（$b=0$）并按参考能量均衡跨 SNR 梯度；$\mathcal L_{\mathrm{pc}}$ 增加脉压保真[11]；$\mathcal L_{\mathrm{tar}}$ 惩罚式（7）的 $C(\mathbf y_{11})-C(\mathbf y_{01})=-\boldsymbol\eta$ 以抑制目标损伤与式（20）算子切换；$\mathcal L_{\mathrm{tail}}$ 将无目标残余 $\mathbf e_{01}=\mathbf j-C(\mathbf y_{01})$ 映至距离—多普勒图，对有效距离 $\mathcal I_{\mathrm{val}}$ 内前 $L_t$ 个峰值 $q_l$（相对同次噪声均值，dB）以平移 softplus（$\tau_q>0$，单位 dB）惩罚超出理想 CA-CFAR 门限 $q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)]$ 的尾峰（$N_r$ 参考单元，名义单元虚警 $p_0$）。令 $C_1=\widehat{\mathbf j}_1$、$C_{\mathrm{final}}=\widehat{\mathbf j}_1+\boldsymbol\delta_2$，配以非负权重 $\omega_{\mathrm{pc}},\omega_{\mathrm{tar}},\omega_{\mathrm{tail}}$ 及防第一阶段退化的辅助权重 $\omega_{\mathrm{aux}}>0$，用 Adam[22] 最小化

<a id="E024"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+\omega_{\mathrm{pc}}\mathcal L_{\mathrm{pc}}(C)+\omega_{\mathrm{tar}}\mathcal L_{\mathrm{tar}}(C)+\omega_{\mathrm{tail}}\mathcal L_{\mathrm{tail}}(C),\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+\omega_{\mathrm{aux}}\mathcal L_{\mathrm{stage}}(C_1). \tag{24}
$$

**渐近复杂度。** 单脉冲 FFT 相关与 $K$ 个非整数模板耗 $O(KN_{\mathrm{fft}}\log N_{\mathrm{fft}})$，构造 $\mathbf B^H\mathbf B$ 耗 $O(NK^2)$，双精度 $K\times K$ 求解耗 $O(K^3)$，两阶段一维 U-Net 均为 $O(N)$。相近参数下，第一阶段的频域与双精度求解会增加单 CPI 时延，但固定调度开销可在较大脉冲批次下摊薄。

## 4 仿真实验与结果分析

验证依次涵盖设置（4.1）、典型脉压相参保真（4.2）、强度与切片宽度边界（4.3）、名义与独立校准基线对比（4.4）、机理与配对消融（4.5），以及无扰透明性、多 seed 稳定性与耗时（4.6）。

### 4.1 仿真设置、实现细节与评价协议

表 1 与表 2 汇总全部波形参数、协议分母（合计 1,804 个条件，各自独立统计不混用分母）与超参数。在 $B=30\text{ MHz}$、$f_s=60\text{ MHz}$（$\rho_{\mathrm{os}}=2$）与 $N_p=600$（$T_p=10\ \mu\text{s}$）下，理想 sinc 主瓣紧邻样点低于峰值约 $3.92\text{ dB}$；600 点脉压加 8 脉冲相参积累提供 $10\log_{10}(600\times 8)\approx 36.81\text{ dB}$ 理论增益（相对单输入复白噪声样点）。

**表 1. 雷达波形设置、检测口径与评价数据协议**

| 项目 | 具体设置、物理父场景数与用途 |
| --- | --- |
| 波形与网格 | $B=30\text{ MHz}$，$f_s=60\text{ MHz}$，$T_p=10\ \mu\text{s}$，$N_p=600$；$P=8$ 脉冲/CPI，$N=1800$ 点/脉冲，有效延迟 $0\le k\le 1200$。 |
| 名义检测器 | 二维 CA-CFAR[23]，$p_0=10^{-6}$，$N_r=436$ 参考单元（$q_0\approx 11.47\text{ dB}$）；误差下限 $\varepsilon_0=10^{-24}$。 |
| SNR 分层与判据 | 极端 $[-30,-20)\text{ dB}$、普通 $[-20,0]\text{ dB}$（含 $-20\text{ dB}$）、正 SNR $>0\text{ dB}$。目标窗命中计检出，有效无目标区任一报警计一帧虚警。 |
| 开发集（DEV256） | 256 父场景：选种、8 种子离散性、机理检验与逐场景阶段分布。 |
| 独立校准 / 评价 | 1,024 / 2,048 互不相交父场景；按方法拟合 1%、2%、5%、10% 帧虚警门限后实测 $P_D$/FA。 |
| 主表 / 密集网格 | 主表：256 父场景/格，145 格 $\times$ 3 机制（29 SNR $-30$ 至 $+20\text{ dB}$ $\times$ 5 JSR $0,10,20,30,35\text{ dB}$）。密集：512 父场景/格，150 格 $\times$ 3 机制（15 SNR $-30$ 至 $-20$ 步长 1 及 $-15,-10,-5,0\text{ dB}$ $\times$ 10 JSR $-10$ 至 $35\text{ dB}$）。 |
| 宽度与专题 | 参考能量宽度扫描：55 格（11 SNR $-20$ 至 $0\text{ dB}$ $\times$ 5 宽度 $0.10$–$1.20\ \mu\text{s}$，$M=2$，JSR $20\text{ dB}$）；扩展支撑扫描 1,450 格（128 父场景）。4 组 ISRRJ 专题 $\times$ 16 父场景；受控网格 48 格 $\times$ 128 父场景。 |

**表 2. ReCoVP-Hybrid 模型实现与训练超参数（总有效实参数 57,525；复参数按 2 实参数计）**

| 模块或类别 | 具体配置 |
| --- | --- |
| 参数分布 | 第一阶段 28,948 + 第二阶段 28,577 = 57,525 有效实参数。 |
| 共享特征 U-Net | 三级实值 1D U-Net（$4\to 13\to 26\to 44$，$C_s=13$，$N\to N/4$），组归一 + ReLU，跳跃连接。 |
| 候选峰与时延头 | $[2,N-3]$ 内 13 点最大池化，$\Delta_{\min}=6$，$K=16$；MLP $59\to 64\to 1$，$\Delta_\tau=2$；$N_{\mathrm{fft}}=4096$。 |
| 局部窗与字典 | $S_w=3$（5/15/31 滑动平均，9 路去斜）；逐点卷积 $22\to 12\to 1$，Sigmoid，3 点平滑，$\epsilon_m=0.05$，$\varepsilon_b=10^{-12}$。 |
| 证据正则与求解 | $I_{\mathrm{rob}}=3$ 次 IDW 中心；正则头 $61\to 16\to 1$；$\kappa_r=2,\ \rho_0=8,\ z_{\max}=30,\ \lambda_0=10^{-4}$（$v_k=\rho_k=0$ 时 $\lambda_k\approx 78.51$）；fp64 复数直接求解。 |
| 纯噪声参照 | 固定子空间界 $K/N=0.89\%$；独立指数顺序统计近似 $K[1+\ln(N/K)]/N\approx 5.09\%$。 |
| 复值残差精修 | 四级无偏置复卷积（$9/13/17/21$，$N\to N/8$），膨胀率 $1/2/4$，平均池化 / 线性插值；$\varepsilon_v=10^{-14},\ \varepsilon_l=10^{-3}$。 |
| 脉冲级标量门 | 20 维 $\widetilde{\mathbf h}_\alpha$：6 路 $\boldsymbol\psi$ 均值/标准差/P95（18）+ 阶段一能量比 + $\widehat{\mathbf u}_1$ 脉压峰均比；MLP $20\to 4\to 1$。 |
| 损失与尾峰 | $(\omega_{\mathrm{pc}},\omega_{\mathrm{tar}},\omega_{\mathrm{tail}},\omega_{\mathrm{aux}})=(0.1,1.0,0.05,0.25)$；$\varepsilon_L=10^{-12}$；$\tau_q=3\text{ dB}$，$L_t=8$，$\mathcal I_{\mathrm{val}}=[36,1165)$，$q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)]$。 |
| 优化与续训 | Adam[22]，批量 32（48 次/轮）；首轮预热至 $10^{-3}$，余弦降至 $2\times 10^{-5}$（128 轮）与 $2\times 10^{-6}$（256 轮）；8 种子（17, 29, 41, 53, 67, 79, 97, 109）续接权重/优化器/RNG 以恒定 $2\times 10^{-6}$ 续训至预设 512 轮（共 24,576 次更新）。 |

**预冻结选种与统计口径。** 测试前将 DEV256 按 SNR 中位数与三机制交叉为 6 组，按 $P_D$、FA、SJRIF 及三类波形误差对 8 个 512 轮实例排序；保留平均名次前一半并取最差组名次 bootstrap 第 95 百分位最小者，锁定 **seed 97、第 512 轮**（简称 Hybrid）。DEV256 不含极端 SNR，该层由专门网格评测；256 轮权重保留用于续训（4.6）与配对消融（4.5）。因脉冲、变换与机制共享父场景，所有配对 95% 置信区间（CI）均按物理父场景联合 bootstrap 重采样[24]（独立评价 4,000 次），以固定权重与门限为条件逐项报告，未作多重校正。“独立”指门限拟合与评价采用互不相交父场景；实验限于单目标仿真。

### 4.2 典型脉压响应与脉间相参保真

将 ISRRJ $0/20\text{ dB}$（SNR/JSR）专题 16 个父场景按 SJRIF 升序排列后取中位附近第 9 个（图 3）：Hybrid 将距离假峰压回同噪声背景，目标单元 8 脉冲多普勒谱与参考紧密重合，最强非目标干扰单元相干尖峰被消除。

![图 3](figures/Fig3.png)

**图 3.** ISRRJ（$0/20\text{ dB}$）脉压距离像及目标/最强非目标距离多普勒谱（面板内共用标尺）。圆点为 8 原生频点，平滑曲线为零填充插值（不增加独立样本）。

四组专题统计见表 3。强干扰（$0/35\text{ dB}$）下，Hybrid 将相位 RMSE 降 **65.9%**（$16.06^\circ\to 5.48^\circ$）、峰频误差降 **69.6%**（$202.43\to 61.54\text{ Hz}$）。在 $-30/35\text{ dB}$ 下，单帧测频受噪声主导（$3,630.57\text{ Hz}$，与参考 $3,647.36\text{ Hz}$ 持平），但配对增量 $\mathbf D$ 的相位 RMSE 仅 $0.59^\circ$、峰频误差 $8.65\text{ Hz}$，证实前端保留了微弱目标相参相位。

**表 3. 四组重复转发专题脉间相参统计（各 16 父场景；无噪纯目标为共同参考）**

| SNR / JSR (dB) | 读数类型 | 相位 RMSE (°) | 峰频绝对误差 (Hz) | 相参功率变化 (dB) |
| --- | --- | :---: | :---: | :---: |
| $0 / 35$ | 受扰输入 / 同噪声参考 | 16.06 / 1.83 | 202.43 / 19.33 | −0.11 / −0.00 |
| $0 / 35$ | 模型输出 / 配对增量 $\mathbf D$ | **5.48** / 2.46 | **61.54** / 31.53 | −2.15 / −2.09 |
| $0 / 20$ | 受扰输入 / 同噪声参考 | 3.86 / 1.83 | 38.15 / 19.33 | −0.03 / −0.00 |
| $0 / 20$ | 模型输出 / 配对增量 $\mathbf D$ | **2.61** / 1.42 | **34.08** / 17.80 | −1.31 / −1.29 |
| $-20 / 20$ | 受扰输入 / 同噪声参考 | 19.53 / 18.96 | 194.80 / 186.16 | −0.07 / −0.04 |
| $-20 / 20$ | 模型输出 / 配对增量 $\mathbf D$ | **19.48** / 0.23 | **192.26** / 2.54 | −0.29 / −0.22 |
| $-30 / 35$ | 受扰输入 / 同噪声参考 | 62.96 / 61.02 | 3,266.40 / 3,647.36 | −0.21 / −0.11 |
| $-30 / 35$ | 模型输出 / 配对增量 $\mathbf D$ | 62.89 / 0.59 | 3,630.57 / 8.65 | −0.91 / −0.61 |

### 4.3 广域强度过渡区与切片宽度边界

在 ISRRJ 150 格密集网格上（图 4，重叠格点汇总仅计一次），对应 $36.81\text{ dB}$ 积累增益（$-20\text{ dB}$ 输入 $\approx +16.8\text{ dB}$ 积累后），检测率在 $[-28,-20]\text{ dB}$ 陡升，跨 45 dB JSR（$-10$ 至 $+35\text{ dB}$）保持平稳。三机制等权平均：普通组 **99.35% $P_D$ / 7.95% FA**，极端组 **37.29% $P_D$ / 6.90% FA**，说明饱和的普通组不能代表弱信号工况。

![图 4](figures/Fig4.png)

**图 4.** 重复转发实测检测概率：全范围网格（左）与弱信号过渡区（右），共用色标（重叠格点为同一观测）。

图 5 展示 $M=2$、能量口径 JSR $20\text{ dB}$ 的 55 格宽度扫描。在 $-20\text{ dB}$ SNR、$T_w\in\{0.10,0.30,0.60,0.90,1.20\}\ \mu\text{s}$（6–72 点）下，$P_D$ 依次为 **53.91、60.16、89.06、96.09、95.31%**，帧虚警 **99.22、22.66、1.56、1.56、7.03%**，SJRIF **5.01、5.52、10.70、11.09、11.50 dB**。$0.10\ \mu\text{s}$ 高虚警与重放数超 $K=16$（能量转入 $\mathbf j_\perp$）相符，$1.20\ \mu\text{s}$ 略降呈非单调性。因该扫描未独立变动 $K$，未单独隔离 $K$ 的因果贡献。

![图 5](figures/Fig5.png)

**图 5.** 能量口径 JSR $20\text{ dB}$、$M=2$ 下 55 格切片宽度扫描：检测概率（左）与 SJRIF（右，dB）。

### 4.4 横向对比：共同名义门限与独立虚警校准

在 145 格主表（256 父场景/格）上对比 **Max-TF**[4]、**GMM-OMP**[6]、同噪声参数相近的 **U-Net** 与 **U-Net-Tail**（59,714 实参数，加 $\mathcal L_{\mathrm{tail}}$）及无噪监督复用 **CVED-Net**[11]（11.02 M 参数，前期数据 320 轮）。

**表 4. 145 格主表六方法对比（三机制等权；$P_D$ / 实测受扰帧 FA，%）**

| 方法 | 分层 | 名义门限 ($P_D$ / FA) | 5% 迁移门限 ($P_D$ / FA) | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ReCoVP-Hybrid** | 全部 145 格 | **88.13 / 7.48** | **88.01** / 7.03 | **6.50** | **0.13750** | **0.08459** | 0.04874 |
| U-Net | 全部 145 格 | 87.84 / 13.79 | 84.79 / 5.07 | 6.25 | 0.16846 | 0.08702 | 0.04471 |
| U-Net-Tail | 全部 145 格 | 87.84 / 12.77 | 84.98 / **4.52** | 6.30 | 0.16766 | 0.08865 | **0.04454** |
| Max-TF[4] | 全部 145 格 | 83.80 / 52.61 | 71.80 / 5.72 | 3.64 | 2.06898 | 8.95669 | 0.16992 |
| GMM-OMP[6] | 全部 145 格 | 65.91 / 99.77 | 43.67 / 5.11 | −2.10 | 2.06619 | 5.97705 | 0.97017 |
| CVED-Net[11] | 全部 145 格 | 66.19 / 82.23 | 60.03 / 5.40 | 1.63 | 2.07891 | 0.62481 | 0.79103 |
| **ReCoVP-Hybrid** | 普通 $[-20,0]$ | **99.69 / 8.14** | **99.68** / 7.65 | **6.95** | **0.07418** | 0.04354 | **$2.22\times 10^{-5}$** |
| U-Net | 普通 $[-20,0]$ | 99.57 / 16.38 | 98.55 / 5.99 | 6.78 | 0.09083 | **0.03691** | $1.22\times 10^{-4}$ |
| U-Net-Tail | 普通 $[-20,0]$ | 99.56 / 15.12 | 98.65 / **5.35** | 6.82 | 0.08975 | 0.03842 | $1.48\times 10^{-4}$ |
| **ReCoVP-Hybrid** | 极端 $[-30,-20)$ | **32.14 / 8.23** | **31.49** / 7.72 | **3.85** | **0.02740** | 0.02197 | **$2.23\times 10^{-6}$** |
| U-Net | 极端 $[-30,-20)$ | 30.62 / 16.34 | 15.65 / 5.99 | 2.55 | 0.04649 | **0.01152** | $9.37\times 10^{-5}$ |
| U-Net-Tail | 极端 $[-30,-20)$ | 30.63 / 15.31 | 16.43 / **5.53** | 2.71 | 0.04432 | 0.01237 | $1.13\times 10^{-4}$ |

*注*：正 SNR（$>0\text{ dB}$）名义 $P_D$/FA（Hybrid、`U-Net`、`U-Net-Tail`）：$99.93\%/6.35\%$、$99.99\%/9.57\%$、$99.99\%/8.83\%$；$D_S$：$0.16156, 0.18056, 0.18268$；$E_0$：$0.12847, 0.11768, 0.11719$；Hybrid 的 SJRIF $7.16\text{ dB}$、$E_U=0.26237$。完整明细见在线资源 1。

表 4 与图 6–8 得出三点结论。第一，**兼容标准 CFAR**：名义门限下 Max-TF 与 GMM-OMP 虚警高达 52.61%、99.77%（$D_S$ 8.96、5.98）；`CVED-Net` 因无噪监督改写背景，名义虚警达 **82.23%**（图 8(f)），低 SNR 同噪声 $E_U\sim 10^0$（图 7(f)）。Hybrid 将名义虚警控于 **7.48%**（$P_D$ **88.13%**）。

第二，**压低同规模 CNN 虚警脊线**：父场景配对 CI 显示，Hybrid 相对 `U-Net` 的 $P_D$ 高 **+0.29 pp**（`[+0.23, +0.35]`）、名义 FA 降 **6.31 pp**（`[−7.32, −5.33]`；普通/极端近腰斩 `−8.24 / −8.11 pp`）、$E_U$ 降 **18.4%**（`−0.03096`）、极端 SJRIF 升 **+1.30 dB**（`[+1.22, +1.39]`）且 $P_D$ 升 **+1.52 pp**（`[+1.26, +1.80]`）。对比同含尾峰损失的 `U-Net-Tail`，FA 仍降 **5.29 pp**（`[−6.26, −4.34]`；普通/极端 `−6.98 / −7.07 pp`），说明收益主因来自**变量投影结构**。图 8 中 ISRRJ 虚警峰沿 $\mathrm{JNR}=\mathrm{SNR}+\mathrm{JSR}$ 平移（提示按背景强度分层，单凭图形不确立独立成因）：`U-Net` 与 `U-Net-Tail` 峰值达 **42.19%** 与 **41.02%**，Hybrid 压至 **19.53%**（均值 **8.07%** vs **17.92%** / **17.11%**），逐格低/平/高分别为 **92/21/32**（vs `U-Net`）与 **112/16/17**（vs `U-Net-Tail`）。

第三，**权衡与门限迁移**：Hybrid 总体 $D_S$ 最优（`0.08459`），但在普通/极端组略高于 `U-Net`（`+0.00663 / +0.01045`），合并 $E_0$ 受正 SNR 抬高（4.6 节）。5% 迁移门限的实测 FA 不同（**7.03%** vs `U-Net` **5.07%**），名义 FA 降幅不可直接等同于等虚警检测增益。

![图 6](figures/Fig6.png)

**图 6.** 六方法在 ISRRJ 下的检测概率（共用纵轴、JSR 图例与名义门限）。

![图 7](figures/Fig7.png)

**图 7.** 与图 6 同工况的整体同噪声误差 $E_U$（对数纵轴）。

![图 8](figures/Fig8.png)

**图 8.** 与图 6 同工况的受扰帧实测虚警率。纯 CNN 在中强 JNR 对角带超 40%，Hybrid 低于 20%。

在互不相交的校准/评价集（1,024 拟合、2,048 实测；表 5 与图 9）上，**Hybrid 相对两纯 CNN 的全档检测率 95% CI 均严格大于零**，且完整两阶段较自身第一阶段再增 **+4.12、+3.21、+4.20、+2.69 pp**（未舍入值）。**2% 目标**处，Hybrid 较 `U-Net` 高 **+12.60 pp**（`[+11.44, +13.77]`）、较 `U-Net-Tail` 高 **+9.90 pp**（`[+8.85, +10.94]`）；虚警差点估计 **−0.03 pp**（`[−0.34, +0.28]`）与 **−0.23 pp**（`[−0.52, +0.08]`）均跨零，故检测优势确立，而微小虚警差方向不确定。1%、5%、10% 处相对 `U-Net` 检测高 **+8.56、+12.17、+5.35 pp**（相对 `U-Net-Tail` **+6.35、+11.34、+4.36 pp**），相对 `U-Net` 虚警差 `+0.34, +0.62, +0.90 pp`（vs `U-Net-Tail` 在 1%/10% 跨零）。重校准 `CVED-Net` 在 1% 档达 91.78%；对照表 4 的 82.23% 名义虚警，这体现监督目标差异（专用门限去噪 vs 同噪声选择性恢复），不能直接等价比架构。

**表 5. 独立 2,048 场景四档校准目标实测工作点（$P_D$ / 实测受扰帧 FA，%）**

| 模型 | 1% 目标 | 2% 目标 | 5% 目标 | 10% 目标 |
| --- | :---: | :---: | :---: | :---: |
| **ReCoVP-Hybrid（完整）** | **58.97** / 1.11 | **75.11** / **1.84** | **88.54** / 5.06 | **91.26** / 10.07 |
| 仅第一阶段（同权重） | 54.85 / 0.99 | 71.91 / 1.92 | 84.34 / 4.74 | 88.57 / 9.75 |
| U-Net | 50.41 / 0.76 | 62.52 / 1.87 | 76.37 / 4.44 | 85.90 / 9.18 |
| U-Net-Tail | 52.62 / 0.91 | 65.22 / 2.07 | 77.20 / 4.31 | 86.90 / 9.44 |
| CVED-Net（无噪监督参考）[11] | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

![图 9](figures/Fig9_independent_ci_zh.png)

**图 9.** 独立 2,048 场景上 Hybrid 减 `U-Net` / `U-Net-Tail` 的配对差值及 95% 父场景联合 bootstrap 区间（4,000 次重采样，虚线为零差）。

### 4.5 内部机理验证、阶段分解与配对消融

**冻结权重机理检验（`seed 97 / 512`，DEV256）。** 三组干预直接核验第 3 节：

- *证据门控与选峰偏差*：$K=16$ 下近零正则使阶段一纯噪声 $E_\epsilon$ 升至 **0.06343（6.34%**，与 5.09% 独立峰近似同量级）、$D_S$ 恶化至 **1.3387**；恢复门控后 $E_\epsilon$ 骤降逾五数量级至 **$1.50\times 10^{-7}$**、$D_S$ 降至 **0.1191**（端到端无正则 $E_\epsilon=0.07280, D_S=1.1084$ vs 完整 $2.12\times 10^{-6}, 0.05112$）。$K\in\{4,8,12,16\}$ 时，无正则 $E_\epsilon$ 从 **2.15%** 升至 **6.34%**；启用门控则阶段一 $E_U$ 单调降（`1.77024 → 0.74678 → 0.50474 → 0.38494`）、最终 $E_U$ 降（`0.17086 → 0.04020`），$E_\epsilon$ 仅从 **$7.63\times 10^{-8}$** 微升至 **$1.50\times 10^{-7}$**。
- *标量门 $\alpha$*：$\mathbf y_{00},\mathbf y_{10}$ 均值仅 **0.00078、0.00081**，受扰态 $\mathbf y_{01},\mathbf y_{11}$ 跃升约 30 倍至 **0.02543、0.02395**。不重训强置 $\alpha=1$ 使 $E_\epsilon$ 飙至 `2.9700`、$E_U$ 达 `22.4245`（作为乘数，$\alpha$ 均值不直接等于移除能量）。
- *等变性*：全局复数缩放下输出相对误差均值 **$9.23\times 10^{-7}$**（P95 **$2.84\times 10^{-6}$**），与单精度舍入一致。

**同实例正交分解（式 (8)）。** 独立 2,048 场景上（同权重），第二阶段将**正交形状误差由 0.14367 降至 0.04486（未舍入 −68.8%）**，公共增益误差由 **0.00053** 微升至 **0.00770**，总 $D_S$ 由 **0.14421 降至 0.05257（−63.5%）**。DEV256（三机制父均值）上 **97.27%** 父场景降低 $E_U$，但仅 **33.20%** 降低 $D_S$（均值差 **−0.06803**、中位差 **+0.00346**）：平均改善主要由挽救重度畸变场景拉动。

**历史配对重训练消融与留一检验。** 表 6 列出原 `seed 17 / epoch 256` 预算下全部 7 项消融与 3 项留一实验（区别于 512 轮重训）。**去除第一阶段（`refiner_only`）使 ISRRJ 帧虚警暴涨 +20.83 pp（普通）与 +13.56 pp（极端）**，印证变量投影主导虚警控制。**去除第二阶段（`stage1_only`）使普通 $E_U$ 激增 +1.7251**（$D_S$ `+0.0389`、$P_D$ `−1.58 pp`）。去 $\omega_{\mathrm{aux}}$ 致两组虚警恶化（`+1.83 / +1.31 pp`）；重训固定 $\alpha=1$ 抬高极端虚警（`+1.08 pp`）。去 $\mathcal L_{\mathrm{tar}}$（`no_damage`）压低虚警（`−6.08 / −3.97 pp`）却致 $D_S$ 恶化（`+0.0985 / +0.0601`），揭示抑制与保真权衡。未见机制（训练与校准均剔除）上，留出 ISCRJ 影响最轻（普通 `+0.98 pp`，极端跨零），留出 ISDRJ/ISRRJ 使普通虚警升 `+3.98 / +6.08 pp`，故未见泛化并不均一。

**表 6. 原训练预算全套配对消融与留一差值（变体减完整 `seed 17 / 256`，逐项 95% CI）**

| 变体 | 机制 | 普通 $\Delta$FA (pp) | 普通 $\Delta E_U$ | 普通 $\Delta D_S$ | 极端 $\Delta$FA (pp) | 极端 $\Delta D_S$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 仅精修（`refiner_only`） | ISRRJ | +20.83 [+17.85, +23.93] | +0.0739 [+0.0576, +0.0919] | +0.0103 [+0.0055, +0.0145] | +13.56 [+11.48, +15.75] | −0.0073 [−0.0112, −0.0040] |
| 仅第一阶段（`stage1_only`） | ISRRJ | +1.71 [+0.32, +3.07] | +1.7251 [+1.5358, +1.9091] | +0.0389 [+0.0251, +0.0544] | −0.94 [−1.69, −0.22] | +0.0072 [+0.0022, +0.0134] |
| 固定 $\alpha=1$（`alpha_one`） | ISRRJ | +0.97 [−0.13, +2.10] | +0.0092 [+0.0009, +0.0169] | −0.0042 [−0.0085, −0.0006] | +1.08 [+0.28, +1.91] | −0.0019 [−0.0043, +0.0004] |
| 无目标保护（`no_damage`） | ISRRJ | −6.08 [−7.88, −4.34] | −0.0368 [−0.0428, −0.0309] | +0.0985 [+0.0910, +0.1056] | −3.97 [−5.27, −2.70] | +0.0601 [+0.0542, +0.0658] |
| 无脉压损失（`no_pc`） | ISRRJ | −0.22 [−1.29, +0.82] | +0.0095 [+0.0074, +0.0119] | −0.0058 [−0.0094, −0.0029] | −0.61 [−1.39, +0.22] | −0.0015 [−0.0030, +0.0002] |
| 无尾部损失（`no_tail`） | ISRRJ | +0.52 [−0.23, +1.27] | −0.0038 [−0.0055, −0.0022] | −0.0062 [−0.0099, −0.0032] | +0.48 [−0.17, +1.16] | −0.0004 [−0.0023, +0.0015] |
| 无辅助损失（`no_aux`） | ISRRJ | +1.83 [+0.49, +3.14] | −0.0007 [−0.0060, +0.0045] | +0.0012 [−0.0025, +0.0043] | +1.31 [+0.38, +2.27] | −0.0007 [−0.0025, +0.0010] |
| 留出 ISDRJ | ISDRJ | +3.98 [+2.97, +4.99] | +0.0191 [+0.0102, +0.0312] | +0.0223 [+0.0127, +0.0346] | +4.09 [+3.08, +5.06] | +0.0018 [−0.0018, +0.0054] |
| 留出 ISRRJ | ISRRJ | +6.08 [+4.42, +7.72] | +0.3031 [+0.2558, +0.3503] | +0.0074 [+0.0020, +0.0138] | +0.72 [+0.03, +1.47] | +0.0111 [+0.0058, +0.0176] |
| 留出 ISCRJ | ISCRJ | +0.98 [+0.02, +1.98] | +0.0277 [+0.0233, +0.0324] | +0.0014 [−0.0005, +0.0032] | −0.09 [−0.63, +0.39] | −0.0022 [−0.0050, +0.0002] |

### 4.6 无干扰保持、多随机种子稳定性与前向耗时

**无干扰保持。** DEV256 上纯噪声 $E_\epsilon$ 为 **$2.12\times 10^{-6}$**（帧虚警 **0.39%**）；主表合并 $E_0$ 在极端/普通组仅为 **$2.23\times 10^{-6}$ / $2.22\times 10^{-5}$**，但在正 SNR（$>0\text{ dB}$）升至 **0.12847**。强目标匹配抬高 $\rho_k$ 与阶段二 $\operatorname{span}(\mathbf B)$ 外改动均可能促成，该汇总未分离二者贡献，表明纯噪声测试不足以代表高 SNR 干净目标透明性。

**多 seed 稳定性与续训。** 全部 8 个 512 轮实例在 DEV256 上离散度小：$P_D$ **87.63%（SD 0.43 pp**，87.11%–88.28%），FA **5.79%（SD 0.57 pp**，5.08%–6.77%），SJRIF **11.14 dB（SD 0.04 dB）**，$E_U$ **0.04226（SD 0.00210）**，$D_S$ **0.05714（SD 0.00379）**。由 256 续训至 512 轮使 $E_U$（`−0.00015`）与 $D_S$（`−0.00041`）微降，而平均 $P_D$ 仅变 **+0.049 pp**（`[0.000, +0.114]`，下限为零）、FA 变 **+0.016 pp**（`[−0.049, +0.081]`），均含零；加倍轮次未带来等比例检测增益。（历史对照 `seed 67 / 256` 主表 `88.12% / 7.56%`、$E_0=0.01373$，seed 与轮次均不同。）

**同卡前向耗时。** 表 7 在服务器 B 单张 RTX 5060 Ti 上随机测 5 轮（每轮 5 预热 + 40 计时，取各轮中位数的中位数）。Hybrid 参数略少于 `U-Net-Tail`，但受 FFT 模板与 fp64 求解影响，8 脉冲耗时更高（`28.47` vs `2.42 ms`）。对比大 **~192×** 的 `CVED-Net`，Hybrid 在 8 脉冲快 **2.18×**，64 脉冲快 **8.65×**（`45.05` vs `389.45 ms`，均摊 **0.70** vs `6.09 ms/脉冲`）。均摊值表征批吞吐而非单次调用延迟（`27.09 ms`）；计时不含后级雷达处理。

**表 7. 服务器 B 单张 RTX 5060 Ti 恢复前向中位耗时（ms；末列为 64 批均摊）**

| 模型 | 有效实参数 | 1 脉冲 | 8 脉冲 | 64 脉冲 | 每脉冲（64 批均摊） |
| --- | :---: | :---: | :---: | :---: | :---: |
| **ReCoVP-Hybrid** | **57,525** | 27.09 | 28.47 | 45.05 | 0.70 |
| U-Net-Tail | 59,714 | **2.28** | **2.42** | **5.12** | **0.08** |
| CVED-Net[11] | 11.02 M | 64.66 | 62.06 | 389.45 | 6.09 |

## 5 讨论与结论

围绕同噪声参考下的选择性波形恢复，ReCoVP-Hybrid 将匹配引导证据门控变量投影（严格收缩、自适应字典能量界、双精度闭式解）与双路无偏置复值等变残差精修有机耦合。主要结论有三：

1. **物理投影主导虚警抑制。** 同噪声监督与相近参数下，Hybrid 名义受扰帧虚警显著低于 `U-Net` 与 `U-Net-Tail`（`7.48%` vs `13.79% / 12.77%`，普通与极端组近腰斩），独立校准全档检测高 `4.36`–`12.60 pp`（2% 档虚警 CI 跨零）；去掉第一阶段（`refiner_only`）致普通组虚警激增 `+20.83 pp`。
2. **两阶段分工解耦形状与增益。** 四状态正交分解显示第二阶段削减正交形状误差 `68.8%`（总 $D_S$ 降 `63.5%`）且仅伴轻度增益偏移；DEV256 异质性（$D_S$ 均值降、中位数微升）表明平均改善主要源于挽救重度畸变回波。
3. **选择性恢复需多维并列评价。** 应分列极端/普通/正 SNR 分层、并列目标增量分解与无干扰改动，同时报告校准目标与实测整帧虚警率。

**局限与展望。** 当前结果基于单目标仿真、单一预选实例与 256 轮配对消融；互不相交校准可防同场景过拟合，但不能替代外场实测。后续将推进：（i）面向极窄切片（$<0.3\ \mu\text{s}$）的自适应原子预算 $K$；（ii）在证据门控中引入脉宽/边缘特征以压低正 SNR 干净目标 $E_0$；（iii）GPU 算子融合与混合精度迭代精化以降低小批量延迟；（iv）拓展至多目标混叠、非 LFM 波形与实测雷达回波。

## 补充材料与声明

**补充材料。** 归档 `Online_Resource_1.md` 及 CSV 提供 145 格六方法主表、150 格密集网格、55/1,450 格宽度扫描、48 格受控网格、独立校准工作点/CI、专题相参、8 种子记录、576 项消融/留一 CI 与完整耗时轮次；随稿附 `source_data/figure9_paired.csv`（图 9 源表）与 `REFERENCE_CHECK.md`（24 条引文核验）。

**声明。** 拟用署名、单位、CRediT 分工、资助、致谢、利益冲突及按期刊政策披露的生成式工具说明均待全体作者投稿前核定；作者对科学内容与数据真实性负全责。随稿提供汇总数值表，原始仿真数据与冻结权重（`seed 97 / epoch 512`，SHA-256: `432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed`）可向通信作者合理申请获取。

## 参考文献

[1] Wang X, Liu J, Zhang W, Fu Q, Liu Z, Xie X (2007) Mathematic principles of interrupted-sampling repeater jamming (ISRJ). Science in China Series F: Information Sciences 50(1):113–123. <https://doi.org/10.1007/s11432-007-2017-y>

[2] Zhang Y, Jiu B, Peng X, Liu H, Jiang W (2022) A new scheme of target detection for pulse Doppler radar in interrupted sampling repeater jamming environment. IET Radar, Sonar & Navigation 16(11):1836–1850. <https://doi.org/10.1049/rsn2.12300>

[3] Guo T, Zhan H, Su X, Wang T (2023) Anti-interrupted sampling repeater jamming method for random pulse repetition interval and intra-pulse frequency agile radar. IET Radar, Sonar & Navigation 17(12):1796–1811. <https://doi.org/10.1049/rsn2.12465>

[4] Chen J, Wu W, Xu S, Chen Z, Zou J (2019) Band pass filter design against interrupted-sampling repeater jamming based on time-frequency analysis. IET Radar, Sonar & Navigation 13(10):1646–1654. <https://doi.org/10.1049/iet-rsn.2018.5658>

[5] Zhou C, Liu Q, Hu C (2019) Time-frequency analysis techniques for recognition and suppression of interrupted sampling repeater jamming. Journal of Radars 8(1):100–106. <https://radars.ac.cn/cn/article/doi/10.12000/JR18080>

[6] Liu Z, Liang W, Fu N, Qiao L, Zhang J (2025) Interrupted sampling repeater jamming suppression based on Gaussian mixture model and sparse reconstruction. Digital Signal Processing 161:105132. <https://doi.org/10.1016/j.dsp.2025.105132>

[7] Su H, Bao Q, Pan J, Guo F, Hu W (2024) Waveform domain adaptive matched filtering for suppressing interrupted sampling repeater jamming. IEEE Transactions on Aerospace and Electronic Systems 60(6):9247–9260. <https://doi.org/10.1109/TAES.2024.3439493>

[8] He X, Liao K, Peng S, Tian Z, Huang J (2022) Interrupted-Sampling Repeater Jamming-Suppression Method Based on a Multi-Stages Multi-Domains Joint Anti-Jamming Depth Network. Remote Sensing 14(14):3445. <https://doi.org/10.3390/rs14143445>

[9] Wang H, Chen B, Ye Q, Huang F (2024) MREDNet: A Multi-Residual Encoder-Decoder Network for recovering LFM interfered by intra-pulse retransmission interferences. Signal Processing 217:109329. <https://doi.org/10.1016/j.sigpro.2023.109329>

[10] Wang Y, Li Y, Zhou Z, Yu G, Li Y (2024) An Attention-Guided Complex-Valued Transformer for Intra-Pulse Retransmission Interference Suppression. Remote Sensing 16(11):1989. <https://doi.org/10.3390/rs16111989>

[11] Dai G, Yang X, Huan S, Chen Z, Peng C, Xu Y (2025) End-to-End Interrupted Sampling Repeater Jamming Countermeasure Network Under Low Signal-to-Noise Ratio. Sensors 25(13):3925. <https://doi.org/10.3390/s25133925>

[12] Huang Q, Zhang L (2026) Interrupted Sampling Repeater Jamming Suppression Using Complex-Valued FISTA-Net. IEEE Transactions on Aerospace and Electronic Systems 62:3270–3286. <https://doi.org/10.1109/TAES.2025.3646182>

[13] Wei S, Han H, Zhang H, Wei S, Zhou Y, Zhang L (2026) Interrupted Sampling Repeater Jamming Suppression for Wideband Radar With MCA-ADMM-Net. IEEE Transactions on Neural Networks and Learning Systems pp 1–15. <https://doi.org/10.1109/TNNLS.2026.3736439>, Early Access

[14] Chen Lei, Wang Ke, Pan Xiaoyi, Gu Zhaoyu, Xiao Shunping (2026) Interrupted sampling repeater jamming suppression based on point-wise temporal classification and sparse signal reconstruction. IET Radar, Sonar & Navigation 20(1):e70251. <https://doi.org/10.1049/rsn2.70251>

[15] Liu M, Gao X, Qiu X, Zhao Y (2026) Structure-informed deep filtering for radar HRRP ISRJ mitigation. IEEE Signal Processing Letters 33:3601–3605. <https://doi.org/10.1109/LSP.2026.3726844>

[16] Golub GH, Pereyra V (1973) The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. SIAM Journal on Numerical Analysis 10(2):413–432. <https://doi.org/10.1137/0710036>

[17] Kovács P, Bognár G, Huber C, Huemer M (2022) VPNET: Variable projection networks. International Journal of Neural Systems 32(1):2150054. <https://doi.org/10.1142/S0129065721500544>

[18] Meng Y, Yu L, Wei Y (2024) Interrupted sampling repeater jamming suppression based on multiple extended complex-valued convolutional auto-encoders. IET Radar, Sonar & Navigation 18(8):1274–1290. <https://doi.org/10.1049/rsn2.12568>

[19] Ronneberger O, Fischer P, Brox T (2015) U-Net: Convolutional Networks for Biomedical Image Segmentation. In: Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015. Lecture Notes in Computer Science, vol 9351, pp 234–241. <https://doi.org/10.1007/978-3-319-24574-4_28>

[20] Wu Y, He K (2018) Group Normalization. In: Computer Vision – ECCV 2018. Lecture Notes in Computer Science, vol 11217, pp 3–19. <https://doi.org/10.1007/978-3-030-01261-8_1>

[21] Trabelsi C, Bilaniuk O, Zhang Y, Serdyuk D, Subramanian S, Santos JF, Mehri S, Rostamzadeh N, Bengio Y, Pal CJ (2018) Deep complex networks. In: Proceedings of the 6th International Conference on Learning Representations. <https://openreview.net/forum?id=H1T2hmZAb>

[22] Kingma DP, Ba J (2015) Adam: A Method for Stochastic Optimization. In: Proceedings of the 3rd International Conference on Learning Representations. <https://arxiv.org/abs/1412.6980>

[23] Gandhi PP, Kassam SA (1988) Analysis of CFAR processors in nonhomogeneous background. IEEE Transactions on Aerospace and Electronic Systems 24(4):427–445. <https://doi.org/10.1109/7.7185>

[24] Efron B (1979) Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics 7(1):1–26. <https://doi.org/10.1214/aos/1176344552>
