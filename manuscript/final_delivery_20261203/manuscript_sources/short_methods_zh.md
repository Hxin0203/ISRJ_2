## 2 信号模型与目标保真

### 2.1 LFM 回波、转发干扰与共享背景

设基带发射信号为线性调频脉冲。本文固定相参脉冲数 $P=8$、单脉冲复采样点数 $N=1800$，发射模板占 600 点，脉压时将 FFT 零填充到 $N_{\mathrm{fft}}=4096$ 点。

<a id="E001"></a>

$$
p(t)=\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp(\mathrm j\pi\mu t^2),\qquad \mu=\frac{B}{T_p}. \tag{1}
$$

其中 $T_p$ 和 $B$ 分别为脉宽和带宽。窄带单目标条件下，第 $m$ 个脉冲的回波写为

<a id="E002"></a>

$$
s_m(t)=a\,p(t-\tau)\exp\{\mathrm j2\pi f_D(t+mT_r)\},\qquad m=0,\ldots,P-1. \tag{2}
$$

这里 $a$、$\tau$ 和 $f_D$ 分别表示复幅度、时延和多普勒频率，$T_r$ 为脉冲重复间隔。第 $m$ 个脉冲中，采样片段 $\ell$ 的转发集合记为 $\mathcal R_{m\ell}$，其副本数为 $M_{m\ell}=|\mathcal R_{m\ell}|$。直接转发、重复转发和循环转发的区别由转发集合及各副本时延决定。接收端的干扰可以表示为

<a id="E003"></a>

$$
j_m(t)=\sum_{\ell}\sum_{r\in\mathcal R_{m\ell}}\beta_{m\ell r}\,
w_{m\ell}(t-d_{m\ell r})\,p(t-d_{m\ell r}-\tau_J)\,
\exp\{\mathrm j2\pi\nu_{m\ell r}t\}. \tag{3}
$$

$w_{m\ell}$ 为局部采样窗，$d_{m\ell r}$、$\beta_{m\ell r}$ 和 $\nu_{m\ell r}$ 分别为转发时延、复增益和附加频偏。该式将一个转发片段写成局部窗与时延 LFM 的乘积，构成后续结构化字典的依据。

将 $P$ 个脉冲组织为复数矩阵 $S,J,\epsilon\in\mathbb C^{P\times N}$。对同一物理场景，$a,b\in\{0,1\}$ 分别指示目标和干扰是否存在，观测 $Y_{ab}$ 与保留同次接收噪声的参考 $U_a$ 为

<a id="E004"></a>

$$
Y_{ab}=aS+bJ+\epsilon,\qquad U_a=aS+\epsilon. \tag{4}
$$

因此四种状态为

<a id="E005"></a>

$$
Y_{00}=\epsilon,\quad Y_{10}=S+\epsilon,\quad
Y_{01}=J+\epsilon,\quad Y_{11}=S+J+\epsilon. \tag{5}
$$

横向比较共享干扰和噪声、只改变目标；纵向比较共享目标和噪声、只改变干扰。本文以 $U_a$ 为恢复参考，要求处理器去除干扰，同时保留实际噪声实现。

![图 1　同一物理场景的四种共享背景状态。](figures/Fig1.png)

### 2.2 目标增量及其正交分解

令处理器映射为 $F$。对同一干扰与噪声背景，目标引起的有限增量为

<a id="E006"></a>

$$
\Delta=F(Y_{11})-F(Y_{01}). \tag{6}
$$

在 $\|S\|_F>0$ 时，将该增量投影到目标方向，定义复增益 $g$ 与正交残差 $Q$

<a id="E007"></a>

$$
g=\frac{\langle S,\Delta\rangle}{\|S\|_F^2},\qquad Q=\Delta-gS,\qquad \langle S,Q\rangle=0. \tag{7}
$$

复数 $g$ 同时刻画目标增量的公共幅度与相位变化，$Q$ 则刻画不能由单一复增益解释的形状变化。由正交性，目标增量损伤可以严格分解为

<a id="E008"></a>

$$
D_S=\frac{\|\Delta-S\|_F^2}{\|S\|_F^2}
=|g-1|^2+\frac{\|Q\|_F^2}{\|S\|_F^2}. \tag{8}
$$

该恒等式使增益偏差与形状误差分别可测。非线性处理器的 $\Delta$ 依赖背景，因此结果解释限定于本文登记的场景分布。

### 2.3 恢复误差、背景改动与检测指标

整段恢复误差以含噪参考能量归一化。无干扰状态的合并误差与纯噪声误差分别定义为

<a id="E009"></a>

$$
E_U=\frac{\|F(Y_{11})-U_1\|_F^2}{\|U_1\|_F^2},\qquad
E_0=\frac{\|F(Y_{00})-U_0\|_F^2+\|F(Y_{10})-U_1\|_F^2}{\|U_0\|_F^2+\|U_1\|_F^2},\qquad
E_\epsilon=\frac{\|F(Y_{00})-\epsilon\|_F^2}{\|\epsilon\|_F^2}. \tag{9}
$$

其中 $E_U$ 对应此前稿件的 $e_U$，$D_S$ 对应 $e_S$。检测概率 $P_D$ 与受扰无目标帧中至少出现一次虚警的实测比例同时报告。SJRIF 表示处理前后信干比改善量，按记录先在 dB 域计算再汇总。

## 3 ReCoVP-Hybrid 的结构与训练

### 3.1 正则化变量投影

网络逐脉冲处理长度为 $N$ 的复数观测。以 RMS 尺度进行归一化，并从局部能量、LFM 匹配幅值和相邻样点相位差构造相位不变特征

<a id="E010"></a>

$$
r=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad
x_n=\frac{y_n}{r},\qquad
\phi_n=[\,|x_n|,\ a_n,\ \operatorname{Re}\ell_n,\ \operatorname{Im}\ell_n\,]^\top,\quad
\ell_n=x_nx_{n-1}^{*}. \tag{10}
$$

$a_n$ 为观测与已知 LFM 模板的相关幅值。匹配滤波的局部峰给出候选时延，网络再为每个候选估计局部窗 $m_k$。设 $t_k$ 是对应的时延 LFM 模板，$K=16$，字典列为归一化开窗原子

<a id="E011"></a>

$$
b_k=\frac{m_k\odot t_k}{\|m_k\odot t_k\|_2+10^{-12}},\qquad
B=[b_1,\ldots,b_K]\in\mathbb C^{N\times K}. \tag{11}
$$

模型依据每个候选的匹配证据调节正则矩阵 $\Lambda\succ0$，然后解析求取复系数

<a id="E012"></a>

$$
\widehat c=\arg\min_{c\in\mathbb C^K}
\left(\|x-Bc\|_2^2+c^H\Lambda c\right)
=(B^HB+\Lambda)^{-1}B^Hx. \tag{12}
$$

结构化估计的干扰分量和初步恢复为

<a id="E013"></a>

$$
\widehat j_1=rB\widehat c,\qquad \widehat u_1=y-\widehat j_1
=(I-H_B)y,\qquad
H_B=B(B^HB+\Lambda)^{-1}B^H. \tag{13}
$$

![图 2　ReCoVP-Hybrid 的结构化估计、复值精修与恢复输出。](figures/Fig2.png)

正定正则保证系数子问题有唯一解。对给定的 $B$ 和 $\Lambda$，$H_B$ 是值域位于字典列空间内的 Hermitian 半正定收缩算子。因候选时延和窗形由观测自适应确定，该固定表示性质本身不推出不同输入之间的全局收缩。

### 3.2 复值残差精修

第二阶段同时读取初步恢复和第一阶段移除分量。无偏置复值卷积与相位不变实门生成校正提案，脉冲级门 $\alpha\in(0,1)$ 控制实际采用幅度

<a id="E014"></a>

$$
\delta_2=r\alpha\,\widetilde\delta_\theta(\widehat u_1/r,\widehat j_1/r),\qquad
\widehat u=\widehat u_1-\delta_2. \tag{14}
$$

令单脉冲含噪参考为 $u$，干扰为 $j$，并写 $y=u+j$。固定第一阶段表示时，其恢复误差恒等于

<a id="E015"></a>

$$
\widehat u_1-u=(I-H_B)j-H_Bu. \tag{15}
$$

第一项表示正则收缩和字典不足留下的干扰，第二项表示估计时从参考中误删的目标或噪声。精修能否降低总误差取决于提案与初始误差的内积

<a id="E016"></a>

$$
\|\widehat u-u\|_2^2-\|\widehat u_1-u\|_2^2
=\|\delta_2\|_2^2-2\operatorname{Re}\langle\widehat u_1-u,\delta_2\rangle. \tag{16}
$$

因此，残差网络的存在不构成误差必然下降的保证。结构中的幅度归一化、相位不变候选特征、无偏置复卷积和实值门共同支持复数缩放等变性

<a id="E017"></a>

$$
F(cY)=cF(Y),\qquad c\in\mathbb C, \tag{17}
$$

该性质按模型确定的候选及其并列处理规则成立。

### 3.3 四状态联合目标

令 $C(Y)=Y-F(Y)$ 为估计干扰，$J^\star_{ab}=bJ$ 为监督目标，$\mathcal H$ 为已知 LFM 脉压算子。四状态波形误差与脉压误差分别为

<a id="E018"></a>

$$
\mathcal L_{\mathrm{wav}}(C)=
\left\langle\frac{\|C(Y_{ab})-J^\star_{ab}\|_F^2}{\max(\|U_a\|_F^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=
\left\langle\frac{\|\mathcal H[C(Y_{ab})-J^\star_{ab}]\|_F^2}{\max(\|\mathcal H U_a\|_F^2,10^{-12})}\right\rangle. \tag{18}
$$

共享背景中的目标增量损失直接约束处理器对目标加入前后的修正差

<a id="E019"></a>

$$
\mathcal L_{\mathrm{tar}}(C)=
\left\langle\frac{\|C(Y_{11})-C(Y_{01})\|_F^2}{\max(\|S\|_F^2,10^{-12})}\right\rangle. \tag{19}
$$

尾峰项只惩罚无目标受扰状态经脉压和 $P$ 点慢时间 FFT 后超过参考水平 $q_0$ 的前八个残余峰。这里 $q_0=10\log_{10}\gamma$，$\gamma=N_r(p_0^{-1/N_r}-1)$，$N_r=436$，$p_0=10^{-6}$。

<a id="E020"></a>

$$
\mathcal L_{\mathrm{tail}}(C)=
\frac{1}{q_0}\left\langle
\left[3\log\{1+\exp((q_l-q_0)/3)\}-3\log2\right]_+
\right\rangle_{l=1,\ldots,8}. \tag{20}
$$

四类目标以预设权重组合，最终输出与第一阶段输出都接受监督

<a id="E021"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=
\mathcal L_{\mathrm{wav}}+0.1\mathcal L_{\mathrm{pc}}
+\mathcal L_{\mathrm{tar}}+0.05\mathcal L_{\mathrm{tail}},\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})
+0.25\mathcal L_{\mathrm{stage}}(C_1). \tag{21}
$$

训练比较按完整的 256 轮检查点报告。阶段输出差异从同一权重实例读取，结构消融则通过独立重训评估。
