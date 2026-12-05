# 同噪声参考下的间歇采样转发干扰波形恢复：正则化变量投影与复值残差精修

Xin Huang<sup>1</sup>，Houhong Xiang<sup>1,*</sup>，Bilei Zhou<sup>2</sup>，Xiaolu Zeng<sup>3</sup>

<sup>1</sup> 合肥工业大学计算机与信息学院，合肥 230601，中国

<sup>2</sup> 空军预警学院，武汉 430019，中国

<sup>3</sup> 北京理工大学信息与电子学院，北京 100081，中国

通信作者为 Houhong Xiang（hhxiang@hfut.edu.cn）。署名及作者信息待全体作者核定。

## 摘要

目标回波和间歇采样转发干扰含有相同的局部调频结构。移除与发射模板匹配的成分时，接收端也可能改变目标的幅度和相位。本文研究脉压前的选择性波形恢复，以保留本次接收噪声的无干扰观测为参考。所提模型 ReCoVP-Hybrid 将第一阶段的修正限制在由发射模板和观测共同确定的局部字典内，用正则化变量投影求解复系数。第二阶段以初步恢复波形和已移除分量为输入，通过相位等变的复值网络估计剩余修正。为检验两阶段对目标的影响，在同一干扰和噪声背景中加入目标，将由此产生的输出变化分解为公共复增益与正交形状两部分。在单目标仿真中，精修主要降低了形状误差，同时增加了公共复增益偏差。在共同名义检测门限下，该模型与参数量相近的卷积基线检出率相近，受扰无目标帧的虚警较少。按方法分别校准门限后，模型相对这两种卷积基线仍有检测优势，实际虚警差随工作点而变化。在普通信噪比组中接近饱和的检测率未延续到极低信噪比组。结果表明，评价波形恢复应同时考察目标增量、无干扰输入的改动以及接收机实际达到的检测工作点。

**关键词** 间歇采样转发干扰，选择性波形恢复，变量投影，复值网络，目标增量，帧虚警率

## 1 引言

脉冲压缩把与发射波形匹配的能量集中到距离峰。真实回波获得处理增益的同时，截取并转发的脉冲片段也可能产生显著响应[1,2]。目标与干扰在时间上重叠时，删去一个强匹配分量，既可能清除了干扰，也可能削弱了目标。只有明确希望保留哪一条波形，才能区分这两种结果。

一条研究路线从发射端改变波形或脉冲时序[3]。发射模板固定时，接收端可利用时频局部性[4,5]、稀疏重构[6]或波形域自适应滤波[7]估计干扰。学习方法从多域级联与残差编码解码发展到复值注意力[8,9,10]。Dai 等的 CVED-Net 以无噪回波为参考，同时监督时域和脉压域输出[11]。如果后续检测门限原本依据接收噪声设定，去噪既可能有利于回波估计，也会改变检测器所见的背景。

另一条路线把求解过程嵌入网络。复值稀疏展开和宽带波形成分分离[12,13]、逐点分类后重构[14]、距离像结构滤波[15]分别约束不同的表示。对于脉压前的复波形，仍需分别回答三个问题：无干扰时处理器改动了什么，加入一个弱目标时它保留了什么，以及恢复误差的变化如何反映在检测与虚警上。单个平均误差同时混合了这些效应。

本文用同一次噪声实现定义参考，让第一阶段通过变量投影[16,17]在局部模板字典中求解修正量，再由复值网络估计字典模型遗漏的部分。两阶段之间有一个可直接读取的中间输出，因而可以在同一组权重上测量精修如何分配形状误差与增益误差。下面先定义观测和配对目标增量，再说明两阶段的数学约束，最后在共同名义门限与独立校准门限下检验这些约束的实际后果。

## 2 观测、参考与评价量

### 2.1 接收波形及其频谱表示

设 $p(t)$ 为已知发射模板，$T_p$ 和 $B$ 分别为脉宽和带宽，线性调频斜率为 $\mu=B/T_p$。在单运动目标假设下，$a_0$、$\tau_0$、$f_d$ 分别为复幅度、往返时延和组内多普勒，$T_r$ 为脉冲重复间隔。第 $m$ 个脉冲的接收信号为

<a id="E001"></a>

$$
y_m(t)=s_m(t)+j_m(t)+\epsilon_m(t),\qquad s_m(t)=a_0p(t-\tau_0)\exp\{j2\pi f_d(mT_r+t)\}. \tag{1}
$$

$j_m$ 表示干扰，$\epsilon_m$ 表示接收噪声。直接转发、重复转发和循环转发分别作为 ISDRJ、ISRRJ、ISCRJ 三类观测。三类场景采用相同的目标和噪声定义。按每脉冲 $N$ 点采样，对有限记录作零填充。若 $J_m[\ell]$、$P[\ell]$ 分别为该记录中干扰分量和模板的离散傅里叶系数，脉压后由干扰贡献的相关响应为

<a id="E002"></a>

$$
J_m[\ell]=\sum_{n=0}^{N-1}j_m[n]\exp(-j2\pi n\ell/L),\qquad r_{jp,m}[k]=\frac1L\sum_{\ell=0}^{L-1}J_m[\ell]P[\ell]^*\exp(j2\pi k\ell/L). \tag{2}
$$

式（2）由有限记录的傅里叶展开和相关定理得到，$L$ 为满足线性相关的变换长度。各频率分量按复相位相加，因此能量相近的两个残余可以产生不同的相关峰。为建立接收端模型，在每个观测上选定一个局部模板字典 $\mathbf B_m$，则有下述不依赖干扰类别的分解：

<a id="E003"></a>

$$
\mathbf j_m=\mathbf B_m\mathbf c_m^\star+\mathbf j_{\perp,m},\qquad \mathbf B_m^H\mathbf j_{\perp,m}=\mathbf0. \tag{3}
$$

$\mathbf c_m^\star$ 取任一最小二乘表示。正交余量量化当前字典不能表示的分量。模型从接收观测估计字典，类别标签仅供分层评价。图 1 表示同一物理场景内如何改变目标或干扰的有无。

![图 1](figures/Fig1_observations_zh.png)

**图 1.** 同一父场景的观测设计。横向比较给出同一背景中加入目标的响应，纵向比较给出同一目标状态下加入干扰的响应。三类场景采用相同的四状态配对。

### 2.2 同噪声参考的估计含义

令 $\mathbf y=\mathbf u+\mathbf j$，其中 $\mathbf u=\mathbf s+\boldsymbol\epsilon$ 保留同一次采样的噪声。恢复器为 $F$，修正量为 $C(\mathbf y)=\mathbf y-F(\mathbf y)$。在已知仿真支撑时，用 $\Pi_0$ 投影至无干扰样点，$\Pi_1=\mathbf I-\Pi_0$。由 $\Pi_0\mathbf j=0$ 与两个支撑正交可得

<a id="E004"></a>

$$
F(\mathbf y)-\mathbf u=\mathbf j-C(\mathbf y),\qquad \|F(\mathbf y)-\mathbf u\|^2=\|\Pi_0 C(\mathbf y)\|^2+\|\Pi_1[\mathbf j-C(\mathbf y)]\|^2. \tag{4}
$$

对具有有限二阶矩的随机观测，在未加权平方损失下，条件期望使恢复风险最小。由于给定 $\mathbf Y$ 后它已是常量，有

<a id="E005"></a>

$$
F_{\rm MMSE}(\mathbf y)=\mathbb E[\mathbf U\mid\mathbf Y=\mathbf y] =\mathbf y-\mathbb E[\mathbf J\mid\mathbf Y=\mathbf y]. \tag{5}
$$

这一恒等式界定了监督参考的含义。在无干扰样点，理想参考等于输入。实际训练还含样本相关的归一化与附加损失，式（5）不保证最终网络达到该条件均值，也不保证接收噪声的分布经处理后不变。

### 2.3 四状态差分与目标保真

将同组脉冲按行叠为矩阵，用 $a,b\in\{0,1\}$ 标记目标和干扰是否存在。四种观测共享目标波形、干扰及噪声的同一组实现。

<a id="E006"></a>

$$
\mathbf Y_{ab}=a\mathbf S+b\mathbf J+\mathbf E,\qquad \mathbf U_{ab}=a\mathbf S+\mathbf E,\qquad a,b\in\{0,1\}. \tag{6}
$$

处理器分别作用于每种状态，记 $\widehat{\mathbf U}_{ab}=F(\mathbf Y_{ab})$。受扰背景上的目标增量 $\mathbf D$ 可由两个输出直接相减得到。取 $\mathbf U=\mathbf S+\mathbf E$，则目标增量误差与背景误差满足

<a id="E007"></a>

$$
\begin{gathered}
\mathbf D=\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01},\qquad \mathbf D-\mathbf S=-[C(\mathbf Y_{11})-C(\mathbf Y_{01})],\\
\widehat{\mathbf U}_{11}-\mathbf U=(\widehat{\mathbf U}_{01}-\mathbf E)+(\mathbf D-\mathbf S).
\end{gathered} \tag{7}
$$

记背景误差 $\mathbf A_0=\widehat{\mathbf U}_{01}-\mathbf E$，增量误差 $\mathbf H_0=\mathbf D-\mathbf S$。整体误差平方除两个平方范数外，还含 $2\operatorname{Re}\langle\mathbf A_0,\mathbf H_0\rangle$。单凭整体误差下降不能判断目标增量是否改善。对 $\mathbf S\ne0$，用 Frobenius 内积 $\langle A,B\rangle=\operatorname{tr}(A^HB)$ 定义 $g=\langle\mathbf S,\mathbf D\rangle/\|\mathbf S\|_F^2$，$\mathbf Q=\mathbf D-g\mathbf S$。正交性给出

<a id="E008"></a>

$$
D_S=\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2} =|g-1|^2+\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2},\qquad |g-1|^2=(|g|-1)^2+2|g|(1-\cos\arg g). \tag{8}
$$

第一项度量公共复增益，第二项度量任何单一复增益都不能解释的形状失真。在 $g=0$ 时按连续性取值。另报含目标受扰波形误差 $E_U$、两个无干扰状态的合并改动 $E_0$ 及纯噪声改动 $E_\epsilon$：

<a id="E009"></a>

$$
\begin{gathered}
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\|\mathbf U\|_F^2},\qquad E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\|\mathbf E\|_F^2},\\
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2} {\|\mathbf E\|_F^2+\|\mathbf U\|_F^2}.
\end{gathered} \tag{9}
$$

数值计算对误差分母使用下限 $\varepsilon_0$。按 Meng 等的峰值对比口径[18]，令 $P_v[k]$ 为脉压后各脉冲的平均距离功率，$k_\star$ 为纯目标的峰值单元，$\mathcal I$ 为有效延迟单元。信干比改善因子（SJRIF）为

<a id="E010"></a>

$$
A(v)=\frac{P_v[k_\star]}{\max_{k\in\mathcal I,\;k\ne k_\star} P_v[k]},\qquad \mathrm{SJRIF}=10\log_{10}\frac{A(\widehat{\mathbf U}_{11})}{A(\mathbf Y_{11})}. \tag{10}
$$

非目标单元也可能包含主瓣肩部、旁瓣或噪声。因此，式（10）描述峰值对比度的变化，而是否检出目标和是否产生帧虚警需在后级另行测量。

## 3 正则化变量投影与复值残差精修

### 3.1 有限字典与第二次修正

式（3）的分解为两阶段结构提供了依据。与端到端卷积回归及固定步数的算法展开[12,13]相比，第一阶段只让网络估计定义表示所需的结构量，随后求解字典内的复系数。第二阶段允许修正离开这个列空间，其作用可以在同一组权重下与第一阶段直接比较。对单脉冲观测，

<a id="E011"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\quad \widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\quad \boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\quad \widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2 . \tag{11}
$$

$\widehat{\mathbf j}_1$ 是第一次移除的分量，$\widehat{\mathbf u}_1$ 是中间可观测输出，$\boldsymbol\delta_2$ 表示第二次修正。推理所需输入是接收波形和已知发射模板。模型框图见图 2。

### 3.2 不变特征、字典估计与变量投影

先对每个非零脉冲按均方根归一化，所有修正均在回到接收波形时再恢复量纲。对零脉冲约定 $r=1$、$\mathbf x=\mathbf0$。对非零输入有

<a id="E012"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_n |y_n|^2\right)^{1/2},\qquad \mathbf x=\mathbf y/r(\mathbf y). \tag{12}
$$

设 $\widetilde{\mathbf p}$ 为单位能量模板。模板相关幅值 $a_n$ 与相邻样点共轭积 $\ell_n$ 在公共相位旋转下保持不变，由此构造实值输入

<a id="E013"></a>

$$
a_n=|(\mathbf x\star\widetilde{\mathbf p})_n|,\quad \ell_n=x_nx_{n-1}^*,\quad \ell_0=0,\qquad \boldsymbol\phi_n=[\,|x_n|,\ a_n,\ \operatorname{Re}\ell_n,\ \operatorname{Im}\ell_n\,]^\top . \tag{13}
$$

采用带组归一化的实值 U-Net[19,20]生成共享表示 $\mathbf h$。$n_k$ 表示所选相关峰的位置，区别于幅值 $a_n$。候选描述符 $\widetilde{\mathbf h}_k$ 汇集局部特征、位置和组内统计量，给出有界时延修正

<a id="E014"></a>

$$
\tau_k=n_k+\Delta_\tau\tanh f_\tau(\widetilde{\mathbf h}_k). \tag{14}
$$

令 $\mathbf f$ 为按离散傅里叶变换顺序排列的频率向量，单位为周／采样点。令 $\mathcal T_N$ 取逆变换结果的前 $N$ 点，$\widetilde{\mathbf P}$ 为零填充模板的频谱，则候选模板为

<a id="E015"></a>

$$
\mathbf t_k=\mathcal T_N\mathcal F_{N_{\rm fft}}^{-1} \big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\big]. \tag{15}
$$

窗网络结合共享表示和候选模板相关的局部特征，输出实值窗 $\mathbf m_k$。各列按下式归一化，其范数至多为一。单个字典列不要求对应唯一的物理分量。

<a id="E016"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+\varepsilon_b}, \qquad \mathbf B=[\,\mathbf b_1,\ldots,\mathbf b_K\,],\qquad \|\mathbf b_k\|_2\le1. \tag{16}
$$

相关峰由观测选出，纯噪声也可能因选择极值而获得较大的匹配量。令 $\widehat\sigma^2$ 为归一化样点到稳健中心的距离平方中位数除以 $\ln 2$，$\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$ 为匹配证据，$v_k$ 为学习所得的调节量。模型使用严格正的对角权重

<a id="E017"></a>

$$
z_k=v_k+\kappa_r[\ln(1+\rho_0)-\ln(1+\rho_k)],\qquad \lambda_k=\lambda_0+\exp\!\big[z_{\max}\tanh(z_k/z_{\max})\big],\qquad \boldsymbol\Lambda=\operatorname{diag}(\lambda_k). \tag{17}
$$

固定 $v_k$ 时，$\lambda_k$ 随 $\rho_k$ 增大而减小。给定 $\mathbf B$ 与 $\boldsymbol\Lambda$ 后，变量投影对应于一个严格凸的复数二次子问题：

<a id="E018"></a>

$$
\begin{gathered}
\widehat{\mathbf c}=\arg\min_{\mathbf c}\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2 +\mathbf c^H\boldsymbol\Lambda\mathbf c\right) =(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\\
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\qquad \mathbf P=\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H .
\end{gathered} \tag{18}
$$

记 $\mathbf A=\mathbf B\boldsymbol\Lambda^{-1/2}$。由 $\mathbf A$ 的奇异值分解，$\mathbf P$ 的非零特征值为 $\gamma_k^2/(1+\gamma_k^2)$，其中 $\gamma_k$ 是 $\mathbf A$ 的非零奇异值。因此，固定表示的修正算子严格收缩，$\mathbf I-\mathbf P$ 非扩张。若白噪声与所选表示独立，给定该表示时，修正与输入的条件期望能量之比为 $\operatorname{tr}(\mathbf P^2)/N<K/N$。在独立指数能量的理想顺序统计近似下，选取最大项会使尺度变为 $K[1+\ln(N/K)]/N$。真实候选之间存在相关性，该近似仅提供参照。

当字典依赖观测时，仍有逐样本上界。记 $\lambda_{\min}=\min_k\lambda_k$。由 $\|\mathbf B\|_2^2\le K$、正则化逆矩阵的谱范数至多为 $1/\lambda_{\min}$，并代入 $\|\mathbf x\|_2^2=N$，得

<a id="E019"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2} \le \frac{K\widehat\sigma^2}{N\lambda_{\min}^2}\sum_{k=1}^K\rho_k . \tag{19}
$$

令 $\mathbf G=\mathbf B^H\mathbf B$。将式（3）代入第一次恢复误差，并分别对有目标、无目标的受扰输入重新估计 $\mathbf P_1,\mathbf P_0$，令 $\boldsymbol\eta_1=F_1(\mathbf y_{11})-F_1(\mathbf y_{01})-\mathbf s$ 表示初步恢复 $F_1$ 的目标增量误差，则

<a id="E020"></a>

$$
\begin{gathered}
\widehat{\mathbf u}_1-\mathbf u=\mathbf B(\mathbf G+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\mathbf c^\star +\mathbf j_\perp-\mathbf P(\mathbf s+\boldsymbol\epsilon),\\
\boldsymbol\eta_1=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}.
\end{gathered} \tag{20}
$$

上式区分系数收缩、字典外余量和原参考泄漏；下式中的第二项说明加入目标还会改变算子本身。强目标也可能与模板高度匹配，因而匹配证据本身不能保证目标受到保护。

### 3.3 复值精修与复数缩放等变性

复值精修器读取归一化后的初步恢复与已移除分量。复卷积按实部与虚部的双线性组合实现[21]，并由实值条件门调制。$\boldsymbol\psi$ 包含两路对数幅值、初步恢复的相邻共轭积以及两路交叉共轭积的实部和虚部。令 $\mathbf v$ 为卷积输出，$|\cdot|_{\varepsilon_v}$ 为经过平滑的幅值，有

<a id="E021"></a>

$$
\mathbf v=\mathbf W*\mathbf z,\qquad \mathbf g=\operatorname{sigmoid}\!\left(\operatorname{SiLU}\left(\mathcal K[\ln(|\mathbf v|_{\varepsilon_v}+\varepsilon_l),\boldsymbol\psi]\right)\right),\qquad \mathbf z^+=\mathbf g\odot\mathbf v . \tag{21}
$$

$\operatorname{SiLU}$ 的最小值约为 $-0.27846$，故这一特征门的取值落在 $[0.4308,1)$ 内。特征门自身不能接近零。另设脉冲标量门 $\alpha$，由描述符 $\widetilde{\mathbf h}_\alpha$ 调节整条修正提案的幅度：

<a id="E022"></a>

$$
\alpha=\operatorname{sigmoid} f_\alpha(\widetilde{\mathbf h}_\alpha),\qquad \boldsymbol\delta_2=r\alpha\widetilde{\boldsymbol\delta},\qquad F(c\mathbf y)=cF(\mathbf y). \tag{22}
$$

对 $c=|c|e^{j\varphi}\ne0$，归一化仅留下公共相位 $e^{j\varphi}$。实值窗、正则项和条件门不受其影响，系数求解、无偏置复卷积及线性重采样的输出均随该相位旋转。最后乘回 RMS 恢复 $|c|$。式（22）描述的是齐次归一化、精确算术及相同并列规则下的理想性质。精修可离开 $\operatorname{span}(\mathbf B)$，因此式（19）的界不延伸至最终输出。对给定字典，构造 Gram 矩阵和稠密求解的代价分别为 $O(NK^2)$ 与 $O(K^3)$，另有候选模板变换和卷积的代价。

### 3.4 同背景监督

每个状态应移除的分量是 $\mathbf j^\star_{ab}=b\mathbf j$，应保留的参考为 $\mathbf u_{ab}=a\mathbf s+\boldsymbol\epsilon$。令 $\mathcal H$ 为脉压算子，$\|z\|_w^2=\|z\|^2/\max(\|w\|^2,\varepsilon_L)$，角括号表示对相应记录与状态求平均。无目标受扰残余记为 $\mathbf e_{01}=\mathbf j-C(\mathbf y_{01})$。在其距离与多普勒功率图上，将有效区 $\mathcal I_{\rm val}$ 内较大的 $L_t$ 个单元对噪声参考的分贝比记为 $q_l$。以 $q_0$ 表示名义基准，$\tau_\ell$ 表示平滑尺度，则四个损失项为

<a id="E023"></a>

$$
\begin{gathered}
\mathcal L_{\rm wav}(C)=\big\langle\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_{\mathbf u_{ab}}^2\big\rangle,\quad \mathcal L_{\rm pc}(C)=\big\langle\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_{\mathcal H\mathbf u_{ab}}^2\big\rangle,\\
\mathcal L_{\rm tar}(C)=\big\langle\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_{\mathbf s}^2\big\rangle,\quad \mathcal L_{\rm tail}(C)=q_0^{-1}\big\langle[\,\tau_\ell\ln(1+e^{(q_l-q_0)/\tau_\ell})-\tau_\ell\ln2\,]_+\big\rangle_l .
\end{gathered} \tag{23}
$$

波形项与脉压项约束两种表示中的修正误差。目标项测量同一背景中加入目标后修正量的改动。尾部项仅对超过基准的强残余计入损失。对第一阶段和末阶段共用同一目标，权重固定：

<a id="E024"></a>

$$
\begin{gathered}
\mathcal L_{\rm stage}(C)=\mathcal L_{\rm wav}(C)+\omega_{\rm pc}\mathcal L_{\rm pc}(C) +\omega_{\rm tar}\mathcal L_{\rm tar}(C)+\omega_{\rm tail}\mathcal L_{\rm tail}(C),\\
\mathcal L=\mathcal L_{\rm stage}(C_{\rm final})+\omega_{\rm aux}\mathcal L_{\rm stage}(C_1).
\end{gathered} \tag{24}
$$

评价的核心在于，这个训练目标能否同时改善恢复与检测，以及付出的波形和计算代价。以下先固定模型与评价口径，再依次报告个例、跨工况对照和阶段证据。

## 4 实验与结果

### 4.1 数据、冻结实例与评价协议

用信噪比（SNR）、干信比（JSR）和干噪比（JNR）表征三种功率关系。表 1 给出仿真和抽样协议，表 2 给出模型与 Adam 优化配置[22]。同一物理场景的脉冲、强度变换和干扰类别相关，统计单位取物理父场景。在共同名义设置下使用二维单元平均恒虚警率检测（CA-CFAR）[23]。有目标帧在目标容许范围内命中即计一次检出。受扰无目标帧的有效区内有任一报警即计一次帧虚警。

**表 1. 观测、抽样与检测协议**

| 项目 | 设置与统计单位 |
| --- | --- |
| 单脉冲与组长 | 带宽 30 MHz，采样率 60 MHz，脉宽 10 μs，模板 600 点。每组 8 脉冲，每脉冲 1,800 点。 |
| 脉压读数 | 有效延迟 0–1,200 点。采样率为带宽的两倍，矩形包络的理想 sinc 近似给出相邻样点功率约 −3.92 dB。理想相参增益相对于单个输入噪声样点为 36.81 dB。 |
| 检测与分层 | 名义单元虚警 $p_0=10^{-6}$，436 个参考单元。极端 SNR 为 $[-30,-20)$ dB，普通为 $[-20,0]$ dB，正 SNR 单列。 |
| 开发与选择 | 256 个父场景。相同开发集用于八个训练实例的端点比较。 |
| 主网格与密集网格 | 每种机制分别有 145 和 150 个强度组合，分别复用 256 和 512 个父场景。三种机制等权。 |
| 宽度与受控专题 | 能量口径 55 格，支撑口径 1,450 格，各用 128 个父场景。波形专题为 4 组 × 16 个父场景，受控网格为 48 格 × 128 个父场景。 |
| 独立工作点 | 1,024 个父场景供校准，另 2,048 个供评价。帧虚警校准目标为 1%、2%、5%、10%。 |

**表 2. 冻结实例的结构与训练设置**

| 项目 | 设置 |
| --- | --- |
| 参数预算 | 第一阶段 28,948，第二阶段 28,577，合计 57,525。 |
| 共享编码器 | 三级实值 U-Net，通道 4 → 13 → 26 → 44，解码输出 13 通道。 |
| 候选与时延头 | 13 点池化，索引 $[2,N-3]$，最小间隔 6 点，$K=16$。时延头 59 → 64 → 1，细化范围 ±2 点，FFT 长度 4,096。 |
| 窗与字典 | 5、15、31 点滑动平均，窗网络 22 → 12 → 1，3 点平滑。峰归一化分母下限 0.05，列归一化加数 $\varepsilon_b=10^{-12}$。 |
| 证据正则 | 稳健中心迭代 3 次，正则头 61 → 16 → 1。$\kappa_r=2,\ \rho_0=8,\ z_{\max}=30,\ \lambda_0=10^{-4}$。当 $v_k=\rho_k=0$ 时，$\lambda_k\approx78.51$。 |
| 纯噪声参照 | 固定独立子空间的上限尺度 $K/N=0.89\%$。独立指数能量极值的近似尺度为 $5.09\%$。 |
| 复值精修 | 四级，通道 9/13/17/21，膨胀率 1/2/4。六路条件，脉冲门 20 → 4 → 1。幅值平方根内加 $10^{-14}$，对数内加 $10^{-3}$。 |
| 目标函数 | $(\omega_{\rm pc},\omega_{\rm tar},\omega_{\rm tail},\omega_{\rm aux})=(0.1,1,0.05,0.25)$。训练分母下限 $10^{-12}$，评价下限 $10^{-24}$。尾部取前 8 个单元，有效距离 $[36,1165)$，$\tau_\ell=3$ dB。 |
| 名义尾部基准 | $q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)],\quad N_r=436,\ p_0=10^{-6}$. |
| 优化与续训 | Adam，批量 32，每轮 48 次更新。首轮预热至 $10^{-3}$，余弦计划在第 128、256 轮分别达到 $2\times10^{-5}$、$2\times10^{-6}$，此后恒定至 512 轮，共 24,576 次更新。 |
| 实例 | 种子 17、29、41、53、67、79、97、109。主评价使用 seed 97／512 轮。 |

八个 512 轮实例在共同开发集上按预定规则筛选。按开发集 SNR 中位数分层并与三种机制交叉，在六组内对检测、帧虚警、SJRIF 和三类波形误差排序，保留平均名次较好的半数，再取最差组名次 bootstrap 第 95 百分位最小的实例。固定 seed 97 后统一评价。该开发集未覆盖极端 SNR，极端组的表现由专门网格给出。配对 bootstrap[24] 共同重采物理父场景。独立工作点的 95% 区间取自 4,000 次重采样，以固定权重和已拟合门限为条件，逐项报告。本文的“独立”指门限拟合与评价使用不同父场景。

![图 2](figures/Fig2_overview_zh.png)

**图 2.** ReCoVP-Hybrid 的变量投影与复值精修。图内 $T$ 对应正文的 $N$，$T\times16$ 是本实例的字典尺寸。“四级，见图 2”指图内复值 U-Net，对应第 3.3 节及表 2。顶部波形为结构示意。

### 4.2 单场景读数与跨脉冲保真

图 3 展示 SNR/JSR 为 0/20 dB 的重复转发场景。将 16 个场景按 SJRIF 升序排列后取第九个。距离由纯目标的脉压峰确定，另在输入的强非目标峰处读取多普勒响应。圆点对应八个原生频点，连续曲线来自同一有限记录的零填充插值。

![图 3](figures/Fig3.png)

**图 3.** 同一重复转发场景的脉压距离像与两处距离的多普勒响应。各面板内共享幅值参考。频谱上的圆点为原生频点，曲线为零填充插值。

四组专题各重复使用相同的 16 个父场景。SNR/JSR 依次为 0/20、0/35、−20/20 和 −30/35 dB 时，受扰输入到输出的脉间相位均方根误差（RMSE）的场景均值依次为 3.86°→2.61°、16.06°→5.48°、19.53°→19.48° 和 62.96°→62.89°。在 0/35 dB 工况下，多普勒峰频绝对误差由 202.43 Hz 降至 61.54 Hz。在 −30/35 dB 工况下，输出误差为 3,630.57 Hz，同噪声无干扰参考本身为 3,647.36 Hz，而配对目标增量的误差为 8.65 Hz。末项回答加入目标后处理器保留了怎样的响应，单帧频率估计仍受背景主导。

### 4.3 强度与切片宽度

图 4 分别显示重复转发的完整强度范围和低 SNR 过渡区，重叠的格点在汇总时只计一次。对密集网格三种机制等权平均，极端与普通组的检测率分别为 37.29% 和 99.35%，实测帧虚警为 6.90% 和 7.95%。两组的检出差距远大于虚警差距。

![图 4](figures/Fig4.png)

**图 4.** 重复转发条件下的实测检测概率。全范围与低 SNR 过渡区使用同一色标，重叠格点代表相同观测。

图 5 使用固定能量口径的 55 格宽度试验。在 −20 dB SNR 下，宽度为 0.10 μs 时，检测率为 53.91%，实测帧虚警为 99.22%。宽度为 1.20 μs 时，两者分别为 95.31% 和 7.03%，SJRIF 从 5.01 dB 提高至 11.50 dB。同一 SNR 下 0.90 μs 的检出率为 96.09%，宽度效应并非单调。有限字典可能遗漏短时成分，但该扫描只改变宽度条件，没有独立辨识候选数的因果作用。

![图 5](figures/Fig5.png)

**图 5.** 能量口径宽度扫描中测得的检测概率与 SJRIF。每个格点复用同一批父场景。

### 4.4 同一名义门限与独立校准

表 3 比较相同 145 个强度组合下的六种方法。Max-TF 和 GMM-OMP 分别取时频滤波[4]与混合模型稀疏重构[6]为参照，U-Net-Tail 在与普通 U-Net 相同的架构上加入尾部损失。与普通 U-Net 相比，Hybrid 检测率增加 0.29 个百分点（配对 95% 区间 0.23 至 0.35），受扰帧虚警率降低 6.31 个百分点（差值区间 −7.32 至 −5.33）。与 U-Net-Tail 的虚警差为 −5.29 个百分点（−6.26 至 −4.34）。整体波形误差也较低，但在无干扰状态上 Hybrid 的总体改动略高。将 5% 校准目标的门限用于主网格后，应按表中的实测虚警重新解读检测差。

**表 3. 主网格六方法比较。两列工作点均为检测率 / 实测受扰帧虚警率（%）**

| 方法 | 共同名义 | 5% 校准 | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 88.13 / 7.48 | 88.01 / 7.03 | 6.50 | 0.13750 | 0.08459 | 0.04874 |
| U-Net | 87.84 / 13.79 | 84.79 / 5.07 | 6.25 | 0.16846 | 0.08702 | 0.04471 |
| U-Net-Tail | 87.84 / 12.77 | 84.98 / 4.52 | 6.30 | 0.16766 | 0.08865 | 0.04454 |
| Max-TF | 83.80 / 52.61 | 71.80 / 5.72 | 3.64 | 2.06898 | 8.95669 | 0.16992 |
| GMM-OMP | 65.91 / 99.77 | 43.67 / 5.11 | -2.10 | 2.06619 | 5.97705 | 0.97017 |
| CVED-Net | 66.19 / 82.23 | 60.03 / 5.40 | 1.63 | 2.07891 | 0.62481 | 0.79103 |

主表按 SNR 分层后（表 4），极端组中 Hybrid 与普通 U-Net 的虚警分别为 8.23% 和 16.34%，普通组分别为 8.14% 和 16.38%。极端组的 SJRIF 增加了 1.30 dB，但两种网络在该组的检测率都明显低于普通组。图 6–8 给出重复转发的逐格响应。在按 SNR 绘制的曲线上，虚警峰的位置随 JSR 改变，按同一支撑功率口径，SNR 与 JSR 的分贝值之和为 JNR。图形提示背景强度值得区分，但未单独确定峰值的成因。Hybrid、U-Net、U-Net-Tail 在该机制各自的最大帧虚警率为 19.53%、42.19%、41.02%。按格计算，Hybrid 相对普通 U-Net 的低／平／高虚警格数为 92／21／32，相对 U-Net-Tail 为 112／16／17。

**表 4. 共同名义门限下的 SNR 分层。三个方法列为检测率 / 实测受扰帧虚警率（%），后两列仅列 Hybrid**

| SNR | Hybrid | U-Net | U-Net-Tail | SJRIF (dB) | $E_0$ |
| --- | --- | --- | --- | --- | --- |
| 极端 | 32.14 / 8.23 | 30.62 / 16.34 | 30.63 / 15.31 | 3.85 | $2.23\times10^{-6}$ |
| 普通 | 99.69 / 8.14 | 99.57 / 16.38 | 99.56 / 15.12 | 6.95 | $2.22\times10^{-5}$ |
| 正值 | 99.93 / 6.35 | 99.99 / 9.57 | 99.99 / 8.83 | 7.16 | 0.12847 |

![图 6](figures/Fig6.png)

**图 6.** 重复转发主网格中六种方法的检测概率。各方法处理相同的物理场景，使用共同名义门限。

![图 7](figures/Fig7.png)

**图 7.** 图 6 同一批场景的整体恢复误差。纵轴为对数刻度，参考保留接收噪声。

![图 8](figures/Fig8.png)

**图 8.** 图 6 同一网格中受扰无目标帧的实测虚警率。有效区域有一次或多次报警均记为一帧虚警。

独立评价中，各方法在另外 1,024 个场景上拟合门限，然后在共同的 2,048 个场景上打分（表 5、图 9）。在 2% 校准目标下，相对普通 U-Net 的检测差为 +12.60 个百分点（11.44 至 13.77），相对 U-Net-Tail 为 +9.90 个百分点（8.85 至 10.94）。对应实测帧虚警差为 −0.03（−0.34 至 +0.28）和 −0.23（−0.52 至 +0.08）个百分点。两个虚警区间均包含零，点估计略低。四个校准目标上两组检测差的逐项区间均在零以上。

**表 5. 独立评价集的检测率 / 实测受扰帧虚警率（%）。列名为校准目标**

| 方法 | 1% | 2% | 5% | 10% |
| --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 58.97 / 1.11 | 75.11 / 1.84 | 88.54 / 5.06 | 91.26 / 10.07 |
| 第一阶段输出 | 54.85 / 0.99 | 71.91 / 1.92 | 84.34 / 4.74 | 88.57 / 9.75 |
| U-Net | 50.41 / 0.76 | 62.52 / 1.87 | 76.37 / 4.44 | 85.90 / 9.18 |
| U-Net-Tail | 52.62 / 0.91 | 65.22 / 2.07 | 77.20 / 4.31 | 86.90 / 9.44 |
| CVED-Net | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

![图 9](figures/Fig9_independent_ci_zh.png)

**图 9.** 在独立评价集上，Hybrid 相对两种 U-Net 的检测率和实测帧虚警率差。横轴为百分点，纵轴为校准目标。横线为以物理父场景配对重采样的逐项 95% 区间，虚线表示零差。

对普通 U-Net，1%、5% 和 10% 目标的实测帧虚警差分别为 +0.34、+0.62 和 +0.90 个百分点。尤其在 5% 目标，独立评价的虚警为 5.06% 对 4.44%，门限迁移至主表后变为 7.03% 对 5.07%。复用的 CVED-Net 使用前期数据训练 320 轮，以无噪目标为监督。在独立 1% 目标，它达到 91.78% 检测与 0.94% 虚警。其固定名义主表虚警为 82.23%。两种设置分别反映按方法调整门限后的检测与既定门限对输出背景的敏感性。对 CVED-Net 的同噪声误差还计入了去噪本身的影响。

### 4.5 冻结实例的阶段诊断与配对重训练

冻结权重，在 $K=16$ 的第一阶段把正则强度设为近零，纯噪声相对改动为 6.34%，保留所学正则时为 $1.50\times10^{-7}$。当 $K$ 从 4 增至 16，近零正则下的纯噪声改动由 2.15% 单调升至 6.34%。同时，保留所学正则时，第一阶段的整体误差 $E_U$ 从 1.77024 单调降至 0.38494，而纯噪声改动从 $7.63\times10^{-8}$ 略升。这两项变化分别衡量受扰与纯噪声输入。6.34% 与表 2 的独立峰近似仅在量级上可比较。四状态中，纯噪声、无干扰含目标、受扰无目标和受扰含目标的平均脉冲门分别为 0.00078、0.00081、0.02543、0.02395。门值是修正提案的乘数，其均值不能直接换算为移除能量。复数缩放检验的相对输出误差均值为 $9.23\times10^{-7}$，第 95 百分位为 $2.84\times10^{-6}$。

在同一批 2,048 个场景上，精修使正交形状误差由 0.14367 降至 0.04486，公共复增益误差由 0.00053 升至 0.00770，总目标损伤由 0.14421 降至 0.05257。按未舍入数值计算，形状误差和总损伤分别下降 68.8% 与 63.5%。另在固定 DEV256 上，97.27% 的父场景整体误差下降，而仅有 33.20% 的父场景目标增量损伤下降。该损伤的平均配对差为 −0.06803，中位差为 +0.00346。部分场景的较大收益降低了平均误差。

表 6 的七项消融与三项留一机制实验均以 seed 17／256 轮的同预算完整模型为配对参照。普通组 ISRRJ 中，仅保留精修器使帧虚警增加 20.83 个百分点（17.85 至 23.93），极端组增加 13.56 个百分点（11.48 至 15.75）。仅保留第一阶段时，普通组的 $E_U$ 增加 1.7251（1.5358 至 1.9091）。去掉目标保护后虚警有所下降，但目标损伤增加。不同变体回答的是原训练预算下的干预效果。

**表 6. 同预算重训的配对差与逐项 95% 区间。普通 SNR，变体减完整模型，seed 17／256 轮**

| 变体 | 评价机制 | 虚警差 (百分点) | $\Delta E_U$ | $\Delta D_S$ |
| --- | --- | --- | --- | --- |
| 仅精修 | ISRRJ | +20.83 [+17.85, +23.93] | +0.0739 [+0.0576, +0.0919] | +0.0103 [+0.0055, +0.0145] |
| 仅第一阶段 | ISRRJ | +1.71 [+0.32, +3.07] | +1.7251 [+1.5358, +1.9091] | +0.0389 [+0.0251, +0.0544] |
| $\alpha=1$ | ISRRJ | +0.97 [−0.13, +2.10] | +0.0092 [+0.0009, +0.0169] | −0.0042 [−0.0085, −0.0006] |
| 无目标保护 | ISRRJ | −6.08 [−7.88, −4.34] | −0.0368 [−0.0428, −0.0309] | +0.0985 [+0.0910, +0.1056] |
| 无脉压损失 | ISRRJ | −0.22 [−1.29, +0.82] | +0.0095 [+0.0074, +0.0119] | −0.0058 [−0.0094, −0.0029] |
| 无尾部损失 | ISRRJ | +0.52 [−0.23, +1.27] | −0.0038 [−0.0055, −0.0022] | −0.0062 [−0.0099, −0.0032] |
| 无辅助损失 | ISRRJ | +1.83 [+0.49, +3.14] | −0.0007 [−0.0060, +0.0045] | +0.0012 [−0.0025, +0.0043] |
| 留出 ISDRJ | ISDRJ | +3.98 [+2.97, +4.99] | +0.0191 [+0.0102, +0.0312] | +0.0223 [+0.0127, +0.0346] |
| 留出 ISRRJ | ISRRJ | +6.08 [+4.42, +7.72] | +0.3031 [+0.2558, +0.3503] | +0.0074 [+0.0020, +0.0138] |
| 留出 ISCRJ | ISCRJ | +0.98 [+0.02, +1.98] | +0.0277 [+0.0233, +0.0324] | +0.0014 [−0.0005, +0.0032] |

### 4.6 无干扰保持、训练离散性与耗时

主模型在固定 DEV256 上的纯噪声改动为 $2.12\times10^{-6}$，纯噪声帧虚警为 0.39%。主表上，包含纯噪声与无干扰目标的合并误差 $E_0$ 在普通组约为 0.00002，在正 SNR 组为 0.12847。强目标与字典模板匹配、或精修改变字典外分量，都是可能的解释。上述分组结果未独立识别两者的贡献。

在共同 DEV 上，八个实例训练至 512 轮的检测率均值为 87.63%（样本标准差 0.43 个百分点），帧虚警率为 5.79%（0.57 个百分点）。从 256 到 512 轮，同实例检测率平均增加 0.049 个百分点，配对区间为 [0.000, 0.114]；帧虚警平均增加 0.016 个百分点，区间为 [−0.049, 0.081]。两个区间都包含零，前者的下限正好为零。

表 7 在服务器 B 的同一张 RTX 5060 Ti 上比较恢复前向耗时。在五轮测量中随机安排各配置的次序，每轮预热五次、计时四十次，取各轮中位数的中位数。八脉冲批次中，Hybrid 耗时 28.47 ms，U-Net-Tail 仅需 2.42 ms。批量增至 64 脉冲后，Hybrid 为 0.70 ms／脉冲，CVED-Net 为 6.09 ms／脉冲，后者的整批耗时为前者的 8.65 倍。该摊薄值描述吞吐，单脉冲调用的延迟应读表中的单脉冲列。

**表 7. 同一 RTX 5060 Ti 的恢复前向中位耗时（ms），末列为 64 脉冲批次的每脉冲均摊值**

| 模型 | 有效实参数 | 1 脉冲 | 8 脉冲 | 64 脉冲 | 每脉冲 |
| --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 27.09 | 28.47 | 45.05 | 0.70 |
| U-Net-Tail | 59,714 | 2.28 | 2.42 | 5.12 | 0.08 |
| CVED-Net | 11.02 M | 64.66 | 62.06 | 389.45 | 6.09 |

## 5 讨论与结论

ReCoVP-Hybrid 用已知模板约束初步修正，再用相位等变网络处理剩余波形。证据最一致的收益是正交形状误差下降，以及在共同名义门限下相对两种 U-Net 对照的受扰帧虚警减少。公共复增益偏差上升说明，形状改善与目标幅相保真需要分别衡量。相对两种 U-Net，独立校准后的检测优势贯穿所测四个工作点，使用这一结论时还需说明对应的实测虚警。

证据来自既有单目标仿真、一个预选主实例以及另一个训练预算下的配对消融。极低 SNR 的漏检、极窄切片条件的虚警、强无干扰目标的改动和小批量的求解耗时限制了适用范围。进一步验证宜使用独立采集的多目标和实测接收记录，预先固定门限策略，同时报告目标增量、无干扰改动和实际工作点。

## 声明

**作者贡献、资助、致谢及利益冲突。** 全体作者将在投稿前核定 CRediT 分工、资助归属、致谢与利益冲突声明。

**数据与代码可用性。** 随稿提供绘制图 9 的汇总表。其余汇总表归档于本研究的冻结版本。原始数据和权重的访问方式由通信作者核定。

**生成式工具声明。** OpenAI Codex 协助整理作者材料、修订和翻译文字、核对表图。作者对研究内容及最终出版文本负责。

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

[19] Ronneberger O, Fischer P, Brox T (2015) U-Net: Convolutional Networks for Biomedical Image Segmentation. In: Medical Image Computing and Computer-Assisted Intervention -- MICCAI 2015. Lecture Notes in Computer Science, vol 9351, pp 234–241. <https://doi.org/10.1007/978-3-319-24574-4_28>

[20] Wu Y, He K (2018) Group Normalization. In: Computer Vision – ECCV 2018. Lecture Notes in Computer Science, vol 11217, pp 3–19. <https://doi.org/10.1007/978-3-030-01261-8_1>

[21] Trabelsi C, Bilaniuk O, Zhang Y, Serdyuk D, Subramanian S, Santos JF, Mehri S, Rostamzadeh N, Bengio Y, Pal CJ (2018) Deep complex networks. In: Proceedings of the 6th International Conference on Learning Representations. <https://openreview.net/forum?id=H1T2hmZAb>

[22] Kingma DP, Ba J (2015) Adam: A Method for Stochastic Optimization. In: Proceedings of the 3rd International Conference on Learning Representations. <https://arxiv.org/abs/1412.6980>

[23] Gandhi PP, Kassam SA (1988) Analysis of CFAR processors in nonhomogeneous background. IEEE Transactions on Aerospace and Electronic Systems 24(4):427–445. <https://doi.org/10.1109/7.7185>

[24] Efron B (1979) Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics 7(1):1–26. <https://doi.org/10.1214/aos/1176344552>
