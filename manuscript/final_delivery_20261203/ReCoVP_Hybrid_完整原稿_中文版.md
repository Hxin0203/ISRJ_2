# 结构化估计与复值残差精修后的目标响应保真度：ReCoVP-Hybrid 的配对波形研究

*拟用署名，待本篇作者核定。*

Xin Huang<sup>1</sup>，Houhong Xiang<sup>1,*</sup>，Bilei Zhou<sup>2</sup>，
Xiaolu Zeng<sup>3</sup>

<sup>1</sup> 合肥工业大学计算机与信息学院，中国安徽省合肥市，230601

<sup>2</sup> 空军预警学院，中国湖北省武汉市，430019

<sup>3</sup> 北京理工大学信息与电子学院，中国北京市，100081

\* 通信作者：Houhong Xiang。

电子邮箱：<2025170718@mail.hfut.edu.cn> (Xin Huang); <hhxiang@hfut.edu.cn> (Houhong Xiang); <zhoubilei666888@sina.com> (Bilei Zhou); <xlzeng@bit.edu.cn> (Xiaolu Zeng)。

## 摘要

间歇采样转发干扰与目标回波共享由发射波形继承的局部结构。抑制干扰时，处理器可能同时改变目标的幅度、相位和波形形状。本文提出 ReCoVP-Hybrid，
一种将正则化变量投影与复值残差精修结合的两阶段波形恢复模型。第一阶段从观测中选取局部时延 LFM 原子并解析估计复系数，
第二阶段以初步恢复和已移除分量为条件补偿有限字典的表示残差。训练采用共享目标、干扰和噪声的四状态构造，联合约束波形恢复、脉冲压缩、目标增量和残余尾峰。
评价中保留同一干扰与噪声实现，通过目标增量将响应误差分解为公共复增益和正交形状两部分，并同时报告无干扰输入保持和检测工作点。结果表明，精修主要降低正交形状误差，
同时增加公共复增益偏差。与参数量相近的 U-Net 相比，Hybrid 在固定名义门限下的总体检测率接近，但受扰帧虚警更低。独立阈值校准显示，
冻结的前期 RSDR-Net 在严格低虚警工作点仍保持更高检测率。

**关键词**　间歇采样转发干扰，变量投影，复值残差精修，目标增量，波形恢复

## 1 引言

脉冲压缩雷达通过发射线性调频（LFM）等大时宽带宽积信号获得距离分辨率和处理增益。数字射频存储（DRFM）技术成熟以后，干扰机可以在一个脉冲持续期内截取、
存储并转发信号片段。间歇采样转发干扰（interrupted-sampling repeater jamming，ISRJ）以“采样—转发”交替的方式工作，
只需单天线收发即可实现，且转发片段与原发射信号相干[1]。这些片段经过匹配滤波后会形成一串具有处理增益的假目标峰，其位置、数量和幅度由采样宽度、
采样周期和转发方式决定[1,2]。当假峰落在真实目标附近或主瓣以内时，后续检测、跟踪和成像都会受到影响[3,4]。

ISRJ的难点在于它与目标回波的相似性。与噪声压制类干扰不同，ISRJ的每个片段在时频面上都位于发射信号的调频轨迹上，只是时间支撑不完整并带有转发延迟。
单纯依据幅度或能量剔除样本，很可能把真实目标的一部分一并剔除；对目标而言，幅度衰减和相位偏移会进一步影响多脉冲相参积累。因此，衡量一种抑制方法，
不仅要看干扰残余是否减少，还要看真实目标的复数响应是否被保留。

现有抑制方法大致可分为三类。第一类是发射端或收发联合设计，通过频率捷变、脉间参差、波形与失配滤波器联合设计等手段提高目标与干扰的可分性[5–8]。这类方法通常有效，
但依赖于发射波形和系统调度的配合，不能直接用于波形固定的接收端处理。第二类是接收端信号处理方法，利用干扰的间歇时间支撑、时频轨迹或稀疏结构进行分离。
时频分析与带通滤波方法根据干扰片段在时频面上的位置构造滤波器[2,9,10]；Su等在波形域构造累积相干函数并设计自适应匹配滤波[11]；
Liu等以高斯混合模型识别未受扰片段，再进行稀疏重构[12]；Wei等利用参数估计构造短时傅里叶字典，并结合形态成分分析联合重构目标与干扰[13]，
并进一步提出多模型融合滤波[14]。这类方法物理含义清楚，但其性能取决于片段边界、转发参数或字典的估计精度。低信噪比或干扰参数变化时，片段漏检会损失目标能量，
误判则使干扰残留在重构结果中[12]。

第三类是数据驱动方法。He等构造多级多域联合网络[16]；Wang等提出多残差编码—解码网络MREDNet，从受脉内转发干扰污染的LFM信号中恢复目标[17]；
复值Transformer[18]和复值编码—解码网络CVEDNet[19]直接在复数域处理接收信号，后者还在训练中同时使用波形域与脉压域约束。
另有研究将识别与抑制结合[20]，对复合ISRJ进行分离和参数测量[21]，利用自监督学习抑制复合转发干扰[22]，
或以Transformer与CFAR融合检测密集干扰[23]。在汽车调频连续波雷达的互干扰抑制中，复值卷积网络[24,25]、
先验引导网络[26]和对比学习方法[27]也表明，学习方法能够利用难以用规则完整描述的干扰特征；近期的系统性评估同时指出，
数据驱动方法的结论高度依赖评价指标与测试条件[28]。

介于两者之间的是模型驱动的学习方法。这类方法把稀疏重构或迭代优化中的计算步骤显式保留在网络中[29–31]。Meng等串联复值片段提取、
片段去噪与压缩感知重构[32]；Lei等依次执行逐点时间分类、I/Q残差去噪和稀疏重构[33]；Huang和Zhang把复值FISTA展开为网络[4]；
Wei等以时延LFM字典和局部傅里叶字典分别表示目标与干扰，展开ADMM进行双分量稀疏求解[34]；
Liu等则在高分辨距离像上利用目标的结构先验约束滤波网络[35]。这些工作把物理模型与学习模型结合起来，提高了结果的可解释性；
但多数方法仍以重构纯净目标或干扰抑制比为主要目标，较少单独检验处理器对真实目标的复数响应。

作者前期的 RSDR-Net 研究[^rsdr]采用同噪声参考、残差输出及共享背景四状态监督，考察处理器在撤除干扰后能否保留原有目标响应。本文沿用这一任务定义，
从修正量的表示方式出发研究同一问题。发射波形已知，而观测中哪些局部成分属于干扰仍有歧义。结构化估计可以说明处理器撤去了什么，也可能因字典不完整而留下残余。为此，
需要区分解析估计与残差学习各自承担的部分，并检验两阶段处理后的目标响应。

ReCoVP-Hybrid 的主模型在每次观测上先估计局部字典，再以正则化变量投影求解复系数。精修网络同时接收初步恢复和已估计干扰，因而可以利用第一阶段做过的修正。
本文从以下三个方面研究这一结构。

1. 将匹配滤波引导的局部字典与复值残差精修结合。给定字典后，第一阶段的修正限定在其列空间内。第二阶段保留复数波形信息，补偿初始估计的残差。字典与两阶段输出都可在推理时单独检查。
2. 区分固定字典与观测自适应字典下的修正能量，给出第一阶段恢复误差的分解，并用共享背景的配对输出度量目标增量损伤。该分析解释了设计第二阶段的动机，也明确了单看整体恢复误差会遗漏哪些变化。
3. 在参数规模相近的卷积基线与前期冻结模型两组对照中，分别报告背景改动、目标增量、恢复误差与检测工作点。主模型的结果按物理场景配对，并单列训练种子间波动。

[^rsdr]: Huang X, Xiang H, Zhou B, Zeng X. *Reliability-guided selective waveform restoration against interrupted-sampling repeater jamming*. 作者稿，2026。

第 2 节定义共享背景下的恢复与目标响应，第 3 节给出结构、性质与训练目标。第 4 节将阶段内比较、跨方法评价及消融置于各自的实验协议下，第 5 节讨论适用范围。

## 2 信号模型与问题描述

### 2.1 目标回波与间歇采样转发干扰

设基带LFM发射脉冲为

$$
p(t)=\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp(\mathrm j\pi\mu t^2),\qquad \mu=\frac{B}{T_p}, \tag{1}
$$

其中$T_p$为脉宽，$B$为带宽，$\operatorname{rect}(\cdot)$为$[-1/2,1/2)$上的矩形窗。
一个相参处理间隔内共有$P$个脉冲，脉冲重复间隔为$T_r$。在窄带、单目标且组内目标参数不变的假设下，
第$m$个脉冲的目标回波为（本文固定相参脉冲数为 $P=8$、单脉冲采样点数为 $N=1800$，模板长度为 600 点，
零填充 FFT 长度为 $N_{\mathrm{fft}}=4096$）

$$
s_m(t)=a\,p(t-\tau)\exp\{\mathrm j2\pi f_D(t+mT_r)\},\qquad m=0,\ldots,P-1, \tag{2}
$$

其中复数$a$包含目标幅度与初始相位，$\tau$为目标时延，$f_D$为多普勒频率。

干扰机以周期$T_s$、宽度$T_w$对截获信号进行间歇采样，第$\ell$个采样窗记为$w_\ell(t)$。每个采样片段经一次或多次转发，
记转发集合为$\mathcal R_\ell$，第$r$次转发相对于采样时刻的延迟为$d_{\ell r}$。统一直接转发、重复转发与循环转发三种方式，
接收端第$m$个脉冲中的干扰可写为

$$
j_m(t)=\sum_{\ell}\sum_{r\in\mathcal R_{m\ell}}\beta_{m\ell r}\,
w_{m\ell}(t-d_{m\ell r})\,p(t-d_{m\ell r}-\tau_J)\,
\exp\{\mathrm j2\pi\nu_{m\ell r}t\}, \tag{3}
$$

其中$\tau_J$为干扰机所在位置对应的基准时延，$\beta_{m\ell r}$为转发复增益，$\nu_{m\ell r}$为附加频偏。
三种转发方式的区别只体现在集合$\mathcal R_{m\ell}$与延迟$d_{m\ell r}$的排列规则上[1,2]。
其中 $M_{m\ell}=|\mathcal R_{m\ell}|$ 表示该采样片段的转发副本数。式（3）说明，
每个干扰片段都是“窗函数×时延LFM×频偏”的乘积，这一结构是第3节构造字典的依据。处理器在推理时并不知道上述参数。

### 2.2 观测模型与恢复参考

以采样率$f_s$对单个脉冲采样$N$点，得到

$$
\boldsymbol y=\boldsymbol s+\boldsymbol j+\boldsymbol\epsilon\in\mathbb C^N,\qquad
\boldsymbol u\triangleq\boldsymbol s+\boldsymbol\epsilon, \tag{4}
$$

其中$\boldsymbol\epsilon$为复高斯噪声。本文以$\boldsymbol u$为恢复参考，即要求处理器去除干扰，但不要求同时消除接收机噪声。
这样做有两方面考虑：一是干扰抑制与噪声抑制本来是两个任务，后续的脉冲压缩与相参积累已经承担了噪声抑制的作用；二是以$\boldsymbol u$为参考时，
理想修正恰好是干扰本身，处理器对无干扰输入的任何改动都可以被单独度量。

记处理器为$F_\theta:\mathbb C^N\to\mathbb C^N$，
并定义其修正量$C_\theta(\boldsymbol y)\triangleq\boldsymbol y-F_\theta(\boldsymbol y)$。
由式（4）直接可得

$$
F_\theta(\boldsymbol y)-\boldsymbol u=\boldsymbol j-C_\theta(\boldsymbol y). \tag{5}
$$

式（5）表明，相对含噪参考的恢复误差等于干扰估计误差。因此，以$\boldsymbol u$为参考的恢复问题等价于从观测中估计应当减去的干扰。需要说明的是，
这一等价关系是监督目标的定义，并不意味着干扰可以从任意单次观测中被唯一辨识；当目标与干扰在某段时间内具有相同的局部结构时，估计仍存在模糊性。

### 2.3 共享背景四状态与目标响应

恢复误差只描述处理器在受扰观测上的整体表现，不能区分误差来自干扰残留还是目标损伤。为此，
对同一组$(\boldsymbol s,\boldsymbol j,\boldsymbol\epsilon)$构造四种状态：

$$
\boldsymbol y_{00}=\boldsymbol\epsilon,\quad
\boldsymbol y_{10}=\boldsymbol s+\boldsymbol\epsilon,\quad
\boldsymbol y_{01}=\boldsymbol j+\boldsymbol\epsilon,\quad
\boldsymbol y_{11}=\boldsymbol s+\boldsymbol j+\boldsymbol\epsilon, \tag{6}
$$

![图 1　采样窗与三种转发方式的示意时序，以及共享背景四状态。A、B、C 表示依次捕获的片段，方块只示意顺序。](figures/Fig1.png)

下标依次表示目标与干扰是否存在。四种状态共享同一次噪声和同一组干扰；去掉目标时，干扰保持不变。物理上，干扰机转发的是被照射目标反射之前的发射信号，因此固定干扰、
单独切换目标是一种合理的离线干预，其目的在于分离处理器对目标的响应。

在受扰背景下，定义目标增量及其误差

$$
\boldsymbol d\triangleq F_\theta(\boldsymbol y_{11})-F_\theta(\boldsymbol y_{01}),\qquad
\boldsymbol\eta\triangleq\boldsymbol d-\boldsymbol s. \tag{7}
$$

若处理器对目标是“透明”的，则$\boldsymbol d=\boldsymbol s$。对非线性、输入自适应的处理器，
$\boldsymbol d$一般不等于$\boldsymbol s$。
令$\boldsymbol e_{11}=F_\theta(\boldsymbol y_{11})-\boldsymbol u$，
$\boldsymbol e_{01}=F_\theta(\boldsymbol y_{01})-\boldsymbol\epsilon$分别为两种受扰状态的恢复残差，
则$\boldsymbol\eta=\boldsymbol e_{11}-\boldsymbol e_{01}$，且

$$
\|\boldsymbol\eta\|_2^2=\|\boldsymbol e_{11}\|_2^2+\|\boldsymbol e_{01}\|_2^2
-2\operatorname{Re}\left(\boldsymbol e_{01}^{H}\boldsymbol e_{11}\right). \tag{8}
$$

式（8）表明，目标增量误差取决于两种状态残差的差。相同的残余分量在取差时抵消。若两项残差都很小，其差也受三角不等式约束；只知道含目标状态的误差，
则不足以推出目标增量误差。这是本文分别报告恢复误差和目标损伤的原因。

为进一步区分目标损伤的类型，设$\boldsymbol s\neq\boldsymbol 0$，将$\boldsymbol d$投影到目标方向：

$$
g\triangleq\frac{\boldsymbol s^{H}\boldsymbol d}{\|\boldsymbol s\|_2^2},\qquad
\boldsymbol q\triangleq\boldsymbol d-g\boldsymbol s,\qquad \boldsymbol s^{H}\boldsymbol q=0. \tag{9}
$$

由$\boldsymbol\eta=(g-1)\boldsymbol s+\boldsymbol q$及正交性得到

$$
\frac{\|\boldsymbol\eta\|_2^2}{\|\boldsymbol s\|_2^2}=|g-1|^2+\frac{\|\boldsymbol q\|_2^2}{\|\boldsymbol s\|_2^2}. \tag{10}
$$

式（10）的第一项衡量复增益偏差，第二项衡量单一复增益无法解释的形状误差。例如，目标增量仅发生公共相位旋转时，幅度比仍为 1，复增益偏差却可大于零。因此，
报告平均幅度比时，还需给出目标增量损伤。

## 3 ReCoVP-Hybrid波形恢复方法

### 3.1 总体结构与设计思路

ReCoVP-Hybrid对每个脉冲独立处理，输入与输出均为长度$N$的复数向量。
方法的设计依据来自式（3）：ISRJ的每个片段可以看作“局部窗×时延LFM”的形式，而时延LFM的形状对接收端是已知的。
只要能从观测中找到干扰所在的时延并估计其窗形，干扰就落在一组已知结构原子的张成空间里，复幅度可以通过线性最小二乘直接求出，无须由网络回归。
网络在这一阶段只承担两类非线性估计：在哪里放原子（时延），以及原子的时间支撑是什么形状（窗）。

这一表示并不完整。候选时延可能漏检，窗形可能估计偏差，干扰频偏没有逐原子建模，正则化又使系数向零收缩，这些都会在第一阶段输出中留下残余（3.5节给出了具体分解）。
第二阶段因此不再受字典张成空间的限制，以复值卷积网络估计附加修正。
它同时读取两路输入：初步恢复结果$\widehat{\boldsymbol u}_1$提供“还剩下什么”，
已估计干扰$\widehat{\boldsymbol j}_1$提供“已经撤掉了什么”，两者结合可以判断残余是否与已撤销的干扰同源。两个阶段的修正都从观测中减去：

$$
\widehat{\boldsymbol j}_1=\mathcal S_1(\boldsymbol y),\qquad
\widehat{\boldsymbol u}_1=\boldsymbol y-\widehat{\boldsymbol j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\boldsymbol u}_1,\widehat{\boldsymbol j}_1),\qquad
\widehat{\boldsymbol u}=\widehat{\boldsymbol u}_1-\boldsymbol\delta_2. \tag{11}
$$

故总修正为$C_\theta(\boldsymbol y)=\widehat{\boldsymbol j}_1+\boldsymbol\delta_2$。
整个流程只使用观测和已知发射波形，不读取目标位置、干扰支撑或真实系数；四状态真值只用于训练与评价。

方法中实值与复值两类计算的分工也由同一原则决定。凡是需要在全局相位旋转下保持不变的判断（候选位置、窗形、正则强度、门控强度），都由相位不变的实值特征计算；
凡是需要保留相位关系的量（字典原子、系数、修正波形），都在复数域计算。3.8节将说明，这一分工使理想映射对整个观测的公共复数缩放保持等变。

表 3-A 将设计动机与检验方式对应起来。式（19）给出了第一阶段修正的取值空间。背景改动与目标损伤则需要用完整处理器的输出分别测量。

**表 3-A　ReCoVP-Hybrid各设计的出发点**

|问题|若不处理的后果|本文的设计|理论或实验检验|
|---|---|---|---|
|通用网络可以改动任意样点|干净输入被改写，CFAR参考窗统计变化；残余中的相干成分在脉压后聚峰|主体修正限制在$K$个开窗时延LFM原子的张成空间内，复幅度闭式求解|式（19）、命题1；第 4 节|
|原子取自观测，纯投影会把噪声中最强的相关峰当作干扰|纯噪声输入上的校正能量约占输入能量的5%，远超$K/N$|逐原子正则强度由匹配能量相对稳健噪声底的大小决定（证据门）|推论1、推论2；第 4 节|
|字典有限，正则又使系数收缩|第一阶段留下收缩偏差与表示残差，恢复误差约为0.4|第二阶段同时读取$\widehat{\boldsymbol u}_1$与$\widehat{\boldsymbol j}_1$，按误差来源补偿|命题2；第 4 节|
|精修网络对干净输入也会给出提案|第一阶段的背景透明被第二阶段抵消|相位不变的逐点门与脉冲级标量门|式（26）；第 4 节|
|目标也是时延LFM，目标的加入还会改变字典|只看恢复误差时，目标收缩与算子切换不可见|共享背景四状态下的目标增量损失，并在完整重估的输出上评价|式（21）—（22）、（31）|
|虚警来自残余中少数相干峰值，波形损失对它不敏感|恢复误差下降而虚警不降|脉压损失与距离–多普勒尾峰损失|式（29）、（32）；第 4 节|
|目标幅度与初始相位任意|网络需要从数据中学习这种对称性|判断用相位不变的实值特征，波形用无偏置复卷积，整体复数缩放等变|命题3；第 4 节|

有限字典和正则项约束了第一阶段可以撤去的分量。第二阶段允许修正转到字典空间之外，因此第一阶段的数学上界不能直接用于最终输出。第 4 节分别比较两个阶段的恢复误差、
目标响应与无干扰改动。

![图 2　结构化估计及复值精修的数据流。](figures/Fig2.png)

算法1概括了推理过程。

> **算法1 ReCoVP-Hybrid单脉冲推理**
> 输入：受扰脉冲$\boldsymbol y\in\mathbb C^N$；已知LFM模板$\boldsymbol p$。
> 1. 计算RMS尺度$r$与归一化输入$\boldsymbol x=\boldsymbol y/r$（式（12））；
> 2. 提取四路相位不变特征$\boldsymbol\phi$（式（13）），经特征编码—解码网络得到共享特征$\boldsymbol h\in\mathbb R^{13\times N}$；
> 3. 由模板相关幅值选出$K$个候选峰$a_k$，并按式（14）细化得到时延$\tau_k$；
> 4. 按式（15）生成时延模板$\boldsymbol t_k$，由窗网络得到实窗$\boldsymbol m_k$，按式（16）构成字典$\boldsymbol B$；
> 5. 由正则头得到$\boldsymbol\Lambda$（式（17）），求解式（19）得到$\widehat{\boldsymbol j}_1$，并令$\widehat{\boldsymbol u}_1=\boldsymbol y-\widehat{\boldsymbol j}_1$；
> 6. 将$(\widehat{\boldsymbol u}_1/r,\widehat{\boldsymbol j}_1/r)$送入复值精修网络，得到修正提案$\widetilde{\boldsymbol\delta}$与脉冲级门$\alpha$（式（23）—（25））；
> 7. 输出$\widehat{\boldsymbol u}=\widehat{\boldsymbol u}_1-r\alpha\widetilde{\boldsymbol\delta}$。

### 3.2 尺度归一化与相位不变特征

接收信号的幅度随目标距离和干扰功率在很大范围内变化。对非零输入，以均方根尺度归一化：

$$
r(\boldsymbol y)=\Big(\tfrac1T\textstyle\sum_{n=0}^{N-1}|y_n|^2\Big)^{1/2},\qquad
\boldsymbol x=\boldsymbol y/r(\boldsymbol y), \tag{12}
$$

全零输入单独定义$r=1$、$\boldsymbol x=\boldsymbol 0$。所有修正量在归一化坐标中估计，再乘以$r$回到物理尺度，
使输出与输入具有相同的物理单位。

记单位能量模板为$\widetilde{\boldsymbol p}$，
相关幅值$\boldsymbol a=|\boldsymbol x\star\widetilde{\boldsymbol p}|$。对每个采样点构造四路特征

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad
\ell_n=x_nx_{n-1}^{*},\ \ell_0=0. \tag{13}
$$

三类特征各有分工：$|x_n|$描述局部能量，能量突变处往往对应干扰片段的边界；$a_n$描述观测与已知LFM的匹配程度，峰值位置给出可能的延迟波形；
相邻样点共轭积$\ell_n$的相位等于局部瞬时频率乘以采样间隔，在LFM信号上随时间线性变化，干扰片段的转发延迟和频偏会使这一规律出现跳变。
若输入乘以单位模复数$e^{\mathrm j\varphi}$，三类特征均不变，因此后续候选选择和窗形估计不会因整体相位变化而改变。

特征编码器为一维U-Net形式[38]，通道宽度依次为$4\to13\to26\to44$，长度依次为$N\to N/2\to N/4$，
每级卷积后接组归一化[39]和ReLU。解码器经两次上采样与跳跃连接回到$13\times N$的共享特征$\boldsymbol h$。
跳跃连接保留了片段边界附近的细节，下采样路径则汇聚较长时间范围的上下文，便于区分重复转发造成的多个相似片段。

### 3.3 候选时延的选择与细化

以未归一化LFM模板计算观测的相关幅值，在索引$2\le n\le N-3$内用13点最大池化寻找局部峰，选出幅值最大的$K=16$个峰作为候选，
并要求任意两个候选间隔不小于6个采样点；局部峰不足$K$个时，从其余位置按幅值补足，幅值并列时取较小索引。候选只依赖观测与已知模板。

整数位置的候选不足以描述非整数时延，也不足以吸收频偏引起的峰值偏移。为此，对每个候选$a_k$提取其邻域内的共享特征、全局池化特征、归一化位置与峰值信息，
组成59维向量$\boldsymbol h_k$，由一个$59\to64\to1$的多层感知机给出有界细化：

$$
\tau_k=a_k+2\tanh\big(f_\tau(\boldsymbol h_k)\big). \tag{14}
$$

细化范围被限制在$\pm2$个采样点以内，使网络只在候选附近微调，而不会把一个候选移到另一个峰上。其代价是，被池化漏掉的干扰片段无法由细化补回，
这部分误差留给第二阶段。

### 3.4 局部窗字典

为了表示非整数时延，在$N_{\mathrm{fft}}=4096$点频域对单位能量模板施加线性相位，再截取前$N$点：

$$
\boldsymbol t_k=\mathcal T_{N}\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\Big[\widetilde{\boldsymbol P}\odot\exp(-\mathrm j2\pi\boldsymbol f\tau_k)\Big], \tag{15}
$$

其中$\widetilde{\boldsymbol P}$为模板零填充后的DFT，$\boldsymbol f$为与DFT排列一致的归一化频率向量，
$\mathcal T_{N}$表示截取前$N$个样点。

候选时延只确定了“哪一段LFM”，没有确定这段LFM中哪些样点属于转发片段。按式（3），干扰片段是时延LFM被采样窗截断后的结果，因此需要为每个候选估计一个时间窗。
窗网络的输入由两部分组成：一部分是13路共享特征$\boldsymbol h$；另一部分是候选专属的匹配特征，
即对共轭乘积$\boldsymbol x\odot\boldsymbol t_k^{*}$分别做5、15、31点滑动平均，取每个尺度的幅值及相邻共轭积的实部与虚部，
共9路。
观测中与$\boldsymbol t_k$匹配的片段在$\boldsymbol x\odot\boldsymbol t_k^{*}$上表现为近似常数的复包络，
其幅值高、相邻相位差接近零；不匹配的部分则表现为快速旋转的相位。多尺度平滑使窗网络能够同时看到窄片段和宽片段。
22路输入经$22\to12\to1$的逐点卷积得到窗权重，经sigmoid、三点均值平滑后按峰值归一化（分母下限0.05），
得到实窗$\boldsymbol m_k\in[0,1]^N$。原子定义为

$$
\boldsymbol b_k=\frac{\boldsymbol m_k\odot\boldsymbol t_k}{\|\boldsymbol m_k\odot\boldsymbol t_k\|_2+10^{-12}},\qquad
\boldsymbol B=[\boldsymbol b_1,\ldots,\boldsymbol b_K]\in\mathbb C^{N\times K}. \tag{16}
$$

所有候选共享同一个窗网络，不同候选因模板位置和匹配特征不同而得到不同的窗。原子被归一化为单位能量，其实际复幅度由下一步的系数求解决定。
这里不要求原子与物理片段一一对应：一个片段可以由几个原子共同表示，一个原子的窗也可以覆盖多个相邻片段。

### 3.5 正则化变量投影

**系数子问题。** 给定字典$\boldsymbol B$，干扰系数可由最小二乘确定。由于候选间隔只有数个采样点，相邻原子高度相关，
$\boldsymbol B^H\boldsymbol B$可能病态，直接求解会产生幅值很大、符号相反的系数组合。
为此为每个候选引入正则强度$\lambda_k>0$。设$\widehat\sigma^2$为归一化输入的稳健离差估计（以三次反距离加权迭代求中心，
再取到中心距离平方的中位数除以$\log2$），
候选的相关强度为$\rho_k=|\boldsymbol b_k^H\boldsymbol x|^2/\widehat\sigma^2$。
正则头（$61\to16\to1$）输出实数$v_k$，并令

$$
z_k=v_k+2\big[\log 9-\log(1+\rho_k)\big],\qquad
\lambda_k=10^{-4}+\exp\{30\tanh(z_k/30)\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_K). \tag{17}
$$

偏置项$-2\log(1+\rho_k)$使相关强度高的候选默认获得较小正则、相关强度低的候选获得较大正则，网络输出$v_k$在此基础上调整；
$\tanh$限幅与正下限保证$\lambda_k\in(10^{-4},10^{-4}+e^{30})$。系数子问题为

$$
\widehat{\boldsymbol c}=\arg\min_{\boldsymbol c\in\mathbb C^K}\;
\|\boldsymbol x-\boldsymbol B\boldsymbol c\|_2^2+\boldsymbol c^H\boldsymbol\Lambda\boldsymbol c. \tag{18}
$$

目标函数关于$\boldsymbol c^{*}$的Wirtinger导数为零，
得到正规方程$(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)\widehat{\boldsymbol c}=\boldsymbol B^H\boldsymbol x$。
对任意$\boldsymbol v\neq\boldsymbol0$，
有$\boldsymbol v^H(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)\boldsymbol v=\|\boldsymbol B\boldsymbol v\|_2^2+\sum_k\lambda_k|v_k|^2>0$，
系数矩阵正定，故无论字典列是否相关，式（18）都有唯一解。第一阶段干扰估计为

$$
\widehat{\boldsymbol j}_1=r\,\boldsymbol B\widehat{\boldsymbol c}=\boldsymbol P\boldsymbol y,\qquad
\boldsymbol P\triangleq\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol B^H. \tag{19}
$$

这一做法沿用了变量投影的思想[40–42]：在可分离的非线性最小二乘问题中，线性参数在给定非线性参数时有闭式解，可以先被消去，从而只需优化非线性参数。在本文中，
非线性参数（时延、窗、正则）由网络估计，线性系数由式（19）解析求出，梯度通过线性方程的解反向传播到网络[31]。与展开固定步数的迭代算法[4,30,34]相比，
这样处理的好处是给定字典与正则项时，系数子问题有唯一最优解，网络不需要学习迭代本身。实现中以线性方程求解器计算$\widehat{\boldsymbol c}$，
不显式求逆；系数求解使用双精度复数，其余计算使用单精度。

**命题1（固定表示下的收缩性质）。** 若$\boldsymbol B$固定且$\boldsymbol\Lambda\succ0$，
则$\boldsymbol P$为Hermitian半正定矩阵，其特征值位于$[0,1)$；
记$\boldsymbol B\boldsymbol\Lambda^{-1/2}$的奇异值为$\sigma_1\ge\cdots\ge\sigma_K$，
则$\boldsymbol P$对应正奇异值的非零特征值为$\sigma_k^2/(1+\sigma_k^2)$，
且$\operatorname{tr}\boldsymbol P=\sum_k\sigma_k^2/(1+\sigma_k^2)<K$。

对给定的$\boldsymbol B,\boldsymbol\Lambda$，命题1约束算子的特征方向增益及整体范数。对非零$\boldsymbol y$，
$\|\boldsymbol P\boldsymbol y\|_2<\|\boldsymbol y\|_2$。
$\boldsymbol I-\boldsymbol P$在该固定表示下非扩张。不同输入可生成不同字典，
因而上述不等式没有给出完整自适应映射的 Lipschitz 常数。$\operatorname{tr}\boldsymbol P$描述固定线性平滑算子的有效自由度。

**推论1（固定字典下的修正自由度）。** 固定$\boldsymbol B,\boldsymbol\Lambda$，
对与二者独立的噪声$\boldsymbol\epsilon\sim\mathcal{CN}(\boldsymbol0,\sigma^2\boldsymbol I_N)$取期望，
则

$$
\frac{\mathbb E\|\boldsymbol P\boldsymbol\epsilon\|_2^2}{\mathbb E\|\boldsymbol\epsilon\|_2^2}=\frac{\operatorname{tr}(\boldsymbol P^2)}{N}\le\frac{\operatorname{tr}\boldsymbol P}{N}<\frac{K}{N}. \tag{19a}
$$

证明只需利用$\mathbb E\|\boldsymbol P\boldsymbol\epsilon\|_2^2=\sigma^2\operatorname{tr}(\boldsymbol P^H\boldsymbol P)=\sigma^2\operatorname{tr}(\boldsymbol P^2)$，
以及特征值$\mu_k\in[0,1)$时$\mu_k^2\le\mu_k$。在本文设置$K=16$、$N=1800$下，右端不超过0.89%。
该期望上界要求字典与正则矩阵均独立于待评估的噪声。实际字典依据同一观测中的相关峰选取，因此较强的随机峰更容易进入候选，校正能量与输入能量之比可能超过$K/N$。
设各位置的匹配能量近似为独立的单位均值指数变量，且原子近似正交，
则选出的$K$个最大值之和的期望为$K(1+H_N-H_K)\approx K[1+\ln(N/K)]$，其中$H_n$为第$n$个调和数。在$K=16$、
$N=1800$时该值约为91，对应的近似最小二乘校正能量约占纯噪声输入能量的5.1%，约为式（19a）上界的6倍；4.5 节的零训练诊断实测为5.6%。
这两个比例处于相同量级。5.1% 取决于匹配能量近似独立、原子近似正交；5.6% 是冻结模型上的测量。两者支持选择偏差这一解释，
但不能据此推出实际字典服从该近似分布。

**推论2（证据门控下的修正能量）。** 对非零观测$\boldsymbol y$及列为单位范数的字典$\boldsymbol B$（可依赖于$\boldsymbol y$），
设$\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_K)$、
$\lambda_{\min}=\min_k\lambda_k>0$，则

$$
\frac{\|\widehat{\boldsymbol j}_1\|_2^2}{\|\boldsymbol y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19b}
$$

证明：记$\boldsymbol G=\boldsymbol B^H\boldsymbol B$，
$\boldsymbol v=(\boldsymbol G+\boldsymbol\Lambda)^{-1}\boldsymbol B^H\boldsymbol x$，
则$\widehat{\boldsymbol j}_1=r\boldsymbol B\boldsymbol v$。
一方面$\|\boldsymbol B\boldsymbol v\|_2^2=\boldsymbol v^H\boldsymbol G\boldsymbol v\le\|\boldsymbol G\|_2\|\boldsymbol v\|_2^2$，
列为单位范数时$\|\boldsymbol G\|_2\le\operatorname{tr}\boldsymbol G=K$；
另一方面$\boldsymbol G\succeq0$，
故$\boldsymbol G+\boldsymbol\Lambda$的最小特征值不小于$\lambda_{\min}$，
$\|\boldsymbol v\|_2\le\|\boldsymbol B^H\boldsymbol x\|_2/\lambda_{\min}$。
再由$\|\boldsymbol B^H\boldsymbol x\|_2^2=\widehat\sigma^2\sum_k\rho_k$、
$\|\boldsymbol y\|_2^2=r^2\|\boldsymbol x\|_2^2$与$\|\boldsymbol x\|_2^2=N$即得式（19b）。
$\square$

式（19b）对每个样本成立，与候选如何选出无关，右端各量都由同一次观测算出，因而不需要推论1的独立性假设。上界同时包含候选数、匹配能量和最小正则强度。按式（17），
匹配能量小的原子对应很大的$\lambda_k$：所有原子都缺少证据时，式（19b）右端极小，第一阶段几乎不触碰观测；出现干扰片段时，
相应原子的$\rho_k$变大、$\lambda_k$变小，修正接近该原子上的最小二乘解。强、弱原子并存时$\lambda_{\min}$由强原子决定，
式（19b）随之变松，所以它刻画的是机制，不用于预测数值；实测值见4.5 节。

**第一阶段误差的来源。** 将真实干扰分解为字典张成空间内外两部分，
$\boldsymbol j=\boldsymbol B\boldsymbol c^\star+\boldsymbol j_\perp$，
其中$\boldsymbol c^\star$为$\boldsymbol j$在$\operatorname{span}(\boldsymbol B)$上的最小二乘系数，
$\boldsymbol B^H\boldsymbol j_\perp=\boldsymbol 0$。

**命题2（第一阶段误差分解）。** 在命题1的条件下，第一阶段恢复误差满足

$$
\widehat{\boldsymbol u}_1-\boldsymbol u=
\underbrace{\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\boldsymbol c^\star}_{\text{正则收缩偏差}}
+\underbrace{\boldsymbol j_\perp}_{\text{表示残差}}
-\underbrace{\boldsymbol P(\boldsymbol s+\boldsymbol\epsilon)}_{\text{目标与噪声泄漏}}. \tag{20}
$$

附录A给出式（20）的推导。前两项分别来自字典空间内的正则收缩和空间外的表示残差，第三项是对目标与噪声的附带修正。空间外的表示残差与字典列空间正交，
收缩项与泄漏项则可能相互抵消。因此，误差恒等式本身不能确定三项在实测误差中的占比。精修器以初步恢复和已估计干扰为输入，其净效果由第 4 节的阶段比较检验。

式（18）的正则项为对角形式，对每个候选系数分别施加惩罚；字典列之间的相关性仍通过数据拟合项进入求解。因此，“未显式约束候选间的关系”并不等于“各系数独立估计”。
若再引入图拉普拉斯惩罚，新增的是对相邻节点系数关系的先验。对于复数系数，同源片段也可能有不同的增益和相位，波形相似并不直接给出这种关系。
本文先用原模型评价两阶段恢复，再于第4.5 节单独检验相似性图。

### 3.6 自适应字典对目标响应的影响

命题1和命题2都在字典固定的前提下成立。实际上，$\boldsymbol B$与$\boldsymbol\Lambda$都由观测估计，目标的加入会改变候选、
窗和正则，因而改变整个算子。记$\boldsymbol y_0=\boldsymbol j+\boldsymbol\epsilon$为无目标受扰观测，
$\boldsymbol P_0=\boldsymbol P(\boldsymbol y_0)$，
$\boldsymbol P_1=\boldsymbol P(\boldsymbol y_0+\boldsymbol s)$，
第一阶段的输出为$F_1(\boldsymbol y)=(\boldsymbol I-\boldsymbol P(\boldsymbol y))\boldsymbol y$。
由定义直接得到第一阶段的目标增量误差

$$
\boldsymbol\eta_1=F_1(\boldsymbol y_0+\boldsymbol s)-F_1(\boldsymbol y_0)-\boldsymbol s
=-\boldsymbol P_1\boldsymbol s-(\boldsymbol P_1-\boldsymbol P_0)\boldsymbol y_0, \tag{21}
$$

并由三角不等式得到

$$
\|\boldsymbol\eta_1\|_2\le\|\boldsymbol P_1\boldsymbol s\|_2+\|\boldsymbol P_1-\boldsymbol P_0\|_2\,\|\boldsymbol y_0\|_2. \tag{22}
$$

式（21）的两项分别来自对目标的直接修改和背景算子的变化。式（22）给出后者的范数上界。上界较大时，实际误差仍可能很小，两项之间也可能发生抵消。
本文对加入目标前后的输入分别重新估计字典，用完整输出评价目标增量；该比较包含两项的合计效应。

### 3.7 复值残差精修

**输入与复值卷积。** 第二阶段在归一化坐标中工作，
输入为两路复数信号$\boldsymbol r_1=\widehat{\boldsymbol u}_1/r$与$\boldsymbol j_1=\widehat{\boldsymbol j}_1/r$。
网络主干由无偏置复值卷积构成[43]。
复数权重$\boldsymbol W=\boldsymbol W_R+\mathrm j\boldsymbol W_I$与复数特征$\boldsymbol z=\boldsymbol z_R+\mathrm j\boldsymbol z_I$的卷积按实部与虚部展开为

$$
\boldsymbol W*\boldsymbol z=(\boldsymbol W_R*\boldsymbol z_R-\boldsymbol W_I*\boldsymbol z_I)+\mathrm j(\boldsymbol W_R*\boldsymbol z_I+\boldsymbol W_I*\boldsymbol z_R). \tag{23}
$$

去掉偏置项是为了让每一层都与全局复数缩放交换：若输入乘以复数$c$，输出也恰好乘以$c$。

**相位不变的实值门。** 复值网络的难点在于非线性。对实部和虚部分别施加ReLU或tanh等逐分量非线性，会使输出依赖于输入的绝对相位，破坏上述交换性质。
本文把非线性全部放在一个相位不变的实值分支中，再把其输出作为乘性门作用回复数特征。
每一层复卷积的输出$\boldsymbol v$乘以门$\boldsymbol g$：

$$
\boldsymbol z^{+}=\boldsymbol g\odot\boldsymbol v,\qquad
\boldsymbol g=\operatorname{sigmoid}\Big(\operatorname{SiLU}\big(\mathcal K[\log(|\boldsymbol v|_\varepsilon+10^{-3}),\,\boldsymbol\psi]\big)\Big),\qquad
|v|_\varepsilon=\sqrt{|v|^2+10^{-14}}, \tag{24}
$$

其中$\mathcal K$为实值卷积，$\boldsymbol\psi$为6路相位不变条件特征：两路输入的逐点对数幅值，
$\boldsymbol r_1$相邻样点共轭积的实部与虚部，以及$\boldsymbol r_1\odot\boldsymbol j_1^{*}$的实部与虚部。
最后两路描述两份中间输出在各样点的相对幅相。式（20）给出子空间归属，无法据此判定两个分量逐点同相，也无法仅凭此特征辨认收缩偏差；
低分辨率层的$\boldsymbol\psi$由平均池化得到。门只缩放复数特征的模，不改变其相位。这种以条件特征调制中间特征的做法在图像恢复中有类似形式[37]，
区别在于本文的调制只有乘性项，没有会破坏相位关系的加性偏移。由于SiLU有下界$-0.278$，门的取值范围约为$(0.431,1)$，它是一个连续的强度调节器，
不能把某个位置完全关闭。

**网络层级。** 精修网络为四级复值U-Net：通道宽度依次为$9,13,17,21$，长度依次为$N,N/2,N/4,N/8$，每级包含复值残差块[36]；
最低分辨率处设置膨胀率为1、2、4的三个复值卷积块，以扩大时间感受野而不进一步降低分辨率，使网络能够覆盖重复转发产生的相隔数十个样点的相似片段；
解码端经三次上采样与跳跃连接回到全分辨率，最后由一个无偏置复卷积输出单通道修正提案$\widetilde{\boldsymbol\delta}$。
上采样采用对实部与虚部分别做线性插值的方式，下采样采用平均池化，两者都与复数缩放交换。

**脉冲级标量门。** 层内门在每个位置、每个通道上调节特征，但不能决定整个脉冲是否需要精修。例如无干扰输入的第一阶段输出已经接近参考，此时最好几乎不采用精修提案。
为此设置一个独立的标量头：它汇总6路条件特征在全脉冲上的均值、标准差与第95百分位数（18维），再加上第一阶段干扰估计能量与观测能量之比、
初步恢复结果的脉压峰均功率比，共20维输入，经$20\to4\to1$的多层感知机输出

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\boldsymbol h_\alpha)\big)\in(0,1),\qquad
\boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta}. \tag{25}
$$

前一个能量比反映第一阶段撤销了多少，后一个峰均比反映初步恢复的脉压结果是否仍有明显的假峰，两者都是判断“是否需要继续修正”的直接线索。
$\alpha$只限制对当前提案的采用比例，不限制提案本身的能量。

**精修何时有效。** 记第一阶段误差为$\boldsymbol e_1=\widehat{\boldsymbol u}_1-\boldsymbol u$。
由$\widehat{\boldsymbol u}-\boldsymbol u=\boldsymbol e_1-\boldsymbol\delta_2$得

$$
\|\widehat{\boldsymbol u}-\boldsymbol u\|_2^2-\|\boldsymbol e_1\|_2^2=\|\boldsymbol\delta_2\|_2^2-2\operatorname{Re}\big(\boldsymbol e_1^H\boldsymbol\delta_2\big). \tag{26}
$$

因此，
单个样本的恢复误差下降当且仅当$2\operatorname{Re}(\boldsymbol e_1^H\boldsymbol\delta_2)>\|\boldsymbol\delta_2\|_2^2$，
即修正量与第一阶段误差在方向上足够一致，且幅度不超过该方向上误差投影的两倍。式（26）对单个样本精确成立，不依赖于独立性或线性化假设。
它也说明了标量门的作用：给定方向，
$\alpha$的最优值为$\operatorname{Re}(\boldsymbol e_1^H\widetilde{\boldsymbol\delta})/(r\|\widetilde{\boldsymbol\delta}\|_2^2)$在非零提案下投影到闭区间 $[0,1]$（允许取端点的标量问题；
实际 sigmoid 门只能逼近端点），当提案方向不可靠时，较小的$\alpha$可以限制误差增大的幅度。这个参照值依赖于已知真值的误差；
实验未检验学习门对该参照值的拟合精度。同样的分析适用于目标损伤，只需把$\boldsymbol\delta_2$换为两种受扰状态精修量之差。

表 3-1 列出了网络各部分的接口与规模。

**表 3-1　ReCoVP-Hybrid的模块与接口**（批量维省略）

|模块|输入→输出|结构|作用|
|---|---|---|---|
|RMS归一化|$\mathbb C^{1800}\to\mathbb C^{1800}$，尺度$r$|式（12）|统一幅度尺度，保留物理输出尺度|
|特征编码—解码|实$4\times1800\to13\times1800$|宽度13/26/44，两次下采样，GN+ReLU，跳连|融合能量、模板匹配和局部相位变化|
|候选选择|相关幅值$\to$16个整数位置|13点最大池化，间隔≥6|定位可能的延迟波形|
|时延细化头|$59\to64\to1$|MLP，$\pm2$点有界输出|吸收非整数时延与峰值偏移|
|窗网络|实$22\times1800\to1\times1800$（每个候选）|$22\to12\to1$逐点卷积，sigmoid，平滑|估计每个原子的时间支撑|
|字典与正则头|$\mathbb C^{1800\times16}$；$61\to16\to1$|式（16）、（17）|构造原子，确定每个候选的正则强度|
|系数求解|$16\times16$正定线性方程|式（19），双精度|求干扰复幅度，得到$\widehat{\boldsymbol j}_1$|
|复值编码器|2路复数$\to$复$9\times1800\to13\times900\to17\times450\to21\times225$|无偏置复卷积，残差块，相位不变实门|聚合多尺度残余结构|
|膨胀瓶颈|复$21\times225$|膨胀率1/2/4|扩大时间感受野|
|复值解码器|复$21\times225\to1\times1800$|三次上采样，跳连|恢复全分辨率修正提案$\widetilde{\boldsymbol\delta}$|
|标量门|实20维$\to$标量$\alpha$|$20\to4\to1$ MLP，sigmoid|决定整个脉冲对提案的采用比例|

整个网络共有57,525个有效实参数（每个复数参数计为两个实参数）。参数主要集中在特征编码器与复值精修网络中，字典构造与系数求解本身没有可训练参数。

### 3.8 复数缩放等变性与计算复杂度

**命题3（理想映射的复数缩放等变性）。** 固定发射模板。设$\boldsymbol y\ne\boldsymbol0$，采用式（12）的齐次归一化、
精确算术及对相同幅值序列一致的并列处理规则。对同一观测整体乘以非零复数$c$时，有

$$
F_\theta(c\boldsymbol y)=c\,F_\theta(\boldsymbol y). \tag{27}
$$

证明见附录A。整体缩放在归一化后只留下公共相位旋转。匹配幅值和实值条件特征对该旋转不变，无偏置复线性运算与旋转可交换，故输出按同一复数因子变换。
群等变网络[44]给出更一般的概念。式（27）涉及对整个观测施加同一因子，单独改变目标、干扰或噪声的幅相超出了这一假设。

需要注意的是，命题3依赖精确算术与确定的并列规则。在单精度实现中，相关幅值的舍入误差可能改变峰值排序，从而引起候选切换。4.5 节给出了实测的数值偏差。

**计算复杂度。** 设$K$为候选数，$L$为模板长度。模板相关与非整数时延模板生成均可通过FFT实现，复杂度为$O(KN\log N)$；
构造$\boldsymbol B^H\boldsymbol B$需要$O(TK^2)$，求解$K\times K$线性方程需要$O(K^3)$；
两阶段卷积网络的复杂度与$N$成线性关系。在$N=1800$、$K=16$的设置下，字典相关计算与卷积网络在总计算量中处于同一量级。

### 3.9 四状态联合训练

第3节的结构限定了修正量的形式，但没有规定如何在撤销干扰与保留目标之间取舍。
训练目标在四状态（式（6））上同时约束这两件事：端点损失要求每种状态的修正量逼近该状态应当撤销的干扰，目标增量损失则要求目标加入后修正量不发生不必要的变化。

#### 3.9.1 波形与脉压约束

对状态$ab$，应撤销的修正量为$\boldsymbol j^\star_{ab}=b\,\boldsymbol j$，
参考为$\boldsymbol u_{ab}=\boldsymbol\epsilon+a\boldsymbol s$。
记$\langle\cdot\rangle$为在训练记录、脉冲和四种状态上的算术平均。对任一阶段的修正量$C$，波形损失为

$$
\mathcal L_{\mathrm{wav}}(C)=\Big\langle\frac{\|C(\boldsymbol y_{ab})-\boldsymbol j^\star_{ab}\|_2^2}{\max(\|\boldsymbol u_{ab}\|_2^2,10^{-12})}\Big\rangle. \tag{28}
$$

两种无干扰状态的监督目标为零修正，式（28）因而直接惩罚处理器对干净输入的改动。以$\boldsymbol u_{ab}$的能量归一化，
使不同信噪比的样本对损失的贡献处于同一量级。

波形误差在时域上平均分布，但检测只关心脉压后的峰值。参照CVEDNet[19]在波形域与脉压域同时施加约束的做法，加入脉压损失

$$
\mathcal L_{\mathrm{pc}}(C)=\Big\langle\frac{\|\mathcal H[C(\boldsymbol y_{ab})-\boldsymbol j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\boldsymbol u_{ab}\|_2^2,10^{-12})}\Big\rangle, \tag{29}
$$

其中$\mathcal H$为已知LFM模板的零填充相关算子。

#### 3.9.2 目标增量约束

由$F(\boldsymbol y)=\boldsymbol y-C(\boldsymbol y)$与式（6），
两种受扰状态的目标增量误差恰好等于修正量之差的相反数：

$$
F(\boldsymbol y_{11})-F(\boldsymbol y_{01})-\boldsymbol s=-\big[C(\boldsymbol y_{11})-C(\boldsymbol y_{01})\big]. \tag{30}
$$

目标损伤损失因此写为

$$
\mathcal L_{\mathrm{tar}}(C)=\Big\langle\frac{\|C(\boldsymbol y_{11})-C(\boldsymbol y_{01})\|_2^2}{\max(\|\boldsymbol s\|_2^2,10^{-12})}\Big\rangle. \tag{31}
$$

式（31）惩罚的是“加入目标后干扰估计的变化”，它与式（21）中的两项都直接相关：既约束当前算子对目标的修改，也约束目标引起的算子变化。
该损失只在训练时需要四状态样本，推理时不需要。

#### 3.9.3 残余尾峰约束

虚警主要来自无目标单元中的残余峰值，而这些峰值在总残余能量中所占比例很小，波形损失对其不敏感。对无目标受扰状态，
令残余$\boldsymbol v=\boldsymbol j-C(\boldsymbol y_{01})$（不含噪声），
对一个相参处理间隔的$P$个脉冲做脉冲压缩与$P$点慢时间FFT，得到距离—多普勒功率图。以同次噪声在全部距离—多普勒单元上的平均功率为分母，
取距离索引$[36,1165)$内残余功率与之的比值（dB），记前8个最大值为$q_l$，$l=1,\ldots,8$。
以理想CA-CFAR的门限因子$\gamma=N_r(p_0^{-1/N_r}-1)$定义参考水平$q_0=10\log_{10}\gamma$，
其中$N_r=436$、$p_0=10^{-6}$。尾峰损失为

$$
\mathcal L_{\mathrm{tail}}(C)=\frac1{q_0}\Big\langle\Big[3\log\{1+e^{(q_l-q_0)/3}\}-3\log2\Big]_+\Big\rangle_{l=1,\ldots,8}, \tag{32}
$$

其中$[x]_+=\max(x,0)$。该项只对超过检测门限水平的少数峰值施加惩罚，softplus使惩罚在门限附近平滑增长。由于前8选择与截断，该损失分段光滑；
它约束的是已知干扰残余相对于噪声的峰值，并非对实际虚警率的可微替代。

#### 3.9.4 联合目标与优化设置

每个阶段的损失为

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+0.1\,\mathcal L_{\mathrm{pc}}(C)+\mathcal L_{\mathrm{tar}}(C)+0.05\,\mathcal L_{\mathrm{tail}}(C), \tag{33}
$$

总损失为$\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+0.25\,\mathcal L_{\mathrm{stage}}(C_1)$，
其中$C_1=\widehat{\boldsymbol j}_1$为第一阶段修正，
$C_{\mathrm{final}}=\widehat{\boldsymbol j}_1+\boldsymbol\delta_2$为总修正。
第一阶段辅助项使字典分支即使在精修分支存在时也保持有意义的干扰估计，避免两阶段退化为“第一阶段任意、第二阶段全包”。两个阶段联合优化，第一阶段不单独预训练或冻结。
各项权重为固定值；GradNorm[45]等自适应加权方法可用于平衡多个损失的梯度尺度，本文未采用。

优化器为Adam[46]（$\beta_1=0.9$，$\beta_2=0.999$，$\varepsilon=10^{-8}$，无权重衰减）。
学习率在第一轮内线性预热至$10^{-3}$，按余弦计划在第128轮降至$2\times10^{-5}$，第256轮降至$2\times10^{-6}$。
有效批量为32条记录，由4个8条记录的微批次梯度累积得到，梯度范数裁剪为5。每轮48次更新，共训练256轮（12,288次更新），取最后一轮的模型参数，
不依据评价集挑选轮次。

## 4 仿真实验与结果分析

### 4.1 实验设置与评价协议

**各项比较使用的训练实例取决于所回答的问题。** 开发集保留五个 256 轮 Hybrid 实例，稀疏主表固定在实例 67，
重训消融使用实例 17 与同种子完整模型配对。表 1 给出评价规模。

**表 1　评价协议与物理场景数**

| 评价 | 物理场景 | 设置 |
| --- | --- | --- |
| 开发集 | 256 | Hybrid 17, 29, 41, 53, 67 |
| 独立门限 | 1,024 / 2,048 | 校准 / 评价 |
| 受控对比 | 128 | 48 格 |
| 稀疏 / 密集网格 | 256 / 512 | 145 / 150 格，每种机制 |
| 固定能量 JSR 宽度扫描 | 128 | 55 格，重复转发 |
| 波形专题 | 16 | 四组强度复用 |

发射带宽为 30 MHz，采样率为 60 MHz，脉宽为 10 μs。每组有 8 个脉冲，每个脉冲 1,800 个采样点。热图与主表按强度组合及机制等权汇总。
用同一物理场景重复生成不同条件时，其所有观测在 bootstrap 中共同重采样。跨实例的标准差另行计算 [57]。
配对 bootstrap 对应物理场景的采样变异 [47]。

二维 CA-CFAR 的固定名义单元虚警概率为 $10^{-6}$。检测概率以有目标帧为分母，帧虚警率以受扰无目标帧为分母，统计其中至少出现一次虚警的比例。
另一协议在独立校准集上为每个模型设定门限，再在评价场景上记录检测概率和实际帧虚警率。

**矩阵指标与脉压读数。** 此处 $E$ 表示同一次噪声实现构成的矩阵。

$$
E_U=\frac{\|\widehat U_{11}-(S+E)\|_F^2}{\|S+E\|_F^2},\quad
D_S=\frac{\|\widehat U_{11}-\widehat U_{01}-S\|_F^2}{\|S\|_F^2},\quad
E_0=\frac{\|\widehat U_{00}-E\|_F^2+\|\widehat U_{10}-(S+E)\|_F^2}{\|E\|_F^2+\|S+E\|_F^2}, \tag{34}
$$

其中 $E_U,D_S$ 分别对应前期稿的 $e_U,e_S$。$E_\epsilon$ 单独度量纯噪声改动。

令 $P_v[k]$ 表示对脉冲平均的距离功率，$k_\star$ 由无噪目标脉压峰确定。

$$
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat U}[k_\star]}{\max_{k\neq k_\star}P_{\widehat U}[k]}-10\log_{10}\frac{P_{Y}[k_\star]}{\max_{k\neq k_\star}P_{Y}[k]}. \tag{35}
$$

式（35）对最大非目标单元取比，包括可能含目标旁瓣的单元。它度量的是峰值对比度改善。图 3 的目标外局部窗口只用于展示。

### 4.2 典型场景的脉压、多普勒与相参保持

**同一距离上的三条响应揭示输出保留了哪些波形结构。** 图 3 使用重复转发干扰（ISRRJ），SNR 为 0 dB，JSR 为 20 dB。
对 16 个场景按 SJRIF 升序排序后取第 9 个。图中目标距离由无噪目标回波的脉压峰确定，目标外局部视图以受扰输入的峰为中心。各方法共用同一参考幅度。

![图 3　重复转发场景的距离剖面及两个距离位置的多普勒谱。点为八个原生频点，曲线为同一八脉冲序列的零填充显示。](figures/Fig3.png)

在该工况的 16 个物理场景中，最终输出相对纯目标的平均脉间相位 RMSE 为 2.62°，多普勒峰频绝对误差为 31.03 Hz，
相参功率变化为 −1.52 dB。配对目标增量的对应结果为 1.66°、21.87 Hz 和 −1.49 dB。前一读数保留了输出中的背景，后一读数使用同背景差分。
图中插值没有增加观测时长或物理频率分辨率。

![图 S1　三组强度下同场景的输入与输出距离–多普勒幅度。每行以该场景参考的峰值归一化。](figures/FigS1.png)

![图 S2　图 3 所选场景首脉冲的同相与正交分量。](figures/FigS2.png)

**四组专题的场景均值**

| SNR / JSR (dB) | 读数 | RMSE (°) | 峰频误差 (Hz) | 功率变化 (dB) |
| --- | --- | --- | --- | --- |
| -20 / 20 | output | 19.47 | 194.30 | -0.30 |
| -20 / 20 | increment | 0.24 | 3.56 | -0.23 |
| -30 / 35 | output | 61.97 | 3003.44 | -0.87 |
| -30 / 35 | increment | 0.69 | 10.68 | -0.68 |
| 0 / 20 | output | 2.62 | 31.03 | -1.52 |
| 0 / 20 | increment | 1.66 | 21.87 | -1.49 |
| 0 / 35 | output | 5.75 | 62.56 | -2.10 |
| 0 / 35 | increment | 2.37 | 28.48 | -2.07 |

在 −30/35 dB 工况，直接输出的峰频误差约为 3 kHz。共享背景差分的误差仍小得多。这种差距反映单帧谱峰可能落在背景或噪声上，
即使处理器对同背景中加入的目标具有稳定响应。

### 4.3 干扰强度与采样窗宽度

**检测随 SNR 的变化集中在弱信号过渡区。** 图 4 的两个面板共享有重叠的实测网格点。150 个不同强度组合在三种机制下各评价一次，
每格复用 512 个物理场景。极端组取 $-30\leq\mathrm{SNR}<-20$ dB，
普通组取 $-20\leq\mathrm{SNR}\leq0$ dB，稀疏主表另外列出正 SNR 组。密集网格三机制等权平均后，
极端组与普通组的检测率分别为 37.12% 与 99.36%，对应帧虚警率为 6.62% 与 7.99%。

![图 4　重复转发机制的实测检测概率。左面板展示全 SNR 范围，右面板展开弱信号过渡区，共用色标。](figures/Fig4.png)

宽度扫描改变干扰片段持续时间。图 5 固定能量口径 JSR 为 20 dB、重复次数为 2。每条曲线跟踪一个固定宽度随 SNR 的变化。
在 −20 dB SNR 下，0.1 μs 与 1.2 μs 切片对应的检测率分别为 52.34% 和 95.31%。第二个扫描按支撑区间定义 JSR，
比较两种重复次数，其数值应在对应的扫描内解释。

![图 5　五种切片宽度下的检测概率与 SJRIF。每个点使用 128 个物理场景。](figures/Fig5.png)

六方法的扩展宽度扫描包含 1,450 个强度、宽度与重复次数组合。对同一宽度内各强度条件等权汇总，
Hybrid 在 $M=2$ 下的平均检测率由 0.1 μs 的 80.92% 变为 1.2 μs 的 88.25%。在 $M=4$ 下，
相应结果为 76.17% 与 88.22%。窄窗与较多转发副本同时出现时，所选实例的检测损失最大。

### 4.4 与既有方法的比较

**检测概率接近时，实际帧虚警仍能区分方法。** 表 2 并列报告固定名义门限与 5% 校准门限迁移后的实际读数。
稀疏网格的 29 个 SNR 与 5 个 JSR 组成 145 个强度组合，各机制每格包含 256 个物理场景。
Hybrid 的总体检测率比普通 U-Net 高 0.28 个百分点，受扰帧虚警率低 6.24 个百分点，差值按未舍入值计算。两者采用不同的训练实例。

**表 2　六方法总体与 Hybrid 分层结果。检测 / 帧虚警均为百分数**

| 方法 / 分层 | 固定名义 | 5% 校准 | SJRIF (dB) | $E_U$ | $D_S$ |
| --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 88.12 / 7.56 | 88.11 / 7.54 | 6.54 | 0.1331 | 0.0676 |
| U-Net | 87.84 / 13.79 | 84.79 / 5.07 | 6.25 | 0.1685 | 0.0870 |
| U-Net-Tail | 87.84 / 12.77 | 84.98 / 4.52 | 6.30 | 0.1677 | 0.0886 |
| Max-TF | 83.80 / 52.61 | 71.80 / 5.72 | 3.64 | 2.0690 | 8.9567 |
| GMM-OMP | 65.91 / 99.77 | 43.67 / 5.11 | -2.10 | 2.0662 | 5.9771 |
| CVED-Net | 66.19 / 82.23 | 60.03 / 5.40 | 1.63 | 2.0789 | 0.6248 |
| Hybrid · extreme | 31.86 / 8.17 | 31.85 / 8.17 | 3.84 | 0.0282 | 0.0232 |
| Hybrid · ordinary | 99.70 / 8.49 | 99.70 / 8.48 | 6.94 | 0.0799 | 0.0450 |
| Hybrid · positive | 100.00 / 6.17 | 100.00 / 6.16 | 7.28 | 0.2435 | 0.1146 |

![图 6　六方法在重复转发干扰下的检测概率。各面板共用纵轴，五条曲线对应固定 JSR。](figures/Fig6.png)

![图 7　同一批工况的恢复误差。各方法共用对数纵轴。](figures/Fig7.png)

目标增量损伤的排序依赖工况权重。极端组 Hybrid 与 U-Net 的 $D_S$ 分别为 0.0232 与 0.0115，
普通组分别为 0.0450 与 0.0369。两组中 U-Net 的损伤都较小，但加入正 SNR 组后总体次序反转。

在 1,024 个场景上校准后，另用 2,048 个场景评价。1% 校准目标下，Hybrid 的检测 / 实测帧虚警为 56.38% / 0.96%，
冻结 RSDR-Net 为 73.50% / 0.93%。两者检测概率的配对差为 −17.12 个百分点，
物理场景 95% 区间为 [−18.52, −15.76]。图 8(b) 给出全部四个校准目标的实测工作点。

CVED-Net 是按前期数据训练至 320 轮的单实例模型，以无噪目标为监督。主表结果同时受监督目标、训练数据和参数规模影响。
它在同噪声参考下的恢复误差包含了主动去噪造成的差异。

![图 S3　ISDRJ 各方法检测概率。](figures/FigS3.png)

![图 S4　ISDRJ 各方法恢复误差。](figures/FigS4.png)

![图 S5　ISCRJ 各方法检测概率。](figures/FigS5.png)

![图 S6　ISCRJ 各方法恢复误差。](figures/FigS6.png)

**五个固定实例在同一 DEV256 上的结果**

| Seed | $E_U$ | $D_S$ | $P_D$ (%) | Frame FA (%) |
| --- | --- | --- | --- | --- |
| 17 | 0.04312 | 0.05967 | 87.11 | 5.60 |
| 29 | 0.04588 | 0.06333 | 87.63 | 6.77 |
| 41 | 0.04078 | 0.05499 | 87.37 | 5.08 |
| 53 | 0.04158 | 0.05625 | 87.63 | 5.47 |
| 67 | 0.04289 | 0.05605 | 88.15 | 5.34 |

五实例恢复误差的均值与标准差为 0.04285 ± 0.00195，目标增量损伤为 0.05806 ± 0.00343。
48 格对照在每个条件复用 128 个父场景。在极端组与普通组中，Hybrid 的目标增量损伤均低于冻结 RSDR-Net，高于 U-Net-Tail。
十二类卷积实例的共同开发集对照见 Online Resource 1。

### 4.5 配对消融与未见机制

**两阶段的变化在正交形状与公共复增益上方向相反。** 在 2,048 个场景上，正交误差由 0.14030 降至 0.04845，
公共复增益误差由 0.00051 升至 0.00958。两项之和由 0.14081 降至 0.05803。精修使形状更接近参考，同时改变了沿目标方向的响应。

表 3 对重复转发给出七项重训消融。每项差值均为变体减同种子完整模型。表 4 则只取每个留一变体在未见机制上的结果。
两表以物理场景为单位给出配对 95% bootstrap 区间，其覆盖范围以实例 17 为条件。

**表 3　重复转发消融的配对差与区间（百分点）**

| 变体 | 极端 Δ检测 | 极端 Δ虚警 | 普通 Δ检测 | 普通 Δ虚警 |
| --- | --- | --- | --- | --- |
| stage1 only | -0.73 [-1.09, -0.39] | -0.94 [-1.69, -0.22] | -1.58 [-2.18, -1.02] | 1.71 [0.32, 3.07] |
| refiner only | -1.77 [-2.31, -1.27] | 13.56 [11.48, 15.75] | -0.23 [-0.40, -0.07] | 20.83 [17.85, 23.93] |
| alpha one | 0.12 [-0.19, 0.45] | 1.08 [0.28, 1.91] | 0.14 [0.04, 0.26] | 0.97 [-0.13, 2.10] |
| no damage | -0.16 [-0.61, 0.31] | -3.97 [-5.27, -2.70] | 0.21 [0.08, 0.35] | -6.08 [-7.88, -4.34] |
| no pc | -0.06 [-0.30, 0.17] | -0.61 [-1.39, 0.22] | -0.06 [-0.17, 0.03] | -0.22 [-1.29, 0.82] |
| no tail | 0.17 [-0.06, 0.42] | 0.48 [-0.17, 1.16] | 0.01 [-0.08, 0.10] | 0.52 [-0.23, 1.27] |
| no aux | -0.41 [-0.73, -0.11] | 1.31 [0.38, 2.27] | 0.04 [-0.10, 0.19] | 1.83 [0.49, 3.14] |

**表 4　未见机制上的配对差与区间（百分点）**

| 变体 | 极端 Δ检测 | 极端 Δ虚警 | 普通 Δ检测 | 普通 Δ虚警 |
| --- | --- | --- | --- | --- |
| leave ISDRJ | -0.36 [-0.63, -0.11] | 4.09 [3.08, 5.06] | -0.11 [-0.23, -0.01] | 3.98 [2.97, 4.99] |
| leave ISRRJ | -0.30 [-0.64, 0.03] | 0.72 [0.03, 1.47] | -0.78 [-1.11, -0.47] | 6.08 [4.42, 7.72] |
| leave ISCRJ | 0.13 [-0.11, 0.38] | -0.09 [-0.62, 0.39] | 0.01 [-0.04, 0.05] | 0.98 [0.02, 1.98] |

![图 8　(a) 表 3、4 的帧虚警差与物理场景区间。(b) 独立评价上的检测概率与实际帧虚警率。](figures/Fig8.png)

普通 SNR 组移除目标保护项后，三种机制的帧虚警率均下降，目标增量损伤却均上升。留出直接转发或重复转发后，模型在各自未见机制上的虚警增加。
循环转发的极端组虚警差区间跨零。完整的 576 项配对差覆盖波形、检测及虚警读数，见补充数据 S10。

![图 S7　DEV256 上精修前后差值的经验分布。在每个物理场景内先对五个训练实例平均，横轴为最终输出减第一阶段。](figures/FigS7.png)

推理期改变候选数而保持权重冻结时，近零正则的纯噪声改动在 $K=4,8,12,16$ 时分别为 1.9%、3.3%、4.5%、5.6%。
相应的次序统计量近似为 1.6%、2.8%、4.0%、5.1%。固定字典的噪声上界要求字典独立于噪声，而实际候选由同一噪声观测选出。
强制门为一的推理诊断与表 3 中固定门后重新训练回答不同问题。

在复数缩放检验中，相对误差均值为 $2.33\times10^{-5}$，第 95 百分位为 $8.72\times10^{-5}$。零训练图拉普拉斯筛查中，
强图约束相对置换图降低 $E_U$ 0.007472，相对原模型却增加 0.090604。边关系提供部分信息，在这一冻结配置上的总体损失仍高于原方法。

### 4.6 无干扰输入保持与计算开销

**纯噪声功率接近原值，逐样点波形仍可能改变。** 在 16 个物理场景上先汇总能量再求比，Hybrid 的纯噪声输出 / 输入功率为 0.98634，
相对改动能量为 0.00007208。Max-TF 的两个比值分别为 0.99121 与 0.003492。独立的 2,048 场景评价中，
Hybrid 实例 67 的 $E_\epsilon$ 为 $7.23\times10^{-5}$，
其余四个实例为 $4.44\times10^{-7}$ 至 $1.34\times10^{-6}$。实际修正幅度同时取决于提案大小及门的采用比例。

**表 5　同一 RTX 4060 上八个脉冲的恢复耗时**

| 模型 | 有效实参数 | 中位数 (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 17.0 |
| U-Net-Tail | 59,714 | 1.5 |
| RSDR-Net | 3.02 M | 25.5 |
| CVED-Net | 11.02 M | 43.0 |

参数量相近的 U-Net 与 U-Net-Tail 均有 59,714 个有效实参数。Hybrid 在该设备上比 U-Net-Tail 慢，比两个历史模型快。
上述耗时仅包含八脉冲恢复前向过程。

五实例 DEV 上，无干扰含目标帧的平均检测概率为 91.88%，纯噪声帧实测虚警率为 0.39%。这些统计量描述检测层面的保持，与波形误差采用不同分母。

## 5 结论

ReCoVP-Hybrid 对间歇采样转发干扰下的含噪波形先做结构化估计，再以复值残差精修。对同一背景中的目标增量逐记录分解后，
可以明确识别精修的收益与代价：正交形状失真下降，公共复增益误差上升，二者之和下降。对所选 256 轮实例，和普通 U-Net 的主要差距体现在较少的受扰帧虚警，
固定名义门限下的总体检测率很接近。与历史 RSDR-Net 比较时，严格低虚警工作点仍是后者的优势。

研究限于单目标仿真和给定场景分布。主表与重训练比较各使用一个实例，历史对照另有训练数据与监督差异。这里的独立门限评价回答了阈值迁移问题，尚缺在模型、
端点和报告指标全部锁定后对新场景的独立确认，也缺能检验同一结论的实测数据。

## 补充材料

[Online Resource 1](Online_Resource_1_补充材料.md) 提供逐条件数据、配对区间及各项实验的统计口径。

## 声明

**CRediT 作者贡献。** 详见随稿作者核定页。

**致谢与资助。** 由作者确认。

**利益冲突。** 由全体作者确认。

**数据与代码可用性。** 随稿提供逐条件汇总表、绘图源和数值溯源。原始波形及权重的访问安排由作者确定。

**生成式工具使用。** OpenAI Codex 辅助材料整理、文字修订、翻译、图表和计算核查。作者对论文的最终内容负责。

## 参考文献

[1] Wang X, Liu J, Zhang W, Fu Q, Liu Z, Xie X. Mathematic principles of interrupted-sampling repeater jamming (ISRJ). Science in China Series F: Information Sciences, 2007, 50(1): 113–123. https://doi.org/10.1007/s11432-007-2017-y

[2] Zhou C, Liu Q, Hu C. Time-frequency analysis techniques for recognition and suppression of interrupted sampling repeater jamming. Journal of Radars, 2019, 8(1): 100–106. https://doi.org/10.12000/JR18080

[3] Zhang Y, Jiu B, Peng X, Liu H, Jiang W. A new scheme of target detection for pulse Doppler radar in interrupted sampling repeater jamming environment. IET Radar, Sonar & Navigation, 2022, 16(11): 1836–1850. https://doi.org/10.1049/rsn2.12300

[4] Huang Q, Zhang L. Interrupted sampling repeater jamming suppression using complex-valued FISTA-Net. IEEE Transactions on Aerospace and Electronic Systems, 2026, 62: 3270–3286. https://doi.org/10.1109/TAES.2025.3646182

[5] Guo T, Zhan H, Su X, Wang T. Anti-interrupted sampling repeater jamming method for random pulse repetition interval and intra-pulse frequency agile radar. IET Radar, Sonar & Navigation, 2023, 17(12): 1796–1811. https://doi.org/10.1049/rsn2.12465

[6] Zhou Y, Zhou Z, Shi Q, Cui G, Fan P. Complementary ISAC waveform and filter design based on minimized AF sidelobes against interrupted sampling repeater jamming. Signal Processing, 2026, 245: 110574. https://doi.org/10.1016/j.sigpro.2026.110574

[7] Liu Y, Yu L, Wei Y. Parameter estimation and suppression of nonperiodic interrupted sampling repeater jamming based on joint transmit-receive design. Signal Processing, 2027, 253: 110998. https://doi.org/10.1016/j.sigpro.2026.110998

[8] Li J, Liu H, Wang W. An anti-interrupted sampling repeater jamming method based on SSFA-MCPC waveform design combined with segmented mismatched filtering. Progress In Electromagnetics Research C, 2026, 167: 254–264. https://doi.org/10.2528/PIERC26012303

[9] Chen J, Wu W, Xu S, Chen Z, Zou J. Band pass filter design against interrupted-sampling repeater jamming based on time-frequency analysis. IET Radar, Sonar & Navigation, 2019, 13(10): 1646–1654. https://doi.org/10.1049/iet-rsn.2018.5658

[10] Li J-M, Li B-Z. Anti-interrupted sampling repeater jamming via linear canonical Wigner distribution lightweight LFM detection. Signal Processing, 2026, 239: 110230. https://doi.org/10.1016/j.sigpro.2025.110230

[11] Su H, Bao Q, Pan J, Guo F, Hu W. Waveform domain adaptive matched filtering for suppressing interrupted sampling repeater jamming. IEEE Transactions on Aerospace and Electronic Systems, 2024, 60(6): 9247–9260. https://doi.org/10.1109/TAES.2024.3439493

[12] Liu Z, Liang W, Fu N, Qiao L, Zhang J. Interrupted sampling repeater jamming suppression based on Gaussian mixture model and sparse reconstruction. Digital Signal Processing, 2025, 161: 105132. https://doi.org/10.1016/j.dsp.2025.105132

[13] Wei S, Han H, Wei S, Zhang L, Zhou Y. ISRJ suppression using joint morphological component analysis and signal reconstruction based on jamming parameters estimation. IEEE Transactions on Aerospace and Electronic Systems, 2026, 62: 3773–3797. https://doi.org/10.1109/TAES.2025.3648973

[14] Wei S, Zhang H, Zhou Y, Zhang L. Multiple models fusion filtering for interrupted sampling repeated jamming suppression. Digital Signal Processing, 2026, 168: 105487. https://doi.org/10.1016/j.dsp.2025.105487

[15] Cai T T, Wang L. Orthogonal matching pursuit for sparse signal recovery with noise. IEEE Transactions on Information Theory, 2011, 57(7): 4680–4688. https://doi.org/10.1109/TIT.2011.2146090

[16] He X, Liao K, Peng S, Tian Z, Huang J. Interrupted-sampling repeater jamming-suppression method based on a multi-stages multi-domains joint anti-jamming depth network. Remote Sensing, 2022, 14(14): 3445. https://doi.org/10.3390/rs14143445

[17] Wang H, Chen B, Ye Q, Huang F. MREDNet: A multi-residual encoder-decoder network for recovering LFM interfered by intra-pulse retransmission interferences. Signal Processing, 2024, 217: 109329. https://doi.org/10.1016/j.sigpro.2023.109329

[18] Wang Y, Li Y, Zhou Z, Yu G, Li Y. An attention-guided complex-valued transformer for intra-pulse retransmission interference suppression. Remote Sensing, 2024, 16(11): 1989. https://doi.org/10.3390/rs16111989

[19] Dai G, Yang X, Huan S, Chen Z, Peng C, Xu Y. End-to-end interrupted sampling repeater jamming countermeasure network under low signal-to-noise ratio. Sensors, 2025, 25(13): 3925. https://doi.org/10.3390/s25133925

[20] Wu Y, Duan L, Yang L, Liu Z, Xing M, Quan Y. Fine-grained recognition and suppression of ISRJ based on UNet-A. IEEE Geoscience and Remote Sensing Letters, 2024, 21: 1–5. https://doi.org/10.1109/LGRS.2024.3448611

[21] Wang G, Lv Q, Liu L, Yang R, Bie B, Wu Y, Quan Y. An end-to-end deep learning framework for separation and parameter measurement of composite intermittent sampling repeater jamming. Aerospace Science and Technology, 2026, 168: 111218. https://doi.org/10.1016/j.ast.2025.111218

[22] Wu Z, Ji T, Cao Y, Zhang L, Zhou C, Yang L. Suppression of radar compound interrupted sampling and repeating jamming based on self-supervised learning method. IEEE Transactions on Aerospace and Electronic Systems, 2025, 61(4): 9374–9391. https://doi.org/10.1109/TAES.2025.3555247

[23] Zhang H, Wei S, Wei S, Zhang L, Ren P, Zhou Y. Intensive interrupted sampling repeater jamming detection based on Transformer–CFAR fusion detection model. IEEE Transactions on Radar Systems, 2024, 2: 936–949. https://doi.org/10.1109/TRS.2024.3465017

[24] Fuchs A, Rock J, Tóth M, Meissner P, Pernkopf F. Complex-valued convolutional neural networks for enhanced radar signal denoising and interference mitigation. In: Proc. IEEE Radar Conference (RadarConf21), 2021: 1–6. https://doi.org/10.1109/RadarConf2147009.2021.9455296

[25] Ristea N-C, Anghel A, Ionescu R T. Estimating the magnitude and phase of automotive radar signals under multiple interference sources with fully convolutional networks. IEEE Access, 2021, 9: 153491–153507. https://doi.org/10.1109/ACCESS.2021.3128151

[26] Wang J, Li R, He Y, Yang Y. Prior-guided deep interference mitigation for FMCW radars. IEEE Transactions on Geoscience and Remote Sensing, 2022, 60: 5118316. https://doi.org/10.1109/TGRS.2022.3211605

[27] Wang J, Li R, Zhang X, He Y. Interference mitigation for automotive FMCW radar based on contrastive learning with dilated convolution. IEEE Transactions on Intelligent Transportation Systems, 2024, 25(1): 545–558. https://doi.org/10.1109/TITS.2023.3306576

[28] Rameez M, Javadi S, Dahl M, Pettersson M I. Evaluating deep learning approaches for mitigating interference in automotive radar systems. Computers and Electrical Engineering, 2026, 140: 111496. https://doi.org/10.1016/j.compeleceng.2026.111496

[29] Shlezinger N, Whang J, Eldar Y C, Dimakis A G. Model-based deep learning. Proceedings of the IEEE, 2023, 111(5): 465–499. https://doi.org/10.1109/JPROC.2023.3247480

[30] Zhang J, Ghanem B. ISTA-Net: Interpretable optimization-inspired deep network for image compressive sensing. In: Proc. IEEE/CVF CVPR, 2018: 1828–1837. https://doi.org/10.1109/CVPR.2018.00196

[31] Kovács P, Bognár G, Huber C, Huemer M. VPNET: Variable projection networks. International Journal of Neural Systems, 2022, 32(1): 2150054. https://doi.org/10.1142/S0129065721500544

[32] Meng Y, Yu L, Wei Y. Interrupted sampling repeater jamming suppression based on multiple extended complex-valued convolutional auto-encoders. IET Radar, Sonar & Navigation, 2024, 18(8): 1274–1290. https://doi.org/10.1049/rsn2.12568

[33] Lei C, Ke W, Xiaoyi P, Zhaoyu G, Shunping X. Interrupted sampling repeater jamming suppression based on point-wise temporal classification and sparse signal reconstruction. IET Radar, Sonar & Navigation, 2026, 20(1): e70251. https://doi.org/10.1049/rsn2.70251

[34] Wei S, Han H, Zhang H, Wei S, Zhou Y, Zhang L. Interrupted sampling repeater jamming suppression for wideband radar with MCA-ADMM-Net. IEEE Transactions on Neural Networks and Learning Systems, 2026: 1–15. https://doi.org/10.1109/TNNLS.2026.3736439

[35] Liu M, Gao X, Qiu X, Zhao Y. Structure-informed deep filtering for radar HRRP ISRJ mitigation. IEEE Signal Processing Letters, 2026, 33: 3601–3605. https://doi.org/10.1109/LSP.2026.3726844

[36] He K, Zhang X, Ren S, Sun J. Deep residual learning for image recognition. In: Proc. IEEE CVPR, 2016: 770–778. https://doi.org/10.1109/CVPR.2016.90

[37] Wang X, Yu K, Dong C, Loy C C. Recovering realistic texture in image super-resolution by deep spatial feature transform. In: Proc. IEEE/CVF CVPR, 2018: 606–615.

[38] Ronneberger O, Fischer P, Brox T. U-Net: Convolutional networks for biomedical image segmentation. In: Proc. MICCAI, 2015: 234–241. https://doi.org/10.1007/978-3-319-24574-4_28

[39] Wu Y, He K. Group normalization. In: Proc. ECCV, 2018: 3–19.

[40] Golub G H, Pereyra V. The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. SIAM Journal on Numerical Analysis, 1973, 10(2): 413–432. https://doi.org/10.1137/0710036

[41] Golub G, Pereyra V. Separable nonlinear least squares: the variable projection method and its applications. Inverse Problems, 2003, 19(2): R1–R26. https://doi.org/10.1088/0266-5611/19/2/201

[42] O'Leary D P, Rust B W. Variable projection for nonlinear least squares problems. Computational Optimization and Applications, 2013, 54(3): 579–593. https://doi.org/10.1007/s10589-012-9492-9

[43] Trabelsi C, Bilaniuk O, Zhang Y, et al. Deep complex networks. In: Proc. ICLR, 2018.

[44] Cohen T, Welling M. Group equivariant convolutional networks. In: Proc. ICML, PMLR 48, 2016: 2990–2999.

[45] Chen Z, Badrinarayanan V, Lee C-Y, Rabinovich A. GradNorm: Gradient normalization for adaptive loss balancing in deep multitask networks. In: Proc. ICML, PMLR 80, 2018: 794–803.

[46] Kingma D P, Ba J. Adam: A method for stochastic optimization. In: Proc. ICLR, 2015.

[47] Efron B. Bootstrap methods: Another look at the jackknife. The Annals of Statistics, 1979, 7(1): 1–26. https://doi.org/10.1214/aos/1176344552

[48] Gu J, Dong C. Interpreting super-resolution networks with local attribution maps. In: Proc. IEEE/CVF CVPR, 2021: 9199–9208.

[49] Kornblith S, Norouzi M, Lee H, Hinton G. Similarity of neural network representations revisited. In: Proc. ICML, PMLR 97, 2019: 3519–3529.

[50] Luo Y, Mesgarani N. Conv-TasNet: Surpassing ideal time-frequency magnitude masking for speech separation. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2019, 27(8): 1256–1266. https://doi.org/10.1109/TASLP.2019.2915167

[51] Zhang K, Zuo W, Chen Y, Meng D, Zhang L. Beyond a Gaussian denoiser: Residual learning of deep CNN for image denoising. IEEE Transactions on Image Processing, 2017, 26(7): 3142–3155. https://doi.org/10.1109/TIP.2017.2662206

[52] Zamir S W, Arora A, Khan S, Hayat M, Khan F S, Yang M-H, Shao L. Multi-stage progressive image restoration. In: Proc. IEEE/CVF CVPR, 2021: 14821–14831.

[53] Guo S, Yan Z, Zhang K, Zuo W, Zhang L. Toward convolutional blind denoising of real photographs. In: Proc. IEEE/CVF CVPR, 2019: 1712–1722.

[54] Wang X, Chan K C K, Yu K, Dong C, Loy C C. EDVR: Video restoration with enhanced deformable convolutional networks. In: Proc. IEEE/CVF CVPR Workshops, 2019.

[55] Karniadakis G E, Kevrekidis I G, Lu L, Perdikaris P, Wang S, Yang L. Physics-informed machine learning. Nature Reviews Physics, 2021, 3: 422–440. https://doi.org/10.1038/s42254-021-00314-5

[56] Zhu B, Liu J Z, Cauley S F, Rosen B R, Rosen M S. Image reconstruction by domain-transform manifold learning. Nature, 2018, 555: 487–492. https://doi.org/10.1038/nature25988

[57] Bouthillier X, Delaunay P, Bronzi M et al (2021) Accounting for variance in machine learning benchmarks. Proceedings of Machine Learning and Systems 3. https://proceedings.mlsys.org/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html

## 附录 A　数学证明

**命题1的证明。** 令$\boldsymbol A=\boldsymbol B\boldsymbol\Lambda^{-1/2}$，
则$\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda=\boldsymbol\Lambda^{1/2}(\boldsymbol A^H\boldsymbol A+\boldsymbol I)\boldsymbol\Lambda^{1/2}$，
于是$$\boldsymbol P=\boldsymbol A(\boldsymbol A^H\boldsymbol A+\boldsymbol I)^{-1}\boldsymbol A^H .$$设$\boldsymbol A=\boldsymbol U\boldsymbol\Sigma\boldsymbol V^H$为奇异值分解，
则$\boldsymbol P=\boldsymbol U\boldsymbol\Sigma(\boldsymbol\Sigma^H\boldsymbol\Sigma+\boldsymbol I)^{-1}\boldsymbol\Sigma^H\boldsymbol U^H$，
其特征值为$\sigma_k^2/(1+\sigma_k^2)\in[0,1)$及$N-K$个零。$\boldsymbol P$显然为Hermitian半正定矩阵，
迹等于非零特征值之和。由于特征值严格小于1，
$\|\boldsymbol P\boldsymbol y\|_2\le\frac{\sigma_1^2}{1+\sigma_1^2}\|\boldsymbol y\|_2$，
且$\boldsymbol I-\boldsymbol P$的特征值位于$(0,1]$，为非扩张算子。若某个$\sigma_k\in(0,\infty)$，
则对应特征值$\sigma_k^2/(1+\sigma_k^2)\neq\{\sigma_k^2/(1+\sigma_k^2)\}^2$，
故$\boldsymbol P^2\neq\boldsymbol P$。证毕。

**命题2的证明。** 由$\widehat{\boldsymbol u}_1=(\boldsymbol I-\boldsymbol P)\boldsymbol y$和$\boldsymbol u=\boldsymbol s+\boldsymbol\epsilon$，
$$\widehat{\boldsymbol u}_1-\boldsymbol u=(\boldsymbol I-\boldsymbol P)\boldsymbol j-\boldsymbol P(\boldsymbol s+\boldsymbol\epsilon).$$以$\boldsymbol c^\star$表示$\boldsymbol j$在$\operatorname{span}(\boldsymbol B)$上的最小二乘系数（$\boldsymbol B$列不满秩时取最小范数解），
则$\boldsymbol j_\perp=\boldsymbol j-\boldsymbol B\boldsymbol c^\star$满足$\boldsymbol B^H\boldsymbol j_\perp=\boldsymbol0$，
从而$\boldsymbol P\boldsymbol j_\perp=\boldsymbol0$。
又$$(\boldsymbol I-\boldsymbol P)\boldsymbol B=\boldsymbol B-\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol B^H\boldsymbol B=\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda,$$代入即得式（20）。
证毕。

**命题3的证明。** 设$c=|c|e^{\mathrm j\varphi}\neq0$。(i) 由式（12），
$r(c\boldsymbol y)=|c|r(\boldsymbol y)$，
$\boldsymbol x'=e^{\mathrm j\varphi}\boldsymbol x$。(ii) 式（13）中$|x_n'|=|x_n|$，
$a_n'=a_n$，$\ell_n'=x_n'x_{n-1}'^{*}=\ell_n$，故特征编码器输出、候选位置（在相同并列规则下）、时延、
窗与$\boldsymbol B$均不变；
$\rho_k'=|\boldsymbol b_k^He^{\mathrm j\varphi}\boldsymbol x|^2/\widehat\sigma'^2=\rho_k$（稳健离差只依赖距离，
不受旋转影响），故$\boldsymbol\Lambda$不变。(iii) 正规方程右端乘以$e^{\mathrm j\varphi}$，
故$\widehat{\boldsymbol c}'=e^{\mathrm j\varphi}\widehat{\boldsymbol c}$，
$\widehat{\boldsymbol j}_1'=|c|r\boldsymbol B e^{\mathrm j\varphi}\widehat{\boldsymbol c}=c\widehat{\boldsymbol j}_1$，
$\widehat{\boldsymbol u}_1'=c\widehat{\boldsymbol u}_1$。
(iv) 第二阶段输入$\boldsymbol r_1'=e^{\mathrm j\varphi}\boldsymbol r_1$，
$\boldsymbol j_1'=e^{\mathrm j\varphi}\boldsymbol j_1$；
条件特征$\boldsymbol\psi$中的对数幅值、共轭积均不变；无偏置复卷积、复数线性插值、平均池化与相位旋转交换；
门$\boldsymbol g$的输入$|\boldsymbol v|$不变，故每层输出乘以$e^{\mathrm j\varphi}$。
标量门输入中的能量比与峰均比不变，故$\alpha'=\alpha$。
于是$\boldsymbol\delta_2'=|c|r\alpha e^{\mathrm j\varphi}\widetilde{\boldsymbol\delta}=c\boldsymbol\delta_2$，
$F_\theta(c\boldsymbol y)=c\widehat{\boldsymbol u}_1-c\boldsymbol\delta_2=cF_\theta(\boldsymbol y)$。
证毕。
