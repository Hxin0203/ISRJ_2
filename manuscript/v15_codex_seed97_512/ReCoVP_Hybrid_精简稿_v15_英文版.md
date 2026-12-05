# Waveform restoration under interrupted-sampling repeater jamming with a same-noise reference, regularized variable projection and complex residual refinement

Xin Huang<sup>1</sup>, Houhong Xiang<sup>1,*</sup>, Bilei Zhou<sup>2</sup>, Xiaolu Zeng<sup>3</sup>

<sup>1</sup> School of Computer Science and Information Engineering, Hefei University of Technology, Hefei 230601, China.

<sup>2</sup> Air Force Early Warning Academy, Wuhan 430019, China.

<sup>3</sup> School of Information and Electronics, Beijing Institute of Technology, Beijing 100081, China.

Correspondence to Houhong Xiang (hhxiang@hfut.edu.cn). The byline and author details await confirmation by all authors.

## Abstract

A target echo and an interrupted-sampling repeater signal share local chirp structure. Removing a component that matches the transmit template can therefore alter the target itself. We study selective restoration before pulse compression and define the reference as the interference-free observation retaining the noise realized at the receiver. The proposed ReCoVP-Hybrid first restricts the correction to a local dictionary estimated from the observation and the known template. Regularized variable projection determines the complex coefficients within this dictionary. A phase-equivariant complex network then estimates a residual correction from the preliminary restoration and the component already removed. To measure what happens to the target, we add it to the same interference and noise background, process both observations, and separate the change in output into common complex-gain and orthogonal shape components. In single-target simulations, refinement reduced shape distortion on average, although common complex-gain error increased. At a common nominal detector threshold, the model achieved detection rates close to those of convolutional baselines with similar parameter counts and produced fewer false alarms on jammed target-absent frames. With thresholds calibrated separately, the model retained a detection advantage over both convolutional baselines, while differences in achieved false alarms depended on the operating point. Detection approached saturation at ordinary signal-to-noise ratios and fell substantially in the weakest stratum. Together, target-increment distortion, modification of interference-free inputs, and the operating point actually attained by the receiver characterize the consequences of restoration.

**Keywords** Interrupted-sampling repeater jamming, selective waveform restoration, variable projection, complex networks, target increments, frame false alarms

## 1 Introduction

Pulse compression concentrates energy matching the transmitted waveform into range peaks. Retransmitted segments can produce prominent responses alongside the true echo [1,2]. When the two overlap in time, removing a strongly matched component may attenuate either one. Distinguishing these outcomes requires specifying which waveform an ideal receiver should retain.

One line of work changes the transmitted waveform or pulse timing [3]. With a fixed transmit template, receiver-side approaches exploit time–frequency locality [4,5], sparse reconstruction [6] or adaptive filtering in the waveform domain [7]. Learned alternatives include multidomain cascades, residual encoder–decoders and complex attention [8,9,10]. CVED-Net, introduced by Dai et al., supervises both time- and pulse-compression-domain outputs against a noise-free echo [11]. Denoising can improve that particular estimate while changing the background presented to a detector calibrated for receiver noise.

Model-based methods constrain different representations through complex sparse unrolling and wideband component separation [12,13], pointwise classification followed by reconstruction [14], or structural filtering of range profiles [15]. For a complex waveform before compression, three questions remain distinct. What changes in an interference-free observation? What response is preserved when a weak target is added? How do these waveform changes affect both detection and false alarms? An average reconstruction error combines the effects.

We retain the realized receiver noise in the reference. Variable projection [16,17] restricts the initial correction to a local template dictionary, and a complex network estimates what the dictionary leaves behind. The intermediate waveform allows us to measure how refinement redistributes shape and gain errors using the same trained weights. We first define the observation and its paired target increment, then derive the constraints on the two stages, and finally examine their consequences at a common nominal threshold and at independently calibrated operating points.

## 2 Observations, references and outcomes

### 2.1 Received waveforms and their spectral representation

Let $p(t)$ be the known transmit template of duration $T_p$ and bandwidth $B$, with linear chirp slope $\mu=B/T_p$. For a single moving target, $a_0$, $\tau_0$ and $f_d$ denote complex amplitude, round-trip delay and within-group Doppler frequency. Pulses are separated by $T_r$. The received signal in pulse $m$ is

<a id="E001"></a>

$$
y_m(t)=s_m(t)+j_m(t)+\epsilon_m(t),\qquad s_m(t)=a_0p(t-\tau_0)\exp\{j2\pi f_d(mT_r+t)\}. \tag{1}
$$

Here $j_m$ denotes interference and $\epsilon_m$ receiver noise. Direct, repetitive and cyclic retransmission are the three observation families, denoted by ISDRJ, ISRRJ and ISCRJ. The target and noise definitions apply to all three. Sample each pulse at $N$ points and zero-pad the finite record. With $J_m[\ell]$ and $P[\ell]$ the discrete Fourier coefficients of the interference component and the template, the interference contribution to the compressed response is

<a id="E002"></a>

$$
J_m[\ell]=\sum_{n=0}^{N-1}j_m[n]\exp(-j2\pi n\ell/L),\qquad r_{jp,m}[k]=\frac1L\sum_{\ell=0}^{L-1}J_m[\ell]P[\ell]^*\exp(j2\pi k\ell/L). \tag{2}
$$

Equation (2) follows from the finite Fourier expansion and correlation theorem, with transform length $L$ sufficient for linear correlation. The spectral components add with their phases, so residuals of similar energy can produce different correlation peaks. Given a local template dictionary $\mathbf B_m$ for the observation, all three families admit the following receiver-side decomposition:

<a id="E003"></a>

$$
\mathbf j_m=\mathbf B_m\mathbf c_m^\star+\mathbf j_{\perp,m},\qquad \mathbf B_m^H\mathbf j_{\perp,m}=\mathbf0. \tag{3}
$$

Any least-squares representation gives a valid $\mathbf c_m^\star$. The orthogonal residual is the component outside the selected span. The model estimates its dictionary from the observation. Family labels are used for evaluation. Figure 1 shows how target and interference presence vary within a physical scene.

![Fig. 1](figures/Fig1_observations_en.png)

**Fig. 1.** Observations derived from one parent. A horizontal contrast adds the target to a fixed background. A vertical contrast adds interference at a fixed target state. All three families use the same four-state pairing.

### 2.2 Estimation with a same-noise reference

Write $\mathbf y=\mathbf u+\mathbf j$, where $\mathbf u=\mathbf s+\boldsymbol\epsilon$ contains the noise realized in that observation. Let $F$ be the restorer and $C(\mathbf y)=\mathbf y-F(\mathbf y)$ its correction. On simulated data with known support, let $\Pi_0$ select interference-free samples and $\Pi_1=\mathbf I-\Pi_0$. Since $\Pi_0\mathbf j=0$ and the two supports are orthogonal,

<a id="E004"></a>

$$
F(\mathbf y)-\mathbf u=\mathbf j-C(\mathbf y),\qquad \|F(\mathbf y)-\mathbf u\|^2=\|\Pi_0 C(\mathbf y)\|^2+\|\Pi_1[\mathbf j-C(\mathbf y)]\|^2. \tag{4}
$$

For random observations with finite second moments, conditional expectation minimizes the unweighted squared error. Conditioning on $\mathbf Y$ fixes its value and gives

<a id="E005"></a>

$$
F_{\rm MMSE}(\mathbf y)=\mathbb E[\mathbf U\mid\mathbf Y=\mathbf y] =\mathbf y-\mathbb E[\mathbf J\mid\mathbf Y=\mathbf y]. \tag{5}
$$

This identity specifies the supervised target. At interference-free samples the ideal reference equals the input. Training also uses sample-dependent normalization and additional losses, so (5) does not establish that the trained network attains the conditional mean or leaves the noise distribution unchanged.

### 2.3 Four-state contrasts and target fidelity

Stack pulses by row into matrices. Let $a,b\in\{0,1\}$ indicate target and interference presence. The four observations share the underlying target, interference and noise realizations:

<a id="E006"></a>

$$
\mathbf Y_{ab}=a\mathbf S+b\mathbf J+\mathbf E,\qquad \mathbf U_{ab}=a\mathbf S+\mathbf E,\qquad a,b\in\{0,1\}. \tag{6}
$$

Apply the processor separately to each state and write $\widehat{\mathbf U}_{ab}=F(\mathbf Y_{ab})$. Subtracting the two outputs on the jammed background gives the target increment $\mathbf D$. With $\mathbf U=\mathbf S+\mathbf E$, target-increment and background errors satisfy

<a id="E007"></a>

$$
\begin{gathered}
\mathbf D=\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01},\qquad \mathbf D-\mathbf S=-[C(\mathbf Y_{11})-C(\mathbf Y_{01})],\\
\widehat{\mathbf U}_{11}-\mathbf U=(\widehat{\mathbf U}_{01}-\mathbf E)+(\mathbf D-\mathbf S).
\end{gathered} \tag{7}
$$

Write $\mathbf A_0=\widehat{\mathbf U}_{01}-\mathbf E$ for the background error and $\mathbf H_0=\mathbf D-\mathbf S$ for the increment error. Squaring the total error gives their squared norms and the cross term $2\operatorname{Re}\langle\mathbf A_0,\mathbf H_0\rangle$. A decrease in total error alone does not identify a change in the target increment. For $\mathbf S\ne0$, use the Frobenius inner product $\langle A,B\rangle=\operatorname{tr}(A^HB)$ to define $g=\langle\mathbf S,\mathbf D\rangle/\|\mathbf S\|_F^2$ and $\mathbf Q=\mathbf D-g\mathbf S$. Orthogonality gives

<a id="E008"></a>

$$
D_S=\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2} =|g-1|^2+\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2},\qquad |g-1|^2=(|g|-1)^2+2|g|(1-\cos\arg g). \tag{8}
$$

The first term measures common complex gain and the second measures distortion unexplained by any single such gain. At $g=0$ the polar expression is interpreted by continuity. We also report restoration error $E_U$ on jammed target-present observations, pooled modification $E_0$ of both unjammed states and noise-only modification $E_\epsilon$:

<a id="E009"></a>

$$
\begin{gathered}
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\|\mathbf U\|_F^2},\qquad E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\|\mathbf E\|_F^2},\\
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2} {\|\mathbf E\|_F^2+\|\mathbf U\|_F^2}.
\end{gathered} \tag{9}
$$

A numerical floor $\varepsilon_0$ applies to error denominators. Following the peak-contrast convention of Meng et al. [18], let $P_v[k]$ be pulse-averaged range power after compression, $k_\star$ the peak cell of the target alone and $\mathcal I$ the set of valid lags. The signal-to-jamming ratio improvement factor (SJRIF) is

<a id="E010"></a>

$$
A(v)=\frac{P_v[k_\star]}{\max_{k\in\mathcal I,\;k\ne k_\star} P_v[k]},\qquad \mathrm{SJRIF}=10\log_{10}\frac{A(\widehat{\mathbf U}_{11})}{A(\mathbf Y_{11})}. \tag{10}
$$

An off-target cell may contain a main-lobe shoulder, a sidelobe or noise. Equation (10) thus measures the change in peak contrast. Detection and frame false alarms require separate downstream measurements.

## 3 Regularized variable projection and complex residual refinement

### 3.1 A finite dictionary and a second correction

The decomposition in (3) motivates two stages. In contrast with direct convolutional regression and fixed-depth algorithm unrolling [12,13], the first stage learns the quantities defining the representation and solves for complex coefficients within it. The second correction may leave that column space. Its effect can be measured against the first-stage output of the same trained instance. For one pulse,

<a id="E011"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\quad \widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\quad \boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\quad \widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2 . \tag{11}
$$

Here $\widehat{\mathbf j}_1$ is the component removed first, $\widehat{\mathbf u}_1$ the observable intermediate output and $\boldsymbol\delta_2$ the second correction. Inference requires the received waveform and the known transmit template. Figure 2 shows the data flow.

### 3.2 Invariant features, dictionary estimation and variable projection

Each nonzero pulse is first normalized by its root-mean-square (RMS) amplitude. The physical scale is restored when the correction returns to the observation domain. Set $r=1$ and $\mathbf x=\mathbf0$ for a zero input. For nonzero input,

<a id="E012"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_n |y_n|^2\right)^{1/2},\qquad \mathbf x=\mathbf y/r(\mathbf y). \tag{12}
$$

Let $\widetilde{\mathbf p}$ denote the unit-energy template. Its correlation magnitude $a_n$ and the adjacent-sample conjugate product $\ell_n$ are invariant to a common phase rotation. The real input features are

<a id="E013"></a>

$$
a_n=|(\mathbf x\star\widetilde{\mathbf p})_n|,\quad \ell_n=x_nx_{n-1}^*,\quad \ell_0=0,\qquad \boldsymbol\phi_n=[\,|x_n|,\ a_n,\ \operatorname{Re}\ell_n,\ \operatorname{Im}\ell_n\,]^\top . \tag{13}
$$

A real U-Net with group normalization [19,20] produces a shared representation $\mathbf h$. The candidate index $n_k$ identifies a selected peak, whereas $a_n$ denotes a magnitude. A descriptor $\widetilde{\mathbf h}_k$ collects local features, position and pooled features to give a bounded delay adjustment,

<a id="E014"></a>

$$
\tau_k=n_k+\Delta_\tau\tanh f_\tau(\widetilde{\mathbf h}_k). \tag{14}
$$

Let $\mathbf f$ be the vector of discrete Fourier frequencies in transform order, in cycles per sample. Let $\mathcal T_N$ retain the first $N$ inverse-transform samples and let $\widetilde{\mathbf P}$ be the spectrum of the zero-padded template. The candidate template is

<a id="E015"></a>

$$
\mathbf t_k=\mathcal T_N\mathcal F_{N_{\rm fft}}^{-1} \big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\big]. \tag{15}
$$

The window network combines shared features with local candidate-dependent features to estimate a real window $\mathbf m_k$. The following normalization bounds each column norm by one. A column need not identify a unique physical component.

<a id="E016"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+\varepsilon_b}, \qquad \mathbf B=[\,\mathbf b_1,\ldots,\mathbf b_K\,],\qquad \|\mathbf b_k\|_2\le1. \tag{16}
$$

Candidates are selected from the observation, so even noise can yield unusually large selected matches. Let $\widehat\sigma^2$ be the median squared distance to a robust center divided by $\ln 2$. Define matched evidence $\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$ and let $v_k$ be a learned adjustment. The model uses positive diagonal weights,

<a id="E017"></a>

$$
z_k=v_k+\kappa_r[\ln(1+\rho_0)-\ln(1+\rho_k)],\qquad \lambda_k=\lambda_0+\exp\!\big[z_{\max}\tanh(z_k/z_{\max})\big],\qquad \boldsymbol\Lambda=\operatorname{diag}(\lambda_k). \tag{17}
$$

For fixed $v_k$, $\lambda_k$ decreases as $\rho_k$ increases. Conditional on $\mathbf B$ and $\boldsymbol\Lambda$, variable projection gives a strictly convex complex quadratic subproblem:

<a id="E018"></a>

$$
\begin{gathered}
\widehat{\mathbf c}=\arg\min_{\mathbf c}\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2 +\mathbf c^H\boldsymbol\Lambda\mathbf c\right) =(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\\
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\qquad \mathbf P=\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H .
\end{gathered} \tag{18}
$$

Set $\mathbf A=\mathbf B\boldsymbol\Lambda^{-1/2}$. Its singular value decomposition gives the nonzero eigenvalues of $\mathbf P$ as $\gamma_k^2/(1+\gamma_k^2)$ for nonzero singular values $\gamma_k$ of $\mathbf A$. The fixed-representation correction is a strict contraction and $\mathbf I-\mathbf P$ is nonexpansive. For white noise independent of the representation, the ratio of expected correction and input energies conditional on that representation is $\operatorname{tr}(\mathbf P^2)/N<K/N$. Selecting the largest of independent exponential energies instead gives an order-statistic scale of approximately $K[1+\ln(N/K)]/N$. Correlated candidates need not follow this ideal approximation.

A samplewise bound remains valid for an observation-dependent dictionary. Write $\lambda_{\min}=\min_k\lambda_k$. Using $\|\mathbf B\|_2^2\le K$, the bound $1/\lambda_{\min}$ on the regularized inverse norm, and $\|\mathbf x\|_2^2=N$ gives

<a id="E019"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2} \le \frac{K\widehat\sigma^2}{N\lambda_{\min}^2}\sum_{k=1}^K\rho_k . \tag{19}
$$

Let $\mathbf G=\mathbf B^H\mathbf B$. Substitute (3) into the preliminary restoration error and re-estimate the operators $\mathbf P_1,\mathbf P_0$ on jammed inputs with and without the target. Writing $\boldsymbol\eta_1=F_1(\mathbf y_{11})-F_1(\mathbf y_{01})-\mathbf s$ for the target-increment error of the preliminary restoration $F_1$ gives

<a id="E020"></a>

$$
\begin{gathered}
\widehat{\mathbf u}_1-\mathbf u=\mathbf B(\mathbf G+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\mathbf c^\star +\mathbf j_\perp-\mathbf P(\mathbf s+\boldsymbol\epsilon),\\
\boldsymbol\eta_1=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}.
\end{gathered} \tag{20}
$$

The first line separates shrinkage, out-of-span residual and reference leakage. The second line shows that adding a target also changes the operator. A strong target can match the template closely, so matched evidence alone cannot guarantee target preservation.

### 3.3 Complex refinement and scaling equivariance

The complex refiner receives the normalized preliminary restoration and removed component. Complex convolution is implemented by bilinear combinations of its real and imaginary parts [21] and modulated by a real-valued gate. The conditions $\boldsymbol\psi$ comprise two log magnitudes and the real and imaginary parts of both the preliminary return's lag product and the cross-product between the two inputs. With convolution output $\mathbf v$ and smoothed magnitude $|\cdot|_{\varepsilon_v}$,

<a id="E021"></a>

$$
\mathbf v=\mathbf W*\mathbf z,\qquad \mathbf g=\operatorname{sigmoid}\!\left(\operatorname{SiLU}\left(\mathcal K[\ln(|\mathbf v|_{\varepsilon_v}+\varepsilon_l),\boldsymbol\psi]\right)\right),\qquad \mathbf z^+=\mathbf g\odot\mathbf v . \tag{21}
$$

The minimum of $\operatorname{SiLU}$ is approximately $-0.27846$, placing the feature gate in $[0.4308,1)$. The feature gate itself cannot approach zero. A separate pulse gate $\alpha$, driven by the descriptor $\widetilde{\mathbf h}_\alpha$, scales the entire proposed correction:

<a id="E022"></a>

$$
\alpha=\operatorname{sigmoid} f_\alpha(\widetilde{\mathbf h}_\alpha),\qquad \boldsymbol\delta_2=r\alpha\widetilde{\boldsymbol\delta},\qquad F(c\mathbf y)=cF(\mathbf y). \tag{22}
$$

For $c=|c|e^{j\varphi}\ne0$, normalization leaves only $e^{j\varphi}$. The real windows, regularizer and conditioning gates are invariant, while the coefficient solve, bias-free complex convolutions and linear resampling commute with that phase. Restoring the RMS reinstates $|c|$. Equation (22) describes homogeneous normalization in exact arithmetic under identical tie rules. Refinement can leave $\operatorname{span}(\mathbf B)$, so the bound in (19) applies only to the first output. For a given dictionary the Gram matrix costs $O(NK^2)$ and the dense solve costs $O(K^3)$, in addition to the template transforms and convolutions.

### 3.4 Supervision on matched backgrounds

In each state the desired correction is $\mathbf j^\star_{ab}=b\mathbf j$ and the desired output is $\mathbf u_{ab}=a\mathbf s+\boldsymbol\epsilon$. Write $\mathcal H$ for pulse compression, $\|z\|_w^2=\|z\|^2/\max(\|w\|^2,\varepsilon_L)$, and use angle brackets to average over the applicable records and states. The jammed target-absent residual is $\mathbf e_{01}=\mathbf j-C(\mathbf y_{01})$. Let $q_l$ denote the largest $L_t$ cell-to-noise power ratios in decibels in the valid region $\mathcal I_{\rm val}$ of its range–Doppler power map. With nominal reference $q_0$ and smoothing scale $\tau_\ell$, the four terms are

<a id="E023"></a>

$$
\begin{gathered}
\mathcal L_{\rm wav}(C)=\big\langle\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_{\mathbf u_{ab}}^2\big\rangle,\quad \mathcal L_{\rm pc}(C)=\big\langle\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_{\mathcal H\mathbf u_{ab}}^2\big\rangle,\\
\mathcal L_{\rm tar}(C)=\big\langle\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_{\mathbf s}^2\big\rangle,\quad \mathcal L_{\rm tail}(C)=q_0^{-1}\big\langle[\,\tau_\ell\ln(1+e^{(q_l-q_0)/\tau_\ell})-\tau_\ell\ln2\,]_+\big\rangle_l .
\end{gathered} \tag{23}
$$

The waveform and compressed losses constrain correction errors in two representations. The target term measures how adding a target changes the correction on the same background. The tail term counts exceedances of the nominal reference. The same stage objective supervises the intermediate and final corrections with fixed weights:

<a id="E024"></a>

$$
\begin{gathered}
\mathcal L_{\rm stage}(C)=\mathcal L_{\rm wav}(C)+\omega_{\rm pc}\mathcal L_{\rm pc}(C) +\omega_{\rm tar}\mathcal L_{\rm tar}(C)+\omega_{\rm tail}\mathcal L_{\rm tail}(C),\\
\mathcal L=\mathcal L_{\rm stage}(C_{\rm final})+\omega_{\rm aux}\mathcal L_{\rm stage}(C_1).
\end{gathered} \tag{24}
$$

The empirical question is whether this objective improves restoration and detection together, and at what waveform and computational cost. We specify the frozen endpoint and evaluation protocols before presenting waveform examples, comparisons across conditions and within-model evidence.

## 4 Experiments and results

### 4.1 Data, frozen endpoint and evaluation protocols

Signal-to-noise ratio (SNR), jamming-to-signal ratio (JSR) and jamming-to-noise ratio (JNR) describe the power relationships. Table 1 specifies the simulation and sampling protocols. Table 2 gives the model and Adam optimization settings [22]. Pulses, intensity transformations and interference families share underlying scenes. The statistical unit is therefore the physical parent scene. The common nominal protocol uses two-dimensional cell-averaging constant false-alarm rate detection (CA-CFAR) [23]. A target-present frame counts once if the target window contains a hit. A jammed target-absent frame counts once if any valid cell raises an alarm.

**Table 1. Observation, sampling and detection protocols**

| Item | Settings and sampling units |
| --- | --- |
| Waveform and group | Bandwidth 30 MHz, sampling rate 60 MHz, duration 10 μs and template length 600 samples. Each group contains 8 pulses of 1,800 samples. |
| Compressed waveform | Valid lags 0–1,200. At twice the bandwidth, the rectangular-envelope sinc approximation gives an adjacent-sample power of about −3.92 dB. Ideal coherent gain relative to a single input noise sample is 36.81 dB. |
| Detection and strata | Nominal cell false-alarm probability $p_0=10^{-6}$ with 436 reference cells. Extreme SNR is $[-30,-20)$ dB, ordinary SNR is $[-20,0]$ dB, and positive SNR is reported separately. |
| Development and selection | 256 parents. All eight training runs use the same development set for endpoint comparisons. |
| Main and dense grids | 145 and 150 intensity combinations per family, reusing 256 and 512 parents, respectively. The three families carry equal weight. |
| Width and controlled studies | 55 energy-defined and 1,450 support-defined width settings with 128 parents each. Four waveform conditions reuse 16 parents. A controlled grid uses 48 settings and 128 parents. |
| Independent operating points | 1,024 calibration parents and 2,048 disjoint evaluation parents. Frame false-alarm targets are 1%, 2%, 5% and 10%. |

**Table 2. Architecture and training of the frozen endpoint**

| Component | Settings |
| --- | --- |
| Effective real parameters | 28,948 in the first stage and 28,577 in the second, for a total of 57,525. |
| Shared encoder | Three levels, widths 4 → 13 → 26 → 44, and 13 decoded channels. |
| Candidates and delay head | Pooling width 13, index range $[2,N-3]$, minimum separation 6 and $K=16$. The 59 → 64 → 1 head refines delays by up to ±2 samples. FFT length 4,096. |
| Window and dictionary | Moving averages of 5, 15 and 31 samples, a 22 → 12 → 1 window and three-sample smoothing. Peak-normalization floor 0.05 and column-normalization offset $\varepsilon_b=10^{-12}$. |
| Evidence regularization | Three robust-center iterations and a 61 → 16 → 1 head. $\kappa_r=2,\ \rho_0=8,\ z_{\max}=30,\ \lambda_0=10^{-4}$. At $v_k=\rho_k=0$, $\lambda_k\approx78.51$. |
| Noise-only reference | Fixed noise-independent span bound $K/N=0.89\%$. Independent exponential order-statistic approximation $5.09\%$. |
| Complex refinement | Four levels of widths 9/13/17/21, dilations 1/2/4, six conditioning channels and a 20 → 4 → 1 pulse gate. Add $10^{-14}$ inside the magnitude square root and $10^{-3}$ inside the logarithm. |
| Objective | $(\omega_{\rm pc},\omega_{\rm tar},\omega_{\rm tail},\omega_{\rm aux})=(0.1,1,0.05,0.25)$. Training denominator floor $10^{-12}$ and evaluation floor $10^{-24}$. The tail uses the largest 8 cells, valid range $[36,1165)$ and $\tau_\ell=3$ dB. |
| Nominal tail reference | $q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)],\quad N_r=436,\ p_0=10^{-6}$. |
| Optimization and continuation | Adam with batch size 32 and 48 updates per epoch. Warm-up to $10^{-3}$ in the first epoch, cosine schedule reaching $2\times10^{-5}$ at epoch 128 and $2\times10^{-6}$ at 256, then constant through 512. Total 24,576 updates. |
| Training runs | Seeds 17, 29, 41, 53, 67, 79, 97 and 109. The primary evaluation uses seed 97 at epoch 512. |

Eight epoch-512 instances were screened on common development data using a prespecified rule. Splitting at the median development SNR and crossing with three families produced six groups. Instances were ranked within groups on detection, frame false alarms, SJRIF and three waveform errors. Among the better half by mean rank, the selected instance minimized the bootstrap 95th percentile of the worst-group rank. Seed 97 was fixed for all subsequent evaluations. The native development set contained no extreme-SNR scenes, so that stratum is assessed on dedicated grids. The paired bootstrap [24] resampled physical parents jointly. The 95% intervals for independent operating points use 4,000 resamples, conditional on fixed checkpoints and fitted thresholds, and are reported marginally. Independence here refers to distinct parents for threshold fitting and evaluation.

![Fig. 2](figures/Fig2_overview_en.png)

**Fig. 2.** Variable projection and complex refinement in ReCoVP-Hybrid. In the diagram $T$ denotes $N$ and $T\times16$ gives the dictionary dimensions in this implementation. The embedded label “4 levels, Fig. 2” refers to the complex U-Net described in Section 3.3 and Table 2. The traces illustrate the architecture.

### 4.2 A single-scene readout and inter-pulse fidelity

Figure 3 shows repetitive retransmission at 0/20 dB SNR/JSR. The example is the ninth of 16 scenes sorted by increasing SJRIF. The compressed target-only peak fixes the target range, and a strong off-target peak in the input defines a second Doppler readout. The markers denote the eight native frequency bins. The continuous traces interpolate the same finite record by zero padding.

![Fig. 3](figures/Fig3.png)

**Fig. 3.** Compressed range profiles and Doppler responses at two range positions in the same repetitive-interference scene. Curves share an amplitude reference within a panel. Dots mark native frequency bins and the curves show zero-padding interpolation.

The same 16 parents appear in each of four waveform conditions. In order of 0/20, 0/35, −20/20 and −30/35 dB SNR/JSR, mean inter-pulse phase root-mean-square error changed from 3.86° to 2.61°, 16.06° to 5.48°, 19.53° to 19.48°, and 62.96° to 62.89°. At 0/35 dB the mean absolute Doppler-peak error fell from 202.43 Hz to 61.54 Hz. At −30/35 dB it was 3,630.57 Hz at the output and 3,647.36 Hz even for the interference-free same-noise reference. The paired target increment gave 8.65 Hz. That last readout measures the response to adding a target, while the single-frame frequency estimate remains dominated by its background.

### 4.3 Intensity and slice width

Figure 4 shows the full intensity grid and its low-SNR transition for repetitive retransmission. Shared cells are counted once in summaries. Equally weighting the three families on the dense grid gave detection rates of 37.29% and 99.35% at extreme and ordinary SNR, with measured frame false alarms of 6.90% and 7.95%. The separation in detection was much larger than the separation in false alarms.

![Fig. 4](figures/Fig4.png)

**Fig. 4.** Measured detection probabilities for the repetitive family. The full range and the low-SNR transition use one color scale. Overlapping grid entries denote the same observations.

Figure 5 uses the 55-cell sweep at fixed energy-defined JSR. At −20 dB SNR and a width of 0.10 μs, detection was 53.91% and measured frame false alarms were 99.22%. At 1.20 μs the corresponding rates were 95.31% and 7.03%, and SJRIF rose from 5.01 dB to 11.50 dB. Detection reached 96.09% at 0.90 μs at the same SNR, so the width effect was nonmonotone. A finite dictionary could miss short components, but the width sweep did not independently vary candidate count to identify that effect.

![Fig. 5](figures/Fig5.png)

**Fig. 5.** Measured detection and SJRIF in the energy-defined width scan. Each grid cell uses the same set of parents.

### 4.4 Common nominal threshold and independent calibration

Table 3 compares six methods on the same 145 intensity settings. The Max-TF and GMM-OMP baselines follow time–frequency filtering [4] and mixture-model sparse reconstruction [6], respectively. U-Net-Tail adds the tail loss to the same architecture as plain U-Net. Relative to plain U-Net, Hybrid gained 0.29 percentage points in detection (paired 95% interval 0.23 to 0.35) and reduced jammed-frame false alarms by 6.31 points (difference interval −7.32 to −5.33). The false-alarm difference from U-Net-Tail was −5.29 points (−6.26 to −4.34). Overall waveform error was lower, although Hybrid modified unjammed inputs slightly more in aggregate. Transferring thresholds calibrated to a 5% target to the main grid changes the measured false alarms at which detection should be read.

**Table 3. Six methods on the main grid. Operating points give detection / measured jammed-frame false alarms (%)**

| Method | Nominal | 5% calibrated | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 88.13 / 7.48 | 88.01 / 7.03 | 6.50 | 0.13750 | 0.08459 | 0.04874 |
| U-Net | 87.84 / 13.79 | 84.79 / 5.07 | 6.25 | 0.16846 | 0.08702 | 0.04471 |
| U-Net-Tail | 87.84 / 12.77 | 84.98 / 4.52 | 6.30 | 0.16766 | 0.08865 | 0.04454 |
| Max-TF | 83.80 / 52.61 | 71.80 / 5.72 | 3.64 | 2.06898 | 8.95669 | 0.16992 |
| GMM-OMP | 65.91 / 99.77 | 43.67 / 5.11 | -2.10 | 2.06619 | 5.97705 | 0.97017 |
| CVED-Net | 66.19 / 82.23 | 60.03 / 5.40 | 1.63 | 2.07891 | 0.62481 | 0.79103 |

Stratifying the main grid by SNR (Table 4) gave false-alarm rates of 8.23% for Hybrid and 16.34% for plain U-Net in the extreme group, and 8.14% and 16.38% in the ordinary group. Extreme-group SJRIF increased by 1.30 dB relative to U-Net, although both networks detected far fewer targets there than at ordinary SNR. Figures 6–8 show the repetitive-family curves. The false-alarm peaks shift across SNR as JSR varies. On the common support-power convention, SNR and JSR add in decibels to give JNR. This pattern motivates stratification by background strength but does not establish the cause of the peaks. The maximum frame false-alarm rates over the grid were 19.53%, 42.19% and 41.02% for Hybrid, U-Net and U-Net-Tail. Hybrid had lower, tied and higher rates in 92, 21 and 32 cells against U-Net, and in 112, 16 and 17 cells against U-Net-Tail.

**Table 4. SNR strata at the common nominal threshold. Method columns give detection / measured jammed-frame false alarms (%). The final two columns refer to Hybrid**

| SNR | Hybrid | U-Net | U-Net-Tail | SJRIF (dB) | $E_0$ |
| --- | --- | --- | --- | --- | --- |
| Extreme | 32.14 / 8.23 | 30.62 / 16.34 | 30.63 / 15.31 | 3.85 | $2.23\times10^{-6}$ |
| Ordinary | 99.69 / 8.14 | 99.57 / 16.38 | 99.56 / 15.12 | 6.95 | $2.22\times10^{-5}$ |
| Positive | 99.93 / 6.35 | 99.99 / 9.57 | 99.99 / 8.83 | 7.16 | 0.12847 |

![Fig. 6](figures/Fig6.png)

**Fig. 6.** Detection for six methods on the repetitive-family main grid. All methods use the same physical scenes and common nominal threshold.

![Fig. 7](figures/Fig7.png)

**Fig. 7.** Overall restoration error for the scenes in Fig. 6. The ordinate is logarithmic and the reference retains the realized noise.

![Fig. 8](figures/Fig8.png)

**Fig. 8.** Measured false-alarm rate on jammed target-absent frames of the grid in Fig. 6. One or more alarms in the valid region count as one frame alarm.

Each method's threshold was fitted on a separate set of 1,024 scenes and scored on 2,048 common evaluation scenes (Table 5 and Fig. 9). At the 2% target the detection difference was +12.60 percentage points (11.44 to 13.77) against U-Net and +9.90 points (8.85 to 10.94) against U-Net-Tail. The corresponding measured false-alarm differences were −0.03 (−0.34 to +0.28) and −0.23 (−0.52 to +0.08) points. Both false-alarm intervals included zero, with slightly lower point estimates for Hybrid. The individual intervals for both detection contrasts lay above zero at all four calibration targets.

**Table 5. Detection / measured jammed-frame false alarms (%) on the disjoint evaluation set. Column headings give calibration targets**

| Method | 1% | 2% | 5% | 10% |
| --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 58.97 / 1.11 | 75.11 / 1.84 | 88.54 / 5.06 | 91.26 / 10.07 |
| First-stage output | 54.85 / 0.99 | 71.91 / 1.92 | 84.34 / 4.74 | 88.57 / 9.75 |
| U-Net | 50.41 / 0.76 | 62.52 / 1.87 | 76.37 / 4.44 | 85.90 / 9.18 |
| U-Net-Tail | 52.62 / 0.91 | 65.22 / 2.07 | 77.20 / 4.31 | 86.90 / 9.44 |
| CVED-Net | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

![Fig. 9](figures/Fig9_independent_ci_en.png)

**Fig. 9.** Differences in detection and measured frame false alarms between Hybrid and the two U-Nets on the disjoint evaluation set. Horizontal axes give percentage points and the vertical axis gives the calibration target. Bars show pointwise 95% intervals from paired resampling of physical parents. The dashed line marks zero difference.

Against plain U-Net, the measured false-alarm differences at the 1%, 5% and 10% targets were +0.34, +0.62 and +0.90 points. At the 5% target, for example, the independent rates were 5.06% versus 4.44%, shifting to 7.03% versus 5.07% when the same thresholds were transferred to the main grid. The reused CVED-Net was trained for 320 epochs on earlier data against a noise-free target. At the independent 1% target it achieved 91.78% detection and 0.94% false alarms. On the main grid at the common nominal setting its false-alarm rate was 82.23%. The two regimes measure detection after method-specific calibration and the sensitivity of an unchanged threshold to the output background. Noise removal also contributes to CVED-Net's same-noise waveform error.

### 4.5 Frozen-stage diagnostics and matched retraining

With weights frozen and $K=16$, setting first-stage regularization near zero gave 6.34% relative noise-only modification. With learned regularization the corresponding value was $1.50\times10^{-7}$. As $K$ increased from 4 to 16, near-zero-regularization noise modification rose monotonically from 2.15% to 6.34%. With learned regularization, first-stage waveform error $E_U$ fell monotonically from 1.77024 to 0.38494, while noise-only modification rose slightly from $7.63\times10^{-8}$. These are distinct outcomes. The 6.34% measurement and the independent-peak approximation in Table 2 agree only in scale. Mean pulse gates on noise alone, an unjammed target, a jammed background and a jammed target were 0.00078, 0.00081, 0.02543 and 0.02395, respectively. A gate scales a proposal, so its mean does not directly measure removed energy. The complex-scaling check gave mean relative output error $9.23\times10^{-7}$ and a 95th percentile of $2.84\times10^{-6}$.

On the same 2,048 scenes, refinement reduced orthogonal shape error from 0.14367 to 0.04486, increased common complex-gain error from 0.00053 to 0.00770, and reduced total target distortion from 0.14421 to 0.05257. The reductions in shape error and total distortion, computed before rounding, were 68.8% and 63.5%. On the separate fixed DEV256 set, waveform error fell for 97.27% of parents, while target-increment distortion fell for only 33.20%. For the latter outcome the mean paired change was −0.06803 and the median +0.00346. Larger improvements in a subset of scenes lowered the mean.

The seven ablations and three family holdouts in Table 6 use the matched full model at seed 17 and epoch 256. With refinement alone, ISRRJ frame false alarms increased by 20.83 points (17.85 to 23.93) at ordinary SNR and by 13.56 points (11.48 to 15.75) at extreme SNR. With the first stage alone, ordinary-group $E_U$ increased by 1.7251 (1.5358 to 1.9091). Removing target protection reduced false alarms but increased target distortion. These interventions quantify effects under the original training budget.

**Table 6. Paired matched-retraining differences with pointwise 95% intervals. Ordinary SNR, variant minus full model, seed 17 at epoch 256**

| Variant | Family | FA difference (pp) | $\Delta E_U$ | $\Delta D_S$ |
| --- | --- | --- | --- | --- |
| Refiner only | ISRRJ | +20.83 [+17.85, +23.93] | +0.0739 [+0.0576, +0.0919] | +0.0103 [+0.0055, +0.0145] |
| First stage only | ISRRJ | +1.71 [+0.32, +3.07] | +1.7251 [+1.5358, +1.9091] | +0.0389 [+0.0251, +0.0544] |
| $\alpha=1$ | ISRRJ | +0.97 [−0.13, +2.10] | +0.0092 [+0.0009, +0.0169] | −0.0042 [−0.0085, −0.0006] |
| No target loss | ISRRJ | −6.08 [−7.88, −4.34] | −0.0368 [−0.0428, −0.0309] | +0.0985 [+0.0910, +0.1056] |
| No PC loss | ISRRJ | −0.22 [−1.29, +0.82] | +0.0095 [+0.0074, +0.0119] | −0.0058 [−0.0094, −0.0029] |
| No tail loss | ISRRJ | +0.52 [−0.23, +1.27] | −0.0038 [−0.0055, −0.0022] | −0.0062 [−0.0099, −0.0032] |
| No auxiliary loss | ISRRJ | +1.83 [+0.49, +3.14] | −0.0007 [−0.0060, +0.0045] | +0.0012 [−0.0025, +0.0043] |
| Hold out ISDRJ | ISDRJ | +3.98 [+2.97, +4.99] | +0.0191 [+0.0102, +0.0312] | +0.0223 [+0.0127, +0.0346] |
| Hold out ISRRJ | ISRRJ | +6.08 [+4.42, +7.72] | +0.3031 [+0.2558, +0.3503] | +0.0074 [+0.0020, +0.0138] |
| Hold out ISCRJ | ISCRJ | +0.98 [+0.02, +1.98] | +0.0277 [+0.0233, +0.0324] | +0.0014 [−0.0005, +0.0032] |

### 4.6 Unjammed inputs, training variability and latency

On fixed DEV256 the primary model modified noise alone by $2.12\times10^{-6}$ and had a noise-only frame false-alarm rate of 0.39%. On the main grid the pooled unjammed error $E_0$ was about 0.00002 at ordinary SNR and 0.12847 at positive SNR. A strong target matching the template and a refinement outside the dictionary are both plausible explanations. The stratum comparison does not isolate their respective contributions.

Across eight instances on common DEV data at epoch 512, mean detection was 87.63% (sample SD 0.43 percentage points) and mean frame false alarms were 5.79% (0.57 points). From epoch 256 to 512, the mean within-instance detection change was +0.049 points, with a paired interval of [0.000, 0.114]. The mean change in frame false alarms was +0.016 points, with interval [−0.049, 0.081]. Both intervals include zero, which is the lower endpoint for detection.

Table 7 compares restoration forward passes on a single RTX 5060 Ti on server B. The configurations ran in randomized order over five rounds, each with five warm-ups and forty measured calls. We report the median of round medians. At eight pulses Hybrid took 28.47 ms and U-Net-Tail took 2.42 ms. At 64 pulses the amortized times were 0.70 ms per pulse for Hybrid and 6.09 ms for CVED-Net. The latter's batch time was 8.65 times that of Hybrid. Amortization measures throughput. The single-pulse column gives the latency of an individual invocation.

**Table 7. Median forward restoration time (ms) on the same RTX 5060 Ti. The last column divides the 64-pulse batch latency by 64**

| Model | Parameters | 1 pulse | 8 pulses | 64 pulses | Per pulse |
| --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 27.09 | 28.47 | 45.05 | 0.70 |
| U-Net-Tail | 59,714 | 2.28 | 2.42 | 5.12 | 0.08 |
| CVED-Net | 11.02 M | 64.66 | 62.06 | 389.45 | 6.09 |

## 5 Discussion and conclusions

ReCoVP-Hybrid constrains the preliminary correction with a known template and refines the remaining waveform with a phase-equivariant network. The most consistent gains were lower orthogonal shape error and fewer jammed-frame false alarms than both U-Net controls at the common nominal threshold. The increase in complex-gain error shows why shape and target amplitude–phase fidelity warrant separate measurements. After independent calibration the detection advantage over both U-Nets persisted at all four sampled operating points, each with its own measured false-alarm rate.

The evidence comes from an established single-target simulator, one preselected primary instance and matched ablations under a different training budget. Missed detections at extreme SNR, false alarms with the narrowest slices, modification of strong unjammed returns and small-batch solve time limit its applicability. Independent multi-target and measured receiver records, evaluated under a prespecified threshold policy, would test whether target increments, unjammed-input modification and achieved operating points transfer together.

## Declarations

**Contributions, funding, acknowledgments and competing interests.** All authors will confirm their CRediT roles, funding attribution, acknowledgments and competing interests before submission.

**Data and code availability.** The aggregate data underlying Fig. 9 accompany this manuscript. Other aggregate tables are archived with the frozen study. The corresponding author will confirm access arrangements for the original data and weights.

**Use of generative tools.** OpenAI Codex assisted with organizing author-provided material, revising and translating the text, and checking tables and figures. The authors retain responsibility for the scientific content and the final text.

## References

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
