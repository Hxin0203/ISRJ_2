# Waveform restoration under interrupted-sampling repeater jamming by regularized variable projection and complex residual refinement

Xin Huang¹, Houhong Xiang¹*, Bilei Zhou², Xiaolu Zeng³

¹ School of Computer Science and Information Engineering, Hefei University of Technology, Hefei 230601, China.

² Air Force Early Warning Academy, Wuhan 430019, China.

³ School of Information and Electronics, Beijing Institute of Technology, Beijing 100081, China.

Correspondence: Houhong Xiang (hhxiang@hfut.edu.cn). Provisional byline; subject to author confirmation.

## Abstract

A target echo and an interrupted-sampling repeater signal share local chirp structure. Removing a component that matches the transmitted waveform can therefore alter the target itself. We propose ReCoVP-Hybrid, a two-stage restorer whose reference is the interference-free observation with the original noise realization. The first stage estimates complex coefficients by regularized variable projection on an observation-dependent dictionary of windowed delays. The second estimates the remaining correction from the preliminary restoration and the component already removed. To distinguish interference suppression from target preservation, we add a target to the same interference and noise, then decompose the distortion of the output increment into common complex-gain and orthogonal shape errors. In single-target simulations, refinement reduced shape error while increasing gain error. Relative to a convolutional baseline of similar size, the model produced fewer false alarms on jammed frames at a common nominal threshold, with similar detection probability. Against a larger earlier model, the detection difference depended on the required false-alarm operating point.

**Keywords:** interrupted-sampling repeater jamming; waveform restoration; variable projection; complex residual refinement; target fidelity

## 1 Introduction

Pulse compression concentrates energy that matches the transmitted waveform into a few range cells. Both a target and a repeated segment of the transmitted pulse benefit from this operation: a small residual in the time domain can become a prominent peak after compression [2,23,28,29]. Conversely, suppressing every matched component can attenuate an overlapping target. Evaluating a restorer therefore requires a definition of what should be removed and a reference against which to measure what remains.

Transmit-side and joint transmit–receive approaches can change the waveform or pulse timing to reduce the coherence of retransmitted segments [8]. With a fixed transmitter, the receiver must distinguish the returns from the observation. Time–frequency filtering and sparse reconstruction exploit local support [1,2,16,20,29], whereas supervised networks learn a mapping from received waveforms to a reference [4,10,22,24,27]. The reference matters: removing thermal noise is appropriate under noise-free supervision, but the same operation changes the background seen by a downstream detector.

Prior methods have incorporated component separation, iterative solvers and target-structure constraints [11,14,15,17,25]. Wei et al. separate components in the wideband waveform, while Liu et al. recover structure in high-resolution range profiles. The output domains differ. Performance on a range profile does not by itself establish fidelity of the complex target waveform before compression.

Our earlier RSDR-Net study used the interference-free waveform with the original noise realization as the reference[^rsdr]. Here we retain that reference but constrain the first correction to a local dictionary built from the transmit template. A second stage can then compensate for dictionary mismatch. Relaxing the representation also allows target amplitude and phase to change. The two outputs of the same trained instance permit a direct measurement of that trade-off.

In image restoration, Zhang et al. used residual learning to change what the network predicts, and Zamir et al. examined the role of intermediate representations in progressive restoration [30,31]. In the present task noise belongs to the reference. We combine variable projection [6,7,13,19] with complex residual learning [3,9,18,21,26]. Once the dictionary is fixed, a positive-definite system determines the complex coefficients; the learned components estimate the unknown representation and the residual correction. For target fidelity, we hold the background fixed, add a target and measure errors parallel and orthogonal to that target. Finally, we report detection probability alongside measured frame false alarms on the same scenes, asking whether waveform improvements persist across operating points.

[^rsdr]: Huang X, Xiang H, Zhou B, Zeng X. *Reliability-guided selective waveform restoration against interrupted-sampling repeater jamming*. Author manuscript, 2026.

## 2 Signal model and selective restoration

### 2.1 Observations of the same physical scene

The known complex baseband pulse has duration $T_p$, bandwidth $B$ and chirp slope $\mu=B/T_p$:

<a id="E001"></a>

$$
x(t)=A_t\,\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp\!\left[j\pi\mu\left(t-\frac{T_p}{2}\right)^2\right], \tag{1}
$$

The rectangular window has support $0\le t<T_p$. The pulses share one moving target with complex amplitude $a_0$, round-trip delay $\tau_q$ and Doppler frequency $f_d$; $T_r$ denotes the pulse repetition interval.

The simulations distinguish direct, repetitive and cyclic retransmission (ISDRJ, ISRRJ and ISCRJ). Each can occupy part of the pulse. The receiver observes a sum rather than separate target, interference and noise components. Let $s_p$, $j_p$ and $e_p$ denote these components at pulse $p$. The interference-free reference for that scene is

<a id="E002"></a>

$$
u_p(t)=s_p(t)+e_p(t). \tag{2}
$$

The reference retains the noise realized in that observation. Adding interference while holding the scene fixed gives

<a id="E003"></a>

$$
y_p(t)-u_p(t)=j_p(t). \tag{3}
$$

![Fig. 1　Four observations of one physical parent. Moving across a row changes only the target; moving down a column changes only the interference. All states share the same realized noise.](figures/Fig1.png)

Fig. 1. Four observations of one physical parent. Moving across a row changes only the target; moving down a column changes only the interference. All states share the same realized noise.

The paired observations in Fig. 1 are available for supervision and evaluation. At inference the receiver sees a single observation and can apply different corrections to two inputs sharing a background. Interference can vary across pulses; neither coherence nor incoherence across pulses is assumed.

Combining the three terms gives the observation in pulse $p$:

<a id="E004"></a>

$$
y_p(t)=\underbrace{a_0\,x(t-\tau_q)e^{j2\pi f_d(pT_r+t)}}_{s_p(t)}+j_p(t)+e_p(t),\qquad p=0,\dots,P-1, \tag{4}
$$

Stack $N$ fast-time samples per pulse by row. The reference retains the actual receiver noise in the observation rather than drawing an independent noise realization:

<a id="E005"></a>

$$
\mathbf Y=\mathbf S+\mathbf J+\mathbf E=\mathbf U+\mathbf J\in\mathbb C^{P\times N},\qquad \mathbf U=\mathbf S+\mathbf E,\qquad F_\theta(\mathbf y)-\mathbf u=\mathbf j-C_\theta(\mathbf y), \tag{5}
$$

The experiments use $P=8$ and $N=1800$; the transmit support is 600 samples. With $C_\theta(\mathbf y)=\mathbf y-F_\theta(\mathbf y)$, error against the reference equals the difference between the true jammer and the correction.

### 2.2 Shared-background increments and performance measures

For the same underlying scene, pair the absence and presence of a target with the absence and presence of interference:

<a id="E006"></a>

$$
\mathbf y_{00}=\boldsymbol\epsilon,\qquad \mathbf y_{10}=\mathbf s+\boldsymbol\epsilon,\qquad \mathbf y_{01}=\mathbf j+\boldsymbol\epsilon,\qquad \mathbf y_{11}=\mathbf s+\mathbf j+\boldsymbol\epsilon, \tag{6}
$$

The first subscript indexes target presence, the second interference presence. The target increment subtracts the processed target-absent observation from the processed target-present observation on the same background. An input-adaptive processor must be applied separately to both states:

<a id="E007"></a>

$$
\mathbf d\triangleq F_\theta(\mathbf y_{11})-F_\theta(\mathbf y_{01}),\qquad \boldsymbol\eta\triangleq\mathbf d-\mathbf s,\qquad g\triangleq\frac{\mathbf s^H\mathbf d}{\|\mathbf s\|_2^2},\qquad \mathbf q\triangleq\mathbf d-g\mathbf s\ (\mathbf s^H\mathbf q=0). \tag{7}
$$

For nonzero $\mathbf S$, let $\mathbf D=\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01}$. With the inner product $\langle\mathbf A,\mathbf B\rangle=\operatorname{tr}(\mathbf A^H\mathbf B)$, a single complex scalar accounts for the part of the increment parallel to the target. The remainder is orthogonal:

<a id="E008"></a>

$$
D_S\triangleq\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2}=\underbrace{|g-1|^2}_{\text{common gain error}}+\underbrace{\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2}}_{\text{orthogonal shape error}}. \tag{8}
$$

The first term includes both amplitude and common phase deviations. The second measures the distortion that no single complex gain can explain. For the four processed states we report the error $E_U$, the pooled interference-free modification $E_0$ and the noise-only modification $E_\epsilon$. Denominators use a numerical floor of $10^{-24}$. Let $P_v[k]$ denote pulse-averaged power at range cell $k$, and $k_\star$ the target-only compressed peak.

<a id="E009"></a>

$$
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\|\mathbf U\|_F^2},\qquad
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2}{\|\mathbf E\|_F^2+\|\mathbf U\|_F^2},\qquad
E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\|\mathbf E\|_F^2}, \tag{9}
$$

<a id="E010"></a>

$$
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat{\mathbf U}}[k_\star]}{\max_{k\ne k_\star}P_{\widehat{\mathbf U}}[k]}-10\log_{10}\frac{P_{\mathbf Y}[k_\star]}{\max_{k\ne k_\star}P_{\mathbf Y}[k]}. \tag{10}
$$

SJRIF measures the change in target-to-largest-off-target-cell peak contrast. A non-target cell can contain a target sidelobe, the shoulder of a main lobe or noise as well as residual interference. The measure is not a direct ratio of removed jammer energies.

## 3 ReCoVP-Hybrid waveform restoration

### 3.1 Architecture and inference

The first stage estimates a correction in a dictionary derived from the observation. A second stage can correct components outside that span. Both corrections are subtracted from the received waveform:

<a id="E011"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\qquad
\widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\qquad
\widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2, \tag{11}
$$

Only the observation and the known transmit template are required at inference. The four paired states and the target-only reference are used for supervision and evaluation. Real features determine where and how strongly a correction is applied; the correction itself remains complex.

![Fig. 2　Data flow of structured estimation and complex refinement. The preliminary restoration and removed component jointly condition the final correction.](figures/Fig2.png)

Fig. 2. Data flow of structured estimation and complex refinement. The preliminary restoration and removed component jointly condition the final correction.

### 3.2 Dictionary estimation and regularized variable projection

For a nonzero pulse, divide by its root-mean-square amplitude; for zero input use unit scale and zero normalized samples. Corrections are rescaled only on returning to the observation domain:

<a id="E012"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad \mathbf x=\frac{\mathbf y}{r(\mathbf y)}. \tag{12}
$$

The encoder combines envelope magnitude, template-correlation magnitude $a_n$ and the real and imaginary parts of the lag product $\ell_n$. A common phase rotation cancels in that product:

<a id="E013"></a>

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad \ell_n=x_nx_{n-1}^{*}\ (\ell_0=0). \tag{13}
$$

A one-dimensional U-Net with group-normalized real features [18,26] uses channel widths 13, 26 and 44, with a 13-channel decoded feature map. Candidate peaks are selected with a 13-sample pooling window and a minimum separation of six samples. For each of $K=16$ candidates, pooled, local and position features are passed to a bounded delay head:

<a id="E014"></a>

$$
\tau_k=a_k+2\tanh\big(f_\tau(\mathbf h_k)\big). \tag{14}
$$

The fractional delay is applied to the known template by a frequency-domain phase shift. $\mathcal T_N$ retains the first $N$ samples of the inverse transform; its length is distinct from $N_{\mathrm{fft}}=4096$:

<a id="E015"></a>

$$
\mathbf t_k=\mathcal T_N\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\!\Big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\Big]. \tag{15}
$$

For each candidate a shared network combines encoder features with multiscale template products, producing a real-valued window. The windowed column is normalized before coefficient estimation:

<a id="E016"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+10^{-12}},\qquad
\mathbf B=[\mathbf b_1,\dots,\mathbf b_K]\in\mathbb C^{N\times K}. \tag{16}
$$

An atom need not match a particular physical slice one to one. Missing or correlated candidates, support mismatch and an unmodelled frequency shift can all leave a component outside the chosen representation.

Adjacent atoms can be correlated. A second concern is selection bias: the largest correlations in noise are precisely those most likely to enter the dictionary. With $\widehat\sigma^2$ a robust variance estimate and $\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$, the learned regularization head makes the positive diagonal weight evidence-dependent:

<a id="E017"></a>

$$
z_k=v_k+2\big[\ln 9-\ln(1+\rho_k)\big],\qquad
\lambda_k=10^{-4}+\exp\!\big\{30\tanh(z_k/30)\big\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_K). \tag{17}
$$

The bounded exponential keeps the coefficient system positive definite. Conditional on the dictionary and diagonal weights, the complex ridge problem has a unique solution. Variable projection separates this linear solve from estimation of the representation [6,7,13]:

<a id="E018"></a>

$$
\widehat{\mathbf c}=\arg\min_{\mathbf c\in\mathbb C^K}\!\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2+\mathbf c^H\boldsymbol\Lambda\mathbf c\right)=(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\qquad
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\quad \mathbf P\triangleq\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H. \tag{18}
$$

The first-stage correction has operator $\mathbf P$, with eigenvalues below one for any fixed representation. Since the candidates are chosen from the observation, the usual independent-noise bound $K/N$ does not apply to the adaptive mapping. For columns of norm at most one and $\lambda_{\min}=\min_k\lambda_k>0$, the following samplewise bound holds:

<a id="E019"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19}
$$

Writing $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$ and denoting the operators before and after target addition by $\mathbf P_0$ and $\mathbf P_1$, respectively, gives two complementary error identities:

<a id="E020"></a>

$$
\widehat{\mathbf u}_1-\mathbf u=\underbrace{\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\mathbf c^\star}_{\text{shrinkage bias}}+\underbrace{\mathbf j_\perp}_{\text{representation residual}}-\underbrace{\mathbf P(\mathbf s+\boldsymbol\epsilon)}_{\text{target and noise leakage}},\qquad
\boldsymbol\eta_1=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}, \tag{20}
$$

One identity separates shrinkage, representation residual and leakage. The other retains the change in the operator itself when a target is added. Both are evaluated by applying the network anew to each paired state.

### 3.3 Complex residual refinement

The normalized preliminary restoration and removed component form two complex inputs. A four-level complex encoder–decoder uses widths 9, 13, 17 and 21, skip connections and dilations 1, 2 and 4 in its bottleneck. Additive biases on the complex paths would break commutation with a common phase rotation. Accordingly, bias-free complex convolutions [21] are modulated by real gates:

<a id="E021"></a>

$$
\mathbf W*\mathbf z=(\mathbf W_R*\mathbf z_R-\mathbf W_I*\mathbf z_I)+j(\mathbf W_R*\mathbf z_I+\mathbf W_I*\mathbf z_R),\qquad
\mathbf z^+=\mathbf g\odot\mathbf v,\quad \mathbf g=\operatorname{sigmoid}\!\Big(\operatorname{SiLU}\big(\mathcal K[\log(|\mathbf v|_\varepsilon+10^{-3}),\,\boldsymbol\psi]\big)\Big), \tag{21}
$$

The six real conditioning channels are the log magnitudes of the two inputs, the real and imaginary parts of the lag product of the preliminary restoration, and those of its product with the conjugate removed component. Average pooling supplies these features at coarser scales. A pulse-level scalar gate sets the fraction of the proposed correction to subtract:

<a id="E022"></a>

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\mathbf h_\alpha)\big)\in(0,1),\qquad
\boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta},\qquad
F_\theta(c\,\mathbf y)=c\,F_\theta(\mathbf y)\quad (\forall\, c\in\mathbb C\setminus\{0\}). \tag{22}
$$

Equation (22) describes the ideal equivariant mapping under homogeneous normalization, exact arithmetic and deterministic candidate selection [3]. Actual numerical errors and latency are reported separately.

### 3.4 Four-state supervision and optimization

For state $ab$, the correction target is $\mathbf j^\star_{ab}=b\mathbf j$ and the same-noise reference is $\mathbf u_{ab}=a\mathbf s+\boldsymbol\epsilon$. Angle brackets denote averaging over the applicable training records, states and pulses. The known template defines the compression operator $\mathcal H$.

The target-absent residual is compressed and transformed across the $P$ pulses. Its strongest eight peaks in the valid interval are measured relative to noise power. With $N_r=436$ reference cells, $p_0=10^{-6}$, $\gamma=N_r(p_0^{-1/N_r}-1)$ and $q_0=10\log_{10}\gamma$, the tail term penalizes exceedances above the reference level:

<a id="E023"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{wav}}(C)&=\left\langle\frac{\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_2^2}{\max(\|\mathbf u_{ab}\|_2^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=\left\langle\frac{\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\mathbf u_{ab}\|_2^2,10^{-12})}\right\rangle,\\
\mathcal L_{\mathrm{tar}}(C)&=\left\langle\frac{\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_2^2}{\max(\|\mathbf s\|_2^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{tail}}(C)=\frac{1}{q_0}\left\langle\Big[3\ln\!\big(1+e^{(q_l-q_0)/3}\big)-3\ln 2\Big]_+\right\rangle_{l=1,\dots,8},
\end{aligned} \tag{23}
$$

The final and intermediate corrections share the same four-term stage objective:

<a id="E024"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+0.1\,\mathcal L_{\mathrm{pc}}(C)+\mathcal L_{\mathrm{tar}}(C)+0.05\,\mathcal L_{\mathrm{tail}}(C),\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+0.25\,\mathcal L_{\mathrm{stage}}(C_1). \tag{24}
$$

The first-stage correction receives auxiliary supervision with weight 0.25. Both stages used the same objective throughout training. Adam [12] updated the weights 48 times per epoch with an effective batch of 32 records. A first-epoch warm-up reached $10^{-3}$, followed by a cosine schedule reaching $2\times10^{-5}$ at epoch 128 and $2\times10^{-6}$ at epoch 256. All eight instances (seeds 17, 29, 41, 53, 67, 79, 97 and 109) resumed from their own epoch-256 weights, optimizer states and random-number states. Training continued at $2\times10^{-6}$ through epoch 512 for a total of 24,576 updates per instance. The training endpoint was fixed in advance. One instance was then selected on development data and retained throughout subsequent evaluation.

## 4 Experiments and results

### 4.1 Evaluation design and model selection

We used three complementary comparisons. The main grid tests receiver outputs at a common nominal threshold. An independent calibration protocol measures where each model actually operates after its threshold is fitted. A within-instance comparison identifies which component of the target response changes during refinement. Each comparison retains its own scenes, thresholds and model identity.

**Table 1. Evaluation populations and their roles**

| Evaluation | Physical parents | Settings or role |
| --- | --- | --- |
| Development | 256 | Selection and dispersion across eight endpoints |
| Calibration / evaluation | 1,024 / 2,048 | Fit thresholds by method; measure achieved operating points |
| Main / dense grid | 256 / 512 | 145 / 150 intensity settings per family |
| Reference / extended width sweep | 128 | 55 / 1,450 settings; different JSR definitions |
| Waveform / controlled grid | 16 / 128 | 4 waveform conditions / 48 controlled cells |

The waveform bandwidth was 30 MHz and the sampling rate was 60 MHz, with eight pulses per coherent processing interval. The common two-dimensional CA-CFAR setting used a nominal cell false-alarm probability of $10^{-6}$. A target-present frame counted once if the target window contained a hit. A jammed target-absent frame counted once if any valid cell raised an alarm. Grid summaries equally weight intensity settings and the three families. Extreme and ordinary SNR correspond to $[-30,-20)$ and $[-20,0]$ dB, respectively; the main grid also includes positive SNR.

The primary endpoint was epoch 512 of seed 97. The native development set was split at its median SNR and crossed with the three families. Within each of the six groups, the eight instances were ranked on detection, frame false alarms, SJRIF and three waveform errors. Among the better half by average rank, selection minimized the 95th percentile of the bootstrapped worst-group rank. The rule was fixed before endpoint evaluation and did not use the test grids. Native development contained no extreme-SNR physical parents; behavior in that stratum is measured separately. Hybrid denotes this single frozen instance unless indicated otherwise.

Paired intervals resample physical parents jointly [5]. Mechanisms, pulses and conditions from a parent remain together. Between-seed standard deviations are reported separately. For the independent evaluation, 95% intervals use 4,000 paired resamples conditional on the selected checkpoints and fitted thresholds. These are individual intervals without multiplicity adjustment. All measurements concern single-target simulations.

### 4.2 A typical waveform and its inter-pulse response

We first examine what remains at the same target range. Figure 3 shows repetitive retransmission at 0 dB SNR and 20 dB JSR. The example is the ninth of 16 physical scenes in order of increasing SJRIF. The target-only compressed return fixes the target range; a strong off-target peak in the interfered input defines a second location. Dots in the Doppler panels mark the eight native bins. The smooth curves interpolate the same finite record by zero padding.

![Fig. 3　Pulse-compression profiles and Doppler responses at two ranges in one repetitive-retransmission scene. The three traces in each panel share a reference.](figures/Fig3.png)

Fig. 3. Pulse-compression profiles and Doppler responses at two ranges in one repetitive-retransmission scene. The three traces in each panel share a reference.

Each of the four waveform conditions reused 16 physical parents. At 0/35 dB (SNR/JSR), scene-mean inter-pulse phase RMSE and absolute Doppler-peak error were 16.06° and 202.4 Hz at the interfered input and 5.48° and 61.5 Hz at the output. The gain did not extend uniformly to weak targets: at −30/35 dB the output peak error remained about 3.63 kHz, whereas the paired target increment had an error of 8.65 Hz. The latter measures the response to adding a target and cannot be read as single-frame frequency-estimation accuracy.

### 4.3 Detection across intensity and slice width

Figure 4 expands the weak-signal transition for repetitive retransmission. The two panels share some measured cells, counted once in summaries. Equally weighting the three families on the dense grid gave 37.29% detection at extreme SNR and 99.35% at ordinary SNR, with frame false alarms of 6.90% and 7.95%. Similar frame false-alarm rates thus coexisted with markedly different detection rates. Near-saturation at ordinary SNR does not describe the weakest signals.

![Fig. 4　Measured detection probability under repetitive retransmission. The full range and weak-signal transition share a colour scale.](figures/Fig4.png)

Fig. 4. Measured detection probability under repetitive retransmission. The full range and weak-signal transition share a colour scale.

A second experiment fixed the repetition count at two and energy-defined JSR at 20 dB, varying only width and SNR (Fig. 5). At −20 dB SNR, detection was 53.91% at 0.1 μs and 95.31% at 1.2 μs; SJRIF was 5.01 and 11.50 dB, respectively. The endpoint contrast does not imply strict monotonicity: detection at 0.9 μs was 96.09% at this same SNR.

![Fig. 5　The 55-cell energy-defined width sweep. Left: detection probability. Right: improvement in pulse-compressed peak contrast.](figures/Fig5.png)

Fig. 5. The 55-cell energy-defined width sweep. Left: detection probability. Right: improvement in pulse-compressed peak contrast.

### 4.4 Method comparisons at common and independently calibrated thresholds

Table 2 compares six methods on 145 intensity settings, each evaluated for three families. At the common nominal threshold, Hybrid and U-Net differed by only 0.29 percentage points in detection, but Hybrid produced 6.31 percentage points fewer jammed-frame false alarms. Whole-waveform error was also lower, although interference-free inputs were modified slightly more. Figures 6–8 show detection, restoration error and achieved frame false alarms for repetitive retransmission; methods share the vertical scale within each figure.

**Table 2. Main grid of 145 intensity settings; entries for detection / jammed-frame false alarms are percentages**

| Method | Nominal | 5% target | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 88.13 / 7.48 | 88.01 / 7.03 | 6.50 | 0.13750 | 0.08459 | 0.04874 |
| U-Net | 87.84 / 13.79 | 84.79 / 5.07 | 6.25 | 0.16846 | 0.08702 | 0.04471 |
| U-Net-Tail | 87.84 / 12.77 | 84.98 / 4.52 | 6.30 | 0.16766 | 0.08865 | 0.04454 |
| Max-TF | 83.80 / 52.61 | 71.80 / 5.72 | 3.64 | 2.06898 | 8.95669 | 0.16992 |
| GMM-OMP | 65.91 / 99.77 | 43.67 / 5.11 | -2.10 | 2.06619 | 5.97705 | 0.97017 |
| CVED-Net | 66.19 / 82.23 | 60.03 / 5.40 | 1.63 | 2.07891 | 0.62481 | 0.79103 |

![Fig. 6　Detection probability for six methods under repetitive retransmission.](figures/Fig6.png)

Fig. 6. Detection probability for six methods under repetitive retransmission.

![Fig. 7　Whole-waveform restoration error on the same conditions as Fig. 6; logarithmic vertical axis.](figures/Fig7.png)

Fig. 7. Whole-waveform restoration error on the same conditions as Fig. 6; logarithmic vertical axis.

![Fig. 8　Achieved frame false-alarm rates on the same jammed target-absent frames.](figures/Fig8.png)

Fig. 8. Achieved frame false-alarm rates on the same jammed target-absent frames.

Threshold transfer changed the interpretation of the comparison. After calibration to a 5% frame false-alarm target, detection on the main grid was 88.01% for Hybrid and 84.79% for U-Net. Actual frame false alarms were 7.03% and 5.07%, respectively. Fewer false alarms at the common nominal threshold do not establish higher detection at exactly matched empirical false-alarm rates. In the repetitive family alone, mean frame false alarms at the nominal setting were 8.07% for Hybrid and 17.92% for U-Net. Hybrid had fewer false alarms in 92 of 145 settings, tied in 21 and had more in 32.

**Table 3. Independent 2,048-scene evaluation: detection / achieved jammed-frame false alarms (%)**

| Model | 1% | 2% | 5% | 10% |
| --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 58.97 / 1.11 | 75.11 / 1.84 | 88.54 / 5.06 | 91.26 / 10.07 |
| First stage | 54.85 / 0.99 | 71.91 / 1.92 | 84.34 / 4.74 | 88.57 / 9.75 |
| RSDR-Net | 73.50 / 0.93 | 81.25 / 1.90 | 88.72 / 5.09 | 91.06 / 10.04 |
| U-Net | 50.41 / 0.76 | 62.52 / 1.87 | 76.37 / 4.44 | 85.90 / 9.18 |
| U-Net-Tail | 52.62 / 0.91 | 65.22 / 2.07 | 77.20 / 4.31 | 86.90 / 9.44 |
| CVED-Net | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

At the 1% calibration target on the independent evaluation set, Hybrid detected 14.53 percentage points fewer frames than RSDR-Net (paired 95% interval for Hybrid minus RSDR-Net, −15.85 to −13.35). At the 5% target their detection rates were 88.54% and 88.72%, at measured false alarms of 5.06% and 5.09%. The detection difference was −0.18 points (−0.55 to +0.23). This interval includes zero; no equivalence margin was specified. At the same target Hybrid gained 12.17 detection points over plain U-Net (+10.95 to +13.36) with an increase of 0.62 points in measured frame false alarms (+0.05 to +1.17).

![Fig. 9　Paired differences in detection and frame false alarms on independent evaluation scenes. Bars are physical-parent 95% intervals; positive values denote larger measurements for Hybrid.](figures/Fig9.png)

Fig. 9. Paired differences in detection and frame false alarms on independent evaluation scenes. Bars are physical-parent 95% intervals; positive values denote larger measurements for Hybrid.

Historical CVED-Net was trained for 320 epochs on earlier data with a noise-free target. It achieved 91.78% detection and 0.94% frame false alarms at the independent 1% calibration target, yet its main-grid frame false-alarm rate at the common nominal threshold was 82.23%. These measurements address different questions: detection after model-specific calibration and the response of a fixed detector to a changed background. Removing noise also counts as error against the same-noise waveform reference, so this comparison cannot isolate architecture under identical supervision.

### 4.5 Effects of refinement and matched retraining controls

On the same weights and 2,048 scenes, orthogonal shape error fell from 0.14367 at the first stage to 0.04486 at the final output, whereas common complex-gain error rose from 0.00053 to 0.00770. Their sum fell from 0.14421 to 0.05257. Most of the gain came from correcting waveform differences that a single complex gain cannot explain. The response parallel to the target also changed.

A smaller average error did not mean that every target benefited. On the separate fixed DEV256 set, after averaging the three families within each parent, refinement reduced restoration error for 97.27% of parents but reduced target-increment distortion for only 33.20%. For the latter measure, the mean paired change was −0.06803 and the median was +0.00346. The different signs reflect the distribution of paired changes.

The historical retraining controls used the full model at seed 17 and epoch 256 as their matched reference. Seven ablations and three leave-one-family-out runs retained that training budget. At ordinary SNR, removing the target-protection term reduced frame false alarms and increased target-increment distortion for all three families. This comparison demonstrates a trade-off under the original training budget; it is not a retrained ablation of the epoch-512 endpoint.

**Table 4. Matched retraining effects under the original budget (variant minus full seed 17/256)**

| Training variant | Family | Ordinary Δframe FA (pp) | Ordinary Δtarget distortion |
| --- | --- | --- | --- |
| no damage | ISRRJ | -6.08 [-7.88, -4.34] | +0.0985 [+0.0910, +0.1056] |
| leave ISDRJ | ISDRJ | +3.98 [+2.97, +4.99] | +0.0223 [+0.0127, +0.0346] |
| leave ISRRJ | ISRRJ | +6.08 [+4.42, +7.72] | +0.0074 [+0.0020, +0.0138] |
| leave ISCRJ | ISCRJ | +0.98 [+0.02, +1.98] | +0.0014 [-0.0005, +0.0032] |

Each holdout is evaluated on the family excluded from both training and threshold fitting. At extreme SNR the frame false-alarm interval for withheld cyclic retransmission crossed zero. Generalization therefore cannot be summarized by a single direction across families. Online Resource 1 gives the paired intervals by variant, stratum and outcome.

### 4.6 Interference-free inputs, training variability and latency

Interference-free preservation depended on what the input contained. On fixed DEV256, relative modification of noise alone was $2.12\times10^{-6}$ and the noise-only frame false-alarm rate was 0.39%. When jammer-free inputs also included targets, the pooled $E_0$ on the main grid was 0.12847 at positive SNR, versus 0.00002 at ordinary SNR. A small noise-only error does not establish transparency to strong unjammed targets.

All eight instances showed small decreases in restoration error and target-increment distortion after continuation on the common development set. At epoch 512, mean detection across instances was 87.63% (sample SD, 0.43 percentage points); mean frame false alarms were 5.79% (0.57 points). Continuing from 256 to 512 epochs increased mean detection by only 0.049 points and frame false alarms by 0.016 points. Both paired scene intervals included zero. Selecting the final endpoint does not imply that doubling the training budget materially improved detection.

**Table 5. Eight-pulse restoration latency on the same RTX 5060 Ti**

| Model | Effective real parameters | Median latency (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 28.47 |
| U-Net-Tail | 59,714 | 2.42 |
| RSDR-Net | 3.02 M | 31.46 |
| CVED-Net | 11.02 M | 62.06 |

Models ran in randomized order on one device for five rounds, with five warm-up runs and 40 measured calls per configuration per round. The table reports the median of round medians. Although Hybrid and U-Net-Tail have similar parameter counts, eight-pulse restoration took 28.47 ms for Hybrid and 2.42 ms for U-Net-Tail; RSDR-Net took 31.46 ms. Parameter count does not determine the cost of the structured solve, and these forward-pass timings do not represent end-to-end radar latency.

## 5 Conclusions

ReCoVP-Hybrid constrains the initial correction with the known transmit template and uses a complex network to estimate the remainder. On matched backgrounds, refinement reduced orthogonal shape distortion while introducing a common complex-gain error. At the common nominal detector threshold, the clearest gain of the frozen epoch-512 endpoint over plain U-Net was fewer false alarms on jammed frames, with slightly greater interference-free modification and a higher computation cost relative to the comparable U-Net-Tail. After independent calibration, RSDR-Net retained higher detection at the strict low-false-alarm target; the measurements were closer at the 5% target. Target increments, background modification and the achieved detector operating point together describe the fidelity of selective restoration.

## Supplementary information

[Online Resource 1](Online_Resource_1.md) provides condition-level grids, calibrated operating points, paired intervals, waveform coherence, between-seed dispersion and the historical matched ablation and holdout results.

## Statements and declarations

**Author contributions, acknowledgments, funding and competing interests.** The proposed byline and correspondence appear on the title page. The authors will verify the CRediT roles, funding attribution, acknowledgments and conflicts for this study before submission.

**Data and code availability.** Aggregate measurements and figure source tables accompany the manuscript. Raw training data and weights are not public supplements; access arrangements require confirmation by the corresponding author.

**Use of generative tools.** OpenAI Codex assisted with organizing author-provided material, revising and translating the text and checking tables and figures. The authors retain responsibility for the scientific content and final text.

## References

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

## Equation index

[1](#E001) · [2](#E002) · [3](#E003) · [4](#E004) · [5](#E005) · [6](#E006) · [7](#E007) · [8](#E008) · [9](#E009) · [10](#E010) · [11](#E011) · [12](#E012) · [13](#E013) · [14](#E014) · [15](#E015) · [16](#E016) · [17](#E017) · [18](#E018) · [19](#E019) · [20](#E020) · [21](#E021) · [22](#E022) · [23](#E023) · [24](#E024)
