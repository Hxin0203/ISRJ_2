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

Pulse compression concentrates energy that matches the transmitted waveform into a few range cells. Both a target and a repeated segment of the transmitted pulse benefit from this operation: a small residual in the time domain can become a prominent peak after compression [1,2,3,4]. Conversely, suppressing every matched component can attenuate an overlapping target. Evaluating a restorer therefore requires a definition of what should be removed and a reference against which to measure what remains.

Transmit-side and joint transmit–receive approaches can change the waveform or pulse timing to reduce the coherence of retransmitted segments [5,6,7,8]. With a fixed transmitter, the receiver must distinguish the returns from the observation. Time–frequency filtering and sparse reconstruction exploit local support [2,9,10,11,12,13,14,15], whereas supervised networks learn a mapping from received waveforms to a reference [16,17,18,19,20,21,22,23]. The reference matters: removing thermal noise is appropriate under noise-free supervision, but the same operation changes the background seen by a downstream detector.

Prior methods have incorporated component separation, iterative solvers and target-structure constraints [4,32,33,34,35]. Wei et al. separate components in the wideband waveform, while Liu et al. recover structure in high-resolution range profiles. The output domains differ. Performance on a range profile does not by itself establish fidelity of the complex target waveform before compression.

Our earlier RSDR-Net study used the interference-free waveform with the original noise realization as the reference[^rsdr]. Here we retain that reference but constrain the first correction to a local dictionary built from the transmit template. A second stage can then compensate for dictionary mismatch. Relaxing the representation also allows target amplitude and phase to change. The two outputs of the same trained instance permit a direct measurement of that trade-off.

In image restoration, Zhang et al. used residual learning to change what the network predicts, and Zamir et al. examined the role of intermediate representations in progressive restoration [48,49]. In the present task noise belongs to the reference. We combine variable projection [29,30,31,40,41,42] with complex residual learning [36,37,38,39,43,44]. Once the dictionary is fixed, a positive-definite system determines the complex coefficients; the learned components estimate the unknown representation and the residual correction. For target fidelity, we hold the background fixed, add a target and measure errors parallel and orthogonal to that target. Finally, we report detection probability alongside measured frame false alarms on the same scenes, asking whether waveform improvements persist across operating points.

The output domain and the treatment of noise also affect comparisons in related radar interference studies [24,25,26,27,28]. We compare the proposed model with a U-Net of similar size and evaluate the frozen earlier RSDR-Net at low false-alarm targets. Retraining under a modified loss is reported separately from measuring two outputs of the same model.

[^rsdr]: Huang X, Xiang H, Zhou B, Zeng X. *Reliability-guided selective waveform restoration against interrupted-sampling repeater jamming*. Author manuscript, 2026.

## 2 Signal model and selective restoration

### 2.1 Observations of the same physical scene

The known complex baseband pulse has duration $T_p$, bandwidth $B$ and chirp slope $\mu=B/T_p$:

<a id="E001"></a>

$$
x(t)=A_t\,\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp\!\left[j\pi\mu\left(t-\frac{T_p}{2}\right)^2\right], \tag{1}
$$

The rectangular window has support $0\le t<T_p$. The pulses share one moving target with complex amplitude $a_0$, round-trip delay $\tau_q$ and Doppler frequency $f_d$; $T_r$ denotes the pulse repetition interval.

<a id="E002"></a>

$$
s_p(t)=a_0\,x(t-\tau_q)\exp\!\big[j2\pi f_d(pT_r+t)\big],\qquad p=0,1,\dots,P-1. \tag{2}
$$

The simulations distinguish direct, repetitive and cyclic retransmission (ISDRJ, ISRRJ and ISCRJ). Each can occupy part of the pulse. The receiver observes a sum rather than separate target, interference and noise components. Let $s_p$, $j_p$ and $e_p$ denote these components at pulse $p$. The interference-free reference for that scene is

<a id="E003"></a>

$$
u_p(t)=s_p(t)+e_p(t). \tag{3}
$$

The reference retains the noise realized in that observation. Adding interference while holding the scene fixed gives

<a id="E004"></a>

$$
y_p(t)-u_p(t)=j_p(t). \tag{4}
$$

A target-absent pair provides a separate check on this convention. The first subscript indicates target presence and the second interference presence. The two contrasts on a common parent must agree:

<a id="E005"></a>

$$
y_{11,p}(t)-y_{10,p}(t)=y_{01,p}(t)-y_{00,p}(t)=j_p(t). \tag{5}
$$

![Fig. 1　Four observations of one physical parent. Moving across a row changes only the target; moving down a column changes only the interference. All states share the same realized noise.](figures/Fig1.png)

Fig. 1. Four observations of one physical parent. Moving across a row changes only the target; moving down a column changes only the interference. All states share the same realized noise.

The paired observations in Fig. 1 are available for supervision and evaluation. At inference the receiver sees a single observation and can apply different corrections to two inputs sharing a background. Interference can vary across pulses; neither coherence nor incoherence across pulses is assumed.

### 2.2 Same-noise reference and correction

Stack $N$ fast-time samples per pulse by row. The reference retains the actual receiver noise in the observation rather than drawing an independent noise realization:

<a id="E006"></a>

$$
\mathbf Y=\mathbf S+\mathbf J+\mathbf E=\mathbf U+\mathbf J\in\mathbb C^{P\times N},\qquad \mathbf U=\mathbf S+\mathbf E, \tag{6}
$$

The experiments use $P=8$ and $N=1800$; the transmit support is 600 samples. With $C_\theta(\mathbf y)=\mathbf y-F_\theta(\mathbf y)$, error against the reference equals the difference between the true jammer and the correction.

<a id="E007"></a>

$$
F_\theta(\mathbf y)-\mathbf u=\mathbf j-C_\theta(\mathbf y). \tag{7}
$$

### 2.3 Shared-background increments and performance measures

For the same underlying scene, pair the absence and presence of a target with the absence and presence of interference:

<a id="E008"></a>

$$
\mathbf y_{00}=\boldsymbol\epsilon,\qquad \mathbf y_{10}=\mathbf s+\boldsymbol\epsilon,\qquad \mathbf y_{01}=\mathbf j+\boldsymbol\epsilon,\qquad \mathbf y_{11}=\mathbf s+\mathbf j+\boldsymbol\epsilon, \tag{8}
$$

The first subscript indexes target presence, the second interference presence. The target increment subtracts the processed target-absent observation from the processed target-present observation on the same background. An input-adaptive processor must be applied separately to both states:

<a id="E009"></a>

$$
\mathbf d\triangleq F_\theta(\mathbf y_{11})-F_\theta(\mathbf y_{01}),\qquad \boldsymbol\eta\triangleq\mathbf d-\mathbf s=\mathbf e_{11}-\mathbf e_{01}, \tag{9}
$$

For nonzero $\mathbf S$, let $\mathbf D=\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01}$. With the inner product $\langle\mathbf A,\mathbf B\rangle=\operatorname{tr}(\mathbf A^H\mathbf B)$, a single complex scalar accounts for the part of the increment parallel to the target. The remainder is orthogonal:

<a id="E010"></a>

$$
g\triangleq\frac{\langle\mathbf S,\mathbf D\rangle}{\|\mathbf S\|_F^2},\qquad \mathbf Q\triangleq\mathbf D-g\mathbf S\ (\langle\mathbf S,\mathbf Q\rangle=0),\qquad
D_S\triangleq\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2}=\underbrace{|g-1|^2}_{\text{common gain error}}+\underbrace{\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2}}_{\text{orthogonal shape error}}. \tag{10}
$$

The first term includes both amplitude and common phase deviations. The second measures the distortion that no single complex gain can explain. For the four processed states we report the error $E_U$, the pooled interference-free modification $E_0$ and the noise-only modification $E_\epsilon$. Denominators use a numerical floor of $10^{-24}$. Let $P_v[k]$ denote pulse-averaged power at range cell $k$, and $k_\star$ the target-only compressed peak.

<a id="E011"></a>

$$
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\|\mathbf U\|_F^2},\quad
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2}{\|\mathbf E\|_F^2+\|\mathbf U\|_F^2},\quad
E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\|\mathbf E\|_F^2},\quad
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat{\mathbf U}}[k_\star]}{\max_{k\ne k_\star}P_{\widehat{\mathbf U}}[k]}-10\log_{10}\frac{P_{\mathbf Y}[k_\star]}{\max_{k\ne k_\star}P_{\mathbf Y}[k]}. \tag{11}
$$

SJRIF measures the change in target-to-largest-off-target-cell peak contrast. A non-target cell can contain a target sidelobe, the shoulder of a main lobe or noise as well as residual interference. The measure is not a direct ratio of removed jammer energies.

## 3 ReCoVP-Hybrid waveform restoration

### 3.1 Architecture and inference

The first stage estimates a correction in a dictionary derived from the observation. A second stage can correct components outside that span. Both corrections are subtracted from the received waveform:

<a id="E012"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\qquad
\widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\qquad
\widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2, \tag{12}
$$

Only the observation and the known transmit template are required at inference. The four paired states and the target-only reference are used for supervision and evaluation. Real features determine where and how strongly a correction is applied; the correction itself remains complex.

**Table 1. Structural assumptions and measurements**

| Design assumption | Measurement |
| --- | --- |
| Constrained first-stage correction | Fixed-representation bound and noise-only modification |
| Evidence-dependent shrinkage | Frozen first-stage regularization intervention |
| Complex refinement | Common-gain and shape errors in matched scenes |
| Target increment | Two independently adapted outputs on the same background |
| Complex-scaling equivariance | Ideal mapping and its numerical scaling error |

![Fig. 2　Data flow of structured estimation and complex refinement. The preliminary restoration and removed component jointly condition the final correction.](figures/Fig2.png)

Fig. 2. Data flow of structured estimation and complex refinement. The preliminary restoration and removed component jointly condition the final correction.

> **Algorithm 1. Single-pulse inference**
> 1. Normalize the received pulse and form the invariant features.
> 2. Locate and refine the candidate delays, and estimate their time windows.
> 3. Form the windowed dictionary and its positive diagonal regularizer.
> 4. Solve for the complex coefficients and subtract the first-stage estimate.
> 5. Compute the gated residual correction from the preliminary output and the removed component; subtract it to obtain the final output.

### 3.2 Scale normalization, invariant features and candidate delays

For a nonzero pulse, divide by its root-mean-square amplitude; for zero input use unit scale and zero normalized samples. Corrections are rescaled only on returning to the observation domain:

<a id="E013"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad \mathbf x=\frac{\mathbf y}{r(\mathbf y)}. \tag{13}
$$

The encoder combines envelope magnitude, template-correlation magnitude $a_n$ and the real and imaginary parts of the lag product $\ell_n$. A common phase rotation cancels in that product:

<a id="E014"></a>

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad \ell_n=x_nx_{n-1}^{*}\ (\ell_0=0). \tag{14}
$$

A one-dimensional U-Net with group-normalized real features [38,39] uses channel widths 13, 26 and 44, with a 13-channel decoded feature map. Candidate peaks are selected with a 13-sample pooling window and a minimum separation of six samples. For each of $K=16$ candidates, pooled, local and position features are passed to a bounded delay head:

<a id="E015"></a>

$$
\tau_k=a_k+2\tanh\big(f_\tau(\mathbf h_k)\big). \tag{15}
$$

### 3.3 Windowed delayed-template dictionary

The fractional delay is applied to the known template by a frequency-domain phase shift. $\mathcal T_N$ retains the first $N$ samples of the inverse transform; its length is distinct from $N_{\mathrm{fft}}=4096$:

<a id="E016"></a>

$$
\mathbf t_k=\mathcal T_N\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\!\Big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\Big], \tag{16}
$$

For each candidate a shared network combines encoder features with multiscale template products, producing a real-valued window. The windowed column is normalized before coefficient estimation:

<a id="E017"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+10^{-12}},\qquad
\mathbf B=[\mathbf b_1,\dots,\mathbf b_K]\in\mathbb C^{N\times K}. \tag{17}
$$

An atom need not match a particular physical slice one to one. Missing or correlated candidates, support mismatch and an unmodelled frequency shift can all leave a component outside the chosen representation.

### 3.4 Regularized variable projection and its bounds

Adjacent atoms can be correlated. A second concern is selection bias: the largest correlations in noise are precisely those most likely to enter the dictionary. With $\widehat\sigma^2$ a robust variance estimate and $\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$, the learned regularization head makes the positive diagonal weight evidence-dependent:

<a id="E018"></a>

$$
z_k=v_k+2\big[\ln 9-\ln(1+\rho_k)\big],\qquad
\lambda_k=10^{-4}+\exp\!\big\{30\tanh(z_k/30)\big\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_K). \tag{18}
$$

The bounded exponential keeps the coefficient system positive definite. Conditional on the dictionary and diagonal weights, the complex ridge problem has a unique solution. Variable projection separates this linear solve from estimation of the representation [31,40,41,42]:

<a id="E019"></a>

$$
\widehat{\mathbf c}=\arg\min_{\mathbf c\in\mathbb C^K}\!\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2+\mathbf c^H\boldsymbol\Lambda\mathbf c\right)=(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\qquad
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\quad \mathbf P\triangleq\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H \tag{19}
$$

**Proposition 1 (fixed-representation contraction).** For fixed $\mathbf B$ and $\boldsymbol\Lambda\succ0$, the Hermitian positive-semidefinite operator $\mathbf P$ has eigenvalues $\sigma_i^2/(1+\sigma_i^2)$ on its nonzero singular directions, where $\sigma_i$ are the singular values of $\mathbf B\boldsymbol\Lambda^{-1/2}$. Both its spectral norm and each of its eigenvalues are smaller than one. The complementary operator is nonexpansive. This need not be an idempotent projection.

**Corollary 1 (noise independent of the representation).** For circular white noise with covariance $\sigma^2\mathbf I$ and a dictionary and regularizer independent of that noise, the expected energy ratio is

<a id="E019a"></a>

$$
\frac{\mathbb E\|\mathbf P\boldsymbol\epsilon\|_2^2}{\mathbb E\|\boldsymbol\epsilon\|_2^2}=\frac{\operatorname{tr}(\mathbf P^2)}{N}\le\frac{\operatorname{tr}\mathbf P}{N}<\frac{K}{N}. \tag{19a}
$$

The identity follows by taking the trace of the noise covariance after applying the fixed operator; each eigenvalue squared is bounded by the same eigenvalue. For data-dependent selection the independence assumption fails. An independent-exponential, nearly orthogonal approximation gives about 5.1% for the energy in selected noise peaks here, not a deterministic noise bound.

**Corollary 2 (samplewise bound).** For a nonzero observation, columns of norm at most one and $\lambda_{\min}>0$, the correction energy is bounded in terms of the matched evidence even when the dictionary is data-dependent:

<a id="E019b"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19b}
$$

Indeed, $\|\mathbf B^H\mathbf B\|_2\le K$, the regularized inverse has norm at most $1/\lambda_{\min}$, and $\|\mathbf B^H\mathbf x\|_2^2=\widehat\sigma^2\sum_k\rho_k$. The bound applies to this stage and does not constrain a subsequent unconstrained residual correction.

**Proposition 2 (first-stage error).** Let $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$ with $\mathbf B^H\mathbf j_\perp=0$. For this representation:

<a id="E020"></a>

$$
\widehat{\mathbf u}_1-\mathbf u=\underbrace{\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\mathbf c^\star}_{\text{shrinkage bias}}+\underbrace{\mathbf j_\perp}_{\text{representation residual}}-\underbrace{\mathbf P(\mathbf s+\boldsymbol\epsilon)}_{\text{target and noise leakage}}. \tag{20}
$$

The terms describe in-span shrinkage, residual outside the span, and removal of part of the target-plus-noise reference. These vectors need not all be mutually orthogonal. Column correlation still enters through the Gram matrix.

### 3.5 Re-estimating the dictionary when the target changes

Let $\mathbf P_0$ be the first-stage operator on $\mathbf y_{01}$ and $\mathbf P_1$ the operator on the same background with a target. Direct subtraction gives

<a id="E021"></a>

$$
\boldsymbol\eta_1=F_1(\mathbf y_{01}+\mathbf s)-F_1(\mathbf y_{01})-\mathbf s=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}, \tag{21}
$$

and hence

<a id="E022"></a>

$$
\|\boldsymbol\eta_1\|_2\le\|\mathbf P_1\mathbf s\|_2+\|\mathbf P_1-\mathbf P_0\|_2\,\|\mathbf y_{01}\|_2. \tag{22}
$$

The first term is target leakage through a given operator; the second arises because the operator changes with the input. A fixed-dictionary calculation cannot establish target preservation of the full adaptive mapping.

### 3.6 Complex residual refinement

The normalized preliminary restoration and removed component form two complex inputs. A four-level complex encoder–decoder uses widths 9, 13, 17 and 21, skip connections and dilations 1, 2 and 4 in its bottleneck. Additive biases on the complex paths would break commutation with a common phase rotation. Accordingly, bias-free complex convolutions [43] are modulated by real gates:

<a id="E023"></a>

$$
\mathbf W*\mathbf z=(\mathbf W_R*\mathbf z_R-\mathbf W_I*\mathbf z_I)+j(\mathbf W_R*\mathbf z_I+\mathbf W_I*\mathbf z_R). \tag{23}
$$

The nonlinear modulation uses invariant amplitude features:

<a id="E024"></a>

$$
\mathbf z^+=\mathbf g\odot\mathbf v,\qquad
\mathbf g=\operatorname{sigmoid}\!\Big(\operatorname{SiLU}\big(\mathcal K[\log(|\mathbf v|_\varepsilon+10^{-3}),\,\boldsymbol\psi]\big)\Big),\qquad
|v|_\varepsilon=\sqrt{|v|^2+10^{-14}}, \tag{24}
$$

The six real conditioning channels are the log magnitudes of the two inputs, the real and imaginary parts of the lag product of the preliminary restoration, and those of its product with the conjugate removed component. Average pooling supplies these features at coarser scales. A pulse-level scalar gate sets the fraction of the proposed correction to subtract:

<a id="E025"></a>

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\mathbf h_\alpha)\big)\in(0,1),\qquad \boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta}. \tag{25}
$$

With $\mathbf e_1=\widehat{\mathbf u}_1-\mathbf u$, expanding the squared norm gives the exact change in restoration error:

<a id="E026"></a>

$$
\|\widehat{\mathbf u}-\mathbf u\|_2^2-\|\mathbf e_1\|_2^2=\|\boldsymbol\delta_2\|_2^2-2\operatorname{Re}(\mathbf e_1^H\boldsymbol\delta_2). \tag{26}
$$

Improvement depends on the alignment and scale of the update. A nonzero residual proposal alone does not guarantee a reduction in error.

**Table 2. Module interfaces and effective parameter count**

| Module | Interface or size | Role |
| --- | --- | --- |
| RMS scaling | Complex vector, 1,800 samples | Remove and restore pulse scale |
| Encoder–decoder | 4 input channels; widths 13/26/44 | Invariant real features |
| Candidate location | 16 peaks; 59–64–1 delay head | Refine integer delays |
| Local windows | 22–12–1 real pointwise channels | Estimate time support |
| Dictionary and ridge head | 1,800 × 16 complex; 61–16–1 real head | Evidence-dependent shrinkage |
| Coefficient system | 16 × 16, complex double precision | Linear coefficient solve |
| Complex encoder–decoder | 2 inputs; widths 9/13/17/21 | Residual proposal |
| Bottleneck | Dilations 1/2/4 | Multiscale context |
| Pulse gate | 20–4–1 real head | Scale the complex proposal |
| Whole model | 57,525 effective real parameters | Single-pulse restoration |

### 3.7 Equivariance and computational cost

**Proposition 3 (ideal complex-scaling equivariance).** For $c\ne0$, with homogeneous normalization, exact arithmetic and deterministic tie-breaking,

<a id="E027"></a>

$$
F_\theta(c\,\mathbf y)=c\,F_\theta(\mathbf y). \tag{27}
$$

The RMS scale absorbs $|c|$. The remaining unit phase leaves the evidence features, dictionary and regularizer unchanged; complex operations rotate with the input and real gates remain fixed [44]. This statement concerns the ideal mapping. Finite-precision peak ordering is tested separately.

Template transforms cost $O(KN_{\mathrm{fft}}\log N_{\mathrm{fft}})$, Gram formation $O(NK^2)$ and the coefficient solve $O(K^3)$. With fixed channel widths, the convolutional cost grows linearly in $N$. Section 5.6 reports measured latency.

## 4 Four-state supervision and optimization

### 4.1 Waveform and pulse-compression constraints

For state $ab$, the correction target is $\mathbf j^\star_{ab}=b\mathbf j$ and the same-noise reference is $\mathbf u_{ab}=a\mathbf s+\boldsymbol\epsilon$. Angle brackets denote averaging over the applicable training records, states and pulses. The known template defines the compression operator $\mathcal H$.

<a id="E028"></a>

$$
\mathcal L_{\mathrm{wav}}(C)=\left\langle\frac{\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_2^2}{\max(\|\mathbf u_{ab}\|_2^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=\left\langle\frac{\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\mathbf u_{ab}\|_2^2,10^{-12})}\right\rangle, \tag{28}
$$

In the absence of interference, both terms penalize departure from the original noisy samples. Because the reference retains the realized noise, removing that noise is counted as an error.

### 4.2 Target-increment constraint

Writing restoration as observation minus correction yields

<a id="E029"></a>

$$
F(\mathbf y_{11})-F(\mathbf y_{01})-\mathbf s=-\big[C(\mathbf y_{11})-C(\mathbf y_{01})\big]. \tag{29}
$$

and the paired loss

<a id="E030"></a>

$$
\mathcal L_{\mathrm{tar}}(C)=\left\langle\frac{\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_2^2}{\max(\|\mathbf s\|_2^2,10^{-12})}\right\rangle. \tag{30}
$$

This constraint penalizes changes to the correction after a target is added on the same background.

### 4.3 Residual-tail constraint

The target-absent residual is compressed and transformed across the $P$ pulses. Its strongest eight peaks in the valid interval are measured relative to noise power. With $N_r=436$ reference cells, $p_0=10^{-6}$, $\gamma=N_r(p_0^{-1/N_r}-1)$ and $q_0=10\log_{10}\gamma$, the tail term penalizes exceedances above the reference level:

<a id="E031"></a>

$$
\mathcal L_{\mathrm{tail}}(C)=\frac{1}{q_0}\left\langle\Big[3\ln\!\big(1+e^{(q_l-q_0)/3}\big)-3\ln 2\Big]_+\right\rangle_{l=1,\dots,8}, \tag{31}
$$

### 4.4 Joint objective and training schedule

The final and intermediate corrections share the same four-term stage objective:

<a id="E032"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+0.1\,\mathcal L_{\mathrm{pc}}(C)+\mathcal L_{\mathrm{tar}}(C)+0.05\,\mathcal L_{\mathrm{tail}}(C),\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+0.25\,\mathcal L_{\mathrm{stage}}(C_1), \tag{32}
$$

The objective supervises both the final and first-stage corrections; intermediate supervision has weight 0.25. The loss weights are fixed rather than dynamically balanced [45]. Both stages used the same objective throughout training. Adam [46] updated the weights 48 times per epoch with an effective batch of 32 records. A first-epoch warm-up reached $10^{-3}$, followed by a cosine schedule reaching $2\times10^{-5}$ at epoch 128 and $2\times10^{-6}$ at epoch 256. All eight instances (seeds 17, 29, 41, 53, 67, 79, 97 and 109) resumed from their own epoch-256 weights, optimizer states and random-number states. Training continued at $2\times10^{-6}$ through epoch 512 for a total of 24,576 updates per instance. The training endpoint was fixed in advance. One instance was then selected on development data and retained throughout subsequent evaluation.

## 5 Experiments and results

### 5.1 Evaluation design and model selection

We used three complementary comparisons. The main grid tests receiver outputs at a common nominal threshold. An independent calibration protocol measures where each model actually operates after its threshold is fitted. A within-instance comparison identifies which component of the target response changes during refinement. Each comparison retains its own scenes, thresholds and model identity.

**Table 3. Evaluation populations and their roles**

| Evaluation | Physical parents | Settings or role |
| --- | --- | --- |
| Development | 256 | Selection and dispersion across eight endpoints |
| Calibration / evaluation | 1,024 / 2,048 | Fit thresholds by method; measure achieved operating points |
| Main / dense grid | 256 / 512 | 145 / 150 intensity settings per family |
| Reference / extended width sweep | 128 | 55 / 1,450 settings; different JSR definitions |
| Waveform / controlled grid | 16 / 128 | 4 waveform conditions / 48 controlled cells |

The waveform bandwidth was 30 MHz and the sampling rate was 60 MHz, with eight pulses per coherent processing interval. The common two-dimensional CA-CFAR setting used a nominal cell false-alarm probability of $10^{-6}$. A target-present frame counted once if the target window contained a hit. A jammed target-absent frame counted once if any valid cell raised an alarm. Grid summaries equally weight intensity settings and the three families. Extreme and ordinary SNR correspond to $[-30,-20)$ and $[-20,0]$ dB, respectively; the main grid also includes positive SNR.

The primary endpoint was epoch 512 of seed 97. The native development set was split at its median SNR and crossed with the three families. Within each of the six groups, the eight instances were ranked on detection, frame false alarms, SJRIF and three waveform errors. Among the better half by average rank, selection minimized the 95th percentile of the bootstrapped worst-group rank. The rule was fixed before endpoint evaluation and did not use the test grids. Native development contained no extreme-SNR physical parents; behavior in that stratum is measured separately. Hybrid denotes this single frozen instance unless indicated otherwise.

Paired intervals resample physical parents jointly [47]. Mechanisms, pulses and conditions from a parent remain together. Between-seed standard deviations are reported separately. For the independent evaluation, 95% intervals use 4,000 paired resamples conditional on the selected checkpoints and fitted thresholds. These are individual intervals without multiplicity adjustment. All measurements concern single-target simulations.

### 5.2 A typical waveform and its inter-pulse response

We first examine what remains at the same target range. Figure 3 shows repetitive retransmission at 0 dB SNR and 20 dB JSR. The example is the ninth of 16 physical scenes in order of increasing SJRIF. The target-only compressed return fixes the target range; a strong off-target peak in the interfered input defines a second location. Dots in the Doppler panels mark the eight native bins. The smooth curves interpolate the same finite record by zero padding.

![Fig. 3　Pulse-compression profiles and Doppler responses at two ranges in one repetitive-retransmission scene. The three traces in each panel share a reference.](figures/Fig3.png)

Fig. 3. Pulse-compression profiles and Doppler responses at two ranges in one repetitive-retransmission scene. The three traces in each panel share a reference.

Each of the four waveform conditions reused 16 physical parents. At 0/35 dB (SNR/JSR), scene-mean inter-pulse phase RMSE and absolute Doppler-peak error were 16.06° and 202.4 Hz at the interfered input and 5.48° and 61.5 Hz at the output. The gain did not extend uniformly to weak targets: at −30/35 dB the output peak error remained about 3.63 kHz, whereas the paired target increment had an error of 8.65 Hz. The latter measures the response to adding a target and cannot be read as single-frame frequency-estimation accuracy.

**Table 4. Coherence across four repetitive-retransmission conditions; target-only reference**

| SNR / JSR (dB) | Readout | RMSE (°) | Peak error (Hz) | Power change (dB) |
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

![Fig. S1　Input and output range–Doppler amplitudes at three strength settings. Both panels in each row use the same reference peak and colour scale.](figures/FigS1.png)

Fig. S1. Input and output range–Doppler amplitudes at three strength settings. Both panels in each row use the same reference peak and colour scale.

![Fig. S2　In-phase and quadrature components of the first pulse in Fig. 3.](figures/FigS2.png)

Fig. S2. In-phase and quadrature components of the first pulse in Fig. 3.

### 5.3 Detection across intensity and slice width

Figure 4 expands the weak-signal transition for repetitive retransmission. The two panels share some measured cells, counted once in summaries. Equally weighting the three families on the dense grid gave 37.29% detection at extreme SNR and 99.35% at ordinary SNR, with frame false alarms of 6.90% and 7.95%. Similar frame false-alarm rates thus coexisted with markedly different detection rates. Near-saturation at ordinary SNR does not describe the weakest signals.

![Fig. 4　Measured detection probability under repetitive retransmission. The full range and weak-signal transition share a colour scale.](figures/Fig4.png)

Fig. 4. Measured detection probability under repetitive retransmission. The full range and weak-signal transition share a colour scale.

A second experiment fixed the repetition count at two and energy-defined JSR at 20 dB, varying only width and SNR (Fig. 5). At −20 dB SNR, detection was 53.91% at 0.1 μs and 95.31% at 1.2 μs; SJRIF was 5.01 and 11.50 dB, respectively. The endpoint contrast does not imply strict monotonicity: detection at 0.9 μs was 96.09% at this same SNR.

![Fig. 5　The 55-cell energy-defined width sweep. Left: detection probability. Right: improvement in pulse-compressed peak contrast.](figures/Fig5.png)

Fig. 5. The 55-cell energy-defined width sweep. Left: detection probability. Right: improvement in pulse-compressed peak contrast.

The extended sweep used support-defined JSR and comprised 1,450 combinations of intensity, width and repetition count, with 128 parents per setting. Overall detection, frame false alarms and SJRIF were 82.92%, 17.84% and 5.94 dB. The corresponding values in the 55-cell energy-defined sweep were 95.85%, 30.70% and 10.70 dB. The sweeps differ in JSR definition and in their mix of conditions; their aggregate difference cannot isolate a single factor. On the separate controlled 48-cell grid, extreme and ordinary SNR gave detection of 33.50% and 99.46%, at frame false alarms of 6.78% and 8.12%.

### 5.4 Method comparisons at common and independently calibrated thresholds

Table 5 compares six methods on 145 intensity settings, each evaluated for three families. At the common nominal threshold, Hybrid and U-Net differed by only 0.29 percentage points in detection, but Hybrid produced 6.31 percentage points fewer jammed-frame false alarms. Whole-waveform error was also lower, although interference-free inputs were modified slightly more. Figures 6–8 show detection, restoration error and achieved frame false alarms for repetitive retransmission; methods share the vertical scale within each figure.

**Table 5. Main grid of 145 intensity settings; entries for detection / jammed-frame false alarms are percentages**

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

**Table 6. Independent 2,048-scene evaluation: detection / achieved jammed-frame false alarms (%)**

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

**Table 7. Primary endpoint by SNR stratum on the sparse main grid**

| SNR (dB) | Detection / frame FA (%) | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | --- | --- | --- | --- |
| [−30, −20) | 32.14 / 8.23 | 3.850 | 0.02740 | 0.02197 | $2.23\times 10^{-6}$ |
| [−20, 0] | 99.69 / 8.14 | 6.954 | 0.07418 | 0.04354 | 0.00002 |
| > 0 | 99.93 / 6.35 | 7.158 | 0.26237 | 0.16156 | 0.12847 |

The historical Hybrid endpoint (seed 67, epoch 256) reached 88.12% detection and 7.56% frame false alarms on the same main grid, with target distortion of 0.06763 and interference-free modification of 0.01373. Detection was similar for the current endpoint, but both distortions were higher, particularly at positive SNR. These endpoints differ in seed and epoch. Within-seed continuation is assessed separately below.

### 5.5 Effects of refinement and matched retraining controls

On the same weights and 2,048 scenes, orthogonal shape error fell from 0.14367 at the first stage to 0.04486 at the final output, whereas common complex-gain error rose from 0.00053 to 0.00770. Their sum fell from 0.14421 to 0.05257. Most of the gain came from correcting waveform differences that a single complex gain cannot explain. The response parallel to the target also changed.

A smaller average error did not mean that every target benefited. On the separate fixed DEV256 set, after averaging the three families within each parent, refinement reduced restoration error for 97.27% of parents but reduced target-increment distortion for only 33.20%. For the latter measure, the mean paired change was −0.06803 and the median was +0.00346. The different signs reflect the distribution of paired changes.

The historical retraining controls used the full model at seed 17 and epoch 256 as their matched reference. Seven ablations and three leave-one-family-out runs retained that training budget. At ordinary SNR, removing the target-protection term reduced frame false alarms and increased target-increment distortion for all three families. This comparison demonstrates a trade-off under the original training budget; it is not a retrained ablation of the epoch-512 endpoint.

**Table 8. Matched retraining effects under the original budget (variant minus full seed 17/256)**

| Training variant | Family | Ordinary Δframe FA (pp) | Ordinary Δtarget distortion |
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

Each holdout is evaluated on the family excluded from both training and threshold fitting. At extreme SNR the frame false-alarm interval for withheld cyclic retransmission crossed zero. Generalization therefore cannot be summarized by a single direction across families. Online Resource 1 gives the paired intervals by variant, stratum and outcome.

### 5.6 Interference-free inputs, training variability and latency

Interference-free preservation depended on what the input contained. On fixed DEV256, relative modification of noise alone was $2.12\times10^{-6}$ and the noise-only frame false-alarm rate was 0.39%. When jammer-free inputs also included targets, the pooled $E_0$ on the main grid was 0.12847 at positive SNR, versus 0.00002 at ordinary SNR. A small noise-only error does not establish transparency to strong unjammed targets.

All eight instances showed small decreases in restoration error and target-increment distortion after continuation on the common development set. At epoch 512, mean detection across instances was 87.63% (sample SD, 0.43 percentage points); mean frame false alarms were 5.79% (0.57 points). Continuing from 256 to 512 epochs increased mean detection by only 0.049 points and frame false alarms by 0.016 points. Both paired scene intervals included zero. Selecting the final endpoint does not imply that doubling the training budget materially improved detection.

**Table 9. Eight epoch-512 endpoints on the common development set**

| Seed | $E_U$ | $D_S$ | $P_D$ (%) | Frame FA (%) | SJRIF (dB) |
| --- | --- | --- | --- | --- | --- |
| 17 | 0.04299 | 0.05917 | 87.11 | 5.47 | 11.102 |
| 29 | 0.04570 | 0.06265 | 87.76 | 6.77 | 11.072 |
| 41 | 0.04065 | 0.05464 | 87.37 | 5.08 | 11.163 |
| 53 | 0.04141 | 0.05594 | 87.76 | 5.60 | 11.148 |
| 67 | 0.04272 | 0.05560 | 88.15 | 5.47 | 11.170 |
| 79 | 0.03991 | 0.05644 | 87.24 | 5.47 | 11.172 |
| 97 | 0.04020 | 0.05112 | 88.28 | 6.38 | 11.191 |
| 109 | 0.04451 | 0.06156 | 87.37 | 6.12 | 11.101 |

With the trained weights fixed and first-stage regularization set near zero, noise-only modification was 0.06343, versus $1.50\times10^{-7}$ with learned regularization ($K=16$ in both cases). The mean pulse gate was 0.00078 on noise and 0.00081 on jammer-free targets, versus 0.02543 and 0.02395 on the respective jammed inputs. A gate is a multiplier; its mean is not the energy actually removed. Under the complex-scaling check the mean relative output error was $9.23\times10^{-7}$ and its 95th percentile was $2.84\times10^{-6}$.

**Table 10. Eight-pulse restoration latency on the same RTX 5060 Ti**

| Model | Effective real parameters | Median latency (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 28.47 |
| U-Net-Tail | 59,714 | 2.42 |
| RSDR-Net | 3.02 M | 31.46 |
| CVED-Net | 11.02 M | 62.06 |

Models ran in randomized order on one device for five rounds, with five warm-up runs and 40 measured calls per configuration per round. The table reports the median of round medians. Although Hybrid and U-Net-Tail have similar parameter counts, eight-pulse restoration took 28.47 ms for Hybrid and 2.42 ms for U-Net-Tail; RSDR-Net took 31.46 ms. Parameter count does not determine the cost of the structured solve, and these forward-pass timings do not represent end-to-end radar latency.

## 6 Discussion

The within-instance comparison separates shape fidelity from common-gain fidelity. The identity explains how the two terms add; it does not predict a benefit in every scene. Mean shape error decreased, yet the median paired change in target distortion on development scenes was positive. Refinement corrected some larger errors, and the benefit was uneven across targets.

Detector performance is likewise conditional on the operating point. Fewer recorded alarms at a common nominal threshold are meaningful for a receiver that keeps that detector setting. After independent calibration each method has its own threshold and may miss the intended frame false-alarm rate. RSDR-Net can therefore retain an advantage at the strict operating point while the two methods produce similar results near the 5% target. The detection performance of CVED-Net further distinguishes a denoised detector input from a restoration that must retain the original noise.

The experiments cover three retransmission families in single-target simulations. Selection, condition characterization and threshold evaluation serve different purposes. Disjoint calibration and evaluation scenes avoid fitting and assessing a threshold on the same examples, but a repeatedly used benchmark is not a prospective confirmation. Extrapolation to measured receiver data, overlapping targets or other waveforms remains untested.

## 7 Conclusions

ReCoVP-Hybrid constrains the initial correction with the known transmit template and uses a complex network to estimate the remainder. On matched backgrounds, refinement reduced orthogonal shape distortion while introducing a common complex-gain error. At the common nominal detector threshold, the clearest gain of the frozen epoch-512 endpoint over plain U-Net was fewer false alarms on jammed frames, with slightly greater interference-free modification and a higher computation cost relative to the comparable U-Net-Tail. After independent calibration, RSDR-Net retained higher detection at the strict low-false-alarm target; the measurements were closer at the 5% target. Target increments, background modification and the achieved detector operating point together describe the fidelity of selective restoration.

## Supplementary information

[Online Resource 1](Online_Resource_1.md) provides condition-level grids, calibrated operating points, paired intervals, waveform coherence, between-seed dispersion and the historical matched ablation and holdout results.

## Statements and declarations

**Author contributions, acknowledgments, funding and competing interests.** The proposed byline and correspondence appear on the title page. The authors will verify the CRediT roles, funding attribution, acknowledgments and conflicts for this study before submission.

**Data and code availability.** Aggregate measurements and figure source tables accompany the manuscript. Raw training data and weights are not public supplements; access arrangements require confirmation by the corresponding author.

**Use of generative tools.** OpenAI Codex assisted with organizing author-provided material, revising and translating the text and checking tables and figures. The authors retain responsibility for the scientific content and final text.

## References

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

## Appendix A. Proofs

**Proposition 1.** With $\mathbf A=\mathbf B\boldsymbol\Lambda^{-1/2}$, factor the regularized Gram matrix as $\boldsymbol\Lambda^{1/2}(\mathbf A^H\mathbf A+\mathbf I)\boldsymbol\Lambda^{1/2}$. Substitution yields $\mathbf P=\mathbf A(\mathbf A^H\mathbf A+\mathbf I)^{-1}\mathbf A^H$. An SVD of $\mathbf A$ gives a nonzero eigenvalue $\sigma_i^2/(1+\sigma_i^2)$ for each positive singular value $\sigma_i$. The remaining eigenvalues are zero. Hence $0\preceq\mathbf P\prec\mathbf I$, $\operatorname{tr}\mathbf P<K$, and $\mathbf I-\mathbf P$ is nonexpansive. Unless $\mathbf A=0$, $\mathbf P$ is not idempotent. None of these statements requires an inversion of the unregularized Gram matrix.

**Proposition 2.** At fixed representation, subtract the target-plus-noise reference from $(\mathbf I-\mathbf P)\mathbf y$. This gives $(\mathbf I-\mathbf P)\mathbf j-\mathbf P(\mathbf s+\boldsymbol\epsilon)$. Decompose $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$, with the remainder orthogonal to every dictionary column. Then $\mathbf P\mathbf j_\perp=0$, and $(\mathbf I-\mathbf P)\mathbf B=\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda$. Combining the two terms gives (20). This is a vector equality and does not imply energy additivity for all three terms.

**Proposition 3.** For $c=|c|e^{j\varphi}\ne0$, the RMS scale transforms by $|c|$ and the normalized input rotates by $e^{j\varphi}$. All features that determine peak selection, offsets, windows and regularization are invariant to that rotation, including conjugate products. With deterministic tie selection the dictionary is unchanged, so the ridge coefficients rotate by the unit phase. Reapplying the scale multiplies the first-stage outputs by $c$. Bias-free complex convolutions commute with the unit phase, and the real gates depend only on invariant features. The refinement therefore transforms by $c$ as well. Subtraction commutes with scaling, proving (27) under the assumptions stated in Section 3.7.

## Equation index

[1](#E001) · [2](#E002) · [3](#E003) · [4](#E004) · [5](#E005) · [6](#E006) · [7](#E007) · [8](#E008) · [9](#E009) · [10](#E010) · [11](#E011) · [12](#E012) · [13](#E013) · [14](#E014) · [15](#E015) · [16](#E016) · [17](#E017) · [18](#E018) · [19](#E019) · [19a](#E019a) · [19b](#E019b) · [20](#E020) · [21](#E021) · [22](#E022) · [23](#E023) · [24](#E024) · [25](#E025) · [26](#E026) · [27](#E027) · [28](#E028) · [29](#E029) · [30](#E030) · [31](#E031) · [32](#E032)
