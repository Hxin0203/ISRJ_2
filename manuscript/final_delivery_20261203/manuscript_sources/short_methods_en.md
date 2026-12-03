## 2 Signal model and target fidelity

### 2.1 LFM echo, repeater interference and shared backgrounds

The transmitted baseband waveform is an LFM pulse. The experiments use $P=8$ coherent pulses and $N=1800$ complex samples per pulse. The pulse template occupies 600 samples, and pulse compression uses a zero-padded FFT of length $N_{\mathrm{fft}}=4096$.

<a id="E001"></a>

$$
p(t)=\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp(\mathrm j\pi\mu t^2),\qquad \mu=\frac{B}{T_p}. \tag{1}
$$

Here $T_p$ and $B$ denote pulse duration and bandwidth. Under the narrowband, single-target model, the echo in pulse $m$ is

<a id="E002"></a>

$$
s_m(t)=a\,p(t-\tau)\exp\{\mathrm j2\pi f_D(t+mT_r)\},\qquad m=0,\ldots,P-1. \tag{2}
$$

The complex amplitude, delay and Doppler frequency are $a$, $\tau$ and $f_D$, respectively, and $T_r$ is the pulse repetition interval. Let $\mathcal R_{m\ell}$ index the forwarded copies of sampled segment $\ell$ in pulse $m$, with $M_{m\ell}=|\mathcal R_{m\ell}|$. Direct, repeated and cyclic forwarding differ in the copy sets and their delays. The received interference is

<a id="E003"></a>

$$
j_m(t)=\sum_{\ell}\sum_{r\in\mathcal R_{m\ell}}\beta_{m\ell r}\,
w_{m\ell}(t-d_{m\ell r})\,p(t-d_{m\ell r}-\tau_J)\,
\exp\{\mathrm j2\pi\nu_{m\ell r}t\}. \tag{3}
$$

The local window, forwarding delay, complex gain and additional frequency offset are $w_{m\ell}$, $d_{m\ell r}$, $\beta_{m\ell r}$ and $\nu_{m\ell r}$. Each forwarded component is a windowed delayed LFM waveform, which motivates the structured dictionary used below.

Stack the $P$ pulses into complex arrays $S,J,\epsilon\in\mathbb C^{P\times N}$. For one physical scene, $a,b\in\{0,1\}$ indicate target and interference presence. The observation and same-noise restoration reference are

<a id="E004"></a>

$$
Y_{ab}=aS+bJ+\epsilon,\qquad U_a=aS+\epsilon. \tag{4}
$$

The four states are

<a id="E005"></a>

$$
Y_{00}=\epsilon,\quad Y_{10}=S+\epsilon,\quad
Y_{01}=J+\epsilon,\quad Y_{11}=S+J+\epsilon. \tag{5}
$$

Within a row, adding the target leaves the interference and noise unchanged. Within a column, adding interference leaves the target and noise unchanged. The restoration reference retains the realized receiver noise while removing the jammer.

![Fig. 1 Four shared-background states from one physical scene.](figures/Fig1.png)

### 2.2 Target increment and its orthogonal decomposition

Let $F$ denote the processor. On the same interference and noise background, the finite target increment is

<a id="E006"></a>

$$
\Delta=F(Y_{11})-F(Y_{01}). \tag{6}
$$

For $\|S\|_F>0$, project the increment onto the target direction and define a complex gain $g$ and an orthogonal remainder $Q$

<a id="E007"></a>

$$
g=\frac{\langle S,\Delta\rangle}{\|S\|_F^2},\qquad Q=\Delta-gS,\qquad \langle S,Q\rangle=0. \tag{7}
$$

The complex scalar $g$ captures common amplitude and phase changes, while $Q$ captures shape changes that cannot be explained by one complex gain. Orthogonality gives the exact decomposition

<a id="E008"></a>

$$
D_S=\frac{\|\Delta-S\|_F^2}{\|S\|_F^2}
=|g-1|^2+\frac{\|Q\|_F^2}{\|S\|_F^2}. \tag{8}
$$

This identity separates gain error from waveform-shape error. Because the processor is nonlinear, $\Delta$ depends on the background, and the interpretation is bounded by the registered scene distribution.

### 2.3 Restoration, background modification and detection metrics

The whole-waveform error is normalized by the same-noise reference energy. The combined interference-free error and the noise-only error are

<a id="E009"></a>

$$
E_U=\frac{\|F(Y_{11})-U_1\|_F^2}{\|U_1\|_F^2},\qquad
E_0=\frac{\|F(Y_{00})-U_0\|_F^2+\|F(Y_{10})-U_1\|_F^2}{\|U_0\|_F^2+\|U_1\|_F^2},\qquad
E_\epsilon=\frac{\|F(Y_{00})-\epsilon\|_F^2}{\|\epsilon\|_F^2}. \tag{9}
$$

$E_U$ and $D_S$ correspond to $e_U$ and $e_S$ in the earlier manuscript. We report detection probability $P_D$ together with the measured fraction of jammed target-absent frames containing at least one false alarm. SJRIF denotes improvement in signal-to-jamming ratio, calculated in decibels per record before aggregation.

## 3 Architecture and training of ReCoVP-Hybrid

### 3.1 Regularized variable projection

The network processes each pulse as a complex vector of length $N$. It normalizes by RMS scale and forms phase-invariant features from local energy, LFM correlation magnitude and adjacent-sample phase change

<a id="E010"></a>

$$
r=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad
x_n=\frac{y_n}{r},\qquad
\phi_n=[\,|x_n|,\ a_n,\ \operatorname{Re}\ell_n,\ \operatorname{Im}\ell_n\,]^\top,\quad
\ell_n=x_nx_{n-1}^{*}. \tag{10}
$$

Here $a_n$ is the correlation magnitude between the observation and the known LFM template. Local matched-filter peaks provide candidate delays, and a network estimates a local window $m_k$ for each candidate. Let $t_k$ be the corresponding delayed LFM template. With $K=16$, the normalized windowed atoms form

<a id="E011"></a>

$$
b_k=\frac{m_k\odot t_k}{\|m_k\odot t_k\|_2+10^{-12}},\qquad
B=[b_1,\ldots,b_K]\in\mathbb C^{N\times K}. \tag{11}
$$

Candidate evidence controls a positive-definite regularization matrix $\Lambda$. The complex coefficients are then obtained analytically

<a id="E012"></a>

$$
\widehat c=\arg\min_{c\in\mathbb C^K}
\left(\|x-Bc\|_2^2+c^H\Lambda c\right)
=(B^HB+\Lambda)^{-1}B^Hx. \tag{12}
$$

The structured jammer estimate and preliminary restoration are

<a id="E013"></a>

$$
\widehat j_1=rB\widehat c,\qquad \widehat u_1=y-\widehat j_1
=(I-H_B)y,\qquad
H_B=B(B^HB+\Lambda)^{-1}B^H. \tag{13}
$$

![Fig. 2 Structured estimation, complex residual refinement and the restored output in ReCoVP-Hybrid.](figures/Fig2.png)

Positive regularization makes the coefficient subproblem uniquely solvable. For fixed $B$ and $\Lambda$, $H_B$ is a Hermitian positive-semidefinite contraction whose range lies in the dictionary span. Because delays and windows depend on the observation, this fixed-representation property does not establish global contraction between different inputs.

### 3.2 Complex-valued residual refinement

The second stage reads both the preliminary restoration and the component removed by the first stage. Bias-free complex convolutions and phase-invariant real gates generate a correction proposal, while a pulse-level gate $\alpha\in(0,1)$ controls its magnitude

<a id="E014"></a>

$$
\delta_2=r\alpha\,\widetilde\delta_\theta(\widehat u_1/r,\widehat j_1/r),\qquad
\widehat u=\widehat u_1-\delta_2. \tag{14}
$$

For a single pulse, write the noisy reference as $u$, the jammer as $j$, and the observation as $y=u+j$. With the first-stage representation fixed, its restoration error satisfies

<a id="E015"></a>

$$
\widehat u_1-u=(I-H_B)j-H_Bu. \tag{15}
$$

The first term is jammer left by shrinkage and dictionary mismatch. The second is desired target or noise removed by the initial estimate. Whether refinement lowers total error depends on the inner product between its proposal and the initial error

<a id="E016"></a>

$$
\|\widehat u-u\|_2^2-\|\widehat u_1-u\|_2^2
=\|\delta_2\|_2^2-2\operatorname{Re}\langle\widehat u_1-u,\delta_2\rangle. \tag{16}
$$

The presence of a residual network therefore does not guarantee a lower error. Amplitude normalization, phase-invariant candidate features, bias-free complex convolutions and real-valued gates support complex-scaling equivariance

<a id="E017"></a>

$$
F(cY)=cF(Y),\qquad c\in\mathbb C, \tag{17}
$$

under the model's deterministic candidate and tie-breaking rules.

### 3.3 Four-state joint objective

Let $C(Y)=Y-F(Y)$ be the estimated jammer, $J^\star_{ab}=bJ$ its supervision target, and $\mathcal H$ the known LFM pulse-compression operator. The four-state waveform and pulse-compression losses are

<a id="E018"></a>

$$
\mathcal L_{\mathrm{wav}}(C)=
\left\langle\frac{\|C(Y_{ab})-J^\star_{ab}\|_F^2}{\max(\|U_a\|_F^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=
\left\langle\frac{\|\mathcal H[C(Y_{ab})-J^\star_{ab}]\|_F^2}{\max(\|\mathcal H U_a\|_F^2,10^{-12})}\right\rangle. \tag{18}
$$

The target-increment term constrains the change in the estimated correction before and after the target is added to the shared background

<a id="E019"></a>

$$
\mathcal L_{\mathrm{tar}}(C)=
\left\langle\frac{\|C(Y_{11})-C(Y_{01})\|_F^2}{\max(\|S\|_F^2,10^{-12})}\right\rangle. \tag{19}
$$

The residual-tail term penalizes only the eight largest target-free residual peaks that exceed the reference level $q_0$ after pulse compression and a $P$-point slow-time FFT. Here $q_0=10\log_{10}\gamma$, $\gamma=N_r(p_0^{-1/N_r}-1)$, $N_r=436$ and $p_0=10^{-6}$.

<a id="E020"></a>

$$
\mathcal L_{\mathrm{tail}}(C)=
\frac{1}{q_0}\left\langle
\left[3\log\{1+\exp((q_l-q_0)/3)\}-3\log2\right]_+
\right\rangle_{l=1,\ldots,8}. \tag{20}
$$

The terms use fixed weights. Both the final and intermediate outputs receive supervision

<a id="E021"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=
\mathcal L_{\mathrm{wav}}+0.1\mathcal L_{\mathrm{pc}}
+\mathcal L_{\mathrm{tar}}+0.05\mathcal L_{\mathrm{tail}},\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})
+0.25\mathcal L_{\mathrm{stage}}(C_1). \tag{21}
$$

The reported models use the complete epoch-256 checkpoint. Stage differences are read from intermediate and final outputs of the same trained instance, whereas structural ablations are evaluated after separate retraining.
