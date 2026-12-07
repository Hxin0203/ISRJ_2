# Selective Waveform Restoration for Interrupted-Sampling Repeater Jamming via Regularized Variable Projection and Complex-Valued Equivariant Refinement

Xin Huang<sup>1</sup>, Houhong Xiang<sup>1,*</sup>, Bilei Zhou<sup>2</sup>, Xiaolu Zeng<sup>3</sup>

<sup>1</sup> School of Computer Science and Information Engineering, Hefei University of Technology, Hefei 230601, China. <sup>2</sup> Air Force Early Warning Academy, Wuhan 430019, China. <sup>3</sup> School of Information and Electronics, Beijing Institute of Technology, Beijing 100081, China.

Correspondence: Houhong Xiang (hhxiang@hfut.edu.cn). Author order and details await confirmation prior to submission.

## Abstract

Deep-learning suppressors for interrupted-sampling repeater jamming (ISRJ) mostly supervise against noise-free targets or replace the full receive window, coupling cancellation with denoising. Because replayed slices mimic true chirp echoes, this risks distorting overlapping weak targets and altering background statistics needed by constant false-alarm rate (CFAR) detectors. We cast pre-compression mitigation as selective restoration referenced to the interference-free observation sharing the same noise realization, leaving integration and detection to standard downstream processing. Our lightweight two-stage complex network, ReCoVP-Hybrid, first builds an adaptive windowed-delay dictionary from the known transmit template and phase-invariant features, then computes jamming coefficients in closed form via evidence-gated variable projection over a robust noise floor. Unlike black-box convolutions or fixed-step unrolling, this confines primary cancellation to an inspectable subspace and curbs peak-selection bias, backed by strict contraction, a samplewise energy bound, and error identities. A bias-free complex residual second stage jointly processes the preliminary restoration and removed component using phase-invariant magnitude gates and a pulse-level scalar gate, correcting out-of-span residuals with global complex-scaling equivariance. Four-state shared-background pairing separates target distortion orthogonally into gain bias and shape error under joint supervision. Simulations show sharp shape-error reduction, lower false alarms than parameter-matched CNNs, higher calibrated detection, and CFAR compatibility with far fewer parameters and higher batched throughput than noise-free-supervised networks.

**Keywords:** Interrupted-sampling repeater jamming; Selective waveform restoration; Regularized variable projection; Evidence gating; Complex-valued equivariant network; Target fidelity

## 1 Introduction

Digital radio-frequency memory (DRFM) jammers intercept and coherently replay pulse slices within the same pulse duration, making interrupted-sampling repeater jamming (ISRJ) a severe threat to coherent pulse-compression radars [1,2]. Under direct, repetitive, or cyclic schedules, replayed slices preserve the linear frequency-modulated (LFM) local chirp and collapse after matched filtering into deceptive false-target clusters that mask echoes and elevate false alarms [1,2]. In pre-compression complex in-phase/quadrature (I/Q) baseband, weak targets often overlap strong jamming at unknown delays, so indiscriminate cancellation harms target amplitude and phase.

Transmitter agility (such as random pulse repetition intervals and intra-pulse frequency hopping) disrupts jamming coherence [3] but requires hardware changes unavailable on fixed-waveform radars. Receiver-side classical schemes include time–frequency bandpass filtering (Max-TF) [4,5], Gaussian mixture modeling with sparse recovery (GMM-OMP) [6], and adaptive waveform matched filtering [7]; under low signal-to-noise ratio (SNR), high jamming power, or narrow slices, resolution trade-offs and model mismatch leave strong residual peaks or attenuate echoes [4,6]. Recent deep models span data-driven architectures (multistage multidomain networks [8], multi-residual encoder–decoders [9], complex Transformers [10], and CVED-Net [11]) and model-driven designs embedding physical priors, including complex unrolling in CV-FISTA-Net [12] and wideband MCA-ADMM-Net [13], cascaded temporal classification with sparse recovery [14], and structure-informed high-resolution range profile (HRRP) filtering [15]. Yet three open gaps persist in pre-compression complex restoration:

1. **Jamming cancellation coupled with denoising.** Supervising against noise-free targets or overwriting the full window [6,9,11] alters unjammed receiver noise alongside interference, distorting weak echoes and shifting CFAR tail statistics under fixed nominal thresholds.
2. **Physical interpretability versus selection bias and closed-form efficiency.** Pure convolutional networks omit explicit transmit-template constraints and exhibit high residual false alarms under tight parameter budgets; unrolled networks approximate sparse solvers with fixed iteration depth [12,13]. Conversely, unregularized projection onto observed correlation peaks suffers extreme-value selection bias on pure noise, treating random spikes as jamming.
3. **Coupled metrics and unaligned operating points.** Aggregate error and peak contrast cannot separate cleaner suppression from weak-target attenuation at low SNR, while nominal detection alone hides realized frame false-alarm (FA) drift.

We address these gaps with **ReCoVP-Hybrid**, restricting front-end processing to selective additive jamming cancellation relative to the same-noise interference-free reference, and uniting variable projection [16,17] with equivariant complex refinement. Our contributions are threefold:

1. **Same-noise selective formulation and orthogonal target-increment metrics.** We link the same-noise reference to selective subtraction under unweighted squared error (distinguished from weighted multi-term training). Shared-background four-state pairings yield an exact aggregate-to-target residual identity, split target-increment distortion orthogonally into common gain bias and shape error, and drive a four-term joint loss over waveform, pulse-compression, target-increment, and range–Doppler tail domains.
2. **Evidence-gated variable projection with adaptive bounds (Stage 1).** Using the known LFM template and phase-invariant real features, Stage 1 builds an adaptive windowed-delay dictionary, sets positive per-atom penalties from matched energy over a robust noise floor, and solves complex coefficients in one closed-form step [16,17]. We establish fixed-representation strict contraction, a samplewise energy bound requiring no independence between dictionary and input, and complementary error identities exposing shrinkage, out-of-span residuals, and operator switching.
3. **Dual-input complex-equivariant refinement and progressive validation (Stage 2).** Conditioning jointly on the preliminary restoration and removed component, Stage 2 combines bias-free complex convolutions, phase-invariant magnitude gates, and a pulse-level scalar gate for exact global complex-scaling equivariance. Because both stages share one model instance, error transfer is directly observable across mechanism checks, stratified grids, slice-width scans, nominal versus independent threshold calibration, matched-budget ablations, and same-GPU latency profiling.

Section 2 states the signal model and four-state metrics, Section 3 presents ReCoVP-Hybrid and its analytical bounds, Section 4 collects all concrete parameters and experimental evidence, and Section 5 concludes with trade-offs and limitations.

## 2 Signal model and selective restoration problem

We formulate a symbolic multi-pulse ISRJ model, the same-noise selective target, and four-state fidelity metrics. All concrete radar, dataset, and numerical settings are listed in Section 4.1.

### 2.1 Multi-pulse target echo and ISRJ signal model

Consider a radar transmitting an LFM pulse of duration $T_p$, bandwidth $B$, chirp slope $\mu=B/T_p$, and amplitude $A_t>0$:

<a id="E001"></a>

$$
x(t)=A_t\,\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp\!\left[j\pi\mu\left(t-\frac{T_p}{2}\right)^2\right], \tag{1}
$$

where half-open $\operatorname{rect}(u)=1$ for $0\le u<1$ ($0$ otherwise) avoids slice boundary overlap. From the intercepted copy $v(t)=x(t-\tau_j)e^{j\phi_j}$ (delay $\tau_j$, phase $\phi_j$), a DRFM jammer takes $N_s$ slices of width $T_w$ at period $T_s$ ($0<T_w<T_s$, duty cycle $D_s=T_w/T_s$). With gate $w_{n_s}(t)\triangleq\operatorname{rect}\!\big((t-\tau_j-n_sT_s)/T_w\big)$, the sliced signal and repetitive repeater jamming (ISRRJ) read [1,6]

<a id="E002"></a>

$$
x_s(t)=\sum_{n_s=0}^{N_s-1}w_{n_s}(t)\,v(t),\qquad
j_{\mathrm{RRJ}}(t)=A_j\,e^{j2\pi\nu_j t}\sum_{m=1}^{M}x_s(t-d_m), \tag{2}
$$

where $A_j$ is repeater amplitude, $\nu_j$ is frequency offset, $M\ge 1$ is repetitions per slice, and $d_m=T_w+\tau_f+(m-1)(T_w+T_g)$ (processing delay $\tau_f$, guard gap $T_g$). Direct replay (ISDRJ) sets $M=1$. Cyclic replay (ISCRJ) retransmits stored slices $n_s-r$ ($r=0,\dots,\min(n_s,M-1)$) newest-first after slice $n_s$, delayed relative to their own sampling start by $d_{n_s,r}=T_w+\tau_f+r(T_s+T_w+T_g)$. All three regimes unify in pulse $p$ as

<a id="E003"></a>

$$
j_p(t)=\sum_{\ell}\sum_{r\in\mathcal R_{p\ell}}\beta_{p\ell r}\,w_{p\ell}(t-d_{p\ell r})\,x(t-d_{p\ell r}-\tau_{j,p})\,e^{j2\pi\nu_{p\ell r}t}, \tag{3}
$$

where schedule-dependent $(\mathcal R_{p\ell},d_{p\ell r})$, complex gain $\beta_{p\ell r}$, and frequency offset $\nu_{p\ell r}$ show that every ISRJ mode is a linear superposition of windowed, delayed, frequency-shifted transmit templates (Fig. 1).

![Fig. 1](figures/Fig1_isrj_timing.png)

**Fig. 1.** Equal-slot timing schematic of ISDRJ, ISRRJ, and ISCRJ ($T_s=4T_w$, $\tau_f=T_g=0$). Slices $S_1,S_2,S_3$ (distinct from target matrix $\mathbf S$) replay newest-first under ISCRJ.

Expanding the periodic sampling train $p_\infty(t)=\sum_{n_s=-\infty}^{\infty}\operatorname{rect}\!\big((t-n_sT_s)/T_w\big)=\sum_{k=-\infty}^{\infty}H_k e^{j2\pi k t/T_s}$ gives harmonic weights $H_k=D_s\operatorname{sinc}(kD_s)e^{-j\pi kD_s}$, where $\operatorname{sinc}(u)=\sin(\pi u)/(\pi u)$ ($\operatorname{sinc}(0)=1$). LFM range–Doppler coupling maps each harmonic $k/T_s$ to a matched-filter delay shift $\Delta\tau_k=-k/(\mu T_s)$ (plus $-\nu/\mu$ from offset $\nu$). In ISRRJ, $k=0$ creates main false targets spaced by $c(T_w+T_g)/2$ and $k\ne 0$ harmonics spaced by $c/(2|\mu|T_s)$, with light speed $c$ [1,2]. Because spectral terms add coherently in phase, equal-energy residuals can form distinct range peaks. Suppressing jamming before pulse compression keeps temporal support compact and directly uses the known transmit template.

Over a coherent processing interval (CPI) of $P$ pulses (interval $T_r$), a single narrowband moving target (speed $\ll c$, negligible range migration) with amplitude $a_0$, delay $\tau_q$, and Doppler $f_d$ yields complex baseband pulse $p$:

<a id="E004"></a>

$$
y_p(t)=\underbrace{a_0\,x(t-\tau_q)e^{j2\pi f_d(pT_r+t)}}_{s_p(t)}+j_p(t)+e_p(t),\qquad p=0,\dots,P-1, \tag{4}
$$

with complex Gaussian noise $e_p(t)$. Jamming parameters may vary per pulse (including partial-CPI jamming); pulse-by-pulse restoration assumes neither inter-pulse coherence nor incoherence, and mode labels serve only stratified evaluation.

### 2.2 Same-noise reference and selective restoration

Sampling at rate $f_s$ on $t_n=n/f_s$ ($n=0,\dots,N-1$, discrete template length $N_p<N$) and stacking rows defines the discrete observation and **same-noise interference-free reference** $\mathbf U$:

<a id="E005"></a>

$$
\mathbf Y=\mathbf S+\mathbf J+\mathbf E=\mathbf U+\mathbf J\in\mathbb C^{P\times N},\qquad
\mathbf U\triangleq\mathbf S+\mathbf E,\qquad
F_\theta(\mathbf y)-\mathbf u=\mathbf j-C_\theta(\mathbf y), \tag{5}
$$

with i.i.d. $E_{p,n}\sim\mathcal{CN}(0,\sigma_e^2)$, single-pulse vectors $\mathbf y,\mathbf s,\mathbf j,\boldsymbol\epsilon,\mathbf u\in\mathbb C^N$, restorer $F_\theta:\mathbb C^N\to\mathbb C^N$, and subtraction $C_\theta(\mathbf y)\triangleq\mathbf y-F_\theta(\mathbf y)$. Under unweighted squared-error risk $\mathbb E[\|\widehat{\mathbf U}-\mathbf U\|_F^2]$ with finite second moments, the conditional mean gives $\mathbb E[\mathbf U\mid\mathbf Y]=\mathbf Y-\mathbb E[\mathbf J\mid\mathbf Y]$ (selective subtraction), whereas both a noise-free target $\mathbf S$ and an independent-noise reference $\mathbf S+\mathbf E'$ ($\mathbf E'$ zero-mean, independent of $\mathbf Y$) collapse to $\mathbb E[\mathbf S\mid\mathbf Y]$, forcing full-window denoising and implicit target detection. Because actual training uses sample-dependent normalization and auxiliary losses (Section 3.4), (5) specifies the unweighted ideal target rather than guaranteeing exact conditional-mean attainment or strictly unaltered noise statistics. Partitioning indices into disjoint unjammed $\Omega_{\mathrm{clean}}=\{(p,n):J_{p,n}=0\}$ and jammed $\Omega_{\mathrm{jam}}=\{(p,n):J_{p,n}\ne 0\}$ sets splits squared error orthogonally as $\|\widehat{\mathbf U}-\mathbf U\|_F^2=\sum_{\Omega_{\mathrm{clean}}}|C_\theta(\mathbf Y)_{p,n}|^2+\sum_{\Omega_{\mathrm{jam}}}|J_{p,n}-C_\theta(\mathbf Y)_{p,n}|^2$: the ideal correction $\mathbf J$ vanishes on $\Omega_{\mathrm{clean}}$, preserving realized receiver noise for downstream processing.

### 2.3 Shared-background four-state decomposition and metrics

At low SNR and high jamming-to-signal ratio (JSR), aggregate error $\|\widehat{\mathbf U}-\mathbf U\|_F^2$ is dominated by noise and residual jamming, masking weak overlapping targets. Because DRFM replays the transmit pulse rather than target scatter, fixing $(\mathbf S,\mathbf J,\mathbf E)$ per physical parent creates four paired offline states ($a,b\in\{0,1\}$ denote target and jamming presence):

<a id="E006"></a>

$$
\mathbf Y_{ab}=a\mathbf S+b\mathbf J+\mathbf E,\qquad
\mathbf U_{ab}=a\mathbf S+\mathbf E,\qquad
(a,b)\in\{0,1\}^2. \tag{6}
$$

Single-pulse instances are $\mathbf y_{00}=\boldsymbol\epsilon$, $\mathbf y_{10}=\mathbf s+\boldsymbol\epsilon$, $\mathbf y_{01}=\mathbf j+\boldsymbol\epsilon$, and $\mathbf y_{11}=\mathbf s+\mathbf j+\boldsymbol\epsilon$. Online inference still processes one pulse at a time, running $F_\theta$ separately on $\mathbf Y_{11}$ and $\mathbf Y_{01}$.

Setting $\widehat{\mathbf U}_{ab}=F_\theta(\mathbf Y_{ab})$, define the **target output increment** $\mathbf D\triangleq\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01}$ (pulse-level $\mathbf d\triangleq F_\theta(\mathbf y_{11})-F_\theta(\mathbf y_{01})$), residuals $\mathbf E_{01}\triangleq\widehat{\mathbf U}_{01}-\mathbf E$ and $\mathbf E_{11}\triangleq\widehat{\mathbf U}_{11}-\mathbf U_{11}$, and inner product $\langle\mathbf U_1,\mathbf U_2\rangle\triangleq\operatorname{tr}(\mathbf U_1^H\mathbf U_2)$ (conjugate-linear in slot 1). Since $\mathbf E_{11}=\mathbf E_{01}+(\mathbf D-\mathbf S)$ and $\boldsymbol\eta\triangleq\mathbf d-\mathbf s=-[C_\theta(\mathbf y_{11})-C_\theta(\mathbf y_{01})]$,

<a id="E007"></a>

$$
\boldsymbol\eta=\mathbf d-\mathbf s=\mathbf e_{11}-\mathbf e_{01},\qquad
\|\mathbf E_{11}\|_F^2=\|\mathbf E_{01}\|_F^2+\|\mathbf D-\mathbf S\|_F^2+2\operatorname{Re}\langle\mathbf E_{01},\mathbf D-\mathbf S\rangle. \tag{7}
$$

Because $2\operatorname{Re}\langle\mathbf E_{01},\mathbf D-\mathbf S\rangle$ can be negative, small $\|\mathbf E_{11}\|_F^2$ does not guarantee small $\|\mathbf D-\mathbf S\|_F^2$. Projecting $\mathbf D$ onto any nonzero $\mathbf S$ with common complex gain $g\triangleq\langle\mathbf S,\mathbf D\rangle/\|\mathbf S\|_F^2=r_g e^{j\vartheta}$ ($r_g=|g|\ge 0$) and orthogonal residual $\mathbf Q\triangleq\mathbf D-g\mathbf S$ ($\langle\mathbf S,\mathbf Q\rangle=0$) decomposes normalized **target-increment distortion** $D_S$ exactly:

<a id="E008"></a>

$$
D_S\triangleq\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2}
=\underbrace{|g-1|^2}_{\text{common gain error}}+\underbrace{\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2}}_{\text{orthogonal shape error}},\qquad
|g-1|^2=(r_g-1)^2+2r_g(1-\cos\vartheta). \tag{8}
$$

The gain term splits into amplitude scaling $(r_g-1)^2$ and phase shift $2r_g(1-\cos\vartheta)$ (continuous at $g=0$), while $\|\mathbf Q\|_F^2/\|\mathbf S\|_F^2$ captures local distortion unexplainable by any single scalar; these components can move in opposite directions under refinement. Whole-waveform error $E_U$, pooled clean modification $E_0$, and pure-noise relative modification $E_\epsilon$ use numerical floor $\varepsilon_0>0$:

<a id="E009"></a>

$$
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\max(\|\mathbf U\|_F^2,\varepsilon_0)},\qquad
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2}{\max(\|\mathbf E\|_F^2+\|\mathbf U\|_F^2,\varepsilon_0)},\qquad
E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\max(\|\mathbf E\|_F^2,\varepsilon_0)}. \tag{9}
$$

After matched filtering each pulse with the $N_p$-sample template over valid lags $0\le k\le N-N_p$, let $P_{\mathbf V}[k]$ be the $P$-pulse mean range power and $k_\star$ the target-only peak. Following [18], the signal-to-jamming ratio improvement factor (SJRIF) is

<a id="E010"></a>

$$
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat{\mathbf U}_{11}}[k_\star]}{\max_{k\ne k_\star}P_{\widehat{\mathbf U}_{11}}[k]}-10\log_{10}\frac{P_{\mathbf Y_{11}}[k_\star]}{\max_{k\ne k_\star}P_{\mathbf Y_{11}}[k]}. \tag{10}
$$

Under oversampling ($\rho_{\mathrm{os}}=f_s/B>1$), main-lobe shoulders adjacent to $k_\star$ carry strong energy, so SJRIF reflects net peak-to-strongest-off-target contrast gain rather than canceled jamming energy alone.

## 3 Proposed ReCoVP-Hybrid methodology

We specify ReCoVP-Hybrid in purely symbolic form; concrete network widths, atom counts, regularization constants, loss weights, and training schedules appear in Section 4.1 (Table 2).

### 3.1 Two-stage framework and symmetry division

Exploiting (3), ReCoVP-Hybrid decomposes selective subtraction (5) into **structured variable projection** ($\mathcal S_1$) and **complex-valued equivariant residual refinement** ($\mathcal S_2$), avoiding both unconstrained black-box overwriting and fixed-step iterative truncation [12,13] (Fig. 2):

<a id="E011"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\qquad
\widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\qquad
\widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2, \tag{11}
$$

with total correction $C_\theta(\mathbf y)=\widehat{\mathbf j}_1+\boldsymbol\delta_2$. Stage 1 builds an observation-adaptive windowed-delay LFM dictionary and computes complex jamming coefficients in closed form inside an inspectable subspace. Stage 2 acts outside that span, ingesting both the preliminary restoration $\widehat{\mathbf u}_1$ and removed estimate $\widehat{\mathbf j}_1$ to suppress residuals from missed slices, unmodeled frequency offsets, and ridge shrinkage. Inference takes only the raw pulse and known transmit template.

Real and complex branches follow a strict symmetry division: phase-invariant decisions (peak picking, delay shifts, window supports, penalties, and gates) use only real invariant features, while phase-coherent operations (atom synthesis, linear solving, and residual reconstruction) stay in bias-free complex arithmetic.

![Fig. 2](figures/Fig2_overview_en.png)

**Fig. 2.** Two-stage ReCoVP-Hybrid architecture. Stage 1 produces $\widehat{\mathbf u}_1$ and $\widehat{\mathbf j}_1$ via evidence-gated variable projection; Stage 2 jointly processes $(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1)$ to estimate out-of-span residual $\boldsymbol\delta_2$ and output $\widehat{\mathbf u}$. Top traces show single-pulse in-phase waveforms (shared window and scale); the lower-left inset shows template $\mathbf p$. *Note*: In the original vector graphic, $T$ denotes pulse length $N$ (column count per Table 2), and embedded label "4 levels, Fig. 2" is an earlier cross-figure reference matching the four-level complex U-Net in Section 3.3.

### 3.2 Stage 1: Adaptive local dictionary and evidence-gated variable projection

Each nonzero pulse $\mathbf y$ is normalized by its root-mean-square (RMS) level ($r=1,\mathbf x=\mathbf 0$ if $\mathbf y=\mathbf 0$), processed in normalized coordinates, and rescaled by $r(\mathbf y)$ at output:

<a id="E012"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad \mathbf x=\frac{\mathbf y}{r(\mathbf y)}. \tag{12}
$$

With unit-energy template $\widetilde{\mathbf p}$ and matched correlation magnitude $\mathbf a=|\mathbf x\star\widetilde{\mathbf p}|$, four algebraically defined phase-invariant channels feed a multiscale real 1D U-Net [19] (group normalization [20], ReLU) to extract shared features $\mathbf h\in\mathbb R^{C_s\times N}$:

<a id="E013"></a>

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad \ell_n=x_nx_{n-1}^{*}\ \ (\ell_0=0). \tag{13}
$$

These encode slice edges, template correlation, and instantaneous frequency; any global phase factor $e^{j\varphi}$ cancels identically.

**Adaptive windowed dictionary.** Local max-pooling over interior indices of $\mathbf a$ picks the top $K$ peaks separated by at least $\Delta_{\min}$ samples as integer indices $n_k$ (shortfalls filled by descending magnitude, smaller index breaking ties). Per candidate, local/global features, normalized index, and peak height form descriptor $\widetilde{\mathbf h}_k$. A lightweight MLP $f_\tau$ predicts a bounded sub-sample shift absorbing fractional delays and mild frequency-offset drift while preventing peak hopping:

<a id="E014"></a>

$$
\tau_k=n_k+\Delta_\tau\tanh\big(f_\tau(\widetilde{\mathbf h}_k)\big). \tag{14}
$$

Zero-padded linear phase shifting of the template spectrum $\widetilde{\mathbf P}$ on the $N_{\mathrm{fft}}$-point DFT frequency grid $\mathbf f$ (cycles/sample), inverse FFT, and truncation $\mathcal T_N$ synthesize each candidate template:

<a id="E015"></a>

$$
\mathbf t_k=\mathcal T_N\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\!\Big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\Big]. \tag{15}
$$

Conjugate dechirping $\mathbf x\odot\mathbf t_k^*$ through $S_w$ moving-average scales yields $3S_w$ candidate channels (magnitude plus real/imaginary lag products per scale): matched slices stay smooth with near-zero lag phase, while unmatched segments average down. Concatenated with $\mathbf h$, these drive a shared window head (pointwise conv, sigmoid, local smoothing, peak normalization with floor $\epsilon_m>0$) giving $\mathbf m_k\in[0,1]^N$, column-normalized ($\varepsilon_b>0$) into dictionary $\mathbf B$:

<a id="E016"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+\varepsilon_b},\qquad
\mathbf B=[\mathbf b_1,\dots,\mathbf b_K]\in\mathbb C^{N\times K}. \tag{16}
$$

Atoms need not map one-to-one onto physical slices, though when ultra-narrow slice counts exceed $K$, uncovered energy shifts to $\mathbf j_\perp$ in (20).

**Evidence-gated variable projection.** Unregularized projection onto $\mathbf B$ invites ill-conditioning of $\mathbf G=\mathbf B^H\mathbf B$ and **adaptive peak-selection bias**. We estimate noise variance $\widehat\sigma^2$ via $I_{\mathrm{rob}}$ inverse-distance-weighted center iterations on $\mathbf x$, dividing median squared distance by $\ln 2$ (exact median factor for circular complex Gaussian $|\cdot|^2$). From evidence ratio $\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$ and learned offset $v_k$, positive diagonal penalties are

<a id="E017"></a>

$$
z_k=v_k+\kappa_r\big[\ln(1+\rho_0)-\ln(1+\rho_k)\big],\qquad
\lambda_k=\lambda_0+\exp\!\big\{z_{\max}\tanh(z_k/z_{\max})\big\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_K), \tag{17}
$$

with slope $\kappa_r>0$, pivot $\rho_0>0$, cap $z_{\max}>0$, and floor $\lambda_0>0$. At $v_k=0$, zero evidence ($\rho_k=0$) yields heavy default shrinkage, $\rho_k=\rho_0$ gives $\lambda_k=\lambda_0+1$, and $\rho_k\gg\rho_0$ rapidly relaxes penalty. Since $\boldsymbol\Lambda\succ 0$, conditional complex ridge regression admits a unique closed-form variable-projection solution [16,17]:

<a id="E018"></a>

$$
\widehat{\mathbf c}=\arg\min_{\mathbf c\in\mathbb C^K}\!\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2+\mathbf c^H\boldsymbol\Lambda\mathbf c\right)=(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\qquad
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\quad \mathbf P\triangleq\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H. \tag{18}
$$

We solve the system directly in double-precision complex arithmetic without explicit inversion, backpropagating exact gradients through the solve so parameters focus strictly on nonlinear support estimation rather than iterative unrolling [12,13].

**Analytical guarantees.** Setting $\lambda_{\min}=\min_k\lambda_k>0$, Stage 1 obeys three properties. First, for *strict contraction under fixed representation*, write $\mathbf A=\mathbf B\boldsymbol\Lambda^{-1/2}$ with singular values $\gamma_k>0$. Then $\mathbf P=\mathbf A(\mathbf A^H\mathbf A+\mathbf I_K)^{-1}\mathbf A^H\succeq 0$ has nonzero eigenvalues $\gamma_k^2/(1+\gamma_k^2)\in(0,1)$, so $\mathbf P$ is strictly contractive and $\mathbf I_N-\mathbf P$ nonexpansive. For white noise independent of $(\mathbf B,\boldsymbol\Lambda)$, conditional expected correction ratio obeys $\operatorname{tr}(\mathbf P^2)/N<K/N$, whereas picking the top $K$ of independent exponential energies scales near $K[1+\ln(N/K)]/N$ (an order-of-magnitude reference since actual peaks correlate).

Second, for a *samplewise energy bound on an adaptive dictionary*, without any independence assumption, $\|\mathbf b_k\|_2<1$ yields $\|\mathbf G\|_2\le\operatorname{tr}\mathbf G\le K$ and $\|(\mathbf G+\boldsymbol\Lambda)^{-1}\|_2\le 1/\lambda_{\min}$. With $\|\mathbf B^H\mathbf x\|_2^2=\widehat\sigma^2\sum_k\rho_k$ and $\|\mathbf y\|_2^2=r^2N$:

<a id="E019"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19}
$$

High $\lambda_{\min}$ and small $\rho_k$ thus clamp noise-only modification tightly. Third, decomposing $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$ ($\mathbf B^H\mathbf j_\perp=\mathbf 0$) and writing $\mathbf P_0=\mathbf P(\mathbf y_{01})$, $\mathbf P_1=\mathbf P(\mathbf y_{11})$ gives the *complementary error identities*:

<a id="E020"></a>

$$
\widehat{\mathbf u}_1-\mathbf u=\underbrace{\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\mathbf c^\star}_{\text{shrinkage bias}}+\underbrace{\mathbf j_\perp}_{\text{representation residual}}-\underbrace{\mathbf P(\mathbf s+\boldsymbol\epsilon)}_{\text{target and noise leakage}},\qquad
\boldsymbol\eta_1=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}. \tag{20}
$$

The first identity motivates Stage 2 (shrinkage and $\mathbf j_\perp$ lie outside Stage 1's pure correction); the second exposes adaptive operator switching $-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}$ alongside direct target attenuation $-\mathbf P_1\mathbf s$, requiring separate evaluation on $\mathbf y_{11},\mathbf y_{01}$ and paired target supervision.

### 3.3 Stage 2: Dual-input complex-equivariant residual refinement

Stage 2 receives two normalized complex channels $(\mathbf r_1,\mathbf j_1)=(\widehat{\mathbf u}_1/r,\widehat{\mathbf j}_1/r)$ (what remains and what Stage 1 removed), helping isolate jammer-linked coherent residuals from standalone targets. Its backbone is a multiscale bias-free complex residual U-Net [19,21] with average pooling, separate real/imaginary linear upsampling, and stacked multi-dilation bottleneck blocks covering cross-slice correlations.

To preserve commutation with global phase rotation $e^{j\varphi}$, all complex convolutions are bias-free and nonlinearity lives exclusively in a real phase-invariant multiplicative magnitude gate $\mathbf g$:

<a id="E021"></a>

$$
\mathbf W*\mathbf z=(\mathbf W_R*\mathbf z_R-\mathbf W_I*\mathbf z_I)+j(\mathbf W_R*\mathbf z_I+\mathbf W_I*\mathbf z_R),\qquad
\mathbf z^+=\mathbf g\odot\mathbf v,\quad \mathbf g=\operatorname{sigmoid}\!\Big(\operatorname{SiLU}\big(\mathcal K[\ln(|\mathbf v|_\varepsilon+\varepsilon_l),\,\boldsymbol\psi]\big)\Big), \tag{21}
$$

where $\mathbf W=\mathbf W_R+j\mathbf W_I$, $\mathbf v=\mathbf W*\mathbf z$, $|v|_\varepsilon=\sqrt{|v|^2+\varepsilon_v}$ ($\varepsilon_v,\varepsilon_l>0$), and $\mathcal K$ is a real convolution. The six invariant channels $\boldsymbol\psi$ hold log magnitudes of $\mathbf r_1$ and $\mathbf j_1$, real/imaginary lag products of $\mathbf r_1$, and real/imaginary cross products $\mathbf r_1\odot\mathbf j_1^*$ (average-pooled across scales), so $\mathbf g$ adjusts magnitude without distorting phase.

Since $\operatorname{SiLU}(u)=u/(1+e^{-u})$ has global minimum $\approx -0.27846$, layerwise gates obey $\mathbf g\in[0.4308,1)$ (exact lower bound $\approx 0.43083$) and **cannot silence Stage 2 on clean pulses alone**. We therefore multiply the decoder proposal $\widetilde{\boldsymbol\delta}$ by a pulse-level scalar gate $\alpha$ fed by invariant summary $\widetilde{\mathbf h}_\alpha$ (per-channel mean, SD, and upper quantile of $\boldsymbol\psi$, plus Stage 1 energy ratio $\|\widehat{\mathbf j}_1\|_2^2/\|\mathbf y\|_2^2$ and pulse-compression PAPR of $\widehat{\mathbf u}_1$):

<a id="E022"></a>

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\widetilde{\mathbf h}_\alpha)\big)\in(0,1),\qquad
\boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta},\qquad
F_\theta(c\,\mathbf y)=c\,F_\theta(\mathbf y)\quad (\forall\, c\in\mathbb C\setminus\{0\}). \tag{22}
$$

**Equivariance and boundaries.** Scaling $\mathbf y$ by $c=|c|e^{j\varphi}$ divides out $|c|$ in (12); $\boldsymbol\phi_n,\boldsymbol\psi,\widehat\sigma^2,\mathbf B,\boldsymbol\Lambda,\mathbf g,\alpha$ remain invariant while (18), (21), pooling, and upsampling commute with $e^{j\varphi}$. Multiplying back by $|c|r$ establishes exact global complex-scaling equivariance (22) under homogeneous normalization, exact arithmetic, and consistent tie-breaking, avoiding parameter waste on arbitrary initial phases or gains. Two boundaries remain: Stage 2 exits $\operatorname{span}(\mathbf B)$, so (19) bounds only Stage 1; and strong positive-SNR targets also match $\widetilde{\mathbf p}$, so matched evidence alone cannot ensure clean-target transparency.

### 3.4 Four-state joint supervision and complexity

On paired states (6), let $\mathbf j^\star_{ab}=b\,\mathbf j$ and $\mathbf u_{ab}=a\mathbf s+\boldsymbol\epsilon$. Each stage's correction $C$ receives four losses (floor $\varepsilon_L>0$, matched-filter operator $\mathcal H$, $[x]_+=\max(x,0)$):

<a id="E023"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{wav}}(C)&=\left\langle\frac{\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_2^2}{\max(\|\mathbf u_{ab}\|_2^2,\varepsilon_L)}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=\left\langle\frac{\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\mathbf u_{ab}\|_2^2,\varepsilon_L)}\right\rangle,\\
\mathcal L_{\mathrm{tar}}(C)&=\left\langle\frac{\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_2^2}{\max(\|\mathbf s\|_2^2,\varepsilon_L)}\right\rangle,\qquad
\mathcal L_{\mathrm{tail}}(C)=\frac{1}{q_0}\left\langle\Big[\tau_q\ln\!\big(1+e^{(q_l-q_0)/\tau_q}\big)-\tau_q\ln 2\Big]_+\right\rangle_{l=1,\dots,L_t},
\end{aligned} \tag{23}
$$

averaged via $\langle\cdot\rangle$ over training records, pulses, and applicable states. Specifically, $\mathcal L_{\mathrm{wav}}$ drives jammed-state cancellation ($b=1$) and clean-state transparency ($b=0$), normalized to balance gradients across SNR; $\mathcal L_{\mathrm{pc}}$ adds matched-filter fidelity [11]; $\mathcal L_{\mathrm{tar}}$ penalizes $C(\mathbf y_{11})-C(\mathbf y_{01})=-\boldsymbol\eta$ from (7), curbing target distortion and switching in (20); and $\mathcal L_{\mathrm{tail}}$ penalizes sparse coherent range–Doppler peaks of $\mathbf e_{01}=\mathbf j-C(\mathbf y_{01})$ over valid range indices $\mathcal I_{\mathrm{val}}$ using the top $L_t$ peaks $q_l$ (in dB above realized noise mean) through a shifted softplus ($\tau_q>0$ in dB) above ideal CA-CFAR threshold $q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)]$ ($N_r$ reference cells, nominal cell FA $p_0$). With $C_1=\widehat{\mathbf j}_1$, $C_{\mathrm{final}}=\widehat{\mathbf j}_1+\boldsymbol\delta_2$, non-negative weights $\omega_{\mathrm{pc}},\omega_{\mathrm{tar}},\omega_{\mathrm{tail}}$, and auxiliary weight $\omega_{\mathrm{aux}}>0$ (preventing Stage 1 collapse), Adam [22] minimizes

<a id="E024"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+\omega_{\mathrm{pc}}\mathcal L_{\mathrm{pc}}(C)+\omega_{\mathrm{tar}}\mathcal L_{\mathrm{tar}}(C)+\omega_{\mathrm{tail}}\mathcal L_{\mathrm{tail}}(C),\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+\omega_{\mathrm{aux}}\mathcal L_{\mathrm{stage}}(C_1). \tag{24}
$$

**Asymptotic complexity.** Per pulse, FFT correlation and $K$ fractional templates cost $O(KN_{\mathrm{fft}}\log N_{\mathrm{fft}})$, assembling $\mathbf B^H\mathbf B$ costs $O(NK^2)$, the double-precision $K\times K$ direct solve costs $O(K^3)$, and both 1D U-Nets scale as $O(N)$. At matched parameter count, Stage 1's spectral and double-precision steps add single-CPI latency versus single-precision CNNs, while fixed launch overhead amortizes across larger pulse batches.

## 4 Simulation experiments and analysis

Validation proceeds from setup (4.1), representative range–Doppler coherence (4.2), and intensity/slice-width boundaries (4.3), to nominal and independently calibrated baseline comparisons (4.4), internal mechanisms and ablations (4.5), and clean-input transparency, multi-seed stability, and runtime (4.6).

### 4.1 Simulation setup, implementation details, and protocols

Tables 1 and 2 consolidate all waveform settings, benchmark denominators (1,804 conditions total, evaluated separately without cross-protocol pooling), and hyperparameters. At $B=30\text{ MHz}$, $f_s=60\text{ MHz}$ ($\rho_{\mathrm{os}}=2$), and $N_p=600$ ($T_p=10\ \mu\text{s}$), adjacent sinc main-lobe samples sit $\approx 3.92\text{ dB}$ below peak, and 600-sample matched filtering plus 8-pulse integration yield $10\log_{10}(600\times 8)\approx 36.81\text{ dB}$ theoretical processing gain over one complex white-noise sample.

**Table 1. Radar waveform settings, detection criteria, and evaluation protocols**

| Item | Concrete setting, physical parents, and purpose |
| --- | --- |
| Waveform & grid | $B=30\text{ MHz}$, $f_s=60\text{ MHz}$, $T_p=10\ \mu\text{s}$, $N_p=600$; $P=8$ pulses/CPI, $N=1800$ samples/pulse, valid lags $0\le k\le 1200$. |
| Nominal detector | 2D CA-CFAR [23], $p_0=10^{-6}$, $N_r=436$ reference cells ($q_0\approx 11.47\text{ dB}$); metric floor $\varepsilon_0=10^{-24}$. |
| SNR strata & rules | Extreme $[-30,-20)\text{ dB}$, ordinary $[-20,0]\text{ dB}$ ($-20\text{ dB}$ included), positive $>0\text{ dB}$. Target window hit = detection; any alarm in unpopulated valid region = one frame FA. |
| Dev set (DEV256) | 256 parents: endpoint selection, 8-seed dispersion, mechanism checks, per-scene stage distributions. |
| Indep. cal. / eval. | 1,024 / 2,048 disjoint parents; per-method threshold fit at 1%, 2%, 5%, 10% frame FA targets, then realized $P_D$/FA. |
| Main / dense grids | Main: 256 parents/cell, 145 cells $\times$ 3 modes (29 SNRs $-30$ to $+20\text{ dB}$ $\times$ 5 JSRs $0,10,20,30,35\text{ dB}$). Dense: 512 parents/cell, 150 cells $\times$ 3 modes (15 SNRs $-30$ to $-20$ step 1, plus $-15,-10,-5,0\text{ dB}$ $\times$ 10 JSRs $-10$ to $35\text{ dB}$). |
| Width & topics | Reference energy width scan: 55 cells (11 SNRs $-20$ to $0\text{ dB}$ $\times$ 5 widths $0.10$–$1.20\ \mu\text{s}$, $M=2$, JSR $20\text{ dB}$); extended support scan: 1,450 cells (128 parents). 4 ISRRJ topics $\times$ 16 parents; controlled grid: 48 cells $\times$ 128 parents. |

**Table 2. Implementation and training hyperparameters of ReCoVP-Hybrid (57,525 effective real parameters; complex = 2 reals)**

| Module or group | Concrete setting |
| --- | --- |
| Parameter budget | 28,948 (Stage 1) + 28,577 (Stage 2) = 57,525 effective real parameters. |
| Shared feature U-Net | 3-level real 1D U-Net ($4\to 13\to 26\to 44$, $C_s=13$, $N\to N/4$), GN + ReLU, skip links. |
| Peak & delay head | 13-pt max-pool on $[2,N-3]$, $\Delta_{\min}=6$, $K=16$; MLP $59\to 64\to 1$, $\Delta_\tau=2$; $N_{\mathrm{fft}}=4096$. |
| Window & dictionary | $S_w=3$ (5/15/31 moving avg., 9 dechirp ch.); conv $22\to 12\to 1$, sigmoid, 3-pt smooth, $\epsilon_m=0.05$, $\varepsilon_b=10^{-12}$. |
| Regularizer & solve | $I_{\mathrm{rob}}=3$ IDW steps; head $61\to 16\to 1$; $\kappa_r=2,\ \rho_0=8,\ z_{\max}=30,\ \lambda_0=10^{-4}$ ($\lambda_k\approx 78.51$ at $v_k=\rho_k=0$); fp64 complex direct solve. |
| Noise references | Fixed span bound $K/N=0.89\%$; independent exponential order-statistic $K[1+\ln(N/K)]/N\approx 5.09\%$. |
| Complex refiner | 4-level bias-free complex conv ($9/13/17/21$, $N\to N/8$), dilations $1/2/4$, avg-pool / linear upsample; $\varepsilon_v=10^{-14},\ \varepsilon_l=10^{-3}$. |
| Pulse scalar gate | 20-D $\widetilde{\mathbf h}_\alpha$: mean/SD/P95 of 6-ch $\boldsymbol\psi$ (18) + Stage 1 energy ratio + $\widehat{\mathbf u}_1$ PC PAPR; MLP $20\to 4\to 1$. |
| Loss & tail term | $(\omega_{\mathrm{pc}},\omega_{\mathrm{tar}},\omega_{\mathrm{tail}},\omega_{\mathrm{aux}})=(0.1,1.0,0.05,0.25)$; $\varepsilon_L=10^{-12}$; $\tau_q=3\text{ dB}$, $L_t=8$, $\mathcal I_{\mathrm{val}}=[36,1165)$, $q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)]$. |
| Optimization | Adam [22], batch 32 (48 updates/ep.); 1-ep. warm-up to $10^{-3}$, cosine decay to $2\times 10^{-5}$ (ep. 128) and $2\times 10^{-6}$ (ep. 256); 8 seeds (17, 29, 41, 53, 67, 79, 97, 109) resume weights/optimizer/RNG at constant $2\times 10^{-6}$ to pre-fixed ep. 512 (24,576 updates). |

**Model selection and uncertainty.** Before any test evaluation, DEV256 was split at its median SNR and crossed with the three modes into six groups. Ranking the eight epoch-512 seeds on $P_D$, FA, SJRIF, and three waveform errors, keeping the top half by mean rank, and minimizing the 95th-percentile bootstrap worst-group rank locked **seed 97 at epoch 512** ("Hybrid"). DEV256 contains no extreme-SNR scenes; dedicated grids evaluate that stratum. Epoch-256 weights are kept for continuation (4.6) and matched-budget ablations (4.5). Because pulses, scales, and modes share physical parent scenes, all paired 95% confidence intervals (CIs) resample parents jointly [24] (4,000 resamples on independent evaluation), conditional on fixed weights and fitted thresholds, without multiplicity adjustment. "Independent" denotes disjoint parent scenes for threshold fitting and evaluation; all tests use single-target simulations.

### 4.2 Representative pulse-compression and inter-pulse coherence

Sorting the 16 parents of the ISRRJ $0/20\text{ dB}$ (SNR/JSR) topic by ascending SJRIF, Fig. 3 shows the unselected ninth (near-median) scene: Hybrid suppresses range false peaks to the same-noise floor, tracks the 8-pulse Doppler response at the true target range, and removes the coherent peak at the strongest off-target jamming cell.

![Fig. 3](figures/Fig3.png)

**Fig. 3.** Compressed range profile and Doppler spectra at the target and strongest off-target jamming ranges (ISRRJ $0/20\text{ dB}$, common per-panel scale). Dots: 8 native Doppler bins; curves: zero-padded interpolation (no extra independent samples).

Across all four ISRRJ topics (Table 3), under strong jamming ($0/35\text{ dB}$) Hybrid cuts phase RMSE by **65.9%** ($16.06^\circ\to 5.48^\circ$) and peak Doppler error by **69.6%** ($202.43\to 61.54\text{ Hz}$). At $-30/35\text{ dB}$, single-frame frequency estimation stays noise-limited ($3,630.57\text{ Hz}$, matching the $3,647.36\text{ Hz}$ reference), yet the paired target increment $\mathbf D$ keeps $0.59^\circ$ RMSE and $8.65\text{ Hz}$ peak error, confirming phase preservation of the weak echo itself.

**Table 3. Inter-pulse coherence across four ISRRJ topics (16 parents each; noise-free target as reference)**

| SNR / JSR (dB) | Readout | Phase RMSE (°) | Peak freq. error (Hz) | Coherent power Δ (dB) |
| --- | --- | :---: | :---: | :---: |
| $0 / 35$ | Jammed input / same-noise ref. | 16.06 / 1.83 | 202.43 / 19.33 | −0.11 / −0.00 |
| $0 / 35$ | Model output / paired increment $\mathbf D$ | **5.48** / 2.46 | **61.54** / 31.53 | −2.15 / −2.09 |
| $0 / 20$ | Jammed input / same-noise ref. | 3.86 / 1.83 | 38.15 / 19.33 | −0.03 / −0.00 |
| $0 / 20$ | Model output / paired increment $\mathbf D$ | **2.61** / 1.42 | **34.08** / 17.80 | −1.31 / −1.29 |
| $-20 / 20$ | Jammed input / same-noise ref. | 19.53 / 18.96 | 194.80 / 186.16 | −0.07 / −0.04 |
| $-20 / 20$ | Model output / paired increment $\mathbf D$ | **19.48** / 0.23 | **192.26** / 2.54 | −0.29 / −0.22 |
| $-30 / 35$ | Jammed input / same-noise ref. | 62.96 / 61.02 | 3,266.40 / 3,647.36 | −0.21 / −0.11 |
| $-30 / 35$ | Model output / paired increment $\mathbf D$ | 62.89 / 0.59 | 3,630.57 / 8.65 | −0.91 / −0.61 |

### 4.3 Operating transition region and slice-width boundaries

On the 150-cell dense grid under ISRRJ (Fig. 4; overlapping panel cells counted once), matching the $36.81\text{ dB}$ CPI gain ($-20\text{ dB}$ input $\approx +16.8\text{ dB}$ post-CPI), detection climbs steeply across $[-28,-20]\text{ dB}$ and stays nearly flat across 45 dB of JSR ($-10$ to $+35\text{ dB}$). Three-mode equal-weighted means give **99.35% $P_D$ / 7.95% FA** (ordinary) versus **37.29% $P_D$ / 6.90% FA** (extreme), proving saturated ordinary scores cannot represent weak-signal regimes.

![Fig. 4](figures/Fig4.png)

**Fig. 4.** Measured ISRRJ detection probability across the broad grid (left) and weak-signal transition band (right), sharing one color scale (overlapping entries are identical observations).

Figure 5 scans slice width at $M=2$ and energy-normalized JSR $20\text{ dB}$ (55 cells). At $-20\text{ dB}$ SNR across $T_w\in\{0.10,0.30,0.60,0.90,1.20\}\ \mu\text{s}$ (6–72 samples), $P_D$ spans **53.91, 60.16, 89.06, 96.09, and 95.31%**, frame FA spans **99.22, 22.66, 1.56, 1.56, and 7.03%**, and SJRIF spans **5.01, 5.52, 10.70, 11.09, and 11.50 dB**. Severe FA at $0.10\ \mu\text{s}$ aligns with replay counts exceeding $K=16$ (pushing energy into $\mathbf j_\perp$), while the slight $1.20\ \mu\text{s}$ dip marks non-monotonicity. Because $K$ was not varied independently in this scan, it does not isolate $K$ as the sole causal driver.

![Fig. 5](figures/Fig5.png)

**Fig. 5.** Fifty-five-cell slice-width scan at energy JSR $20\text{ dB}$, $M=2$: detection probability (left) and SJRIF in dB (right).

### 4.4 Baseline comparisons under nominal and calibrated thresholds

On the 145-cell main grid (256 parents/cell), we benchmark against **Max-TF** [4], **GMM-OMP** [6], parameter-matched same-noise **U-Net** and **U-Net-Tail** (59,714 real params, adding $\mathcal L_{\mathrm{tail}}$), and the reused noise-free-supervised **CVED-Net** [11] (11.02 M params, epoch 320 on prior data).

**Table 4. Main six-method comparison on 145 intensity cells (three modes equal-weighted; $P_D$ / realized frame FA in %)**

| Method | Stratum | Nominal ($P_D$ / FA) | 5% transferred ($P_D$ / FA) | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ReCoVP-Hybrid** | All 145 cells | **88.13 / 7.48** | **88.01** / 7.03 | **6.50** | **0.13750** | **0.08459** | 0.04874 |
| U-Net | All 145 cells | 87.84 / 13.79 | 84.79 / 5.07 | 6.25 | 0.16846 | 0.08702 | 0.04471 |
| U-Net-Tail | All 145 cells | 87.84 / 12.77 | 84.98 / **4.52** | 6.30 | 0.16766 | 0.08865 | **0.04454** |
| Max-TF [4] | All 145 cells | 83.80 / 52.61 | 71.80 / 5.72 | 3.64 | 2.06898 | 8.95669 | 0.16992 |
| GMM-OMP [6] | All 145 cells | 65.91 / 99.77 | 43.67 / 5.11 | −2.10 | 2.06619 | 5.97705 | 0.97017 |
| CVED-Net [11] | All 145 cells | 66.19 / 82.23 | 60.03 / 5.40 | 1.63 | 2.07891 | 0.62481 | 0.79103 |
| **ReCoVP-Hybrid** | Ordinary $[-20,0]$ | **99.69 / 8.14** | **99.68** / 7.65 | **6.95** | **0.07418** | 0.04354 | **$2.22\times 10^{-5}$** |
| U-Net | Ordinary $[-20,0]$ | 99.57 / 16.38 | 98.55 / 5.99 | 6.78 | 0.09083 | **0.03691** | $1.22\times 10^{-4}$ |
| U-Net-Tail | Ordinary $[-20,0]$ | 99.56 / 15.12 | 98.65 / **5.35** | 6.82 | 0.08975 | 0.03842 | $1.48\times 10^{-4}$ |
| **ReCoVP-Hybrid** | Extreme $[-30,-20)$ | **32.14 / 8.23** | **31.49** / 7.72 | **3.85** | **0.02740** | 0.02197 | **$2.23\times 10^{-6}$** |
| U-Net | Extreme $[-30,-20)$ | 30.62 / 16.34 | 15.65 / 5.99 | 2.55 | 0.04649 | **0.01152** | $9.37\times 10^{-5}$ |
| U-Net-Tail | Extreme $[-30,-20)$ | 30.63 / 15.31 | 16.43 / **5.53** | 2.71 | 0.04432 | 0.01237 | $1.13\times 10^{-4}$ |

*Note*: Positive-SNR ($>0\text{ dB}$) nominal $P_D$/FA for Hybrid, `U-Net`, and `U-Net-Tail`: $99.93\%/6.35\%$, $99.99\%/9.57\%$, $99.99\%/8.83\%$; $D_S$: $0.16156, 0.18056, 0.18268$; $E_0$: $0.12847, 0.11768, 0.11719$; Hybrid SJRIF $7.16\text{ dB}$, $E_U=0.26237$. Complete tables appear in Online Resource 1.

Table 4 and Figs. 6–8 yield three conclusions. First, **direct CFAR compatibility**: under the nominal threshold, Max-TF and GMM-OMP suffer severe FA (52.61%, 99.77%) and $D_S$ (8.96, 5.98); `CVED-Net` alters background statistics under noise-free supervision, pushing nominal FA to **82.23%** (Fig. 8(f)) with same-noise $E_U\sim 10^0$ at low SNR (Fig. 7(f)). Hybrid holds nominal FA to **7.48%** at **88.13%** $P_D$.

Second, **lower false alarms than parameter-matched CNNs**: via parent-joint paired CIs, Hybrid beats `U-Net` by **+0.29 pp** (`[+0.23, +0.35]`) in $P_D$ while cutting nominal FA by **6.31 pp** (`[−7.32, −5.33]`, nearly halved in ordinary `−8.24 pp` and extreme `−8.11 pp`), cutting $E_U$ by **18.4%** (`−0.03096`), and lifting extreme SJRIF by **+1.30 dB** (`[+1.22, +1.39]`) and $P_D$ by **+1.52 pp** (`[+1.26, +1.80]`). Against `U-Net-Tail` (identical tail loss), Hybrid still cuts FA by **5.29 pp** (`[−6.26, −4.34]`; ordinary/extreme `−6.98/−7.07 pp`), implicating **variable projection** over loss shaping alone. In Fig. 8, ISRRJ FA ridges track $\mathrm{JNR}=\mathrm{SNR}+\mathrm{JSR}$ (motivating background stratification without establishing standalone causality): `U-Net` and `U-Net-Tail` peak at **42.19%** and **41.02%**, whereas Hybrid caps peak FA at **19.53%** (mean **8.07%** vs. **17.92%** / **17.11%**), winning/tying/losing **92/21/32** cells vs. `U-Net` and **112/16/17** vs. `U-Net-Tail`.

Third, **trade-offs and threshold transfer**: Hybrid wins aggregate $D_S$ (`0.08459`), though `U-Net` is slightly lower inside ordinary (`+0.00663`) and extreme (`+0.01045`) strata, and positive SNR raises Hybrid's pooled $E_0$ (Section 4.6). Transferred 5% thresholds yield unequal realized FA (**7.03%** vs. **5.07%** for `U-Net`), so nominal FA cuts cannot be equated directly with equal-FA detection gains.

![Fig. 6](figures/Fig6.png)

**Fig. 6.** ISRRJ detection probability of six methods (shared scale, JSR legend, and common nominal threshold).

![Fig. 7](figures/Fig7.png)

**Fig. 7.** Whole-waveform same-noise error $E_U$ for the conditions of Fig. 6 (log vertical axis).

![Fig. 8](figures/Fig8.png)

**Fig. 8.** Realized jammed-frame FA for the conditions of Fig. 6. Pure CNNs exceed 40% along mid-JNR diagonals; Hybrid stays below 20%.

On strictly disjoint sets (thresholds fit on 1,024 parents, tested on 2,048; Table 5 and Fig. 9), **every pointwise 95% CI for Hybrid's detection gain over both CNNs lies strictly above zero**, and Stage 2 adds **+4.12, +3.21, +4.20, and +2.69 pp** (unrounded) over its own Stage 1. At the **2% target**, Hybrid leads `U-Net` by **+12.60 pp** (`[+11.44, +13.77]`) and `U-Net-Tail` by **+9.90 pp** (`[+8.85, +10.94]`); FA point estimates sit lower at **−0.03 pp** (`[−0.34, +0.28]`) and **−0.23 pp** (`[−0.52, +0.08]`), both crossing zero, so the data establish the detection gain while leaving the small FA direction uncertain. At 1%, 5%, and 10%, Hybrid gains **+8.56, +12.17, +5.35 pp** over `U-Net` (**+6.35, +11.34, +4.36 pp** over `U-Net-Tail`), with FA shifts of `+0.34, +0.62, +0.90 pp` vs. `U-Net` (CIs vs. `U-Net-Tail` cross zero at 1% and 10%). Recalibrated `CVED-Net` hits 91.78% at 1% FA; paired with 82.23% nominal FA (Table 4), this reflects different task objectives (noise-free denoising for custom thresholds vs. same-noise restoration), not a matched architectural comparison.

**Table 5. Independent 2,048-scene operating points across four calibration targets ($P_D$ / realized frame FA, %)**

| Model | 1% target | 2% target | 5% target | 10% target |
| --- | :---: | :---: | :---: | :---: |
| **ReCoVP-Hybrid (full)** | **58.97** / 1.11 | **75.11** / **1.84** | **88.54** / 5.06 | **91.26** / 10.07 |
| Stage 1 only (same weights) | 54.85 / 0.99 | 71.91 / 1.92 | 84.34 / 4.74 | 88.57 / 9.75 |
| U-Net | 50.41 / 0.76 | 62.52 / 1.87 | 76.37 / 4.44 | 85.90 / 9.18 |
| U-Net-Tail | 52.62 / 0.91 | 65.22 / 2.07 | 77.20 / 4.31 | 86.90 / 9.44 |
| CVED-Net (noise-free ref.) [11] | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

![Fig. 9](figures/Fig9_independent_ci_en.png)

**Fig. 9.** Paired differences (Hybrid minus `U-Net` / `U-Net-Tail`) with pointwise 95% parent-joint bootstrap CIs (4,000 resamples) on the independent 2,048-scene set. Dashed lines mark zero difference.

### 4.5 Mechanism verification, stage decomposition, and ablations

**Frozen-weight checks (`seed 97 / 512`, DEV256).** Three interventions test Section 3 directly:

- *Evidence gating & selection bias.* At $K=16$, near-zero Stage 1 regularization lifts pure-noise $E_\epsilon$ to **0.06343 (6.34%)** (matching the 5.09% independent-peak benchmark in order of magnitude) and $D_S$ to **1.3387**. Restoring gating cuts $E_\epsilon$ over five orders of magnitude to **$1.50\times 10^{-7}$** and $D_S$ to **0.1191** (full-model unregularized: $E_\epsilon=0.07280, D_S=1.1084$ vs. nominal $2.12\times 10^{-6}, 0.05112$). Across $K\in\{4,8,12,16\}$, unregularized $E_\epsilon$ rises from **2.15%** to **6.34%**, whereas with gating Stage 1 $E_U$ drops monotonically (`1.77024 → 0.74678 → 0.50474 → 0.38494`) and final $E_U$ drops (`0.17086 → 0.04020`) while $E_\epsilon$ moves only from **$7.63\times 10^{-8}$** to **$1.50\times 10^{-7}$**.
- *Scalar gate $\alpha$.* Mean $\alpha$ sits at **0.00078** ($\mathbf y_{00}$) and **0.00081** ($\mathbf y_{10}$), jumping $\approx 30\times$ to **0.02543** ($\mathbf y_{01}$) and **0.02395** ($\mathbf y_{11}$) under jamming. Forcing $\alpha=1$ without retraining inflates $E_\epsilon$ to `2.9700` and $E_U$ to `22.4245` (as a multiplier, mean $\alpha$ does not directly equal removed energy).
- *Equivariance.* Under global complex scaling, mean relative output discrepancy is **$9.23\times 10^{-7}$** (95th percentile **$2.84\times 10^{-6}$**), matching fp32 rounding.

**Within-instance orthogonal split (8).** Across the 2,048 independent scenes (identical weights), Stage 2 slashes **orthogonal shape error from 0.14367 to 0.04486 (−68.8% unrounded)** while common gain error edges from **0.00053 to 0.00770**, lowering total $D_S$ from **0.14421 to 0.05257 (−63.5%)**. On DEV256 (3-mode parent mean), **97.27%** of parents reduce $E_U$ but only **33.20%** reduce $D_S$ (mean Δ **−0.06803**, median **+0.00346**): mean fidelity gains stem largely from rescuing heavily distorted echoes rather than uniform per-scene gains.

**Matched-budget retraining ablations and holdouts.** Table 6 lists all seven ablations and three leave-one-out holdouts retrained under the original `seed 17 / epoch 256` budget (distinct from epoch-512 retraining). **Dropping Stage 1 (`refiner_only`) spikes ISRRJ FA by +20.83 pp (ordinary) and +13.56 pp (extreme)**, verifying variable projection as the primary false-alarm anchor. **Dropping Stage 2 (`stage1_only`) jumps ordinary $E_U$ by +1.7251** ($D_S$ `+0.0389`, $P_D$ `−1.58 pp`). Omitting $\omega_{\mathrm{aux}}$ degrades both FA strata (`+1.83 / +1.31 pp`), and retrained $\alpha=1$ raises extreme FA (`+1.08 pp`). Removing $\mathcal L_{\mathrm{tar}}$ (`no_damage`) cuts FA (`−6.08 / −3.97 pp`) at severe $D_S$ cost (`+0.0985 / +0.0601`), exposing the suppression–fidelity trade-off. On unseen modes (excluded from training and calibration), holding out ISCRJ causes minor shift (`+0.98 pp` ordinary; extreme CI crosses zero), whereas ISDRJ/ISRRJ holdouts raise ordinary FA by `+3.98 / +6.08 pp`, precluding claims of uniform unseen-mode generalization.

**Table 6. Full matched-budget retraining ablations and leave-one-out holdouts (variant minus full `seed 17 / 256`, pointwise 95% CIs)**

| Variant | Mode | Ord. ΔFA (pp) | Ord. Δ$E_U$ | Ord. Δ$D_S$ | Ext. ΔFA (pp) | Ext. Δ$D_S$ |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Refiner only (`refiner_only`) | ISRRJ | +20.83 [+17.85, +23.93] | +0.0739 [+0.0576, +0.0919] | +0.0103 [+0.0055, +0.0145] | +13.56 [+11.48, +15.75] | −0.0073 [−0.0112, −0.0040] |
| Stage 1 only (`stage1_only`) | ISRRJ | +1.71 [+0.32, +3.07] | +1.7251 [+1.5358, +1.9091] | +0.0389 [+0.0251, +0.0544] | −0.94 [−1.69, −0.22] | +0.0072 [+0.0022, +0.0134] |
| Fixed $\alpha=1$ (`alpha_one`) | ISRRJ | +0.97 [−0.13, +2.10] | +0.0092 [+0.0009, +0.0169] | −0.0042 [−0.0085, −0.0006] | +1.08 [+0.28, +1.91] | −0.0019 [−0.0043, +0.0004] |
| No target loss (`no_damage`) | ISRRJ | −6.08 [−7.88, −4.34] | −0.0368 [−0.0428, −0.0309] | +0.0985 [+0.0910, +0.1056] | −3.97 [−5.27, −2.70] | +0.0601 [+0.0542, +0.0658] |
| No PC loss (`no_pc`) | ISRRJ | −0.22 [−1.29, +0.82] | +0.0095 [+0.0074, +0.0119] | −0.0058 [−0.0094, −0.0029] | −0.61 [−1.39, +0.22] | −0.0015 [−0.0030, +0.0002] |
| No tail loss (`no_tail`) | ISRRJ | +0.52 [−0.23, +1.27] | −0.0038 [−0.0055, −0.0022] | −0.0062 [−0.0099, −0.0032] | +0.48 [−0.17, +1.16] | −0.0004 [−0.0023, +0.0015] |
| No aux. loss (`no_aux`) | ISRRJ | +1.83 [+0.49, +3.14] | −0.0007 [−0.0060, +0.0045] | +0.0012 [−0.0025, +0.0043] | +1.31 [+0.38, +2.27] | −0.0007 [−0.0025, +0.0010] |
| Hold out ISDRJ | ISDRJ | +3.98 [+2.97, +4.99] | +0.0191 [+0.0102, +0.0312] | +0.0223 [+0.0127, +0.0346] | +4.09 [+3.08, +5.06] | +0.0018 [−0.0018, +0.0054] |
| Hold out ISRRJ | ISRRJ | +6.08 [+4.42, +7.72] | +0.3031 [+0.2558, +0.3503] | +0.0074 [+0.0020, +0.0138] | +0.72 [+0.03, +1.47] | +0.0111 [+0.0058, +0.0176] |
| Hold out ISCRJ | ISCRJ | +0.98 [+0.02, +1.98] | +0.0277 [+0.0233, +0.0324] | +0.0014 [−0.0005, +0.0032] | −0.09 [−0.63, +0.39] | −0.0022 [−0.0050, +0.0002] |

### 4.6 Clean-input preservation, multi-seed stability, and runtime

**Clean-input preservation.** On DEV256, pure-noise modification $E_\epsilon$ is **$2.12\times 10^{-6}$** (frame FA **0.39%**). On the main grid, pooled clean $E_0$ stays at **$2.23\times 10^{-6}$** (extreme) and **$2.22\times 10^{-5}$** (ordinary), rising to **0.12847** at positive SNR ($>0\text{ dB}$). Both strong-target template matching (higher $\rho_k$) and Stage 2 modifications outside $\operatorname{span}(\mathbf B)$ are plausible drivers; this summary does not separate them, showing pure-noise checks alone do not guarantee high-SNR clean-target transparency.

**Multi-seed stability and continuation.** Across all eight epoch-512 seeds on DEV256, dispersion is tight: $P_D$ **87.63% (SD 0.43 pp**, range 87.11%–88.28%), FA **5.79% (SD 0.57 pp**, 5.08%–6.77%), SJRIF **11.14 dB (SD 0.04 dB)**, $E_U$ **0.04226 (SD 0.00210)**, and $D_S$ **0.05714 (SD 0.00379)**. Continuing from epoch 256 to 512 trims $E_U$ (`−0.00015`) and $D_S$ (`−0.00041`), while mean $P_D$ shifts **+0.049 pp** (`[0.000, +0.114]`, lower bound zero) and FA shifts **+0.016 pp** (`[−0.049, +0.081]`), both containing zero; doubling epochs thus yields no proportionate detection gain. (Historical reference `seed 67 / 256` attained `88.12% / 7.56%` and $E_0=0.01373$ on the main grid, differing in seed and epoch.)

**Same-GPU forward latency.** Table 7 reports median restoration times on one server-B RTX 5060 Ti (5 randomized rounds; 5 warm-ups + 40 timed calls per setting per round). Despite fewer parameters than `U-Net-Tail`, Hybrid runs slower at 8 pulses (`28.47` vs. `2.42 ms`) because of FFT template generation and fp64 solves. Against **~192×** larger `CVED-Net`, Hybrid is **2.18× faster** at 8 pulses and **8.65× faster** at 64 pulses (`45.05` vs. `389.45 ms`, i.e., **0.70** vs. `6.09 ms/pulse` amortized). Amortization reflects batched throughput rather than single-invocation latency (`27.09 ms`); downstream radar processing is excluded.

**Table 7. Median forward restoration latency (ms) on one server-B RTX 5060 Ti (last column: 64-batch divided by 64)**

| Model | Effective real params | 1 pulse | 8 pulses | 64 pulses | Per pulse (64-batch) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **ReCoVP-Hybrid** | **57,525** | 27.09 | 28.47 | 45.05 | 0.70 |
| U-Net-Tail | 59,714 | **2.28** | **2.42** | **5.12** | **0.08** |
| CVED-Net [11] | 11.02 M | 64.66 | 62.06 | 389.45 | 6.09 |

## 5 Discussion and conclusion

Cast as selective restoration toward the same-noise reference, ReCoVP-Hybrid couples matched-filter-guided evidence-gated variable projection (strictly contractive, bounded on adaptive dictionaries, exact fp64 solve) with dual-input bias-free complex equivariant refinement. Three conclusions stand out:

1. **Physical projection drives false-alarm control.** At matched parameter count under same-noise supervision, Hybrid lowers nominal jammed-frame FA below `U-Net` and `U-Net-Tail` (`7.48%` vs. `13.79% / 12.77%`, roughly halved in ordinary and extreme SNR) and gains `4.36`–`12.60 pp` across all independent calibration targets (FA CIs cross zero at 2%). Removing Stage 1 (`refiner_only`) raises ordinary FA by `+20.83 pp`.
2. **Two-stage refinement decouples shape from gain.** Orthogonal four-state splitting shows Stage 2 cuts target shape error by `68.8%` (total $D_S$ by `63.5%`) with mild gain bias; DEV256 heterogeneity (mean $D_S$ down, median slightly up) shows averages are driven by rescuing severely distorted echoes.
3. **Selective restorers need multi-axis reporting.** Fair evaluation requires stratifying extreme, ordinary, and positive SNR separately, pairing target-increment splits with clean-input distortion, and reporting calibration targets alongside realized frame FA.

**Limitations and future work.** Evidence derives from single-target simulations, one preselected instance, and epoch-256 matched ablations; disjoint calibration avoids same-scene overfitting but does not replace field tests. Future work targets: (i) adaptive atom budgets $K$ for ultra-narrow slices ($<0.3\ \mu\text{s}$); (ii) pulse-width/edge cues in the evidence gate to cut positive-SNR clean $E_0$; (iii) fused GPU kernels and mixed-precision iterative refinement to shrink small-batch latency; and (iv) multi-target scenes, non-LFM waveforms, and measured radar data.

## Supplementary material and declarations

**Supplementary material.** Archived `Online_Resource_1.md` and CSVs provide full 145-cell six-method tables, 150-cell dense scans, 55- and 1,450-cell width scans, 48-cell controlled grids, independent operating points/CIs, topic coherence, eight-seed records, 576 ablation/holdout CIs, and timing rounds. This package includes `source_data/figure9_paired.csv` (Fig. 9 source) and `REFERENCE_CHECK.md` (24-entry citation audit).

**Declarations.** Author order, affiliations, CRediT roles, funding, acknowledgments, competing interests, and any journal-required generative-tool disclosure will be confirmed by all authors prior to submission; authors assume full responsibility for all scientific claims and content. Summary tables accompany the manuscript; raw simulation datasets and frozen weights (`seed 97 / epoch 512`, SHA-256: `432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed`) are available from the corresponding author upon reasonable request.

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

[19] Ronneberger O, Fischer P, Brox T (2015) U-Net: Convolutional Networks for Biomedical Image Segmentation. In: Medical Image Computing and Computer-Assisted Intervention – MICCAI 2015. Lecture Notes in Computer Science, vol 9351, pp 234–241. <https://doi.org/10.1007/978-3-319-24574-4_28>

[20] Wu Y, He K (2018) Group Normalization. In: Computer Vision – ECCV 2018. Lecture Notes in Computer Science, vol 11217, pp 3–19. <https://doi.org/10.1007/978-3-030-01261-8_1>

[21] Trabelsi C, Bilaniuk O, Zhang Y, Serdyuk D, Subramanian S, Santos JF, Mehri S, Rostamzadeh N, Bengio Y, Pal CJ (2018) Deep complex networks. In: Proceedings of the 6th International Conference on Learning Representations. <https://openreview.net/forum?id=H1T2hmZAb>

[22] Kingma DP, Ba J (2015) Adam: A Method for Stochastic Optimization. In: Proceedings of the 3rd International Conference on Learning Representations. <https://arxiv.org/abs/1412.6980>

[23] Gandhi PP, Kassam SA (1988) Analysis of CFAR processors in nonhomogeneous background. IEEE Transactions on Aerospace and Electronic Systems 24(4):427–445. <https://doi.org/10.1109/7.7185>

[24] Efron B (1979) Bootstrap Methods: Another Look at the Jackknife. The Annals of Statistics 7(1):1–26. <https://doi.org/10.1214/aos/1176344552>
