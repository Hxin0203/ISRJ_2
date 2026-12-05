# Selective Waveform Restoration for Interrupted-Sampling Repeater Jamming via Regularized Variable Projection and Complex-Valued Equivariant Refinement

Xin Huang<sup>1</sup>, Houhong Xiang<sup>1,*</sup>, Bilei Zhou<sup>2</sup>, Xiaolu Zeng<sup>3</sup>

<sup>1</sup> School of Computer Science and Information Engineering, Hefei University of Technology, Hefei 230601, China.

<sup>2</sup> Air Force Early Warning Academy, Wuhan 430019, China.

<sup>3</sup> School of Information and Electronics, Beijing Institute of Technology, Beijing 100081, China.

Correspondence to Houhong Xiang (hhxiang@hfut.edu.cn). The author order and details await confirmation by all authors prior to submission.

## Abstract

Existing deep-learning methods for interrupted-sampling repeater jamming (ISRJ) mostly supervise against noise-free targets or replace the receive window, coupling jamming cancellation with denoising. Because retransmitted slices share the local chirp structure of true echoes, this risks distorting overlapping weak targets and altering noise statistics required by constant false-alarm rate (CFAR) detectors. We cast pre-compression ISRJ mitigation as selective restoration referenced to the interference-free observation sharing the same noise realization, proposing ReCoVP-Hybrid, a lightweight two-stage complex-valued network that subtracts only additive jamming while leaving integration and detection to standard downstream processing. Guided by the known transmit template and phase-invariant features, Stage 1 builds an adaptive windowed-delay dictionary. An evidence-gated per-atom regularizer driven by matched energy over a robust noise floor enables closed-form variable projection of jamming coefficients. Unlike black-box convolutions or fixed-step unrolling, this confines primary cancellation to an inspectable subspace and curbs selection bias, backed by strict contraction, a samplewise energy bound, and error identities. Stage 2 pairs the preliminary restoration with the removed component in a bias-free complex residual network using phase-invariant magnitude gates and a pulse-level scalar gate, compensating out-of-dictionary coherent residuals with global complex-scaling equivariance. Using shared-background four-state observations, we decompose target-increment distortion orthogonally into common gain bias and shape error, supervising four joint losses. Simulations across three jamming modes, slice widths, mechanism checks, and paired ablations show marked shape-error reduction with mild gain bias, lower jammed-frame false alarms than parameter-matched CNNs, higher calibrated detection, and direct CFAR compatibility with far fewer parameters and higher batched throughput than noise-free-supervised networks.

**Keywords:** Interrupted-sampling repeater jamming; Selective waveform restoration; Regularized variable projection; Evidence gating; Complex-valued equivariant network; Target fidelity

## 1 Introduction

Digital radio-frequency memory (DRFM) jammers intercept, store, and coherently retransmit slices of a radar pulse within the same pulse duration, making interrupted-sampling repeater jamming (ISRJ) a persistent threat to coherent pulse-compression radars [1,2]. Replayed under direct, repetitive, or cyclic timing schedules, these slices preserve the local chirp trajectory of the transmitted linear frequency-modulated (LFM) waveform and collapse after matched filtering into dense clusters of deceptive false targets that mask true returns and trigger excessive false alarms [1,2]. In the pre-compression complex baseband in-phase/quadrature (I/Q) domain, weak targets frequently overlap strong interference at unknown delays; simply canceling waveform components aligned with the transmit template risks distorting target amplitude and phase alike.

Existing countermeasures fall broadly into transmitter-side and receiver-side schemes. Transmitter waveform diversity, such as random pulse repetition intervals and intra-pulse frequency agility, disrupts jamming coherence [3] but cannot be applied to radars constrained to a fixed transmit template. Under a fixed template, conventional receiver methods include time–frequency bandpass filtering (e.g., Max-TF) [4,5], Gaussian mixture modeling with sparse reconstruction (GMM-OMP) [6], and waveform-domain adaptive matched filtering [7]. Limited by time–frequency resolution trade-offs, parametric mismatch, and poor amplitude separability at low signal-to-noise ratio (SNR), these methods often leave strong residual false peaks or severely attenuate weak echoes under narrow slices and high jamming power [4,6].

Deep learning has expanded receiver-side mitigation along data-driven and model-driven lines. End-to-end data-driven networks include multistage multidomain models [8], multi-residual encoder–decoders [9], complex-valued attention Transformers [10], and CVED-Net, which combines time-domain and pulse-compression supervision [11]. Model-driven architectures embed physical priors via complex iterative unrolling such as CV-FISTA-Net [12], morphological separation in wideband MCA-ADMM-Net [13], cascaded point-wise temporal classification with sparse recovery [14], and structure-informed filtering for high-resolution range profiles (HRRPs) [15]. Despite clear progress, three unresolved gaps hinder pre-compression complex waveform restoration:

1. **Coupling jamming removal with full-window denoising.** Most pipelines supervise against noise-free targets or replace the entire receive window [6,9,11]. In a Bayesian sense, this compels the front end to overwrite unjammed noise samples alongside interference, distorting weak echoes and altering the background statistics expected by downstream constant false-alarm rate (CFAR) detectors, which induces severe false-alarm drift under a fixed nominal threshold.
2. **Tension between physical interpretability, selection bias, and compact closed-form solving.** Pure convolutional backbones lack explicit transmit-template constraints and opaque internal cancellation leaves high residual false alarms under tight parameter budgets. Unrolled networks introduce sparse priors but still approximate optimization through a fixed number of iterations [12,13]. Conversely, constructing a local dictionary by adaptively selecting strong observed correlation peaks exposes unregularized projection to extreme-value selection bias on pure noise, mistaking random correlation spikes for jamming.
3. **Coupled metrics masking weak-target distortion and unaligned operating points.** Standard assessments rely on whole-waveform error or peak suppression ratios, which cannot separate cleaner jamming cancellation from unintended target attenuation at low SNR. Likewise, reporting detection probability under a single nominal threshold without realized frame false-alarm rates obscures how preprocessing reshapes the residual tail distribution.

To address these three gaps directly, we develop ReCoVP-Hybrid, a lightweight, model-driven two-stage complex-valued restoration network. We restrict front-end processing strictly to **selective additive jamming cancellation relative to the same-noise interference-free reference**, returning noise integration and detection decisions to matched filtering, coherent Doppler processing, and CFAR. Architecturally, we unite classical variable projection [16,17] with equivariant complex residual learning so that primary cancellation executes in closed form inside an inspectable physical subspace while a compact second stage corrects out-of-span coherent residuals. Our main distinctions and contributions are threefold:

1. **Same-noise selective restoration and orthogonal target-increment decomposition.** We specify that under unweighted squared-error risk the same-noise reference corresponds directly to selective subtraction (while distinguishing this from weighted multi-term training). Using shared-background four-state pairings, we derive an exact coupling identity between aggregate and target residuals, orthogonally split target-increment distortion into common complex-gain bias and orthogonal shape error, and design a four-state joint objective uniting waveform, pulse-compression, target-increment, and range–Doppler tail-peak supervision.
2. **Evidence-gated regularized variable projection with adaptive-dictionary bounds (Stage 1).** Guided by the known LFM template and phase-invariant real features, Stage 1 constructs an adaptive windowed-delay dictionary and assigns positive per-atom diagonal penalties driven by matched energy over a robust noise floor, solving for linear complex coefficients in one closed-form step [16,17]. Unlike black-box convolutions or fixed-step unrolling [12,13], primary subtraction stays inside an inspectable subspace. We prove fixed-representation strict contraction, a samplewise energy bound valid for arbitrary observation-adaptive dictionaries without independence assumptions, and complementary error identities exposing shrinkage bias, representation residual, and target-induced operator switching.
3. **Dual-input complex-equivariant refinement and progressive validation (Stage 2).** Unlike single-input denoisers, Stage 2 conditions on both the preliminary restoration and the component already removed, combining bias-free complex convolutions, phase-invariant multiplicative magnitude gates, and a pulse-level scalar gate to preserve exact global complex-scaling equivariance under ideal normalization and arithmetic. Because both stages share one training instance, refinement effects can be inspected directly. A progressive simulation suite covering mechanism interventions, stratified intensity grids, slice-width scans, shared nominal versus independent threshold calibration, full matched-budget ablations, and multi-batch same-GPU latency profiling establishes both gains and operating limits.

The remainder of this article is organized as follows. Section 2 formulates the multi-pulse signal model, same-noise selective restoration, and four-state target-increment metrics. Section 3 details the two-stage ReCoVP-Hybrid architecture, theoretical guarantees, joint supervision, and asymptotic complexity. Section 4 collects all concrete simulation and implementation parameters and presents the experimental analysis. Section 5 discusses key trade-offs, limitations, and future directions before concluding.

## 2 Signal model and selective restoration problem

To formalize the three gaps identified in Section 1, this section develops a symbolic multi-pulse ISRJ model and its compressed false-target structure, characterizes the same-noise reference, and establishes the four-state orthogonal target-increment decomposition. All concrete radar, dataset, and numerical settings appear in Section 4.1.

### 2.1 Multi-pulse target echo and ISRJ signal model

Consider a coherent pulse-compression radar transmitting an LFM pulse of duration $T_p$, bandwidth $B$, and chirp slope $\mu=B/T_p$. Its complex baseband waveform is

<a id="E001"></a>

$$
x(t)=A_t\,\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp\!\left[j\pi\mu\left(t-\frac{T_p}{2}\right)^2\right], \tag{1}
$$

where $A_t>0$ is the transmit amplitude, and the half-open window $\operatorname{rect}(u)$ equals $1$ for $0\le u<1$ and $0$ otherwise so that adjacent equal-width slices do not overlap at boundaries. Let $v(t)=x(t-\tau_j)e^{j\phi_j}$ denote the intercepted reference signal with interception delay $\tau_j$ and channel phase $\phi_j$. Within a single pulse, a DRFM jammer acquires $N_s$ slices of width $T_w$ at sampling period $T_s$ ($0<T_w<T_s$, duty cycle $D_s=T_w/T_s$). Defining the $n_s$-th sampling gate $w_{n_s}(t)\triangleq\operatorname{rect}\!\big((t-\tau_j-n_sT_s)/T_w\big)$, the gated slice signal and interrupted-sampling repetitive repeater jamming (ISRRJ) take the form [1,6]

<a id="E002"></a>

$$
x_s(t)=\sum_{n_s=0}^{N_s-1}w_{n_s}(t)\,v(t),\qquad
j_{\mathrm{RRJ}}(t)=A_j\,e^{j2\pi\nu_j t}\sum_{m=1}^{M}x_s(t-d_m), \tag{2}
$$

where $A_j$ is the repeater amplitude, $\nu_j$ is an added frequency offset, $M\ge 1$ is the repetition count per slice, and $d_m=T_w+\tau_f+(m-1)(T_w+T_g)$ is the delay of the $m$-th replay (with processing delay $\tau_f$ and inter-replay guard gap $T_g$). Setting $M=1$ yields direct retransmission (ISDRJ). Under cyclic retransmission (ISCRJ), after acquiring slice $n_s$, the jammer replays stored slices $n_s-r$ ($r=0,\dots,\min(n_s,M-1)$) in newest-first order, each delayed relative to its own sampling start by $d_{n_s,r}=T_w+\tau_f+r(T_s+T_w+T_g)$. Unifying all three regimes, the jamming component in pulse $p$ reads

<a id="E003"></a>

$$
j_p(t)=\sum_{\ell}\sum_{r\in\mathcal R_{p\ell}}\beta_{p\ell r}\,w_{p\ell}(t-d_{p\ell r})\,x(t-d_{p\ell r}-\tau_{j,p})\,e^{j2\pi\nu_{p\ell r}t}, \tag{3}
$$

where the index set $\mathcal R_{p\ell}$ and delays $d_{p\ell r}$ reflect the active schedule, $\beta_{p\ell r}$ absorbs the complex forwarding gain and channel phase, and $\nu_{p\ell r}$ is the frequency offset. Equation (3) makes explicit that every ISRJ mode is a linear superposition of windowed, delayed, and frequency-shifted copies of the known transmit template. Figure 1 illustrates the three retransmission schedules.

![Fig. 1](figures/Fig1_isrj_timing.png)

**Fig. 1.** Equal-slot timing schematic of direct (ISDRJ), repetitive (ISRRJ), and cyclic (ISCRJ) interrupted-sampling repeater jamming (drawn for $T_s=4T_w$ and $\tau_f=T_g=0$). Labels $S_1,S_2,S_3$ denote consecutively sampled pulse slices (distinct from the target matrix $\mathbf S$), with newest-first replay in ISCRJ.

Spectrally, the periodic sampling train $p_\infty(t)=\sum_{n_s=-\infty}^{\infty}\operatorname{rect}\!\big((t-n_sT_s)/T_w\big)$ admits the Fourier expansion $p_\infty(t)=\sum_{k=-\infty}^{\infty}H_k e^{j2\pi k t/T_s}$, whose $k$-th harmonic coefficient is

$$
H_k=D_s\operatorname{sinc}(kD_s)e^{-j\pi kD_s},\qquad \operatorname{sinc}(u)\triangleq\frac{\sin(\pi u)}{\pi u}\ \ (\operatorname{sinc}(0)=1).
$$

Because of the linear time–frequency coupling of LFM waveforms, each harmonic offset $k/T_s$ shifts the matched-filter output in delay by $\Delta\tau_k=-k/(\mu T_s)$ (plus $-\nu/\mu$ from an added frequency offset $\nu$). In ISRRJ, the $k=0$ term produces primary false targets spaced in range by $c(T_w+T_g)/2$, while $k\ne 0$ harmonics generate higher-order false targets spaced by $c/(2|\mu|T_s)$, where $c$ is the speed of light [1,2]. Spectral terms also add coherently with their phases under matched filtering, so residuals of comparable total energy can yield distinct correlation peaks. Pulse compression thus spreads temporally intermittent jamming across wide range swaths, whereas canceling interference in the pre-compression baseband I/Q domain keeps its support localized and enables direct use of the known transmit template.

Across a coherent processing interval (CPI) of $P$ pulses with pulse repetition interval $T_r$, consider a single narrowband moving target (radial velocity much smaller than $c$, negligible range migration within one CPI) with complex amplitude $a_0$, round-trip delay $\tau_q$, and Doppler frequency $f_d$. The complex baseband received signal in pulse $p$ is

<a id="E004"></a>

$$
y_p(t)=\underbrace{a_0\,x(t-\tau_q)e^{j2\pi f_d(pT_r+t)}}_{s_p(t)}+j_p(t)+e_p(t),\qquad p=0,\dots,P-1, \tag{4}
$$

where $e_p(t)$ represents complex Gaussian receiver noise. Equation (3) allows jamming parameters to vary across pulses and permits partial-CPI jamming; because the front-end restorer acts pulse by pulse, neither inter-pulse coherence nor incoherence of the jammer is assumed, and mode labels are used strictly for stratified evaluation.

### 2.2 Same-noise reference and selective restoration

Sampling each pulse at rate $f_s$ on the grid $t_n=n/f_s$ ($n=0,\dots,N-1$, with discrete transmit template length $N_p<N$) and stacking pulses row-wise yields the discrete observation matrix and its **same-noise interference-free reference** $\mathbf U$:

<a id="E005"></a>

$$
\mathbf Y=\mathbf S+\mathbf J+\mathbf E=\mathbf U+\mathbf J\in\mathbb C^{P\times N},\qquad
\mathbf U\triangleq\mathbf S+\mathbf E,\qquad
F_\theta(\mathbf y)-\mathbf u=\mathbf j-C_\theta(\mathbf y), \tag{5}
$$

with i.i.d. entries $E_{p,n}\sim\mathcal{CN}(0,\sigma_e^2)$, single-pulse vectors $\mathbf y,\mathbf s,\mathbf j,\boldsymbol\epsilon,\mathbf u\in\mathbb C^N$, restorer $F_\theta:\mathbb C^N\to\mathbb C^N$, and subtracted correction $C_\theta(\mathbf y)\triangleq\mathbf y-F_\theta(\mathbf y)$.

Compared with noise-free target supervision, (5) provides two foundational properties:

- **Conditional-mean optimality and scope caveat.** For random observations with finite second moments, conditional expectation minimizes unweighted squared-error risk $\mathbb E[\|\widehat{\mathbf U}-\mathbf U\|_F^2]$, giving $\mathbb E[\mathbf U\mid\mathbf Y]=\mathbf Y-\mathbb E[\mathbf J\mid\mathbf Y]$ and corresponding directly to subtracting the conditional jamming mean. In contrast, both a noise-free target reference $\mathbf S$ and an independent-noise reference $\mathbf S+\mathbf E'$ (zero-mean $\mathbf E'$ independent of $\mathbf Y$) collapse to $\mathbb E[\mathbf S\mid\mathbf Y]$, forcing implicit full-window denoising and target-presence decisions at the front end. Because practical training incorporates sample-dependent normalization and auxiliary loss terms (Section 3.4), (5) defines the ideal unweighted target rather than guaranteeing that the trained network attains that exact conditional mean or leaves the receiver-noise distribution strictly unchanged.
- **Clean/jammed orthogonal split.** Partitioning indices into disjoint unjammed and jammed sets $\Omega_{\mathrm{clean}}=\{(p,n):J_{p,n}=0\}$ and $\Omega_{\mathrm{jam}}=\{(p,n):J_{p,n}\ne 0\}$ splits total squared error orthogonally into

$$
\|\widehat{\mathbf U}-\mathbf U\|_F^2=\sum_{(p,n)\in\Omega_{\mathrm{clean}}}|C_\theta(\mathbf Y)_{p,n}|^2+\sum_{(p,n)\in\Omega_{\mathrm{jam}}}|J_{p,n}-C_\theta(\mathbf Y)_{p,n}|^2.
$$

The ideal correction $\mathbf J$ vanishes identically on $\Omega_{\mathrm{clean}}$, leaving the realized receiver noise intact for matched filtering, coherent integration, and CFAR detection.

### 2.3 Shared-background four-state decomposition and metrics

At low SNR and high jamming-to-signal ratio (JSR), aggregate waveform error $\|\widehat{\mathbf U}-\mathbf U\|_F^2$ is dominated by noise and residual interference, hiding whether a weak overlapping target survives. Because the jammer intercepts the transmitted waveform rather than the target scatterer return, we fix $(\mathbf S,\mathbf J,\mathbf E)$ per physical parent scene and construct four paired states and references:

<a id="E006"></a>

$$
\mathbf Y_{ab}=a\mathbf S+b\mathbf J+\mathbf E,\qquad
\mathbf U_{ab}=a\mathbf S+\mathbf E,\qquad
(a,b)\in\{0,1\}^2, \tag{6}
$$

where $a,b$ indicate target and interference presence, respectively (single-pulse vectors $\mathbf y_{00}=\boldsymbol\epsilon$, $\mathbf y_{10}=\mathbf s+\boldsymbol\epsilon$, $\mathbf y_{01}=\mathbf j+\boldsymbol\epsilon$, and $\mathbf y_{11}=\mathbf s+\mathbf j+\boldsymbol\epsilon$). This pairing serves strictly offline supervision and diagnosis; at inference, the processor sees only one pulse at a time and must be invoked separately on $\mathbf Y_{11}$ and $\mathbf Y_{01}$.

Let $\widehat{\mathbf U}_{ab}=F_\theta(\mathbf Y_{ab})$, define the **target output increment** $\mathbf D\triangleq\widehat{\mathbf U}_{11}-\widehat{\mathbf U}_{01}$ (pulse-level $\mathbf d\triangleq F_\theta(\mathbf y_{11})-F_\theta(\mathbf y_{01})$), and write the target-absent and target-present jammed residuals as $\mathbf E_{01}\triangleq\widehat{\mathbf U}_{01}-\mathbf E$ and $\mathbf E_{11}\triangleq\widehat{\mathbf U}_{11}-\mathbf U_{11}$. With $\mathbf E_{11}=\mathbf E_{01}+(\mathbf D-\mathbf S)$, pulse-level $\boldsymbol\eta\triangleq\mathbf d-\mathbf s=-[C_\theta(\mathbf y_{11})-C_\theta(\mathbf y_{01})]$, and the Frobenius inner product $\langle\mathbf U_1,\mathbf U_2\rangle\triangleq\operatorname{tr}(\mathbf U_1^H\mathbf U_2)$ (conjugate-linear in the first slot, linear in the second), we obtain

<a id="E007"></a>

$$
\boldsymbol\eta=\mathbf d-\mathbf s=\mathbf e_{11}-\mathbf e_{01},\qquad
\|\mathbf E_{11}\|_F^2=\|\mathbf E_{01}\|_F^2+\|\mathbf D-\mathbf S\|_F^2+2\operatorname{Re}\langle\mathbf E_{01},\mathbf D-\mathbf S\rangle. \tag{7}
$$

Because the cross term $2\operatorname{Re}\langle\mathbf E_{01},\mathbf D-\mathbf S\rangle$ can be negative, small aggregate error $\|\mathbf E_{11}\|_F^2$ does not guarantee small target error $\|\mathbf D-\mathbf S\|_F^2$. For any nonzero $\mathbf S$, project $\mathbf D$ orthogonally onto $\mathbf S$ with common complex gain $g\triangleq\langle\mathbf S,\mathbf D\rangle/\|\mathbf S\|_F^2=r_g e^{j\vartheta}$ ($r_g=|g|\ge 0$) and orthogonal residual $\mathbf Q\triangleq\mathbf D-g\mathbf S$. Since $\langle\mathbf S,\mathbf Q\rangle=\langle\mathbf S,\mathbf D\rangle-g\|\mathbf S\|_F^2=0$, the normalized **target-increment distortion** $D_S$ separates exactly as

<a id="E008"></a>

$$
D_S\triangleq\frac{\|\mathbf D-\mathbf S\|_F^2}{\|\mathbf S\|_F^2}
=\underbrace{|g-1|^2}_{\text{common gain error}}+\underbrace{\frac{\|\mathbf Q\|_F^2}{\|\mathbf S\|_F^2}}_{\text{orthogonal shape error}},\qquad
|g-1|^2=(r_g-1)^2+2r_g(1-\cos\vartheta). \tag{8}
$$

Here $(r_g-1)^2$ measures amplitude scaling, $2r_g(1-\cos\vartheta)$ captures common phase shift (interpreted by continuity at $g=0$), and the orthogonal shape term quantifies local waveform distortion unexplainable by any single complex scalar. These components capture distinct physical mechanisms and can move in opposite directions under refinement.

Across the four states, we track whole-waveform error $E_U$, pooled interference-free modification $E_0$, and pure-noise relative modification $E_\epsilon$ (with numerical floor $\varepsilon_0>0$):

<a id="E009"></a>

$$
E_U=\frac{\|\widehat{\mathbf U}_{11}-\mathbf U\|_F^2}{\max(\|\mathbf U\|_F^2,\varepsilon_0)},\qquad
E_0=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2+\|\widehat{\mathbf U}_{10}-\mathbf U\|_F^2}{\max(\|\mathbf E\|_F^2+\|\mathbf U\|_F^2,\varepsilon_0)},\qquad
E_\epsilon=\frac{\|\widehat{\mathbf U}_{00}-\mathbf E\|_F^2}{\max(\|\mathbf E\|_F^2,\varepsilon_0)}. \tag{9}
$$

In the pulse-compression domain, each pulse is matched-filtered with the $N_p$-sample transmit template over valid lag indices $0\le k\le N-N_p$. Denoting the $P$-pulse averaged range power of $\mathbf V$ by $P_{\mathbf V}[k]$ and the target-only peak index by $k_\star$, we follow Meng et al. [18] and define the signal-to-jamming ratio improvement factor (SJRIF) as

<a id="E010"></a>

$$
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat{\mathbf U}_{11}}[k_\star]}{\max_{k\ne k_\star}P_{\widehat{\mathbf U}_{11}}[k]}-10\log_{10}\frac{P_{\mathbf Y_{11}}[k_\star]}{\max_{k\ne k_\star}P_{\mathbf Y_{11}}[k]}. \tag{10}
$$

Under oversampling ($\rho_{\mathrm{os}}=f_s/B>1$), main-lobe samples immediately adjacent to $k_\star$ retain substantial amplitude. Because the denominator may reflect main-lobe shoulders, sidelobes, noise, or residual jamming, SJRIF quantifies net peak-to-strongest-off-target contrast gain rather than a direct ratio of canceled jamming energy. Together, (3), (5), and (7) directly guide the two-stage architecture in Section 3.

## 3 Proposed ReCoVP-Hybrid methodology

Building on (3) and (5), this section presents the architecture, analytical properties, joint loss, and asymptotic complexity of ReCoVP-Hybrid in purely symbolic form. Concrete channel widths, atom counts, regularization constants, loss weights, and training schedules appear in Section 4.1 (Table 2).

### 3.1 Two-stage overall framework and symmetry division

Equation (3) states that dominant ISRJ is a linear combination of windowed, delayed copies of the known LFM template. Rather than letting a black-box convolutional network modify arbitrary time samples without template constraints, or using fixed-step deep unrolling to approximate an iterative solver [12,13], ReCoVP-Hybrid splits the selective subtraction in (5) into **structured variable projection** followed by **complex-valued equivariant residual refinement** (Fig. 2):

<a id="E011"></a>

$$
\widehat{\mathbf j}_1=\mathcal S_1(\mathbf y),\qquad
\widehat{\mathbf u}_1=\mathbf y-\widehat{\mathbf j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1),\qquad
\widehat{\mathbf u}=\widehat{\mathbf u}_1-\boldsymbol\delta_2, \tag{11}
$$

with total correction $C_\theta(\mathbf y)=\widehat{\mathbf j}_1+\boldsymbol\delta_2$. Stage 1 ($\mathcal S_1$) constructs an observation-adaptive windowed-delay LFM dictionary and computes complex jamming coefficients in closed form via evidence-gated variable projection, confining primary cancellation to an inspectable physical subspace. Stage 2 ($\mathcal S_2$) operates outside that column span; by receiving both the preliminary restoration $\widehat{\mathbf u}_1$ (remaining structure) and the removed component $\widehat{\mathbf j}_1$ (canceled jamming), it suppresses coherent residuals left by missed slices, unmodeled frequency offsets, and shrinkage. At inference, only the raw received pulse and transmit template are supplied, with no target-location or jamming-support priors.

![Fig. 2](figures/Fig2_overview_en.png)

**Fig. 2.** Two-stage architecture of ReCoVP-Hybrid. Evidence-gated variable projection produces the preliminary restoration $\widehat{\mathbf u}_1$ and removed estimate $\widehat{\mathbf j}_1$ from the jammed pulse $\mathbf y$; Stage 2 jointly processes $(\widehat{\mathbf u}_1,\widehat{\mathbf j}_1)$ to refine out-of-dictionary residuals $\boldsymbol\delta_2$ and output $\widehat{\mathbf u}$. Top traces show in-phase waveforms from a single simulated pulse (reference and estimate share the same time window and amplitude scale), and the lower-left inset shows the clean LFM template $\mathbf p$. *Note*: In the original vector graphic, $T$ denotes pulse length $N$ in the text with column count set to the instantiation in Section 4.1, and the embedded sub-label "4 levels, Fig. 2" is an earlier cross-figure reference corresponding to the four-level complex residual U-Net specified in Section 3.3 and Table 2.

Real and complex paths follow a strict symmetry division. Decisions that must stay invariant under global phase rotation (peak selection, delay refinement, local window supports, regularization weights, and gates) rely exclusively on phase-invariant real features. Operations that maintain complex phase coherence (atom synthesis, linear coefficient solving, and residual reconstruction) stay strictly within bias-free complex arithmetic.

### 3.2 Stage 1: Matched-filter-guided dictionary and evidence-gated variable projection

To accommodate wide target and jamming dynamic ranges, every nonzero pulse $\mathbf y$ undergoes root-mean-square (RMS) normalization (zero input sets $r=1,\mathbf x=\mathbf 0$), with internal inference computed in normalized coordinates and outputs rescaled by $r(\mathbf y)$:

<a id="E012"></a>

$$
r(\mathbf y)=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad \mathbf x=\frac{\mathbf y}{r(\mathbf y)}. \tag{12}
$$

Denoting the unit-energy transmit template by $\widetilde{\mathbf p}$ and its matched correlation magnitude by $\mathbf a=|\mathbf x\star\widetilde{\mathbf p}|$, we form four algebraically defined phase-invariant real channels and feed them into a multiscale 1D U-Net [19] with group normalization [20] and ReLU activations to extract shared features $\mathbf h\in\mathbb R^{C_s\times N}$:

<a id="E013"></a>

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad \ell_n=x_nx_{n-1}^{*}\ \ (\ell_0=0). \tag{13}
$$

These components represent envelope transitions (slice edges), template correlation strength, and local instantaneous frequency. Multiplying $\mathbf x$ by any unit-modulus factor $e^{j\varphi}$ cancels identically in both magnitudes and the lag product $\ell_n$.

**Adaptive windowed local dictionary.** Local max-pooling over interior indices of $\mathbf a$ selects the top $K$ peaks separated by at least $\Delta_{\min}$ samples as integer candidate indices $n_k$ (distinct from magnitudes $a_n$; shortfalls are filled in descending magnitude order, breaking ties by smaller index). For each candidate, local neighborhood features, pooled global features, normalized index, and peak height form a descriptor $\widetilde{\mathbf h}_k$. A lightweight multilayer perceptron $f_\tau$ predicts a bounded sub-sample shift absorbing fractional delays and modest frequency-offset peak drift while capping displacement at $\pm\Delta_\tau$ to prevent hopping to unrelated peaks:

<a id="E014"></a>

$$
\tau_k=n_k+\Delta_\tau\tanh\big(f_\tau(\widetilde{\mathbf h}_k)\big). \tag{14}
$$

Applying a linear phase shift to the zero-padded template spectrum $\widetilde{\mathbf P}$ over the $N_{\mathrm{fft}}$-point discrete Fourier frequency grid $\mathbf f$ (in transform order, cycles per sample), followed by inverse FFT and truncation $\mathcal T_N$ to the first $N$ samples, generates each fractional-delay template:

<a id="E015"></a>

$$
\mathbf t_k=\mathcal T_N\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\!\Big[\widetilde{\mathbf P}\odot\exp(-j2\pi\mathbf f\tau_k)\Big]. \tag{15}
$$

To estimate each atom's active retransmission window, the conjugate dechirped product $\mathbf x\odot\mathbf t_k^*$ passes through moving-average filters at $S_w$ temporal scales, yielding $3S_w$ candidate-specific channels (magnitude plus real and imaginary lag products per scale): slices originating from $\mathbf t_k$ exhibit nearly constant envelope and zero lag phase, whereas unmatched segments rotate rapidly and average down. Concatenated with $\mathbf h$, these channels drive a shared window network (pointwise convolution, sigmoid, local smoothing, and peak normalization with floor $\epsilon_m>0$) to produce $\mathbf m_k\in[0,1]^N$. Column normalization (with stabilizer $\varepsilon_b>0$) yields the dictionary:

<a id="E016"></a>

$$
\mathbf b_k=\frac{\mathbf m_k\odot\mathbf t_k}{\|\mathbf m_k\odot\mathbf t_k\|_2+\varepsilon_b},\qquad
\mathbf B=[\mathbf b_1,\dots,\mathbf b_K]\in\mathbb C^{N\times K}. \tag{16}
$$

Individual atoms need not correspond one-to-one with physical retransmission slices. However, under very narrow slices whose per-pulse replay count exceeds the fixed budget $K$, uncovered jamming energy passes into the out-of-span residual $\mathbf j_\perp$ in (20).

**Evidence-gated regularized variable projection.** Unregularized projection onto $\mathbf B$ suffers both ill-conditioning of $\mathbf G=\mathbf B^H\mathbf B$ and **adaptive peak-selection bias**. We therefore compute a robust noise-variance estimate $\widehat\sigma^2$ via $I_{\mathrm{rob}}$ inverse-distance-weighted center iterations on $\mathbf x$, taking the median squared distance divided by $\ln 2$ (the exact median calibration factor for circular complex Gaussian magnitude squared). With evidence ratio $\rho_k=|\mathbf b_k^H\mathbf x|^2/\widehat\sigma^2$ and learned regularization adjustment $v_k$, we construct positive diagonal penalties:

<a id="E017"></a>

$$
z_k=v_k+\kappa_r\big[\ln(1+\rho_0)-\ln(1+\rho_k)\big],\qquad
\lambda_k=\lambda_0+\exp\!\big\{z_{\max}\tanh(z_k/z_{\max})\big\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\dots,\lambda_K), \tag{17}
$$

where $\kappa_r>0$ controls slope, $\rho_0>0$ sets the default evidence pivot, $z_{\max}>0$ bounds the exponent, and $\lambda_0>0$ imposes a strict floor. For fixed $v_k$, $\lambda_k$ decreases monotonically with $\rho_k$; at $v_k=0$, zero evidence ($\rho_k=0$) triggers strong default shrinkage, $\rho_k=\rho_0$ zeroes the log-ratio offset ($\lambda_k=\lambda_0+1$), and strong jamming ($\rho_k\gg\rho_0$) relaxes regularization rapidly. Because $\boldsymbol\Lambda\succ 0$, complex ridge regression conditional on $(\mathbf B,\boldsymbol\Lambda)$ forms a strictly convex quadratic subproblem with a unique closed-form variable-projection solution [16,17]:

<a id="E018"></a>

$$
\widehat{\mathbf c}=\arg\min_{\mathbf c\in\mathbb C^K}\!\left(\|\mathbf x-\mathbf B\mathbf c\|_2^2+\mathbf c^H\boldsymbol\Lambda\mathbf c\right)=(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H\mathbf x,\qquad
\widehat{\mathbf j}_1=r\mathbf B\widehat{\mathbf c}=\mathbf P\mathbf y,\quad \mathbf P\triangleq\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\mathbf B^H. \tag{18}
$$

The linear system is solved directly in double-precision complex arithmetic without explicit matrix inversion, and gradients propagate analytically through the solve to the delay, window, and regularization heads. Unlike fixed-step unrolling [12,13], one exact solve eliminates all linear coefficients so the compact parameter budget focuses purely on nonlinear support estimation.

**Contraction, samplewise bound, and error identities.** Let $\lambda_{\min}=\min_k\lambda_k>0$. Stage 1 obeys three analytical properties. First, for **strict contraction under fixed representations**, set $\mathbf A=\mathbf B\boldsymbol\Lambda^{-1/2}$ with nonzero singular values $\gamma_k>0$. Then $\mathbf P=\mathbf A(\mathbf A^H\mathbf A+\mathbf I_K)^{-1}\mathbf A^H$ is Hermitian positive semidefinite with nonzero eigenvalues $\gamma_k^2/(1+\gamma_k^2)\in(0,1)$, so $\mathbf P$ is strictly contractive and $\mathbf I_N-\mathbf P$ is nonexpansive. For complex white noise independent of the representation, the conditional ratio of expected correction energy to input energy is $\operatorname{tr}(\mathbf P^2)/N < K/N$. By contrast, selecting the $K$ largest of independent exponential energies yields an order-statistic scale near $K[1+\ln(N/K)]/N$ (because real candidates are correlated, this serves strictly as an order-of-magnitude benchmark).

Second, for an **observation-dependent dictionary**, a samplewise bound holds without any independence assumption. By (16), $\|\mathbf b_k\|_2<1$ implies $\|\mathbf G\|_2\le\operatorname{tr}\mathbf G\le K$, and $\mathbf G\succeq 0$ gives $\|(\mathbf G+\boldsymbol\Lambda)^{-1}\|_2\le 1/\lambda_{\min}$. Combining $\|\mathbf B^H\mathbf x\|_2^2=\widehat\sigma^2\sum_{k=1}^K\rho_k$ with $\|\mathbf y\|_2^2=r^2 N$ yields

<a id="E019"></a>

$$
\frac{\|\widehat{\mathbf j}_1\|_2^2}{\|\mathbf y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19}
$$

On noise-only or weak-evidence pulses, high $\lambda_{\min}$ and small $\rho_k$ jointly constrain relative modification to a tight envelope.

Third, splitting the true jammer orthogonally as $\mathbf j=\mathbf B\mathbf c^\star+\mathbf j_\perp$ ($\mathbf B^H\mathbf j_\perp=\mathbf 0$), and writing $\mathbf P_0=\mathbf P(\mathbf y_{01})$ and $\mathbf P_1=\mathbf P(\mathbf y_{11})$ for operators recomputed before and after target insertion, yields the **complementary error identities**:

<a id="E020"></a>

$$
\widehat{\mathbf u}_1-\mathbf u=\underbrace{\mathbf B(\mathbf B^H\mathbf B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\mathbf c^\star}_{\text{shrinkage bias}}+\underbrace{\mathbf j_\perp}_{\text{representation residual}}-\underbrace{\mathbf P(\mathbf s+\boldsymbol\epsilon)}_{\text{target and noise leakage}},\qquad
\boldsymbol\eta_1=-\mathbf P_1\mathbf s-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}. \tag{20}
$$

The first identity motivates Stage 2 directly: neither regularization shrinkage nor out-of-span energy $\mathbf j_\perp$ can be removed within Stage 1 alone. The second shows that adaptive dictionary construction introduces operator switching $-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}$ alongside direct target attenuation $-\mathbf P_1\mathbf s$, necessitating separate evaluation on $\mathbf y_{11}$ and $\mathbf y_{01}$ with paired target-increment supervision.

### 3.3 Stage 2: Dual-input complex-equivariant residual refinement

Unlike single-input denoisers, Stage 2 ingests two normalized complex channels $(\mathbf r_1,\mathbf j_1)=(\widehat{\mathbf u}_1/r,\widehat{\mathbf j}_1/r)$, exposing both what remains and what Stage 1 canceled. This dual conditioning helps distinguish jammer-linked coherent residuals from isolated target returns. The backbone is a multiscale bias-free complex residual U-Net [19,21] using average pooling for downsampling, separate real/imaginary linear interpolation for upsampling, and stacked multi-dilation complex blocks at the bottleneck to span cross-slice correlations in repetitive and cyclic jamming.

Additive biases or component-wise activations break commutation with global phase rotation $e^{j\varphi}$. Every complex convolution is therefore bias-free, and all nonlinearity resides in a phase-invariant real multiplicative magnitude gate $\mathbf g$:

<a id="E021"></a>

$$
\mathbf W*\mathbf z=(\mathbf W_R*\mathbf z_R-\mathbf W_I*\mathbf z_I)+j(\mathbf W_R*\mathbf z_I+\mathbf W_I*\mathbf z_R),\qquad
\mathbf z^+=\mathbf g\odot\mathbf v,\quad \mathbf g=\operatorname{sigmoid}\!\Big(\operatorname{SiLU}\big(\mathcal K[\ln(|\mathbf v|_\varepsilon+\varepsilon_l),\,\boldsymbol\psi]\big)\Big), \tag{21}
$$

where $\mathbf W=\mathbf W_R+j\mathbf W_I$, $\mathbf v=\mathbf W*\mathbf z$, $|v|_\varepsilon=\sqrt{|v|^2+\varepsilon_v}$ ($\varepsilon_v,\varepsilon_l>0$), and $\mathcal K$ is a real convolution. The six algebraically defined conditioning channels $\boldsymbol\psi$ consist of the log magnitudes of $\mathbf r_1$ and $\mathbf j_1$, the real and imaginary lag products of $\mathbf r_1$, and the real and imaginary cross products $\mathbf r_1\odot\mathbf j_1^*$ capturing inter-stage relative amplitude and phase (average-pooled at coarser scales). Thus $\mathbf g$ rescales magnitudes strictly without distorting phase.

Because $\operatorname{SiLU}(u)=u/(1+e^{-u})$ has a global minimum near $-0.27846$, each layerwise gate is strictly bounded within $\mathbf g\in[0.4308,1)$ (exact minimum $\approx 0.43083$). Layerwise gates can attenuate features smoothly but **cannot silence the refinement branch on interference-free pulses alone**. We therefore multiply the decoder's single-channel complex proposal $\widetilde{\boldsymbol\delta}$ by a pulse-level scalar gate $\alpha$ driven by invariant pulse statistics $\widetilde{\mathbf h}_\alpha$ (per-channel mean, standard deviation, and upper quantile of $\boldsymbol\psi$, concatenated with Stage 1 energy ratio $\|\widehat{\mathbf j}_1\|_2^2/\|\mathbf y\|_2^2$ and the pulse-compression peak-to-average power ratio of $\widehat{\mathbf u}_1$):

<a id="E022"></a>

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\widetilde{\mathbf h}_\alpha)\big)\in(0,1),\qquad
\boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta},\qquad
F_\theta(c\,\mathbf y)=c\,F_\theta(\mathbf y)\quad (\forall\, c\in\mathbb C\setminus\{0\}). \tag{22}
$$

**Global complex-scaling equivariance and theoretical boundaries.** Scaling $\mathbf y$ by any nonzero $c=|c|e^{j\varphi}$ removes $|c|$ in (12), leaving only $e^{j\varphi}$. All real conditioning features $\boldsymbol\phi_n,\boldsymbol\psi$, $\widehat\sigma^2$, $\mathbf B$, $\boldsymbol\Lambda$, $\mathbf g$, and $\alpha$ remain strictly unchanged, while (18), (21), average pooling, and complex linear upsampling commute with $e^{j\varphi}$. Rescaling by $|c|r$ establishes exact equivariance (22) under homogeneous normalization, exact arithmetic, and a consistent tie rule, freeing the compact network from relearning arbitrary initial phases or gain scales. Two theoretical boundaries hold: Stage 2 exits $\operatorname{span}(\mathbf B)$, so (19) governs only the first stage rather than $\widehat{\mathbf u}$; and strong positive-SNR target echoes also match $\widetilde{\mathbf p}$ closely, meaning matched evidence alone cannot guarantee target preservation. Both are tested directly in Section 4.

### 3.4 Four-state joint supervision and asymptotic complexity

Over the paired states in (6), let $\mathbf j^\star_{ab}=b\,\mathbf j$ and $\mathbf u_{ab}=a\mathbf s+\boldsymbol\epsilon$ ($ab\in\{00,10,01,11\}$). Each stage's correction $C$ is supervised by four complementary loss terms (with floor $\varepsilon_L>0$):

<a id="E023"></a>

$$
\begin{aligned}
\mathcal L_{\mathrm{wav}}(C)&=\left\langle\frac{\|C(\mathbf y_{ab})-\mathbf j^\star_{ab}\|_2^2}{\max(\|\mathbf u_{ab}\|_2^2,\varepsilon_L)}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=\left\langle\frac{\|\mathcal H[C(\mathbf y_{ab})-\mathbf j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\mathbf u_{ab}\|_2^2,\varepsilon_L)}\right\rangle,\\
\mathcal L_{\mathrm{tar}}(C)&=\left\langle\frac{\|C(\mathbf y_{11})-C(\mathbf y_{01})\|_2^2}{\max(\|\mathbf s\|_2^2,\varepsilon_L)}\right\rangle,\qquad
\mathcal L_{\mathrm{tail}}(C)=\frac{1}{q_0}\left\langle\Big[\tau_q\ln\!\big(1+e^{(q_l-q_0)/\tau_q}\big)-\tau_q\ln 2\Big]_+\right\rangle_{l=1,\dots,L_t},
\end{aligned} \tag{23}
$$

where $\langle\cdot\rangle$ averages over training records, pulses, and applicable states, $\mathcal H$ is the zero-padded matched-filter correlation operator, and $[x]_+=\max(x,0)$. Their roles are distinct:

- $\mathcal L_{\mathrm{wav}}$ enforces time-domain cancellation on jammed states ($b=1$) and transparency on clean states ($b=0,\ \mathbf j^\star_{a0}=\mathbf 0$), normalized by reference energy to balance gradients across SNR.
- $\mathcal L_{\mathrm{pc}}$ adds pulse-compression supervision following CVED-Net [11] to preserve matched-filter main-lobe and sidelobe fidelity.
- $\mathcal L_{\mathrm{tar}}$ penalizes $C(\mathbf y_{11})-C(\mathbf y_{01})=-\boldsymbol\eta$ from (7), directly curbing target distortion and the operator-switching term in (20).
- $\mathcal L_{\mathrm{tail}}$ targets sparse coherent peaks that drive downstream CFAR frame false alarms: it transforms the target-absent jamming residual $\mathbf e_{01}=\mathbf j-C(\mathbf y_{01})$ into a range–Doppler power map, takes the top $L_t$ peaks $q_l$ (in dB relative to the realized noise mean power) over valid range indices $\mathcal I_{\mathrm{val}}$, and applies a shifted softplus with smoothing scale $\tau_q>0$ (in dB) strictly above the ideal CA-CFAR threshold $q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)]$, where $N_r$ is the reference-cell count and $p_0$ is the nominal cell false-alarm rate.

The single-stage and joint objectives are

<a id="E024"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+\omega_{\mathrm{pc}}\mathcal L_{\mathrm{pc}}(C)+\omega_{\mathrm{tar}}\mathcal L_{\mathrm{tar}}(C)+\omega_{\mathrm{tail}}\mathcal L_{\mathrm{tail}}(C),\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+\omega_{\mathrm{aux}}\mathcal L_{\mathrm{stage}}(C_1), \tag{24}
$$

with $C_1=\widehat{\mathbf j}_1$ and $C_{\mathrm{final}}=\widehat{\mathbf j}_1+\boldsymbol\delta_2$. Fixed weights $\omega_{\mathrm{pc}},\omega_{\mathrm{tar}},\omega_{\mathrm{tail}}\ge 0$ balance dual-domain fidelity, target protection, and tail suppression, while auxiliary supervision ($\omega_{\mathrm{aux}}>0$) prevents Stage 1 from collapsing during end-to-end training so that it continues handling primary structured cancellation. Both stages are trained jointly via first-order adaptive moment estimation (Adam) [22].

**Asymptotic computational complexity.** Per pulse, FFT-based template correlation and $K$ fractional-delay templates require $O(KN_{\mathrm{fft}}\log N_{\mathrm{fft}})$ operations, assembling $\mathbf B^H\mathbf B$ costs $O(NK^2)$, solving the double-precision $K\times K$ positive-definite system costs $O(K^3)$, and both 1D convolutional backbones scale as $O(N)$. At matched parameter count, Stage 1's structured transforms and double-precision solve thus carry higher single-CPI overhead than pure single-precision convolutions, though fixed kernel-launch costs amortize effectively across larger pulse batches. Concrete implementation settings and empirical evidence follow in Section 4.

## 4 Simulation experiments and analysis

Experiments are organized as a progressive evidence chain. Section 4.1 collects all concrete waveform, protocol, and implementation parameters. Section 4.2 examines representative range–Doppler outputs and inter-pulse phase coherence. Section 4.3 maps weak-signal transition and slice-width boundaries. Section 4.4 benchmarks against five baselines under both a shared nominal threshold and independent threshold calibration. Section 4.5 verifies internal mechanisms, within-instance stagewise decomposition, and full paired retraining ablations and holdouts. Section 4.6 assesses interference-free preservation, multi-seed stability, and same-GPU latency.

### 4.1 Simulation setup, implementation details, and protocols

Tables 1 and 2 consolidate all waveform parameters, benchmark denominators, and architectural and optimization hyperparameters corresponding to the symbols in Sections 2 and 3. Across all benchmarks, 1,804 protocol conditions are defined (145 main, 150 dense, 55 and 1,450 width, and 4 topics), each evaluated over its own denominator without cross-protocol pooling. At $B=30\text{ MHz}$, $f_s=60\text{ MHz}$ ($\rho_{\mathrm{os}}=2$), and $N_p=600$ ($T_p=10\ \mu\text{s}$), the ideal rectangular-envelope sinc approximation places samples adjacent to the peak about $3.92\text{ dB}$ below the peak; combining 600-sample matched filtering with 8-pulse coherent integration yields a theoretical processing gain of $10\log_{10}(600\times 8)\approx 36.81\text{ dB}$ relative to one complex white-noise sample.

**Table 1. Radar waveform settings, detection criteria, and evaluation protocols**

| Item | Concrete setting, physical parents, and purpose |
| --- | --- |
| Waveform and grid | Bandwidth $B=30\text{ MHz}$, sampling rate $f_s=60\text{ MHz}$, duration $T_p=10\ \mu\text{s}$, template $N_p=600$ samples; $P=8$ pulses/CPI, $N=1800$ samples/pulse, valid lags $0\le k\le 1200$. |
| Nominal detector | 2D CA-CFAR [23], nominal cell $p_0=10^{-6}$, $N_r=436$ reference cells ($q_0\approx 11.47\text{ dB}$); evaluation denominator floor $\varepsilon_0=10^{-24}$. |
| SNR strata and rules | Extreme $[-30,-20)\text{ dB}$, ordinary $[-20,0]\text{ dB}$ ($-20\text{ dB}$ included), positive $>0\text{ dB}$ reported separately. Target window hit = detection; any alarm in valid unpopulated region = one frame FA. |
| Dev set (DEV256) | 256 parents; used for endpoint selection, eight-seed dispersion, mechanism checks, and per-scene stage distributions. |
| Indep. cal. / eval. | 1,024 / 2,048 disjoint parents; per-method threshold fit at 1%, 2%, 5%, and 10% frame FA targets, then realized $P_D$/FA. |
| Main grid | 256 parents/cell, 145 cells $\times$ 3 modes equal-weighted: 29 SNRs ($-30$ to $+20\text{ dB}$) $\times$ 5 JSRs ($0,10,20,30,35\text{ dB}$). |
| Dense grid | 512 parents/cell, 150 cells $\times$ 3 modes equal-weighted: 15 SNRs ($-30$ to $-20$ step 1, plus $-15,-10,-5,0\text{ dB}$) $\times$ 10 JSRs ($-10$ to $35\text{ dB}$). |
| Width and topics | Reference energy-defined width scan: 55 cells (11 SNRs $-20$ to $0\text{ dB}$ $\times$ 5 widths $0.10$–$1.20\ \mu\text{s}$, $M=2$, JSR $20\text{ dB}$); extended support-defined scan: 1,450 cells (128 parents each). Four ISRRJ coherence topics $\times$ 16 parents; controlled grid: 48 cells $\times$ 128 parents. |

**Table 2. Implementation and training hyperparameters of ReCoVP-Hybrid (57,525 effective real parameters; each complex weight counts as two reals)**

| Module or group | Concrete setting |
| --- | --- |
| Parameter budget | 28,948 in Stage 1 and 28,577 in Stage 2, totaling 57,525 effective real parameters. |
| Shared feature U-Net | 3-level real 1D U-Net (widths $4\to 13\to 26\to 44$, $C_s=13$, scales $N\to N/4$), GN + ReLU, skip connections. |
| Peak and delay head | 13-pt max-pool on $[2,N-3]$, minimum gap $\Delta_{\min}=6$, $K=16$; MLP $59\to 64\to 1$, $\Delta_\tau=2$; FFT length $N_{\mathrm{fft}}=4096$. |
| Window and dictionary | $S_w=3$ (5, 15, and 31 moving averages, 9 dechirped channels); pointwise conv $22\to 12\to 1$, sigmoid, 3-pt smooth, peak norm floor $\epsilon_m=0.05$, column offset $\varepsilon_b=10^{-12}$. |
| Regularizer and solve | $I_{\mathrm{rob}}=3$ IDW center iterations; head $61\to 16\to 1$; $\kappa_r=2,\ \rho_0=8,\ z_{\max}=30,\ \lambda_0=10^{-4}$ ($\lambda_k\approx 78.51$ at $v_k=\rho_k=0$); double-precision complex direct solve. |
| Noise-only references | Fixed noise-independent span bound $K/N=0.89\%$; independent exponential order-statistic approximation $K[1+\ln(N/K)]/N\approx 5.09\%$. |
| Complex refiner | 4-level bias-free complex conv (widths $9/13/17/21$, $N\to N/8$), bottleneck dilations $1/2/4$, avg-pool / linear upsample; $\varepsilon_v=10^{-14},\ \varepsilon_l=10^{-3}$. |
| Pulse scalar gate | 20-D $\widetilde{\mathbf h}_\alpha$: mean/SD/P95 of 6-ch $\boldsymbol\psi$ (18) + Stage 1 energy ratio + $\widehat{\mathbf u}_1$ PC PAPR; MLP $20\to 4\to 1$. |
| Loss and tail term | $(\omega_{\mathrm{pc}},\omega_{\mathrm{tar}},\omega_{\mathrm{tail}},\omega_{\mathrm{aux}})=(0.1,1.0,0.05,0.25)$; $\varepsilon_L=10^{-12}$; $\tau_q=3\text{ dB}$, $L_t=8$, $\mathcal I_{\mathrm{val}}=[36,1165)$, $q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)]$. |
| Optimization schedule | Adam [22], effective batch 32 records (48 updates/epoch); 1-epoch linear warm-up to $10^{-3}$, cosine decay to $2\times 10^{-5}$ (ep. 128) and $2\times 10^{-6}$ (ep. 256); 8 seeds (17, 29, 41, 53, 67, 79, 97, 109) resume weights, optimizer, and RNG states at constant $2\times 10^{-6}$ to pre-fixed epoch 512 (24,576 total updates). |

**Pre-registered model selection and uncertainty estimation.** One primary model was selected prior to test evaluation using DEV256 alone. Splitting DEV256 at its median SNR and crossing with the three jamming modes formed six groups; within each group, the eight epoch-512 instances were ranked across detection, frame false alarms, SJRIF, and three waveform errors. Retaining the top half by mean rank and choosing the smallest 95th-percentile bootstrap worst-group rank locked **seed 97 at epoch 512** (referred to as Hybrid below), without tuning on test grids. Because DEV256 contains no extreme-SNR parent scenes, that stratum is evaluated on dedicated grids. Epoch-256 checkpoints are retained for continuation checks (Section 4.6) and matched-budget ablations (Section 4.5). Because pulses, intensity transforms, and jamming modes share underlying scenes, all paired 95% confidence intervals resample physical parent scenes jointly [24] (4,000 resamples on independent evaluation), conditional on selected weights and fitted thresholds, reported marginally without multiplicity adjustment. Throughout, "independent" denotes disjoint parent scenes for threshold fitting and evaluation. All experiments consider single-target simulations.

### 4.2 Representative pulse-compression and inter-pulse coherence

We first verify what is preserved at the true target range on an unselected example. Sorting all 16 parents of the ISRRJ $0\text{ dB}$ SNR / $20\text{ dB}$ JSR topic by ascending SJRIF, Fig. 3 displays the ninth scene (near the median). ReCoVP-Hybrid suppresses deceptive range false peaks back to the same-noise background level while closely tracking the 8-pulse Doppler spectrum at the true target cell and eliminating the coherent peak at the strongest off-target jamming cell.

![Fig. 3](figures/Fig3.png)

**Fig. 3.** Compressed range profile and Doppler responses at the true target range and a strong off-target jamming range under ISRRJ ($0\text{ dB}$ SNR, $20\text{ dB}$ JSR; common amplitude reference per panel). Filled markers show the eight native Doppler bins; smooth lines show zero-padded interpolation without adding independent samples.

Table 3 aggregates inter-pulse coherence across all four ISRRJ topics (reusing 16 parents each). Under strong jamming ($0/35\text{ dB}$), reading the jammed input directly yields a phase RMSE of $16.06^\circ$ and a peak Doppler error of $202.43\text{ Hz}$; ReCoVP-Hybrid lowers these to $5.48^\circ$ and $61.54\text{ Hz}$ (reductions of 65.9% and 69.6%), moving close to the interference-free noisy reference. At $-30/35\text{ dB}$, single-frame output remains noise-limited at $3,630.57\text{ Hz}$ (matching the $3,647.36\text{ Hz}$ same-noise reference), whereas the paired target increment $\mathbf D$ keeps phase RMSE at $0.59^\circ$ and peak error at $8.65\text{ Hz}$. Thus the front end preserves coherent target phase even under severe attenuation, though the paired increment measures target-insertion response while single-frame frequency estimation remains dominated by background noise.

**Table 3. Inter-pulse coherence statistics across four ISRRJ topics (16 parents each; noise-free target as common reference)**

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

Figure 4 maps measured detection probability over the 150-cell dense grid under ISRRJ (shared cells between panels are counted once in summaries). Consistent with the $36.81\text{ dB}$ coherent integration gain placing $-20\text{ dB}$ input SNR near $+16.8\text{ dB}$ post-CPI, detection rises sharply across $[-28,-20]\text{ dB}$ while remaining nearly invariant across a 45 dB JSR span ($-10$ to $+35\text{ dB}$). Equal-weighted across all three jamming modes, the ordinary stratum reaches **99.35%** detection (**7.95%** frame FA), whereas the extreme stratum yields **37.29%** detection (**6.90%** frame FA). The separation in detection far exceeds that in false alarms, confirming that saturated ordinary performance cannot represent extreme weak-signal regimes.

![Fig. 4](figures/Fig4.png)

**Fig. 4.** Measured detection probability under ISRRJ across the broad grid (left) and the zoomed weak-signal transition band (right), sharing a common color scale (overlapping entries denote identical observations).

Figure 5 evaluates slice-width sensitivity at fixed repetition $M=2$ and energy-normalized JSR $20\text{ dB}$ (55 cells). At $-20\text{ dB}$ SNR, increasing $T_w$ across $0.10, 0.30, 0.60, 0.90, 1.20\ \mu\text{s}$ (6, 18, 36, 54, 72 samples) yields detection rates of **53.91%, 60.16%, 89.06%, 96.09%, and 95.31%**, jammed-frame false-alarm rates of **99.22%, 22.66%, 1.56%, 1.56%, and 7.03%**, and SJRIF values of **5.01, 5.52, 10.70, 11.09, and 11.50 dB**. Elevated false alarms at $0.10\ \mu\text{s}$ match expectations when per-pulse replay counts exceed the fixed dictionary capacity $K=16$ and push uncovered energy into $\mathbf j_\perp$. Once $T_w$ reaches $0.60$–$0.90\ \mu\text{s}$, false alarms drop to $1.56\%$ and detection reaches $96.09\%$, while the slight dip at $1.20\ \mu\text{s}$ shows non-monotonicity. Because this scan varies width alone without independently manipulating candidate count $K$, it does not isolate $K$ as the sole causal driver.

![Fig. 5](figures/Fig5.png)

**Fig. 5.** Fifty-five-cell slice-width scan at fixed energy JSR ($20\text{ dB}$, $M=2$). Left: detection probability; right: SJRIF (dB).

### 4.4 Baseline comparisons under nominal and calibrated thresholds

On the 145-cell main grid (three modes per cell, 256 parents), ReCoVP-Hybrid is compared with five baselines: time–frequency filtering **Max-TF** [4], sparse reconstruction **GMM-OMP** [6], parameter-matched (59,714 real parameters) same-noise convolutional **U-Net** and **U-Net-Tail** (adding the tail loss), and the reused noise-free-supervised **CVED-Net** [11] (11.02 M parameters, trained for 320 epochs on prior data).

**Table 4. Main six-method comparison on 145 intensity cells (three modes equal-weighted; detection / realized frame FA in %)**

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

*Note*: In the positive-SNR stratum ($>0\text{ dB}$), nominal $P_D$/FA for ReCoVP-Hybrid, `U-Net`, and `U-Net-Tail` are $99.93\%/6.35\%$, $99.99\%/9.57\%$, and $99.99\%/8.83\%$; $D_S$ values are $0.16156, 0.18056, 0.18268$; $E_0$ values are $0.12847, 0.11768, 0.11719$; Hybrid attains SJRIF $7.16\text{ dB}$ and $E_U=0.26237$. Full stratified entries appear in Online Resource 1.

Three findings emerge from Table 4 and Figs. 6–8. First, **substantial gains over classical methods and direct CFAR compatibility**: under the shared nominal threshold, Max-TF and GMM-OMP suffer 52.61% and 99.77% frame false alarms with $D_S$ of 8.96 and 5.98. Because `CVED-Net` trains against noise-free targets and alters background noise statistics, its nominal frame false-alarm rate climbs to **82.23%** (Fig. 8(f)), while its same-noise $E_U$ stays near $10^0$ at low SNR due to embedded denoising differences (Fig. 7(f)). ReCoVP-Hybrid retains receiver-noise statistics and holds nominal false alarms to **7.48%** at **88.13%** detection.

Second, **flattening the false-alarm ridges below parameter-matched CNNs**: parent-joint paired contrasts (95% CIs) show that ReCoVP-Hybrid gains **+0.29 pp** (`[+0.23, +0.35]`) in detection while cutting nominal frame false alarms by **6.31 pp** (`[−7.32, −5.33]`) relative to `U-Net`, roughly halving false alarms in both ordinary (`−8.24 pp`) and extreme (`−8.11 pp`) strata. Whole-waveform error $E_U$ drops by **18.4%** (`−0.03096`), and extreme-SNR SJRIF rises by **+1.30 dB** (`[+1.22, +1.39]`) with **+1.52 pp** (`[+1.26, +1.80]`) higher detection. Against `U-Net-Tail`, which shares the same tail loss, Hybrid still lowers frame false alarms by **5.29 pp** (`[−6.26, −4.34]`; `−6.98 / −7.07 pp` in ordinary/extreme), indicating that the gain arises primarily from **structured variable projection** rather than loss shaping alone. In Fig. 8, ISRRJ false-alarm ridges shift across SNR as JSR varies (summing in decibels to jamming-to-noise ratio $\mathrm{JNR}=\mathrm{SNR}+\mathrm{JSR}$ under the common support-power convention; this pattern motivates stratification by background strength without establishing a standalone cause). Peak single-cell frame false alarms reach **42.19%** for `U-Net` and **41.02%** for `U-Net-Tail`, whereas Hybrid caps the peak at **19.53%** (ISRRJ mean **8.07%** vs. **17.92%** / **17.11%**). Cell by cell across 145 ISRRJ conditions, Hybrid yields lower/tied/higher false alarms in **92 / 21 / 32** cells versus `U-Net`, and **112 / 16 / 17** cells versus `U-Net-Tail`.

Third, **trade-offs and threshold transfer**: overall $D_S$ favors Hybrid (`0.08459` vs. `0.08702/0.08865`), though its $D_S$ is slightly higher within ordinary (`+0.00663`) and extreme (`+0.01045`) strata versus `U-Net`, and aggregate $E_0$ is slightly higher due to positive SNR (Section 4.6). In addition, transferring the 5%-calibrated threshold to the main grid produces distinct realized false-alarm rates (**7.03%** for Hybrid vs. **5.07%** for `U-Net`, extreme detection `31.49%` vs. `15.65%`); nominal false-alarm reductions therefore cannot be equated directly to detection gains at identical realized false alarms.

![Fig. 6](figures/Fig6.png)

**Fig. 6.** Detection probability of six methods under ISRRJ (shared vertical scale, JSR legend, and common nominal threshold).

![Fig. 7](figures/Fig7.png)

**Fig. 7.** Whole-waveform same-noise restoration error $E_U$ under the conditions of Fig. 6 (logarithmic vertical axis).

![Fig. 8](figures/Fig8.png)

**Fig. 8.** Realized jammed-frame false-alarm rates under the conditions of Fig. 6. Pure convolutional baselines exhibit ridges exceeding 40% across mid-JNR diagonals, whereas ReCoVP-Hybrid keeps the peak below 20%.

To compare operating points on strictly disjoint scenes, Table 5 and Fig. 9 report performance on 2,048 independent parents using thresholds fitted separately per method on 1,024 calibration parents.

**Table 5. Independent 2,048-scene operating points across four calibration targets (detection / realized frame FA, %)**

| Model | 1% target | 2% target | 5% target | 10% target |
| --- | :---: | :---: | :---: | :---: |
| **ReCoVP-Hybrid (full)** | **58.97** / 1.11 | **75.11** / **1.84** | **88.54** / 5.06 | **91.26** / 10.07 |
| Stage 1 only (same weights) | 54.85 / 0.99 | 71.91 / 1.92 | 84.34 / 4.74 | 88.57 / 9.75 |
| U-Net | 50.41 / 0.76 | 62.52 / 1.87 | 76.37 / 4.44 | 85.90 / 9.18 |
| U-Net-Tail | 52.62 / 0.91 | 65.22 / 2.07 | 77.20 / 4.31 | 86.90 / 9.44 |
| CVED-Net (noise-free ref.) [11] | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

Among lightweight same-noise models, **every pointwise 95% interval for ReCoVP-Hybrid's detection advantage over both convolutional baselines lies strictly above zero**, and Stage 2 adds **+4.12, +3.21, +4.20, and +2.69 pp** (from unrounded values) over its own Stage 1. At the **2% target**, Hybrid exceeds `U-Net` by **+12.60 pp** (`[+11.44, +13.77]`) and `U-Net-Tail` by **+9.90 pp** (`[+8.85, +10.94]`); the corresponding realized false-alarm point estimates are slightly lower at **−0.03 pp** (`[−0.34, +0.28]`) and **−0.23 pp** (`[−0.52, +0.08]`). Both false-alarm intervals cross zero, so the data strongly establishes the detection gain while leaving the direction of the small false-alarm difference uncertain. At 1%, 5%, and 10%, Hybrid gains **+8.56, +12.17, and +5.35 pp** over `U-Net` (**+6.35, +11.34, and +4.36 pp** over `U-Net-Tail`), alongside realized false-alarm shifts of `+0.34, +0.62, and +0.90 pp` vs. `U-Net` (intervals vs. `U-Net-Tail` cross zero at 1% and 10%). Recalibrated to its own denoised output, `CVED-Net` achieves 91.78% detection at the 1% target; paired with its 82.23% nominal false alarms in Table 4, this clarifies the task distinction between noise-free denoising for custom-threshold detection and same-noise selective restoration, preventing direct architectural comparison under unmatched supervision.

![Fig. 9](figures/Fig9_independent_ci_en.png)

**Fig. 9.** Paired differences (ReCoVP-Hybrid minus `U-Net` and `U-Net-Tail`) with pointwise 95% parent-joint bootstrap intervals (4,000 resamples) on the independent 2,048-scene set. Positive values indicate higher readings for ReCoVP-Hybrid; dashed lines mark zero difference.

### 4.5 Mechanism verification, stage decomposition, and ablations

**Mechanism checks on frozen `seed 97 / 512` (DEV256).** Holding primary weights fixed, three targeted interventions test the analysis in Section 3:

- *Selection bias and evidence gating.* With $K=16$, setting Stage 1 regularization near zero pushes pure-noise modification $E_\epsilon$ to **0.06343 (6.34%)** and target damage $D_S$ to **1.3387**. Restoring learned evidence gating cuts $E_\epsilon$ by over five orders of magnitude to **$1.50\times 10^{-7}$** and lowers $D_S$ to **0.1191** (end-to-end unregularized: $E_\epsilon=0.07280,\ D_S=1.1084$, vs. full model $2.12\times 10^{-6},\ 0.05112$). Sweeping $K$ across $\{4,8,12,16\}$, near-zero-regularization noise modification climbs monotonically from **2.15%** to **6.34%**; with evidence gating active, Stage 1 $E_U$ falls monotonically from **1.77024** to **0.38494** (`1.77024 → 0.74678 → 0.50474 → 0.38494`) and final $E_U$ falls from **0.17086** to **0.04020**, while noise-only modification edges only from **$7.63\times 10^{-8}$** to **$1.50\times 10^{-7}$**. Because real candidates are correlated, 6.34% and the independent-peak approximation (5.09% in Table 2) agree only in order of magnitude.
- *Selective shutoff by scalar gate $\alpha$.* Mean $\alpha$ equals **0.00078** on noise-only ($\mathbf y_{00}$) and **0.00081** on clean target-present ($\mathbf y_{10}$) pulses, rising roughly 30-fold to **0.02543** ($\mathbf y_{01}$) and **0.02395** ($\mathbf y_{11}$) under jamming. Forcing $\alpha=1$ without retraining inflates pure-noise $E_\epsilon$ to `2.9700` and $E_U$ to `22.4245`. Because $\alpha$ scales the residual proposal, its mean does not convert directly into removed energy.
- *Complex-scaling equivariance.* Under global complex scaling, mean relative output error is **$9.23\times 10^{-7}$** (95th percentile **$2.84\times 10^{-6}$**), consistent with single-precision floating-point rounding.

**Within-instance orthogonal decomposition (8).** Across the 2,048 independent evaluation scenes, comparing Stage 1 and final outputs of the exact same weights shows that **orthogonal shape error drops from 0.14367 to 0.04486 (68.8% before rounding)**, while common complex-gain error rises mildly from **0.00053 to 0.00770**; total $D_S$ falls from **0.14421 to 0.05257 (63.5%)**. Refinement thus chiefly eliminates local waveform distortion unexplainable by a single complex scalar, at the expense of slight gain bias. Examining parent-level distributions on DEV256 (averaged over three modes) reveals heterogeneity: **97.27%** of parents lower $E_U$, whereas only **33.20%** lower $D_S$, giving a mean difference of **−0.06803** yet a median difference of **+0.00346**. Average target-fidelity gains are driven by rescuing strongly distorted cases rather than uniform per-target improvement.

**Historical matched-budget retraining ablations and holdouts.** Table 6 reports all seven architectural/loss ablations and three leave-one-out mechanism holdouts retrained under the original `seed 17 / epoch 256` budget against the matched complete model (explicitly distinct from epoch-512 retraining).

**Table 6. Full matched-budget retraining ablations and leave-one-out holdouts (variant minus full `seed 17 / 256`, pointwise 95% intervals)**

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

Causal roles under the original training budget are sharply delineated. **Removing Stage 1 (`refiner_only`) raises ISRRJ frame false alarms by +20.83 pp (ordinary) and +13.56 pp (extreme)**, proving that physical variable projection drives false-alarm control. **Removing Stage 2 (`stage1_only`) increases ordinary $E_U$ by +1.7251**, raises $D_S$ by `+0.0389`, and lowers detection by `−1.58 pp`. Dropping intermediate supervision (`no_aux`) degrades false alarms in both strata (`+1.83 / +1.31 pp`), and fixing $\alpha=1$ after retraining still elevates extreme false alarms (`+1.08 pp`). Removing $\mathcal L_{\mathrm{tar}}$ (`no_damage`) cuts false alarms (`−6.08 / −3.97 pp`) at the cost of much higher $D_S$ (`+0.0985 / +0.0601`), which exposes the inherent trade-off between suppression aggressiveness and target preservation. On unseen jamming modes (omitted from both training and threshold fitting), holding out ISCRJ produces the mildest shift (`+0.98 pp` ordinary; extreme CI crosses zero), whereas holding out ISDRJ or ISRRJ increases ordinary false alarms by `+3.98` and `+6.08 pp`, ruling out claims of uniform unseen-mode generalization.

### 4.6 Clean-input preservation, multi-seed stability, and runtime

**Interference-free preservation.** Transparency depends strongly on whether a strong target is present. On DEV256, pure-noise modification $E_\epsilon$ is **$2.12\times 10^{-6}$** (noise-only frame FA **0.39%**). On the main grid, pooled clean error $E_0$ stays at **$2.23\times 10^{-6}$** (extreme) and **$2.22\times 10^{-5}$** (ordinary), yet climbs to **0.12847** in the positive-SNR stratum ($>0\text{ dB}$). Strong targets matching the transmit template (elevating $\rho_k$) and Stage-2 modifications outside $\operatorname{span}(\mathbf B)$ are both plausible mechanisms; this stratum summary does not isolate their separate contributions, but demonstrates that pure-noise tests alone do not imply transparency on high-SNR target-only inputs.

**Multi-seed stability and continuation check.** Across all eight epoch-512 instances on DEV256, variation is tight: detection averages **87.63% (sample SD: 0.43 pp**, range 87.11%–88.28%), frame FA **5.79% (SD: 0.57 pp**, range 5.08%–6.77%), SJRIF **11.14 dB (SD: 0.04 dB)**, $E_U$ **0.04226 (SD: 0.00210)**, and $D_S$ **0.05714 (SD: 0.00379)**. Extending each seed from epoch 256 to 512 slightly lowers $E_U$ (`−0.00015`) and $D_S$ (`−0.00041`), while average detection shifts by **+0.049 pp** (`[0.000, +0.114]`, lower endpoint exactly zero) and frame FA by **+0.016 pp** (`[−0.049, +0.081]`), both intervals containing zero. Doubling the training schedule therefore did not produce proportionate detection gains. (As a historical checkpoint reference, `seed 67 / 256` reached `88.12% / 7.56%` with $E_0=0.01373$ on the main grid, differing in both seed and epoch.)

**Same-GPU forward latency.** Table 7 reports median restoration latency measured on a single RTX 5060 Ti on server B across five randomized rounds (5 warm-up runs and 40 timed calls per configuration per round; median of round medians).

**Table 7. Median forward restoration latency (ms) on one RTX 5060 Ti; last column divides the 64-pulse batch time by 64**

| Model | Effective real params | 1 pulse | 8 pulses | 64 pulses | Per pulse (64-batch) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **ReCoVP-Hybrid** | **57,525** | 27.09 | 28.47 | 45.05 | 0.70 |
| U-Net-Tail | 59,714 | **2.28** | **2.42** | **5.12** | **0.08** |
| CVED-Net [11] | 11.02 M | 64.66 | 62.06 | 389.45 | 6.09 |

Two operational lessons stand out. First, despite having slightly fewer parameters than `U-Net-Tail`, ReCoVP-Hybrid runs slower at 8 pulses (`28.47 ms` vs. `2.42 ms`), confirming that Stage 1's FFT template generation and double-precision solve incur latency not captured by parameter count alone. Second, compared with `CVED-Net` (**~192×** larger), ReCoVP-Hybrid is **2.18× faster** at 8 pulses and reaches **45.05 ms (0.70 ms/pulse amortized)** at 64 pulses, where `CVED-Net`'s batch latency (`389.45 ms`, `6.09 ms/pulse`) is **8.65×** larger. Amortization reflects batched throughput, whereas single-invocation latency is given by the 1-pulse column (`27.09 ms`). These timings cover waveform restoration only, excluding downstream radar processing.

## 5 Discussion and conclusion

This article addressed three standing obstacles in pre-compression ISRJ mitigation: coupling jamming suppression with denoising that distorts CFAR backgrounds, balancing physical interpretability with compact closed-form solving, and isolating weak-target waveform distortion from aggregate errors. We formulated the task as selective restoration referenced to the same-noise interference-free waveform and introduced ReCoVP-Hybrid, combining matched-filter-guided evidence-gated variable projection (Stage 1) with dual-input bias-free complex equivariant residual refinement (Stage 2). Analytically, Stage 1 establishes strict fixed-representation contraction, a samplewise energy bound valid for observation-adaptive dictionaries, and complementary error identities, while the full mapping preserves exact global complex-scaling equivariance.

Systematic experiments yield three conclusions:

1. **Structured physical projection anchors false-alarm suppression.** At matched parameter budgets under same-noise supervision, ReCoVP-Hybrid cuts nominal jammed-frame false alarms well below `U-Net` and `U-Net-Tail` (`7.48%` vs. `13.79% / 12.77%`, roughly halved in ordinary and extreme SNR) and outperforms both by `4.36` to `12.60` percentage points across all four independent calibration targets (with false-alarm intervals crossing zero at 2%). Removing Stage 1 (`refiner_only`) spikes ordinary false alarms by `+20.83 pp`, confirming its decisive role.
2. **Two-stage refinement decouples shape fidelity from common gain.** Orthogonal four-state decomposition shows that Stage 2 cuts target orthogonal shape error by `68.8%` (total $D_S$ by `63.5%`) while common-gain error rises slightly, showing why shape and amplitude–phase fidelity warrant separate measurements. Simultaneously, parent-level DEV256 heterogeneity (mean $D_S$ improved, median slightly positive) clarifies that average fidelity gains come chiefly from rescuing heavily distorted echoes.
3. **Evaluation of selective restorers requires multi-axis reporting.** Single aggregate errors or uncalibrated nominal thresholds are insufficient; fair assessment requires reporting extreme, ordinary, and positive SNR strata separately, pairing target-increment decomposition with clean-input distortion, and listing calibration targets alongside realized frame false-alarm rates.

**Limitations and future work.** All results rest on an established single-target simulator, one preselected primary instance, and matched ablations under a separate training budget; disjoint calibration and evaluation prevent same-scene threshold overfitting but do not equate to prospective field validation. Four directions merit follow-up: (i) adaptive atom budgets $K$ to mitigate high false alarms under ultra-narrow slices ($<0.3\ \mu\text{s}$); (ii) pulse-width and edge cues inside the evidence gate to reduce clean-target modification $E_0$ at positive SNR; (iii) custom GPU kernel fusion and mixed-precision iterative refinement to narrow small-batch solve latency against pure CNNs; and (iv) extension to independently acquired multi-target scenes, non-LFM waveforms, and measured radar recordings.

## Supplementary material

Online Resource 1 (`Online_Resource_1.md`) and accompanying CSV tables archived with the frozen study provide cell-wise six-method results (145 main cells), dense 150-cell scans, 55- and 1,450-cell slice-width scans, the 48-cell controlled grid, independent operating points and paired CIs, topic coherence readouts, eight-seed multi-epoch records, all 576 historical ablation/holdout intervals, and complete same-GPU latency rounds. The 16-row paired dataset underlying Fig. 9 (`source_data/figure9_paired.csv`) and the 24-entry citation audit (`REFERENCE_CHECK.md`) accompany this package.

## Declarations

**Author contributions, funding, acknowledgments, and competing interests.** Author order, affiliations, CRediT roles, funding attribution, acknowledgments, and competing-interest statements will be confirmed by all authors prior to submission.

**Data and code availability.** Aggregated summary tables and plotting sources accompany the manuscript. Access to raw simulation datasets and frozen model weights (`seed 97 / epoch 512`, SHA-256: `432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed`) is available from the corresponding author upon reasonable request.

**Generative-tool disclosure.** Any disclosure of writing, translation, typesetting, or verification tools will be finalized by the authors according to journal policy before submission; the authors assume full responsibility for all scientific claims, numerical integrity, and final published content.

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
