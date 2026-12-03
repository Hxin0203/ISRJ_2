# Target-response fidelity after structured estimation and complex residual refinement in ReCoVP-Hybrid

*Provisional byline, subject to confirmation by the authors of this paper.*

Xin Huang¹, Houhong Xiang¹*, Bilei Zhou², Xiaolu Zeng³

¹ School of Computer Science and Information Engineering, Hefei University
of Technology, Hefei 230601, China.

² Air Force Early Warning Academy, Wuhan 430019, China.

³ School of Information and Electronics, Beijing Institute of Technology,
Beijing 100081, China.

*Corresponding author: Houhong Xiang (hhxiang@hfut.edu.cn).

## Abstract

Interrupted-sampling repeater jamming shares local waveform structure with
the target echo. Removing a component common to both signals can improve
reconstruction of the observation while changing the amplitude or phase of
the target. We study ReCoVP-Hybrid, a two-stage complex-valued model that
obtains an initial estimate by regularized variable projection and refines
the residual using both the restored waveform and the component already
removed. To measure the response to a target, we add it to a fixed
realization of interference and noise and compare the two outputs. We
separate the resulting distortion into a common complex-gain error and an
orthogonal shape error. In single-target simulations, refinement reduced
shape distortion but increased gain error. At a fixed nominal threshold,
the selected model produced fewer false alarms on target-absent frames than
a convolutional baseline of similar size, with similar overall detection
probability. Under independent threshold calibration, an earlier frozen
model retained a detection advantage at the strictest operating point
examined here. These results identify which aspect of the waveform benefits
from refinement and show why detection comparisons require the measured
false-alarm rate alongside the hit rate.

**Keywords** Interrupted-sampling repeater jamming, waveform restoration,
variable projection, complex-valued networks, target fidelity, paired
evaluation

## 1 Introduction

Waveform restoration is often judged by the distance between the output and
a reference observation. When the target accounts for little of the
observed energy, that distance can be small even if the target has been
attenuated. Interrupted-sampling repeater jamming is a revealing case
because the target and the interference share local structure inherited
from the transmitted waveform [1]. A single restored trace gives little
indication of how much of its apparent target response comes from a change
in the background.

Complex encoder–decoders have been used to reconstruct a clean target in
this setting [2]. Attenuating receiver noise is consistent with that
objective. Here the desired output is the target together with the
particular noise realization that accompanied it. On noise alone, ideal
restoration would return the input sample for sample. A method may
therefore score well on clean-target reconstruction and poorly on
background preservation without any inconsistency in the measurements.

The encoder–decoder representation of U-Net provides a learned comparator
of similar size [3]. Model-based learning offers a second approach in which
an estimation step remains explicit [4]. Variable projection distinguishes
coefficients that enter linearly from the quantities that determine the
representation [5]. Residual learning allows a later module to describe a
correction to an initial estimate [6]. Combining these ideas gives access
to an intermediate waveform as well as a final one, so that the effect of
refinement on the target can be measured directly.

In related work, Wei et al. examine component separation in wideband
waveforms using deep unfolding [7], whereas Liu et al. study recovered
scattering structure in high-resolution range profiles [8]. Their different
output domains illustrate why the reference signal needs to be specified
before comparing recovery scores. Here the reference consists of complex
samples with their original noise, and the quantities of interest are the
shape and complex gain of the target increment.

We retain the same-noise reference and shared-background evaluation of our
earlier RSDR-Net manuscript. This study makes three contributions. First,
we examine structured estimation followed by complex refinement and compare
the two outputs of the same trained instance. Second, we partition
target-response distortion exactly into complex-gain and orthogonal shape
terms to establish which term accounts for the change in total error.
Third, we evaluate fixed thresholds, independently calibrated thresholds
and variability across training runs separately, including a comparison
with the frozen earlier model.

## 2 Signal model and target fidelity

### 2.1 LFM echo, repeater interference and shared backgrounds

The transmitted baseband waveform is an LFM pulse. The experiments use
$P=8$ coherent pulses and $N=1800$ complex samples per pulse. The pulse
template occupies 600 samples, and pulse compression uses a zero-padded FFT
of length $N_{\mathrm{fft}}=4096$.

<a id="E001"></a>

$$
p(t)=\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp(\mathrm j\pi\mu t^2),\qquad \mu=\frac{B}{T_p}. \tag{1}
$$

Here $T_p$ and $B$ denote pulse duration and bandwidth. Under the
narrowband, single-target model, the echo in pulse $m$ is

<a id="E002"></a>

$$
s_m(t)=a\,p(t-\tau)\exp\{\mathrm j2\pi f_D(t+mT_r)\},\qquad m=0,\ldots,P-1. \tag{2}
$$

The complex amplitude, delay and Doppler frequency are $a$, $\tau$ and
$f_D$, respectively, and $T_r$ is the pulse repetition interval. Let
$\mathcal R_{m\ell}$ index the forwarded copies of sampled segment $\ell$
in pulse $m$, with $M_{m\ell}=|\mathcal R_{m\ell}|$. Direct, repeated and
cyclic forwarding differ in the copy sets and their delays. The received
interference is

<a id="E003"></a>

$$
j_m(t)=\sum_{\ell}\sum_{r\in\mathcal R_{m\ell}}\beta_{m\ell r}\,
w_{m\ell}(t-d_{m\ell r})\,p(t-d_{m\ell r}-\tau_J)\,
\exp\{\mathrm j2\pi\nu_{m\ell r}t\}. \tag{3}
$$

The local window, forwarding delay, complex gain and additional frequency
offset are $w_{m\ell}$, $d_{m\ell r}$, $\beta_{m\ell r}$ and
$\nu_{m\ell r}$. Each forwarded component is a windowed delayed LFM
waveform, which motivates the structured dictionary used below.

Stack the $P$ pulses into complex arrays
$S,J,\epsilon\in\mathbb C^{P\times N}$. For one physical scene,
$a,b\in\{0,1\}$ indicate target and interference presence. The observation
and same-noise restoration reference are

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

Within a row, adding the target leaves the interference and noise
unchanged. Within a column, adding interference leaves the target and noise
unchanged. The restoration reference retains the realized receiver noise
while removing the jammer.

![Fig. 1　Schematic timing for three forwarding families and their four shared-background states. A, B and C denote successive sampled segments. Blocks show order only.](figures/Fig1.png)

### 2.2 Target increment and its orthogonal decomposition

Let $F$ denote the processor. On the same interference and noise
background, the finite target increment is

<a id="E006"></a>

$$
\Delta=F(Y_{11})-F(Y_{01}). \tag{6}
$$

For $\|S\|_F>0$, project the increment onto the target direction and
define a complex gain $g$ and an orthogonal remainder $Q$

<a id="E007"></a>

$$
g=\frac{\langle S,\Delta\rangle}{\|S\|_F^2},\qquad Q=\Delta-gS,\qquad \langle S,Q\rangle=0. \tag{7}
$$

The complex scalar $g$ captures common amplitude and phase changes, while
$Q$ captures shape changes that cannot be explained by one complex gain.
Orthogonality gives the exact decomposition

<a id="E008"></a>

$$
D_S=\frac{\|\Delta-S\|_F^2}{\|S\|_F^2}
=|g-1|^2+\frac{\|Q\|_F^2}{\|S\|_F^2}. \tag{8}
$$

This identity separates gain error from waveform-shape error. Because the
processor is nonlinear, $\Delta$ depends on the background, and the
interpretation is bounded by the registered scene distribution.

### 2.3 Restoration, background modification and detection metrics

The whole-waveform error is normalized by the same-noise reference energy.
The combined interference-free error and the noise-only error are

<a id="E009"></a>

$$
E_U=\frac{\|F(Y_{11})-U_1\|_F^2}{\|U_1\|_F^2},\qquad
E_0=\frac{\|F(Y_{00})-U_0\|_F^2+\|F(Y_{10})-U_1\|_F^2}{\|U_0\|_F^2+\|U_1\|_F^2},\qquad
E_\epsilon=\frac{\|F(Y_{00})-\epsilon\|_F^2}{\|\epsilon\|_F^2}. \tag{9}
$$

$E_U$ and $D_S$ correspond to $e_U$ and $e_S$ in the earlier manuscript. We
report detection probability $P_D$ together with the measured fraction of
jammed target-absent frames containing at least one false alarm. SJRIF
measures the change in target-peak power relative to the strongest
non-target range cell. It is computed in decibels for each record before
aggregation. The floor for evaluation energy denominators is $10^{-24}$.

## 3 Architecture and training of ReCoVP-Hybrid

### 3.1 Regularized variable projection

The network processes each pulse as a complex vector of length $N$. It
normalizes by RMS scale and forms phase-invariant features from local
energy, LFM correlation magnitude and adjacent-sample phase change

<a id="E010"></a>

$$
r=\left(\frac{1}{N}\sum_{n=0}^{N-1}|y_n|^2\right)^{1/2},\qquad
x_n=\frac{y_n}{r},\qquad
\phi_n=[\,|x_n|,\ a_n,\ \operatorname{Re}\ell_n,\ \operatorname{Im}\ell_n\,]^\top,\quad
\ell_n=x_nx_{n-1}^{*}. \tag{10}
$$

For a zero input the normalized waveform is set to zero. Here $a_n$ is the
correlation magnitude between the observation and the known LFM template.
Local matched-filter peaks provide candidate delays, and a network
estimates a local window $m_k$ for each candidate. Let $t_k$ be the
corresponding delayed LFM template. With $K=16$, the normalized windowed
atoms form

<a id="E011"></a>

$$
b_k=\frac{m_k\odot t_k}{\|m_k\odot t_k\|_2+10^{-12}},\qquad
B=[b_1,\ldots,b_K]\in\mathbb C^{N\times K}. \tag{11}
$$

Candidate evidence controls a positive-definite regularization matrix
$\Lambda$. The complex coefficients are then obtained analytically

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

Positive regularization makes the coefficient subproblem uniquely solvable.
For fixed $B$ and $\Lambda$, $H_B$ is a Hermitian positive-semidefinite
contraction whose range lies in the dictionary span. Because delays and
windows depend on the observation, this fixed-representation property does
not establish global contraction between different inputs.

### 3.2 Complex-valued residual refinement

The second stage reads both the preliminary restoration and the component
removed by the first stage. Bias-free complex convolutions and
phase-invariant real gates generate a correction proposal, while a
pulse-level gate $\alpha\in(0,1)$ controls its magnitude

<a id="E014"></a>

$$
\delta_2=r\alpha\,\widetilde\delta_\theta(\widehat u_1/r,\widehat j_1/r),\qquad
\widehat u=\widehat u_1-\delta_2. \tag{14}
$$

For a single pulse, write the noisy reference as $u$, the jammer as $j$,
and the observation as $y=u+j$. With the first-stage representation fixed,
its restoration error satisfies

<a id="E015"></a>

$$
\widehat u_1-u=(I-H_B)j-H_Bu. \tag{15}
$$

The first term is jammer left by shrinkage and dictionary mismatch. The
second is desired target or noise removed by the initial estimate. Whether
refinement lowers total error depends on the inner product between its
proposal and the initial error

<a id="E016"></a>

$$
\|\widehat u-u\|_2^2-\|\widehat u_1-u\|_2^2
=\|\delta_2\|_2^2-2\operatorname{Re}\langle\widehat u_1-u,\delta_2\rangle. \tag{16}
$$

The presence of a residual network therefore does not guarantee a lower
error. Amplitude normalization, phase-invariant candidate features,
bias-free complex convolutions and real-valued gates support
complex-scaling equivariance

<a id="E017"></a>

$$
F(cY)=cF(Y),\qquad c\in\mathbb C\setminus\{0\}, \tag{17}
$$

in exact arithmetic with deterministic candidate selection and
tie-breaking. The zero input is assigned zero normalized features.

### 3.3 Four-state joint objective

Let $C(Y)=Y-F(Y)$ be the estimated jammer, $J^\star_{ab}=bJ$ its
supervision target, and $\mathcal H$ the known LFM pulse-compression
operator. The four-state waveform and pulse-compression losses are

<a id="E018"></a>

$$
\mathcal L_{\mathrm{wav}}(C)=
\left\langle\frac{\|C(Y_{ab})-J^\star_{ab}\|_F^2}{\max(\|U_a\|_F^2,10^{-12})}\right\rangle,\qquad
\mathcal L_{\mathrm{pc}}(C)=
\left\langle\frac{\|\mathcal H[C(Y_{ab})-J^\star_{ab}]\|_F^2}{\max(\|\mathcal H U_a\|_F^2,10^{-12})}\right\rangle. \tag{18}
$$

The target-increment term constrains the change in the estimated correction
before and after the target is added to the shared background

<a id="E019"></a>

$$
\mathcal L_{\mathrm{tar}}(C)=
\left\langle\frac{\|C(Y_{11})-C(Y_{01})\|_F^2}{\max(\|S\|_F^2,10^{-12})}\right\rangle. \tag{19}
$$

The residual-tail term penalizes only the eight largest target-free
residual peaks that exceed the reference level $q_0$ after pulse
compression and a $P$ -point slow-time FFT. Here $q_0=10\log_{10}\gamma$,
$\gamma=N_r(p_0^{-1/N_r}-1)$, $N_r=436$ and $p_0=10^{-6}$.

<a id="E020"></a>

$$
\mathcal L_{\mathrm{tail}}(C)=
\frac{1}{q_0}\left\langle
\left[3\log\{1+\exp((q_l-q_0)/3)\}-3\log2\right]_+
\right\rangle_{l=1,\ldots,8}. \tag{20}
$$

### 3.4 Joint supervision and optimization

The terms use fixed weights. Both the final and intermediate outputs
receive supervision

<a id="E021"></a>

$$
\mathcal L_{\mathrm{stage}}(C)=
\mathcal L_{\mathrm{wav}}+0.1\mathcal L_{\mathrm{pc}}
+\mathcal L_{\mathrm{tar}}+0.05\mathcal L_{\mathrm{tail}},\qquad
\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})
+0.25\mathcal L_{\mathrm{stage}}(C_1). \tag{21}
$$

The reported models use the complete epoch-256 checkpoint. Stage
differences are read from intermediate and final outputs of the same
trained instance, whereas structural ablations are evaluated after separate
retraining.

Adam used a first-epoch warm-up to $10^{-3}$, followed by cosine schedules
reaching $2\times10^{-5}$ at epoch 128 and $2\times10^{-6}$ at epoch 256.
Each epoch comprised 48 updates at an effective batch size of 32.

## 4 Experiments and results

### 4.1 Experimental setting and evaluation protocol

**The experiments distinguish variation across training runs from variation
across scenes.** Five epoch-256 Hybrid instances were evaluated on the
development set. The main grid used seed 67. Each ablation used seed 17 and
was compared with its full-model counterpart. Table 1 gives the scope of
each comparison.

**Table 1 Evaluation protocols and physical scene counts**

| Evaluation | Physical scenes | Design |
| --- | --- | --- |
| Development | 256 | Hybrid 17, 29, 41, 53, 67 |
| Independent thresholds | 1,024 / 2,048 | Calibration / evaluation |
| Controlled grid | 128 | 48 cells |
| Sparse / dense grid | 256 / 512 | 145 / 150 cells per family |
| Reference width sweep | 128 | 55 repetitive-repeater cells |
| Waveform examples | 16 | Four strength settings |

The transmitted bandwidth was 30 MHz, the sampling rate 60 MHz and the
pulse duration 10 μs. Each group contained eight pulses of 1,800 samples.
Strength settings and interference families received equal weight in the
grid summaries. For bootstrap intervals, all observations from the same
physical scene were resampled together. Between-seed standard deviations
were estimated separately [9,10].

The nominal cell-level false-alarm probability of the two-dimensional
CA-CFAR detector was $10^{-6}$. Detection used target-present frames. The
false-alarm denominator was the number of jammed target-absent frames, and
a frame counted once if any alarm occurred. A second protocol fitted a
threshold for each model on independent calibration scenes and measured
both detection and frame false alarms on the evaluation set.

### 4.2 Pulse compression, Doppler response and coherence

**The three responses at a common range show which parts of the waveform
survive restoration.** Figure 3 uses repetitive retransmission (ISRRJ) at 0
dB SNR and 20 dB JSR. The example ranks ninth among 16 scenes in increasing
SJRIF. The target-only return defines the target range. An off-target peak
in the interfered input defines the second location. The traces in each
panel share a reference amplitude.

![Fig. 3　Range profiles and Doppler spectra at two ranges under repetitive retransmission. Dots mark the eight native frequency bins. Curves interpolate the same eight pulses by zero padding.](figures/Fig3.png)

Across all 16 scenes at this setting, the final output had a mean
inter-pulse phase RMSE of 2.62°, a mean absolute Doppler-peak error of
31.03 Hz and a coherent-power change of −1.52 dB relative to the target
alone. The corresponding target-increment measurements were 1.66°, 21.87 Hz
and −1.49 dB. The first measurement includes the output background. The
paired difference isolates the response to adding a target. Spectral
interpolation leaves the observation time and physical frequency resolution
unchanged.

### 4.3 Interference strength and sampling-window width

**Most of the change in detection occurred in the weak-signal transition.**
The panels in Fig. 4 share measured cells where their axes overlap. Each of
150 distinct strength settings was evaluated for all three families on 512
physical scenes. Extreme SNR denotes $-30\leq\mathrm{SNR}<-20$ dB and
ordinary SNR denotes $-20\leq\mathrm{SNR}\leq0$ dB. The sparse grid also
includes positive SNR. Averaged across the three families on the dense
grid, detection was 37.12% and 99.36% in the extreme and ordinary strata,
with frame false-alarm rates of 6.62% and 7.99%.

![Fig. 4　Measured detection probability for repetitive retransmission. The panels share a colour scale and show the full SNR range and the weak-signal transition.](figures/Fig4.png)

The width sweep varies the duration of a forwarded segment. Figure 5 fixes
the energy-defined JSR at 20 dB and the repetition count at two. Each curve
follows one width over SNR. At −20 dB SNR, detection was 52.34% at 0.1 μs
and 95.31% at 1.2 μs. A separate sweep uses support-defined JSR and two
repetition counts. Its contrasts are evaluated within that sweep.

![Fig. 5　Detection probability and SJRIF at five slice widths. Each point uses 128 physical scenes.](figures/Fig5.png)

### 4.4 Comparison with existing methods

**Methods with similar detection probabilities produced different frame
false-alarm rates.** Table 2 reports the nominal threshold alongside the
measured results after transferring a threshold calibrated to 5%. The
sparse grid crosses 29 SNR values with five JSR values, giving 145
intensity settings per family and 256 physical parents per cell. Hybrid
detection exceeded plain U-Net by 0.28 percentage points, while frame false
alarms were 6.24 points lower, computed before rounding. These estimates
compare two selected training instances.

**Table 2 Six methods overall and Hybrid by SNR stratum. Detection / frame
false alarms are percentages**

| Method / stratum | Nominal | 5% target | SJRIF (dB) | $E_U$ | $D_S$ |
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

![Fig. 6　Detection under repetitive retransmission. All six methods share the vertical scale. The curves denote fixed JSR values.](figures/Fig6.png)

![Fig. 7　Restoration error on the same conditions, shown on a common logarithmic vertical scale.](figures/Fig7.png)

The ordering by target-increment distortion depended on the mixture of
conditions. Hybrid and U-Net had $D_S$ of 0.0232 and 0.0115 at extreme SNR,
and 0.0450 and 0.0369 at ordinary SNR. U-Net had lower distortion in both
strata. Including positive SNR reversed the overall ordering.

Thresholds fitted on 1,024 scenes were evaluated on a separate 2,048
scenes. At the 1% calibration target, Hybrid achieved 56.38% detection at
0.96% measured frame false alarms. Frozen RSDR-Net achieved 73.50% at
0.93%. The paired detection difference was −17.12 percentage points, with a
physical-scene 95% interval of [−18.52, −15.76]. Figure 8(b) shows the
measured operating points for all four calibration targets.

CVED-Net is a single historical model trained for 320 epochs on earlier
data with noise-free target supervision. Its main-grid measurements reflect
differences in supervision, training data and parameter count. With a
same-noise reference, removing noise contributes to its measured
restoration error.

### 4.5 Paired ablations and withheld families

**Refinement changed orthogonal shape and common complex gain in opposite
directions.** On 2,048 scenes, orthogonal error fell from 0.14030 to
0.04845, while gain error rose from 0.00051 to 0.00958. Their sum fell from
0.14081 to 0.05803. Refinement improved shape fidelity while altering the
component parallel to the target.

Table 3 compares seven retrained variants for repetitive retransmission.
Differences are variant minus the full model trained with the same seed.
Table 4 restricts each holdout to its omitted family. Both tables give
paired 95% bootstrap intervals over physical scenes, conditional on seed
17.

**Table 3 Paired ablation effects for repetitive retransmission (percentage
points)**

| Variant | Extreme Δdetection | Extreme ΔFA | Ordinary Δdetection | Ordinary ΔFA |
| --- | --- | --- | --- | --- |
| stage1 only | -0.73 [-1.09, -0.39] | -0.94 [-1.69, -0.22] | -1.58 [-2.18, -1.02] | 1.71 [0.32, 3.07] |
| refiner only | -1.77 [-2.31, -1.27] | 13.56 [11.48, 15.75] | -0.23 [-0.40, -0.07] | 20.83 [17.85, 23.93] |
| alpha one | 0.12 [-0.19, 0.45] | 1.08 [0.28, 1.91] | 0.14 [0.04, 0.26] | 0.97 [-0.13, 2.10] |
| no damage | -0.16 [-0.61, 0.31] | -3.97 [-5.27, -2.70] | 0.21 [0.08, 0.35] | -6.08 [-7.88, -4.34] |
| no pc | -0.06 [-0.30, 0.17] | -0.61 [-1.39, 0.22] | -0.06 [-0.17, 0.03] | -0.22 [-1.29, 0.82] |
| no tail | 0.17 [-0.06, 0.42] | 0.48 [-0.17, 1.16] | 0.01 [-0.08, 0.10] | 0.52 [-0.23, 1.27] |
| no aux | -0.41 [-0.73, -0.11] | 1.31 [0.38, 2.27] | 0.04 [-0.10, 0.19] | 1.83 [0.49, 3.14] |

**Table 4 Paired effects on each withheld family (percentage points)**

| Variant | Extreme Δdetection | Extreme ΔFA | Ordinary Δdetection | Ordinary ΔFA |
| --- | --- | --- | --- | --- |
| leave ISDRJ | -0.36 [-0.63, -0.11] | 4.09 [3.08, 5.06] | -0.11 [-0.23, -0.01] | 3.98 [2.97, 4.99] |
| leave ISRRJ | -0.30 [-0.64, 0.03] | 0.72 [0.03, 1.47] | -0.78 [-1.11, -0.47] | 6.08 [4.42, 7.72] |
| leave ISCRJ | 0.13 [-0.11, 0.38] | -0.09 [-0.62, 0.39] | 0.01 [-0.04, 0.05] | 0.98 [0.02, 1.98] |

![Fig. 8　(a) Frame false-alarm differences and physical-scene intervals from Tables 3 and 4. (b) Detection versus achieved frame false alarms on independent evaluation scenes.](figures/Fig8.png)

Removing the target-protection loss reduced frame false alarms but
increased target distortion for all three families at ordinary SNR.
Withholding direct or repetitive retransmission increased false alarms on
the respective unseen family. For cyclic retransmission at extreme SNR, the
false-alarm interval crossed zero. Supplementary table S10 gives all 576
contrasts across waveform and detection measures.

### 4.6 Interference-free preservation and computational cost

**Noise power can remain close to its input level even when individual
samples change.** Pooling energies over 16 physical scenes, Hybrid gave an
output-to-input noise-power ratio of 0.98634 and relative modification
energy of 0.00007208. For Max-TF the respective ratios were 0.99121 and
0.003492. On the separate 2,048-scene evaluation, $E_\epsilon$ was
$7.23\times10^{-5}$ for Hybrid seed 67 and ranged from $4.44\times10^{-7}$
to $1.34\times10^{-6}$ for the other four seeds. The actual correction
depends on the proposal magnitude as well as the gate.

**Table 5 Restoration time for eight pulses on the same RTX 4060**

| Model | Effective real parameters | Median (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 17.0 |
| U-Net-Tail | 59,714 | 1.5 |
| RSDR-Net | 3.02 M | 25.5 |
| CVED-Net | 11.02 M | 43.0 |

Both plain U-Net and U-Net-Tail have 59,714 effective real parameters. On
this device Hybrid was slower than U-Net-Tail and faster than the two
historical models. The timing covers the eight-pulse restoration forward
pass.

## 5 Conclusions

ReCoVP-Hybrid applies structured estimation followed by complex residual
refinement to restore a noisy waveform affected by interrupted-sampling
repeater jamming. A record-level decomposition identifies where refinement
helps and what it costs. Orthogonal distortion decreased, common
complex-gain error increased and their sum decreased. For the selected
epoch-256 instance, the clearest difference from plain U-Net was fewer
false alarms on interfered target-absent frames. Overall detection
probabilities at the common nominal setting were close. The earlier frozen
RSDR-Net retained an advantage at the strict low-false-alarm operating
point.

The evidence is limited to single-target simulations under the stated scene
distributions. The main grid and the retraining comparisons each use one
instance, and the historical comparators differ in training data and
supervision. The separate calibration evaluation tests threshold transfer.
Independent confirmation on new scenes after freezing the model, endpoint
and reported outcomes, as well as measurements on recorded signals, remain
open.

## Supplementary information

[Online Resource 1](Online_Resource_1_补充材料.md) provides condition-level measurements, paired intervals and evaluation protocols.

## Statements and declarations

**CRediT author contributions.** See the author-verification page.

**Acknowledgments and funding.** Awaiting author confirmation.

**Competing interests.** Awaiting confirmation by all authors.

**Data and code availability.** Condition-level summaries, plotting sources
and a numerical provenance ledger accompany the manuscript. The authors
determine access arrangements for the original waveforms and weights.

**Use of generative tools.** OpenAI Codex assisted with organizing
material, revising and translating text, preparing figures and checking
calculations. The authors take responsibility for the final manuscript.

## References

[1] Wang X, Liu J, Zhang W, Fu Q, Liu Z, Xie X (2007) Mathematic principles of interrupted-sampling repeater jamming (ISRJ). Science in China Series F: Information Sciences 50:113–123. https://doi.org/10.1007/s11432-007-2017-y

[2] Dai G, Yang X, Huan S, Chen Z, Peng C, Xu Y (2025) End-to-end interrupted sampling repeater jamming countermeasure network under low signal-to-noise ratio. Sensors 25:3925. https://doi.org/10.3390/s25133925

[3] Ronneberger O, Fischer P, Brox T (2015) U-Net: convolutional networks for biomedical image segmentation. In: Medical Image Computing and Computer-Assisted Intervention, pp 234–241. https://doi.org/10.1007/978-3-319-24574-4_28

[4] Shlezinger N, Whang J, Eldar YC, Dimakis AG (2023) Model-based deep learning. Proceedings of the IEEE 111:465–499. https://doi.org/10.1109/JPROC.2023.3247480

[5] Golub GH, Pereyra V (1973) The differentiation of pseudo-inverses and nonlinear least squares problems whose variables separate. SIAM Journal on Numerical Analysis 10:413–432. https://doi.org/10.1137/0710036

[6] He K, Zhang X, Ren S, Sun J (2016) Deep residual learning for image recognition. In: IEEE Conference on Computer Vision and Pattern Recognition, pp 770–778. https://doi.org/10.1109/CVPR.2016.90

[7] Wei S, Han H, Zhang H, Wei S, Zhou Y, Zhang L (2026) Interrupted sampling repeater jamming suppression for wideband radar with MCA-ADMM-Net. IEEE Transactions on Neural Networks and Learning Systems. https://doi.org/10.1109/TNNLS.2026.3736439

[8] Liu M, Gao X, Qiu X, Zhao Y (2026) Structure-informed deep filtering for radar HRRP ISRJ mitigation. IEEE Signal Processing Letters 33:3601–3605. https://doi.org/10.1109/LSP.2026.3726844

[9] Bouthillier X, Delaunay P, Bronzi M et al (2021) Accounting for variance in machine learning benchmarks. Proceedings of Machine Learning and Systems 3. https://proceedings.mlsys.org/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html

[10] Efron B (1979) Bootstrap methods: another look at the jackknife. The Annals of Statistics 7:1–26. https://doi.org/10.1214/aos/1176344552

## Equation index

1. Transmitted LFM pulse.
2. Single-pulse target echo.
3. Windowed delayed-LFM repeater interference.
4. Shared-background observation and restoration reference.
5. Four paired states.
6. Target increment on the same background.
7. Complex gain and orthogonal remainder.
8. Orthogonal decomposition of target-increment distortion.
9. Restoration and interference-free preservation metrics.
10. RMS normalization and phase-invariant features.
11. Local windowed delayed-LFM dictionary.
12. Regularized coefficient problem and closed-form solution.
13. First-stage jammer estimate and restoration output.
14. Structured-estimation operator.
15. First-stage error decomposition.
16. Identity for the change in refinement error.
17. Complex-scaling equivariance.
18. Waveform and pulse-compression losses.
19. Target-increment loss.
20. Residual-tail loss.
21. Joint training objective.
