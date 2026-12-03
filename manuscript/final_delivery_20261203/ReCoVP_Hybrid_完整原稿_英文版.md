# Target-response fidelity after structured estimation and complex residual refinement in ReCoVP-Hybrid

*Provisional byline, subject to confirmation by the authors of this paper.*

Xin Huang¹, Houhong Xiang¹*, Bilei Zhou², Xiaolu Zeng³

¹ School of Computer Science and Information Engineering, Hefei University of Technology, Hefei 230601, China.

² Air Force Early Warning Academy, Wuhan 430019, China.

³ School of Information and Electronics, Beijing Institute of Technology, Beijing 100081, China.

*Corresponding author: Houhong Xiang (hhxiang@hfut.edu.cn).

## Abstract

Interrupted-sampling repeater jamming and the target echo share local structure inherited from the transmitted waveform. Jammer
suppression can therefore alter the amplitude, phase and shape of the target response. We propose ReCoVP-Hybrid, a two-stage
restorer that combines regularized variable projection with complex-valued residual refinement. The first stage selects local
delayed-LFM atoms from the observation and solves their complex coefficients analytically. The second stage uses the preliminary
restoration and the removed component to compensate the residual left by the finite dictionary. Training uses four states that
share the target, jammer and noise and jointly constrains waveform error, pulse-compression response, target increments and
residual tail peaks. Evaluation preserves the same interference and noise realization, decomposes the target response into common
complex-gain and orthogonal shape errors, and reports interference-free modification together with detector operating points.
Refinement mainly reduces orthogonal shape error while increasing common gain deviation. Compared with a parameter-matched U-Net,
Hybrid has similar overall detection at the nominal threshold and fewer false alarms on jammed target-absent frames. Under
independent threshold calibration, frozen RSDR-Net retains higher detection at the strict low-false-alarm operating point.

**Keywords** Interrupted-sampling repeater jamming, variable projection, complex residual refinement, target increment, waveform
restoration

## 1 Introduction

Pulse-compression radars transmit signals with a large time–bandwidth product, such as linear frequency modulation (LFM), to
obtain range resolution and processing gain. With mature digital radio-frequency memory (DRFM), a jammer can intercept, store and
retransmit fragments of a pulse while the pulse is still being received. Interrupted-sampling repeater jamming (ISRJ) alternates
between sampling and forwarding, needs only a single antenna, and remains coherent with the transmitted signal [1]. After matched
filtering, the forwarded fragments produce a train of false peaks with processing gain, whose positions, number and amplitudes
depend on the sampling width, the sampling period and the forwarding scheme [1,2]. When these peaks fall near the true target or
inside its main lobe, detection, tracking and imaging are all affected [3,4].

The difficulty of ISRJ lies in its similarity to the target echo. Unlike noise jamming, every ISRJ fragment lies on the chirp
trajectory of the transmitted signal in the time–frequency plane; it differs only by an incomplete time support and a forwarding
delay. Removing samples on the basis of amplitude or energy alone is therefore likely to remove part of the true target as well,
and attenuation or phase offset of the target further degrades coherent integration over pulses. A suppression method should thus
be judged not only by how much jammer it removes but also by how well it preserves the complex response of the true target.

Existing countermeasures fall roughly into three groups. The first group works at the transmitter or jointly at the transmitter
and receiver, increasing separability through frequency agility, pulse staggering, or joint design of waveforms and mismatched
filters [5,6,7,8]. These methods are effective but require cooperation from the waveform and the scheduler, and do not apply
directly to receiver-side processing with a fixed waveform. The second group is receiver-side signal processing that exploits the
interrupted time support, the time–frequency trajectory, or the sparsity of the jammer. Time–frequency analysis and band-pass
filtering build filters from the location of jammer fragments in the time–frequency plane [2,9,10]; Su et al. construct a
cumulative waveform coherence function and an adaptive matched filter in the waveform domain [11]; Liu et al. identify jammer-free
segments with a Gaussian mixture model and then perform sparse reconstruction [12]; Wei et al. estimate jammer parameters to build
a short-time Fourier dictionary and jointly reconstruct target and jammer by morphological component analysis [13], and further
propose multiple-model fusion filtering [14]. These methods are physically interpretable, but their performance depends on how
accurately fragment boundaries, forwarding parameters or dictionaries are estimated. At low SNR or under varying jammer
parameters, missed fragments lose target energy, while misclassified ones leave jammer in the reconstruction [12,15].

The third group is data driven. He et al. build a multistage multidomain network [16]; Wang et al. propose MREDNet, a
multi-residual encoder–decoder that restores LFM signals contaminated by intra-pulse retransmission interference [17]; a
complex-valued Transformer [18] and the complex-valued encoder–decoder CVEDNet [19] process the received signal directly in the
complex domain, the latter combining waveform-domain and pulse-compression-domain losses. Other studies combine recognition and
suppression [20], separate and measure composite ISRJ [21], suppress compound repeater jamming with self-supervised learning [22],
or detect dense jamming by fusing a Transformer with CFAR [23]. In automotive FMCW interference mitigation, complex-valued
convolutional networks [24,25], prior-guided networks [26] and contrastive learning [27] likewise show that learning can exploit
jammer features that are hard to describe by rules; a recent systematic evaluation also points out that conclusions about
data-driven methods depend strongly on the metrics and test conditions [28].

Model-based learning lies between the two. These methods keep the computational steps of sparse reconstruction or iterative
optimization explicit inside the network [29,30,31]. Meng et al. cascade complex-valued segment extraction, segment denoising and
compressed-sensing reconstruction [32]; Lei et al. perform point-wise temporal classification, I/Q residual denoising and sparse
reconstruction in sequence [33]; Huang and Zhang unfold complex-valued FISTA into a network [4]; Wei et al. represent the target
and the jammer with a delayed-LFM dictionary and a local Fourier dictionary and unfold ADMM for two-component sparse recovery
[34]; Liu et al. constrain a filtering network on high-resolution range profiles with structural priors of the target [35]. These
works improve interpretability by combining physical and learned models, but most of them still take clean-target reconstruction
or the jamming suppression ratio as the main objective and rarely examine the complex response of the processor to the true target
separately.

Image and speech restoration offer useful ideas on this point. Conv-TasNet replaces a fixed time–frequency transform with a
learnable encoder and mask estimation, showing that the representation and the treatment of phase directly affect separation
quality [50]. Residual learning [36,51], multistage progressive restoration [52] and blind denoising of real noise [53] show that
decomposing a hard restoration task into stages with clear responsibilities lowers the learning difficulty of each stage. Spatial
feature transform modulates intermediate features with conditional information [37], and deformable alignment in video restoration
aligns before restoring details [54]. Physics-informed learning [55] and data-driven learning of inverse transforms [56] further
show that prior knowledge can enter the representation and the computation of a network rather than only a preprocessing step.
These mechanisms cannot be transplanted to radar signals without verification, but their way of dividing work between structured
estimation and residual compensation matches the needs of ISRJ suppression.

The two routes sit at opposite ends in the degrees of freedom of the correction. Model-based methods modify only a few
parameterized components, so the correction is tightly constrained, but the constraint is only as good as the parameter estimates.
Data-driven methods output a correction waveform as long as the observation; they are expressive, yet nothing prevents them from
altering clean samples. For detection this matters: the residual left by a generic network often still carries part of the chirp
structure of the forwarded fragments and refocuses into peaks in target-free cells after pulse compression, while small
modifications of jammer-free inputs change the statistics of the CFAR reference window. We argue that ISRJ suppression needs not a
larger network but an evidence-gated correction: its bulk should lie in a low-dimensional subspace of LFM fragments identified
from the observation, the amount of correction applied to each fragment should be set by its matched energy relative to the noise
floor so that fragments without evidence shrink to zero automatically, and only what this subspace cannot represent should be
passed to a network whose correction strength is itself gated.

We therefore study receiver-side complex waveform restoration for a fixed LFM waveform and address three questions. First, since
ISRJ fragments inherit the structure of the transmitted waveform, can the explicitly representable part of the jammer be handled
by an analytically solvable model so that the network learns only what the model cannot describe? Second, a finite dictionary
always leaves a representation residual and regularization introduces shrinkage bias; how can these errors be compensated while
keeping the structured estimate? Third, how large is the incidental modification of the target made by an adaptive processor while
it removes the jammer, and how can this modification be measured separately during training and evaluation?

To this end we propose ReCoVP-Hybrid (regularized complex variable projection with hybrid refinement). The method takes the
jammer-free observation with the realized noise as the reference, so that the ideal correction is exactly the jammer. The first
stage selects candidate delays, estimates local windows and regularization weights from phase-invariant features, builds a complex
dictionary, and solves for the jammer coefficients by regularized variable projection. The second stage reads the preliminary
restoration and the estimated jammer and compensates the remaining error with a complex-valued residual network. What
distinguishes this structure from generic restoration networks is how the correction is organized: the first stage has only $K$
complex coefficients per pulse, and the regularization weight of each candidate is set by its matched energy relative to the noise
floor, so candidates without evidence are pushed to zero; the second-stage correction is conditioned on the first-stage estimate
and its applied fraction is limited by a pulse-level gate. Two consequences follow directly: the change made to jammer-free inputs
is governed by evidence rather than by the number of candidates, and what is removed is mainly the component coherent with the
transmitted waveform. The main contributions are as follows.

1. An evidence-gated two-stage structure for complex waveform restoration under ISRJ. In the first stage the network estimates where and which LFM fragments are present, while their complex amplitudes are solved analytically by regularized variable projection with a regularization weight set by each candidate's matched energy relative to the noise floor, so that the bulk of the correction lies in a low-dimensional, interpretable subspace and fragments without evidence are switched off automatically. The second stage, conditioned on the preliminary restoration and the removed jammer, compensates in complex-valued channels the representation residual and the regularization shrinkage bias, with correction strength controlled by phase-invariant gates. The whole mapping is equivariant to complex scaling of the input.
2. An analysis that establishes uniqueness and contraction of the coefficient subproblem; shows that the fixed-dictionary $K/N$ bound on the energy removed from noise does not hold for candidates selected from the observation, estimating the removal of plain projection by order statistics; and gives a deterministic bound on the correction energy under evidence gating that needs no independence assumption, explaining why selecting candidates from noise still leaves the background untouched; decomposes the first-stage error into regularization shrinkage bias, representation residual and target–noise leakage to motivate the refinement stage; and derives the effect of the input-adaptive dictionary on the target-increment response, on which a shared-background four-state training objective is built.
3. An evaluation protocol that reports restoration error, target-increment damage, jammer-free modification and two-dimensional CA-CFAR detection side by side, comparing against 12 parameter-matched families of convolutional restoration networks with three trained instances each, the classical Max-TF and GMM-OMP, and the larger CVEDNet and RSDR-Net, under nominal CFAR, equal measured false-alarm rate and a controlled SNR–JSR sweep. At a comparable parameter count the proposed structure has the smallest jammer-free modification and jammed-background false-alarm rate and the highest detection probability at equal false-alarm rate; inference-time structural diagnostics confirm that the background transparency comes from evidence gating. The cost in target-amplitude shrinkage is quantified.

Section 2 defines the restoration reference and target response. Section 3 develops the model, its properties and the training
objective. Section 4 evaluates these claims at the scene and training-instance levels. Section 5 discusses their scope.

## 2 Signal model and target fidelity

### 2.1 Target Echo and Interrupted-Sampling Repeater Jamming

Let the baseband LFM pulse be

$$
p(t)=\operatorname{rect}\!\left(\frac{t}{T_p}\right)\exp(\mathrm j\pi\mu t^2),\qquad \mu=\frac{B}{T_p}, \tag{1}
$$

where $T_p$ is the pulse width, $B$ the bandwidth, and $\operatorname{rect}(\cdot)$ the rectangular window on $[-1/2,1/2)$. A
coherent processing interval (CPI) contains $P$ pulses with pulse repetition interval $T_r$. Under narrowband, single-target
conditions with target parameters constant within the CPI, the echo in the $m$ th pulse is (the experiments use $P=8$ coherent
pulses, $N=1800$ samples per pulse, a 600-sample template and $N_{\mathrm{fft}}=4096$ zero-padding)

$$
s_m(t)=a\,p(t-\tau)\exp\{\mathrm j2\pi f_D(t+mT_r)\},\qquad m=0,\ldots,P-1, \tag{2}
$$

where the complex $a$ contains the target amplitude and initial phase, $\tau$ is the target delay and $f_D$ the Doppler frequency.

The jammer samples the intercepted signal intermittently with period $T_s$ and width $T_w$ ; the $\ell$ th sampling window is
$w_\ell(t)$. Each fragment is forwarded once or several times; let $\mathcal R_\ell$ be the forwarding set and $d_{\ell r}$ the
delay of the $r$ th forwarding relative to the sampling instant. Covering direct, repeated and cyclic forwarding, the jammer in
the $m$ th received pulse can be written as

$$
j_m(t)=\sum_{\ell}\sum_{r\in\mathcal R_{m\ell}}\beta_{m\ell r}\,
w_{m\ell}(t-d_{m\ell r})\,p(t-d_{m\ell r}-\tau_J)\,
\exp\{\mathrm j2\pi\nu_{m\ell r}t\}, \tag{3}
$$

where $\tau_J$ is the reference delay of the jammer, $\beta_{m\ell r}$ the complex forwarding gain and $\nu_{m\ell r}$ an
additional frequency offset. The three forwarding schemes differ only in the arrangement of $\mathcal R_{m\ell}$ and $d_{m\ell r}$
[1,2]. Here $M_{m\ell}=|\mathcal R_{m\ell}|$ is the number of forwarded copies of that sampled segment. Equation (3) shows that
each jammer fragment is the product of a window, a delayed LFM and a frequency offset; this structure is the basis for the
dictionary in Section 3. None of these parameters is known to the processor at inference. ### 2.2 Observation Model and
Restoration Reference

Sampling one pulse at rate $f_s$ gives $N$ samples:

$$
\boldsymbol y=\boldsymbol s+\boldsymbol j+\boldsymbol\epsilon\in\mathbb C^N,\qquad
\boldsymbol u\triangleq\boldsymbol s+\boldsymbol\epsilon, \tag{4}
$$

where $\boldsymbol\epsilon$ is complex Gaussian noise. We take $\boldsymbol u$ as the restoration reference: the processor must
remove the jammer but is not required to remove receiver noise. There are two reasons. Jammer suppression and noise suppression
are different tasks, and the subsequent pulse compression and coherent integration already suppress noise. Moreover, with
$\boldsymbol u$ as the reference the ideal correction is exactly the jammer, so any change that the processor makes to a
jammer-free input can be measured separately.

Let the processor be $F_\theta:\mathbb C^N\to\mathbb C^N$ and define its correction
$C_\theta(\boldsymbol y)\triangleq\boldsymbol y-F_\theta(\boldsymbol y)$. From (4),

$$
F_\theta(\boldsymbol y)-\boldsymbol u=\boldsymbol j-C_\theta(\boldsymbol y). \tag{5}
$$

Equation (5) states that the restoration error against the noisy reference equals the jammer estimation error, so restoration
against $\boldsymbol u$ is equivalent to estimating the jammer to be subtracted. This equivalence defines the supervision target;
it does not imply that the jammer is uniquely identifiable from an arbitrary single observation, which remains ambiguous when
target and jammer share the same local structure over some interval.

### 2.3 Shared-Background Four States and Target Response

The restoration error describes only the overall behavior on a jammed observation and cannot tell whether the error comes from
residual jammer or from target damage. For one realization $(\boldsymbol s,\boldsymbol j,\boldsymbol\epsilon)$ we therefore
construct four states,

$$
\boldsymbol y_{00}=\boldsymbol\epsilon,\quad
\boldsymbol y_{10}=\boldsymbol s+\boldsymbol\epsilon,\quad
\boldsymbol y_{01}=\boldsymbol j+\boldsymbol\epsilon,\quad
\boldsymbol y_{11}=\boldsymbol s+\boldsymbol j+\boldsymbol\epsilon, \tag{6}
$$

![Fig. 1　Schematic timing for three forwarding families and their four shared-background states. A, B and C denote successive sampled segments. Blocks show order only.](figures/Fig1.png)

where the subscripts indicate the presence of the target and the jammer. The four states share the same noise and the same jammer;
removing the target leaves the jammer unchanged. Physically, the jammer forwards the transmitted signal before it is reflected by
the target, so fixing the jammer and toggling the target is a reasonable offline intervention that isolates the processor's
response to the target.

Under the jammed background, define the target increment and its error

$$
\boldsymbol d\triangleq F_\theta(\boldsymbol y_{11})-F_\theta(\boldsymbol y_{01}),\qquad
\boldsymbol\eta\triangleq\boldsymbol d-\boldsymbol s. \tag{7}
$$

A processor that is transparent to the target gives $\boldsymbol d=\boldsymbol s$ ; a nonlinear input-adaptive processor generally
does not. With the residuals $\boldsymbol e_{11}=F_\theta(\boldsymbol y_{11})-\boldsymbol u$ and
$\boldsymbol e_{01}=F_\theta(\boldsymbol y_{01})-\boldsymbol\epsilon$ of the two jammed states,
$\boldsymbol\eta=\boldsymbol e_{11}-\boldsymbol e_{01}$ and

$$
\|\boldsymbol\eta\|_2^2=\|\boldsymbol e_{11}\|_2^2+\|\boldsymbol e_{01}\|_2^2
-2\operatorname{Re}\left(\boldsymbol e_{01}^{H}\boldsymbol e_{11}\right). \tag{8}
$$

Equation (8) shows that lowering the restoration error $\|\boldsymbol e_{11}\|_2$ alone does not guarantee a lower
target-increment error; the correlation between the two residuals also matters. When they are highly correlated, residual jammer
cancels in the difference and target damage can be small; when they are uncorrelated, the target-increment error can be large even
if each residual is small. This is why we evaluate restoration error and target damage separately.

To distinguish types of target damage, assume $\boldsymbol s\neq\boldsymbol 0$ and project $\boldsymbol d$ onto the target
direction:

$$
g\triangleq\frac{\boldsymbol s^{H}\boldsymbol d}{\|\boldsymbol s\|_2^2},\qquad
\boldsymbol q\triangleq\boldsymbol d-g\boldsymbol s,\qquad \boldsymbol s^{H}\boldsymbol q=0. \tag{9}
$$

Since $\boldsymbol\eta=(g-1)\boldsymbol s+\boldsymbol q$ with orthogonal terms,

$$
\frac{\|\boldsymbol\eta\|_2^2}{\|\boldsymbol s\|_2^2}=|g-1|^2+\frac{\|\boldsymbol q\|_2^2}{\|\boldsymbol s\|_2^2}. \tag{10}
$$

The first term is the complex-gain deviation, with $|g|<1$ corresponding to attenuation and $\arg g\neq0$ to a phase offset; the
second is the shape error that a single complex gain cannot explain. They affect detection differently: gain deviation lowers the
compressed peak directly, whereas shape error mainly raises sidelobes or broadens the peak. Equation (10) also shows that mean
amplitude preservation and mean target damage can move in different directions and cannot substitute for each other.

## 3 ReCoVP-Hybrid

### 3.1 Overall Structure and Design Rationale

ReCoVP-Hybrid processes each pulse independently; input and output are complex vectors of length $N$. The design follows from
(3): each ISRJ fragment has the form "local window × delayed LFM", and the shape of the delayed LFM is known at the receiver. Once
the delays of the jammer fragments and their window shapes are estimated from the observation, the jammer lies in the span of a
set of known structured atoms, and the complex amplitudes follow from linear least squares without regression by a network. In
this stage the network only performs two kinds of nonlinear estimation: where to place atoms (delays) and what time support each
atom has (windows).

This representation is incomplete. Candidate delays can be missed, windows can be misestimated, jammer frequency offsets are not
modeled per atom, and regularization shrinks the coefficients toward zero; all of these leave residuals in the first-stage output
(Section 3-E gives the exact decomposition). The second stage is therefore not restricted to the span of the dictionary and
estimates an additional correction with a complex-valued convolutional network. It reads two inputs: the preliminary restoration
$\widehat{\boldsymbol u}_1$ shows what is left, and the estimated jammer $\widehat{\boldsymbol j}_1$ shows what has already been
removed; together they indicate whether a residual has the same origin as the removed jammer. Both corrections are subtracted from
the observation:

$$
\widehat{\boldsymbol j}_1=\mathcal S_1(\boldsymbol y),\qquad
\widehat{\boldsymbol u}_1=\boldsymbol y-\widehat{\boldsymbol j}_1,\qquad
\boldsymbol\delta_2=\mathcal S_2(\widehat{\boldsymbol u}_1,\widehat{\boldsymbol j}_1),\qquad
\widehat{\boldsymbol u}=\widehat{\boldsymbol u}_1-\boldsymbol\delta_2. \tag{11}
$$

The total correction is $C_\theta(\boldsymbol y)=\widehat{\boldsymbol j}_1+\boldsymbol\delta_2$. The pipeline uses only the
observation and the known transmitted waveform; it never reads target positions, jammer supports or true coefficients, and the
four-state ground truth is used only for training and evaluation.

The same principle decides the split between real-valued and complex-valued computation. Every decision that must be invariant to
a global phase rotation (candidate positions, window shapes, regularization weights, gate strengths) is computed from
phase-invariant real features, and every quantity that must preserve phase relations (atoms, coefficients, correction waveforms)
is computed in the complex domain. Section 3-H shows that this split makes the whole mapping equivariant to complex scaling of the
input.

**Table 3-A Design assumptions and measurements**

| Design choice | Evidence used to assess it |
| --- | --- |
| Constrained first-stage correction | Proposition 1 and jammer-free responses |
| Positive candidate-wise regularization | Noise-only modification after removing regularization |
| Gated residual update | Retrained fixed-gate control in Table 3 |
| Shared-background increments | Gain and orthogonal error on the same target |
| Pulse-compression and tail terms | Retrained loss controls in Table 3 |
| Phase-invariant real features and complex updates | Proposition 3 and the numerical scaling check |

![Fig. 2　Structured estimation and complex refinement.](figures/Fig2.png)

Algorithm 1 summarizes inference.

> **Algorithm 1: Single-pulse inference of ReCoVP-Hybrid**
> Input: jammed pulse $\boldsymbol y\in\mathbb C^N$; known LFM template $\boldsymbol p$.
> 1. Compute the RMS scale $r$ and the normalized input $\boldsymbol x=\boldsymbol y/r$ (12).
> 2. Extract the four phase-invariant features $\boldsymbol\phi$ (13) and obtain shared features $\boldsymbol h\in\mathbb R^{13\times N}$ from the feature encoder–decoder.
> 3. Select $K$ candidate peaks $a_k$ from the template correlation magnitude and refine them to delays $\tau_k$ by (14).
> 4. Generate delayed templates $\boldsymbol t_k$ by (15), obtain real windows $\boldsymbol m_k$ from the window network, and form the dictionary $\boldsymbol B$ by (16).
> 5. Obtain $\boldsymbol\Lambda$ from the regularization head (17), solve (19) for $\widehat{\boldsymbol j}_1$, and set $\widehat{\boldsymbol u}_1=\boldsymbol y-\widehat{\boldsymbol j}_1$.
> 6. Feed $(\widehat{\boldsymbol u}_1/r,\widehat{\boldsymbol j}_1/r)$ to the complex refinement network to obtain the proposal $\widetilde{\boldsymbol\delta}$ and the pulse-level gate $\alpha$ ((23)–(25)).
> 7. Output $\widehat{\boldsymbol u}=\widehat{\boldsymbol u}_1-r\alpha\widetilde{\boldsymbol\delta}$.

### 3.2 Scale Normalization and Phase-Invariant Features

The amplitude of the received signal varies widely with target range and jammer power. A nonzero input is normalized by its
root-mean-square scale,

$$
r(\boldsymbol y)=\Big(\tfrac1T\textstyle\sum_{n=0}^{N-1}|y_n|^2\Big)^{1/2},\qquad
\boldsymbol x=\boldsymbol y/r(\boldsymbol y), \tag{12}
$$

and the all-zero input is defined separately by $r=1$, $\boldsymbol x=\boldsymbol 0$. All corrections are estimated in
normalized coordinates and multiplied by $r$, so the output keeps the absolute amplitude of the input.

With the unit-energy template $\widetilde{\boldsymbol p}$ and the correlation magnitude
$\boldsymbol a=|\boldsymbol x\star\widetilde{\boldsymbol p}|$, four features are formed at each sample:

$$
\boldsymbol\phi_n=\big[\,|x_n|,\;a_n,\;\operatorname{Re}\ell_n,\;\operatorname{Im}\ell_n\,\big]^\top,\qquad
\ell_n=x_nx_{n-1}^{*},\ \ell_0=0. \tag{13}
$$

The three kinds of features play different roles. $|x_n|$ describes local energy, and abrupt energy changes often mark the
boundaries of jammer fragments. $a_n$ describes how well the observation matches the known LFM, and its peaks indicate possible
delayed waveforms. The phase of the lag product $\ell_n$ equals the local instantaneous frequency times the sampling interval; on
an LFM it changes linearly with time, and the forwarding delays and frequency offsets of jammer fragments introduce jumps into
this pattern. All three are unchanged when the input is multiplied by $e^{\mathrm j\varphi}$, so candidate selection and window
estimation do not depend on the global phase.

The feature encoder is a one-dimensional U-Net [38] with widths $4\to13\to26\to44$ and lengths $N\to N/2\to N/4$ ; each
convolution is followed by group normalization [39] and ReLU. The decoder returns to shared features $\boldsymbol h$ of size
$13\times N$ through two upsampling steps with skip connections. The skips keep details near fragment boundaries, and the
downsampling path gathers context over longer time spans, which helps to distinguish the multiple similar fragments produced by
repeated forwarding.

### 3.3 Candidate Delay Selection and Refinement

The correlation magnitude of the observation with the unnormalized LFM template is computed, local peaks are found by a 13-point
max pooling over indices $2\le n\le N-3$, and the $K=16$ largest peaks are selected with a minimum spacing of 6 samples. If fewer
than $K$ local peaks exist, the remainder is filled by magnitude from other positions, with ties broken by the smaller index. The
candidates depend only on the observation and the known template.

Integer candidates cannot represent fractional delays or absorb peak shifts caused by frequency offsets. For each candidate $a_k$
, the shared features in its neighborhood, globally pooled features, its normalized position and peak information form a
59-dimensional vector $\boldsymbol h_k$, and a $59\to64\to1$ multilayer perceptron gives a bounded refinement

$$
\tau_k=a_k+2\tanh\big(f_\tau(\boldsymbol h_k)\big). \tag{14}
$$

The refinement is limited to $\pm2$ samples so that the network adjusts near each candidate and cannot move a candidate onto
another peak. The cost is that jammer fragments missed by pooling cannot be recovered by refinement; this error is left to the
second stage.

### 3.4 Local-Window Dictionary

To represent fractional delays, a linear phase is applied to the unit-energy template in an $N_{\mathrm{fft}}=4096$ -point
frequency domain and the first $N$ samples are kept:

$$
\boldsymbol t_k=\mathcal T_{N}\,\mathcal F_{N_{\mathrm{fft}}}^{-1}\Big[\widetilde{\boldsymbol P}\odot\exp(-\mathrm j2\pi\boldsymbol f\tau_k)\Big], \tag{15}
$$

where $\widetilde{\boldsymbol P}$ is the DFT of the zero-padded template, $\boldsymbol f$ the normalized frequency vector in DFT
order, and $\mathcal T_{N}$ the truncation to the first $N$ samples.

A candidate delay identifies which delayed LFM is present but not which of its samples belong to a forwarded fragment. By (3) a
fragment is a delayed LFM truncated by a sampling window, so a time window is estimated for each candidate. The window network
takes two groups of inputs: the 13 shared feature channels $\boldsymbol h$, and 9 candidate-specific matching channels obtained
by smoothing the conjugate product $\boldsymbol x\odot\boldsymbol t_k^{*}$ with 5-, 15- and 31-point moving averages and taking,
at each scale, the magnitude and the real and imaginary parts of the lag product. A fragment that matches $\boldsymbol t_k$
appears in $\boldsymbol x\odot\boldsymbol t_k^{*}$ as a nearly constant complex envelope with large magnitude and near-zero
adjacent phase difference, whereas mismatched parts appear as fast phase rotation; the multiscale smoothing lets the network see
both narrow and wide fragments. The 22 input channels pass through $22\to12\to1$ point-wise convolutions, a sigmoid and
three-point mean smoothing, and are normalized by their peak (with a floor of 0.05) to give a real window
$\boldsymbol m_k\in[0,1]^N$. The atoms are

$$
\boldsymbol b_k=\frac{\boldsymbol m_k\odot\boldsymbol t_k}{\|\boldsymbol m_k\odot\boldsymbol t_k\|_2+10^{-12}},\qquad
\boldsymbol B=[\boldsymbol b_1,\ldots,\boldsymbol b_K]\in\mathbb C^{N\times K}. \tag{16}
$$

All candidates share one window network and obtain different windows because their template positions and matching features
differ. Atoms are normalized to unit energy and their complex amplitudes are determined by the coefficient solve. A one-to-one
correspondence between atoms and physical fragments is not required: one fragment may be represented by several atoms, and one
window may cover several adjacent fragments.

### 3.5 Regularized Variable Projection

**Coefficient subproblem.** Given $\boldsymbol B$, the jammer coefficients can be found by least squares. Because candidates are
only a few samples apart, neighboring atoms are highly correlated and $\boldsymbol B^H\boldsymbol B$ may be ill-conditioned; a
direct solve then produces large coefficients of opposite signs. Each candidate therefore receives a regularization weight
$\lambda_k>0$. Let $\widehat\sigma^2$ be a robust spread of the normalized input (a center obtained by three
inverse-distance-weighted updates, then the median squared distance to it divided by $\log2$), and let
$\rho_k=|\boldsymbol b_k^H\boldsymbol x|^2/\widehat\sigma^2$ be the correlation strength of candidate $k$. The regularization
head ($61\to16\to1$) outputs a real $v_k$, and

$$
z_k=v_k+2\big[\log 9-\log(1+\rho_k)\big],\qquad
\lambda_k=10^{-4}+\exp\{30\tanh(z_k/30)\},\qquad
\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_K). \tag{17}
$$

The bias $-2\log(1+\rho_k)$ assigns weaker regularization by default to strongly correlated candidates and stronger regularization
to weak ones, and the network output $v_k$ adjusts this default; the $\tanh$ limiter and the positive floor ensure
$\lambda_k\in(10^{-4},10^{-4}+e^{30})$. The subproblem is

$$
\widehat{\boldsymbol c}=\arg\min_{\boldsymbol c\in\mathbb C^K}\;
\|\boldsymbol x-\boldsymbol B\boldsymbol c\|_2^2+\boldsymbol c^H\boldsymbol\Lambda\boldsymbol c. \tag{18}
$$

Setting the Wirtinger derivative with respect to $\boldsymbol c^{*}$ to zero gives the normal equations
$(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)\widehat{\boldsymbol c}=\boldsymbol B^H\boldsymbol x$. For any
$\boldsymbol v\neq\boldsymbol0$,
$\boldsymbol v^H(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)\boldsymbol v=\|\boldsymbol B\boldsymbol v\|_2^2+\sum_k\lambda_k|v_k|^2>0$
; the system matrix is positive definite and (18) has a unique solution whether or not the columns of the dictionary are
correlated. The first-stage jammer estimate is

$$
\widehat{\boldsymbol j}_1=r\,\boldsymbol B\widehat{\boldsymbol c}=\boldsymbol P\boldsymbol y,\qquad
\boldsymbol P\triangleq\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol B^H. \tag{19}
$$

This follows the idea of variable projection [40,41,42]: in a separable nonlinear least-squares problem the linear parameters have
a closed-form solution given the nonlinear ones and can be eliminated, so that only the nonlinear parameters need to be optimized.
Here the nonlinear parameters (delays, windows, regularization) are estimated by networks, the linear coefficients are obtained
analytically from (19), and gradients propagate to the networks through the solution of the linear system [31]. Compared with
unfolding a fixed number of iterations [4,30,34], the coefficients are always exactly optimal for the given dictionary and the
network does not have to learn the iteration itself. The implementation solves for $\widehat{\boldsymbol c}$ with a linear solver
rather than forming an inverse; the solve uses double-precision complex arithmetic and the rest uses single precision.

**Proposition 1 (contraction for a fixed representation).** If $\boldsymbol B$ is fixed and $\boldsymbol\Lambda\succ0$, then
$\boldsymbol P$ is Hermitian positive semidefinite with eigenvalues in $[0,1)$. With $\sigma_1\ge\cdots\ge\sigma_K$ the singular
values of $\boldsymbol B\boldsymbol\Lambda^{-1/2}$, the nonzero eigenvalues of $\boldsymbol P$ are $\sigma_k^2/(1+\sigma_k^2)$
and $\operatorname{tr}\boldsymbol P=\sum_k\sigma_k^2/(1+\sigma_k^2)<K$.

Appendix A gives the proof. For every nonzero observation, the norm of the structured correction is strictly smaller than the norm
of the observation. The complementary operator is nonexpansive. The bound applies to a fixed representation. In general
$\boldsymbol P^2\ne\boldsymbol P$, so regularized variable projection is distinct from orthogonal projection.

**Corollary 1 (degrees of freedom of the correction for a fixed dictionary).** Under the conditions of Proposition 1, if the noise
$\boldsymbol\epsilon\sim\mathcal{CN}(\boldsymbol0,\sigma^2\boldsymbol I_N)$ is independent of $\boldsymbol B$ and
$\boldsymbol\Lambda$, then

$$
\frac{\mathbb E\|\boldsymbol P\boldsymbol\epsilon\|_2^2}{\mathbb E\|\boldsymbol\epsilon\|_2^2}=\frac{\operatorname{tr}(\boldsymbol P^2)}{N}\le\frac{\operatorname{tr}\boldsymbol P}{N}<\frac{K}{N}. \tag{19a}
$$

The proof uses
$\mathbb E\|\boldsymbol P\boldsymbol\epsilon\|_2^2=\sigma^2\operatorname{tr}(\boldsymbol P^H\boldsymbol P)=\sigma^2\operatorname{tr}(\boldsymbol P^2)$
and $\mu_k^2\le\mu_k$ for eigenvalues $\mu_k\in[0,1)$. With $K=16$ and $N=1800$ the right-hand side is below 0.89%. This bound
holds only for a fixed dictionary that is independent of the noise. The actual dictionary is selected from the observation, and
data-adaptive selection pushes the atoms onto the strongest correlation peaks of the noise, so projection removes more than $K/N$
. If the matched energies at different positions are approximated as independent unit-mean exponential variables and the atoms as
nearly orthogonal, the expected sum of the $K$ largest values is $K(1+H_N-H_K)\approx K[1+\ln(N/K)]$, where $H_n$ is the $n$ th
harmonic number. For $K=16$ and $N=1800$ this is about 91, i.e. unregularized least squares would remove about 5.1% of the noise
energy, about six times the bound (19a); the zero-training diagnostic in Section 4.5 measures 5.6%. The fixed-dictionary bound
therefore does not determine the noise modification produced by the adaptive estimator.

**Corollary 2 (correction energy under evidence gating).** For any dictionary $\boldsymbol B$ with unit-norm columns (which may
depend on $\boldsymbol y$) and $\boldsymbol\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_K)$ with
$\lambda_{\min}=\min_k\lambda_k>0$, the first-stage correction satisfies

$$
\frac{\|\widehat{\boldsymbol j}_1\|_2^2}{\|\boldsymbol y\|_2^2}\le\frac{K\,\widehat\sigma^2}{N\,\lambda_{\min}^2}\sum_{k=1}^{K}\rho_k. \tag{19b}
$$

Proof: let $\boldsymbol G=\boldsymbol B^H\boldsymbol B$ and
$\boldsymbol v=(\boldsymbol G+\boldsymbol\Lambda)^{-1}\boldsymbol B^H\boldsymbol x$, so that
$\widehat{\boldsymbol j}_1=r\boldsymbol B\boldsymbol v$. First,
$\|\boldsymbol B\boldsymbol v\|_2^2=\boldsymbol v^H\boldsymbol G\boldsymbol v\le\|\boldsymbol G\|_2\|\boldsymbol v\|_2^2$, with
$\|\boldsymbol G\|_2\le\operatorname{tr}\boldsymbol G=K$ for unit-norm columns. Second, $\boldsymbol G\succeq0$, so the smallest
eigenvalue of $\boldsymbol G+\boldsymbol\Lambda$ is at least $\lambda_{\min}$ and
$\|\boldsymbol v\|_2\le\|\boldsymbol B^H\boldsymbol x\|_2/\lambda_{\min}$. Using
$\|\boldsymbol B^H\boldsymbol x\|_2^2=\widehat\sigma^2\sum_k\rho_k$, $\|\boldsymbol y\|_2^2=r^2\|\boldsymbol x\|_2^2$ and
$\|\boldsymbol x\|_2^2=N$ gives (19b). $\square$

Equation (19b) holds for every sample regardless of how the candidates were selected; every quantity on its right-hand side is
computed from the same observation, so it does not need the independence assumption of Corollary 1. It shows that the correction
energy is controlled jointly by the evidence $\rho_k$ and the smallest regularization weight, not by the number of candidates $K$
. By (17), atoms with small matched energy receive large $\lambda_k$: when no atom has evidence the right-hand side of (19b) is
tiny and the first stage hardly touches the observation; when a jammer fragment is present the corresponding $\rho_k$ grows,
$\lambda_k$ shrinks and the correction approaches the least-squares solution on that atom. When strong and weak atoms coexist,
$\lambda_{\min}$ is set by the strong atom and (19b) becomes loose, so it describes the mechanism rather than predicting values;
measured values are given in Section 4.5.

**Sources of first-stage error.** Decompose the true jammer into parts inside and outside the span of the dictionary,
$\boldsymbol j=\boldsymbol B\boldsymbol c^\star+\boldsymbol j_\perp$, where $\boldsymbol c^\star$ is the least-squares
coefficient of $\boldsymbol j$ on $\operatorname{span}(\boldsymbol B)$ and $\boldsymbol B^H\boldsymbol j_\perp=\boldsymbol 0$.

**Proposition 2 (decomposition of the first-stage error).** Under the conditions of Proposition 1,

$$
\widehat{\boldsymbol u}_1-\boldsymbol u=
\underbrace{\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda\,\boldsymbol c^\star}_{\text{shrinkage bias}}
+\underbrace{\boldsymbol j_\perp}_{\text{representation residual}}
-\underbrace{\boldsymbol P(\boldsymbol s+\boldsymbol\epsilon)}_{\text{target and noise leakage}}. \tag{20}
$$

The proof uses $\boldsymbol P\boldsymbol j_\perp=\boldsymbol 0$ and
$(\boldsymbol I-\boldsymbol P)\boldsymbol B=\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda$
; see Appendix A. The three terms correspond to three failure modes. The first grows with $\boldsymbol\Lambda$: regularization
stabilizes the coefficients but leaves part of the representable jammer behind, and this part lies in the span of the dictionary,
close in direction to $\widehat{\boldsymbol j}_1$. The second comes from missed candidates, window errors and unmodeled frequency
offsets and cannot be removed by regularization. The third is the incidental modification of target and noise by the first stage
and is most pronounced when an atom coincides with the target in delay and window. The three terms pull in different directions:
reducing $\boldsymbol\Lambda$ lowers the first but amplifies the third when the dictionary is ill-conditioned, and enlarging the
dictionary lowers the second but raises the chance that an atom overlaps the target. Tuning the first stage alone can hardly
suppress all three at once, which is the direct reason for the second stage. The second stage reads both
$\widehat{\boldsymbol u}_1$ and $\widehat{\boldsymbol j}_1$: the first term shares its origin with $\widehat{\boldsymbol j}_1$
and can be recognized from the correlation between the two inputs; the second remains in $\widehat{\boldsymbol u}_1$ as unremoved
LFM-like fragments; and the third requires the second stage not to weaken the target further, which is enforced by the
target-increment loss of Section 3.9.

### 3.6 Effect of the Adaptive Dictionary on the Target Response

Propositions 1 and 2 hold for a fixed dictionary. In practice $\boldsymbol B$ and $\boldsymbol\Lambda$ are estimated from the
observation, and adding the target changes the candidates, windows and regularization, hence the whole operator. Let
$\boldsymbol y_0=\boldsymbol j+\boldsymbol\epsilon$ be the target-free jammed observation,
$\boldsymbol P_0=\boldsymbol P(\boldsymbol y_0)$, $\boldsymbol P_1=\boldsymbol P(\boldsymbol y_0+\boldsymbol s)$, and
$F_1(\boldsymbol y)=(\boldsymbol I-\boldsymbol P(\boldsymbol y))\boldsymbol y$ the first-stage output. The first-stage
target-increment error follows directly from the definitions:

$$
\boldsymbol\eta_1=F_1(\boldsymbol y_0+\boldsymbol s)-F_1(\boldsymbol y_0)-\boldsymbol s
=-\boldsymbol P_1\boldsymbol s-(\boldsymbol P_1-\boldsymbol P_0)\boldsymbol y_0, \tag{21}
$$

and the triangle inequality gives

$$
\|\boldsymbol\eta_1\|_2\le\|\boldsymbol P_1\boldsymbol s\|_2+\|\boldsymbol P_1-\boldsymbol P_0\|_2\,\|\boldsymbol y_0\|_2. \tag{22}
$$

The first term on the right of (21) is the direct modification of the target by the current operator; the second is the additional
term produced when the operator change acts on the background. Under strong jamming $\|\boldsymbol y_0\|_2$ is large, and even a
small operator change caused by the target can make the second term dominate. Checking $\boldsymbol P\boldsymbol s$ with a frozen
dictionary is therefore insufficient for assessing target fidelity: candidates switch discontinuously where the peak ordering
changes, and no global Lipschitz bound on the operator change exists. For this reason the target increment (7) is computed on the
fully re-estimated output in both training and evaluation, instead of on outputs with some modules frozen. Equation (22) also
suggests a measurable diagnostic: recording $\|\boldsymbol P_1-\boldsymbol P_0\|_2$ together with the target damage shows whether
the damage comes mainly from direct modification or from operator switching.

### 3.7 Complex-Valued Residual Refinement

**Inputs and complex convolution.** The second stage operates in normalized coordinates on two complex inputs,
$\boldsymbol r_1=\widehat{\boldsymbol u}_1/r$ and $\boldsymbol j_1=\widehat{\boldsymbol j}_1/r$. Its backbone consists of
bias-free complex convolutions [43]. For complex weights $\boldsymbol W=\boldsymbol W_R+\mathrm j\boldsymbol W_I$ and features
$\boldsymbol z=\boldsymbol z_R+\mathrm j\boldsymbol z_I$,

$$
\boldsymbol W*\boldsymbol z=(\boldsymbol W_R*\boldsymbol z_R-\boldsymbol W_I*\boldsymbol z_I)+\mathrm j(\boldsymbol W_R*\boldsymbol z_I+\boldsymbol W_I*\boldsymbol z_R). \tag{23}
$$

Biases are removed so that every layer commutes with global complex scaling: multiplying the input by $c$ multiplies the output by
exactly $c$.

**Phase-invariant real gates.** The difficulty of complex networks lies in the nonlinearity. Applying ReLU or tanh separately to
real and imaginary parts makes the output depend on the absolute phase of the input and breaks the commutation above. We place all
nonlinearity in a phase-invariant real branch and apply its output as a multiplicative gate to the complex features. The output
$\boldsymbol v$ of each complex convolution is multiplied by a gate $\boldsymbol g$:

$$
\boldsymbol z^{+}=\boldsymbol g\odot\boldsymbol v,\qquad
\boldsymbol g=\operatorname{sigmoid}\Big(\operatorname{SiLU}\big(\mathcal K[\log(|\boldsymbol v|_\varepsilon+10^{-3}),\,\boldsymbol\psi]\big)\Big),\qquad
|v|_\varepsilon=\sqrt{|v|^2+10^{-14}}, \tag{24}
$$

where $\mathcal K$ is a real convolution and $\boldsymbol\psi$ consists of six phase-invariant conditioning channels: the
point-wise log magnitudes of the two inputs, the real and imaginary parts of the lag product of $\boldsymbol r_1$, and the real
and imaginary parts of $\boldsymbol r_1\odot\boldsymbol j_1^{*}$. The last two measure, at each instant, how strongly the
preliminary restoration is correlated with the removed jammer, and are the main cue for identifying the shrinkage bias in (20); at
lower resolutions $\boldsymbol\psi$ is obtained by average pooling. The gate scales only the modulus of the complex features and
leaves their phase unchanged. Modulating intermediate features with conditioning features has a counterpart in image restoration
[37]; the difference is that the modulation here is purely multiplicative, without the additive offset that would break phase
relations. Because SiLU is bounded below by $-0.278$, the gate takes values in about $(0.431,1)$ ; it is a continuous strength
adjuster and cannot switch a position off completely.

**Network hierarchy.** The refinement network is a four-level complex U-Net with widths $9,13,17,21$ and lengths $N,N/2,N/4,N/8$,
each level containing complex residual blocks [36]. At the lowest resolution, three complex convolution blocks with dilation rates
1, 2 and 4 enlarge the temporal receptive field without further downsampling, so that the network covers similar fragments tens of
samples apart produced by repeated forwarding. The decoder returns to full resolution through three upsampling steps with skip
connections, and a final bias-free complex convolution outputs a single-channel proposal $\widetilde{\boldsymbol\delta}$.
Upsampling interpolates real and imaginary parts linearly and downsampling uses average pooling; both commute with complex
scaling.

**Pulse-level scalar gate.** The in-layer gates adjust features at each position and channel but cannot decide whether a pulse
needs refinement at all. For a jammer-free input, for example, the first-stage output is already close to the reference and the
proposal should hardly be used. An independent scalar head therefore summarizes the mean, standard deviation and 95th percentile
of the six conditioning channels over the pulse (18 values) together with the ratio of first-stage jammer energy to observation
energy and the peak-to-average power ratio of the compressed preliminary restoration, 20 inputs in total, and a $20\to4\to1$
perceptron outputs

$$
\alpha=\operatorname{sigmoid}\big(f_\alpha(\boldsymbol h_\alpha)\big)\in(0,1),\qquad
\boldsymbol\delta_2=r\,\alpha\,\widetilde{\boldsymbol\delta}. \tag{25}
$$

The energy ratio indicates how much the first stage has removed, and the peak-to-average ratio indicates whether the compressed
preliminary restoration still contains obvious false peaks; both are direct cues for whether further correction is needed.
$\alpha$ limits only the fraction of the proposal that is applied, not the energy of the proposal itself.

**When refinement helps.** Let $\boldsymbol e_1=\widehat{\boldsymbol u}_1-\boldsymbol u$ be the first-stage error. Since
$\widehat{\boldsymbol u}-\boldsymbol u=\boldsymbol e_1-\boldsymbol\delta_2$,

$$
\|\widehat{\boldsymbol u}-\boldsymbol u\|_2^2-\|\boldsymbol e_1\|_2^2=\|\boldsymbol\delta_2\|_2^2-2\operatorname{Re}\big(\boldsymbol e_1^H\boldsymbol\delta_2\big). \tag{26}
$$

The restoration error of a sample therefore decreases if and only if
$2\operatorname{Re}(\boldsymbol e_1^H\boldsymbol\delta_2)>\|\boldsymbol\delta_2\|_2^2$, i.e., the correction is sufficiently
aligned with the first-stage error and its magnitude is less than twice the projection of the error onto it. Equation (26) holds
exactly for each sample and requires no independence or linearization. It also clarifies the role of the scalar gate: for a given
direction the optimal $\alpha$ is
$\operatorname{Re}(\boldsymbol e_1^H\widetilde{\boldsymbol\delta})/(r\|\widetilde{\boldsymbol\delta}\|_2^2)$ clipped to $(0,1)$,
and when the direction of the proposal is unreliable a small $\alpha$ limits the possible increase of error. The same analysis
applies to target damage if $\boldsymbol\delta_2$ is replaced by the difference of the refinements in the two jammed states.

Table 3-1 lists the interfaces and sizes of the network.

**Table 3-1. Modules and interfaces of ReCoVP-Hybrid** (batch dimension omitted)

|Module|Input → output|Structure|Role|
|---|---|---|---|
|RMS normalization|$\mathbb C^{1800}\to\mathbb C^{1800}$, scale $r$|(12)|Common amplitude scale; physical output scale kept|
|Feature encoder–decoder|real $4\times1800\to13\times1800$|widths 13/26/44, two downsamplings, GN+ReLU, skips|Fuse energy, template matching and local phase change|
|Candidate selection|correlation magnitude → 16 integer positions|13-point max pooling, spacing ≥6|Locate possible delayed waveforms|
|Delay refinement head|$59\to64\to1$|MLP, bounded ±2 samples|Absorb fractional delays and peak shifts|
|Window network|real $22\times1800\to1\times1800$ per candidate|$22\to12\to1$ point-wise conv, sigmoid, smoothing|Estimate the time support of each atom|
|Dictionary and regularization head|$\mathbb C^{1800\times16}$; $61\to16\to1$|(16), (17)|Build atoms; set per-candidate regularization|
|Coefficient solve|$16\times16$ positive-definite system|(19), double precision|Complex amplitudes and $\widehat{\boldsymbol j}_1$|
|Complex encoder|2 complex inputs → complex $9\times1800\to13\times900\to17\times450\to21\times225$|bias-free complex conv, residual blocks, phase-invariant real gates|Aggregate multiscale residual structure|
|Dilated bottleneck|complex $21\times225$|dilation 1/2/4|Enlarge temporal receptive field|
|Complex decoder|complex $21\times225\to1\times1800$|three upsamplings, skips|Full-resolution proposal $\widetilde{\boldsymbol\delta}$|
|Scalar gate|real 20 → scalar $\alpha$|$20\to4\to1$ MLP, sigmoid|Fraction of the proposal applied to the pulse|

The network has 57,525 effective real parameters, a complex parameter counting as two. Most of them lie in the feature encoder and
the complex refinement network; dictionary construction and the coefficient solve have no trainable parameters. ### 3.8
Complex-Scaling Equivariance and Complexity

**Proposition 3 (complex-scaling equivariance).** Assume exact arithmetic and a deterministic tie-breaking rule in candidate
selection. For any nonzero complex $c$,

$$
F_\theta(c\boldsymbol y)=c\,F_\theta(\boldsymbol y). \tag{27}
$$

In outline (details in Appendix A): by (12), $r(c\boldsymbol y)=|c|\,r(\boldsymbol y)$ and the normalized input becomes
$e^{\mathrm j\arg c}\boldsymbol x$, a global phase rotation. The features (13), the correlation magnitude and the deterministic
peak selection are unchanged, so candidates, windows, regularization and dictionary are unchanged; $\widehat{\boldsymbol c}$ is
multiplied by $e^{\mathrm j\arg c}$ and $\widehat{\boldsymbol j}_1$ by $c$. In the second stage, bias-free complex convolutions,
complex linear interpolation and average pooling commute with phase rotation, while the phase-invariant conditioning features and
gates are unchanged, so $\boldsymbol\delta_2$ is also multiplied by $c$. The proposition means that changes in target amplitude
and initial phase do not change how the processor interprets the observation, and the network does not need to learn this symmetry
from data. Group-equivariant networks [44] treat more general symmetries; only global complex scaling is considered here.

Proposition 3 relies on exact arithmetic and a fixed tie-breaking rule. In single precision, rounding of the correlation magnitude
can change the peak ordering and switch a candidate. Section 4.5 reports the measured numerical deviation.

**Complexity.** Let $K$ be the number of candidates. Template correlation and fractional-delay template generation can be
implemented with FFTs at cost $O(KN\log N)$ ; forming $\boldsymbol B^H\boldsymbol B$ costs $O(TK^2)$ and solving the $K\times K$
system $O(K^3)$ ; the convolutional networks of both stages scale linearly with $N$. With $N=1800$ and $K=16$, the dictionary
computations and the convolutional networks are of the same order in total cost.

### 3.9 Four-state joint training

The structure of Section 3 restricts the form of the correction but does not specify how to trade jammer removal against target
preservation. The training objective constrains both on the four states (6): endpoint losses require the correction in each state
to approach the jammer that should be removed, and the target-increment loss requires the correction not to change unnecessarily
when the target is added.

#### 3.9.1 Waveform and Pulse-Compression Losses

For state $ab$, the correction to be removed is $\boldsymbol j^\star_{ab}=b\,\boldsymbol j$ and the reference is
$\boldsymbol u_{ab}=\boldsymbol\epsilon+a\boldsymbol s$. Let $\langle\cdot\rangle$ denote the arithmetic mean over training
records, pulses and the four states. For the correction $C$ of either stage, the waveform loss is

$$
\mathcal L_{\mathrm{wav}}(C)=\Big\langle\frac{\|C(\boldsymbol y_{ab})-\boldsymbol j^\star_{ab}\|_2^2}{\max(\|\boldsymbol u_{ab}\|_2^2,10^{-12})}\Big\rangle. \tag{28}
$$

The target for the two jammer-free states is the zero correction, so (28) directly penalizes changes to clean inputs. Normalizing
by the energy of $\boldsymbol u_{ab}$ keeps samples of different SNR on the same scale.

Waveform error is spread uniformly over time, whereas detection depends on compressed peaks. Following CVEDNet [19], which
constrains both the waveform and the pulse-compression domain, a pulse-compression loss is added:

$$
\mathcal L_{\mathrm{pc}}(C)=\Big\langle\frac{\|\mathcal H[C(\boldsymbol y_{ab})-\boldsymbol j^\star_{ab}]\|_2^2}{\max(\|\mathcal H\boldsymbol u_{ab}\|_2^2,10^{-12})}\Big\rangle, \tag{29}
$$

where $\mathcal H$ is the zero-padded correlation with the known LFM template.

#### 3.9.2 Target-Increment Loss

From $F(\boldsymbol y)=\boldsymbol y-C(\boldsymbol y)$ and (6), the target-increment error between the two jammed states equals
the negative difference of the corrections:

$$
F(\boldsymbol y_{11})-F(\boldsymbol y_{01})-\boldsymbol s=-\big[C(\boldsymbol y_{11})-C(\boldsymbol y_{01})\big]. \tag{30}
$$

The target-damage loss is therefore

$$
\mathcal L_{\mathrm{tar}}(C)=\Big\langle\frac{\|C(\boldsymbol y_{11})-C(\boldsymbol y_{01})\|_2^2}{\max(\|\boldsymbol s\|_2^2,10^{-12})}\Big\rangle. \tag{31}
$$

Equation (31) penalizes the change of the jammer estimate caused by adding the target and is directly related to both terms of
(21): it constrains the modification of the target by the current operator and the operator change induced by the target.
Four-state samples are needed only during training, not at inference.

#### 3.9.3 Residual Tail-Peak Loss

False alarms arise mainly from residual peaks in target-free cells, and these peaks carry a small fraction of the total residual
energy, to which the waveform loss is insensitive. For the target-free jammed state, let
$\boldsymbol v=\boldsymbol j-C(\boldsymbol y_{01})$ be the residual without noise. Pulse compression and a $P$ -point slow-time
FFT over the CPI give a range–Doppler power map. The denominator is the mean power of the same noise realization over all
range–Doppler cells; the ratios (in dB) of residual power to this mean within range indices $[36,1165)$ are computed, and the
eight largest are denoted $q_l$, $l=1,\ldots,8$. A reference level $q_0=10\log_{10}\gamma$ is defined from the ideal CA-CFAR
threshold factor $\gamma=N_r(p_0^{-1/N_r}-1)$ with $N_r=436$ and $p_0=10^{-6}$. The tail loss is

$$
\mathcal L_{\mathrm{tail}}(C)=\frac1{q_0}\Big\langle\Big[3\log\{1+e^{(q_l-q_0)/3}\}-3\log2\Big]_+\Big\rangle_{l=1,\ldots,8}, \tag{32}
$$

with $[x]_+=\max(x,0)$. It penalizes only the few peaks that exceed the detection-threshold level, and the softplus makes the
penalty grow smoothly near the threshold. Because of the top-8 selection and the truncation the loss is piecewise smooth; it
constrains the peaks of the known jammer residual relative to noise and is not a differentiable substitute for the actual
false-alarm rate.

#### 3.9.4 Joint Objective and Optimization

The loss of each stage is

$$
\mathcal L_{\mathrm{stage}}(C)=\mathcal L_{\mathrm{wav}}(C)+0.1\,\mathcal L_{\mathrm{pc}}(C)+\mathcal L_{\mathrm{tar}}(C)+0.05\,\mathcal L_{\mathrm{tail}}(C), \tag{33}
$$

and the total loss is $\mathcal L=\mathcal L_{\mathrm{stage}}(C_{\mathrm{final}})+0.25\,\mathcal L_{\mathrm{stage}}(C_1)$, where
$C_1=\widehat{\boldsymbol j}_1$ is the first-stage correction and
$C_{\mathrm{final}}=\widehat{\boldsymbol j}_1+\boldsymbol\delta_2$ the total correction. The auxiliary first-stage term keeps the
dictionary branch producing a meaningful jammer estimate in the presence of the refinement branch, preventing the degenerate
solution in which the first stage is arbitrary and the second does all the work. Both stages are optimized jointly; the first
stage is neither pretrained nor frozen. The weights are fixed; adaptive weighting such as GradNorm [45] could balance the gradient
scales of the losses but is not used here.

The optimizer is Adam [46] ($\beta_1=0.9$, $\beta_2=0.999$, $\varepsilon=10^{-8}$, no weight decay). The learning rate is warmed
up linearly to $10^{-3}$ in the first epoch and follows a cosine schedule to $2\times10^{-5}$ at epoch 128 and $2\times10^{-6}$ at
epoch 256. The effective batch is 32 records, accumulated from four micro-batches of 8, with gradient-norm clipping at 5. Each
epoch has 48 updates and training runs for 256 epochs (12,288 updates); the parameters of the last epoch are used, without
selecting epochs on the evaluation set.

## 4 Experiments and results

### 4.1 Experimental setting and evaluation protocol

**The experiments distinguish variation across training runs from variation across scenes.** Five epoch-256 Hybrid instances were
evaluated on the development set. The main grid used seed 67. Each ablation used seed 17 and was compared with its full-model
counterpart. Table 1 gives the scope of each comparison.

**Table 1 Evaluation protocols and physical scene counts**

| Evaluation | Physical scenes | Design |
| --- | --- | --- |
| Development | 256 | Hybrid 17, 29, 41, 53, 67 |
| Independent thresholds | 1,024 / 2,048 | Calibration / evaluation |
| Controlled grid | 128 | 48 cells |
| Sparse / dense grid | 256 / 512 | 145 / 150 cells per family |
| Reference width sweep | 128 | 55 repetitive-repeater cells |
| Waveform examples | 16 | Four strength settings |

The transmitted bandwidth was 30 MHz, the sampling rate 60 MHz and the pulse duration 10 μs. Each group contained eight pulses of
1,800 samples. Strength settings and interference families received equal weight in the grid summaries. For bootstrap intervals,
all observations from the same physical scene were resampled together. Between-seed standard deviations were estimated separately
[57]. Paired bootstrap intervals describe physical-scene sampling variation [47].

The nominal cell-level false-alarm probability of the two-dimensional CA-CFAR detector was $10^{-6}$. Detection used
target-present frames. The false-alarm denominator was the number of jammed target-absent frames, and a frame counted once if any
alarm occurred. A second protocol fitted a threshold for each model on independent calibration scenes and measured both detection
and frame false alarms on the evaluation set.

**Matrix metrics and pulse-compression readouts.** Here $E$ is the matrix of the shared noise realization.

$$
E_U=\frac{\|\widehat U_{11}-(S+E)\|_F^2}{\|S+E\|_F^2},\quad
D_S=\frac{\|\widehat U_{11}-\widehat U_{01}-S\|_F^2}{\|S\|_F^2},\quad
E_0=\frac{\|\widehat U_{00}-E\|_F^2+\|\widehat U_{10}-(S+E)\|_F^2}{\|E\|_F^2+\|S+E\|_F^2}, \tag{34}
$$

$E_U,D_S$ correspond to $e_U,e_S$ in the earlier study. $E_\epsilon$ measures modification of noise alone.

Let $P_v[k]$ be pulse-averaged range power. The target-only compressed peak defines $k_\star$.

$$
\mathrm{SJRIF}=10\log_{10}\frac{P_{\widehat U}[k_\star]}{\max_{k\neq k_\star}P_{\widehat U}[k]}-10\log_{10}\frac{P_{Y}[k_\star]}{\max_{k\neq k_\star}P_{Y}[k]}. \tag{35}
$$

Equation (35) uses the strongest non-target cell, which may include target sidelobes. It measures improvement in peak contrast.
The off-target window in Fig. 3 is for illustration.

### 4.2 Pulse compression, Doppler response and coherence

**The three responses at a common range show which parts of the waveform survive restoration.** Figure 3 uses repetitive
retransmission (ISRRJ) at 0 dB SNR and 20 dB JSR. The example ranks ninth among 16 scenes in increasing SJRIF. The target-only
return defines the target range. An off-target peak in the interfered input defines the second location. The traces in each panel
share a reference amplitude.

![Fig. 3　Range profiles and Doppler spectra at two ranges under repetitive retransmission. Dots mark the eight native frequency bins. Curves interpolate the same eight pulses by zero padding.](figures/Fig3.png)

Across all 16 scenes at this setting, the final output had a mean inter-pulse phase RMSE of 2.62°, a mean absolute Doppler-peak
error of 31.03 Hz and a coherent-power change of −1.52 dB relative to the target alone. The corresponding target-increment
measurements were 1.66°, 21.87 Hz and −1.49 dB. The first measurement includes the output background. The paired difference
isolates the response to adding a target. Spectral interpolation leaves the observation time and physical frequency resolution
unchanged.

![Fig. S1　Input and output range–Doppler amplitudes at three strength settings. Both columns in a row use that scene’s reference peak.](figures/FigS1.png)

![Fig. S2　In-phase and quadrature components of the first pulse in Fig. 3.](figures/FigS2.png)

**Scene means for the four waveform conditions**

| SNR / JSR (dB) | Readout | RMSE (°) | Peak error (Hz) | Power change (dB) |
| --- | --- | --- | --- | --- |
| -20 / 20 | output | 19.47 | 194.30 | -0.30 |
| -20 / 20 | increment | 0.24 | 3.56 | -0.23 |
| -30 / 35 | output | 61.97 | 3003.44 | -0.87 |
| -30 / 35 | increment | 0.69 | 10.68 | -0.68 |
| 0 / 20 | output | 2.62 | 31.03 | -1.52 |
| 0 / 20 | increment | 1.66 | 21.87 | -1.49 |
| 0 / 35 | output | 5.75 | 62.56 | -2.10 |
| 0 / 35 | increment | 2.37 | 28.48 | -2.07 |

At −30/35 dB, the mean peak-frequency error of the output was about 3 kHz. The paired increment gave a much smaller error. A
background or noise peak can dominate the single-frame spectrum even when the response to adding a target remains stable.

### 4.3 Interference strength and sampling-window width

**Most of the change in detection occurred in the weak-signal transition.** The panels in Fig. 4 share measured cells where their
axes overlap. Each of 150 distinct strength settings was evaluated for all three families on 512 physical scenes. Extreme SNR
denotes $-30\leq\mathrm{SNR}<-20$ dB and ordinary SNR denotes $-20\leq\mathrm{SNR}\leq0$ dB. The sparse grid also includes
positive SNR. Averaged across the three families on the dense grid, detection was 37.12% and 99.36% in the extreme and ordinary
strata, with frame false-alarm rates of 6.62% and 7.99%.

![Fig. 4　Measured detection probability for repetitive retransmission. The panels share a colour scale and show the full SNR range and the weak-signal transition.](figures/Fig4.png)

The width sweep varies the duration of a forwarded segment. Figure 5 fixes the energy-defined JSR at 20 dB and the repetition
count at two. Each curve follows one width over SNR. At −20 dB SNR, detection was 52.34% at 0.1 μs and 95.31% at 1.2 μs. A
separate sweep uses support-defined JSR and two repetition counts. Its contrasts are evaluated within that sweep.

![Fig. 5　Detection probability and SJRIF at five slice widths. Each point uses 128 physical scenes.](figures/Fig5.png)

The six-method width sweep comprised 1,450 combinations of intensity, width and repetition count. Averaged over intensity
settings, Hybrid detection at $M=2$ was 80.92% at 0.1 μs and 88.25% at 1.2 μs. At $M=4$ the corresponding values were 76.17% and
88.22%. The narrower window incurred the larger detection loss when the repetition count was higher.

### 4.4 Comparison with existing methods

**Methods with similar detection probabilities produced different frame false-alarm rates.** Table 2 reports the nominal threshold
alongside the measured results after transferring a threshold calibrated to 5%. The sparse grid crosses 29 SNR values with five
JSR values, giving 145 intensity settings per family and 256 physical parents per cell. Hybrid detection exceeded plain U-Net by
0.28 percentage points, while frame false alarms were 6.24 points lower, computed before rounding. These estimates compare two
selected training instances.

**Table 2 Six methods overall and Hybrid by SNR stratum. Detection / frame false alarms are percentages**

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

The ordering by target-increment distortion depended on the mixture of conditions. Hybrid and U-Net had $D_S$ of 0.0232 and 0.0115
at extreme SNR, and 0.0450 and 0.0369 at ordinary SNR. U-Net had lower distortion in both strata. Including positive SNR reversed
the overall ordering.

Thresholds fitted on 1,024 scenes were evaluated on a separate 2,048 scenes. At the 1% calibration target, Hybrid achieved 56.38%
detection at 0.96% measured frame false alarms. Frozen RSDR-Net achieved 73.50% at 0.93%. The paired detection difference was
−17.12 percentage points, with a physical-scene 95% interval of [−18.52, −15.76]. Figure 8(b) shows the measured operating points
for all four calibration targets.

CVED-Net is a single historical model trained for 320 epochs on earlier data with noise-free target supervision. Its main-grid
measurements reflect differences in supervision, training data and parameter count. With a same-noise reference, removing noise
contributes to its measured restoration error.

![Fig. S3　Detection probability across methods for ISDRJ.](figures/FigS3.png)

![Fig. S4　Restoration error across methods for ISDRJ.](figures/FigS4.png)

![Fig. S5　Detection probability across methods for ISCRJ.](figures/FigS5.png)

![Fig. S6　Restoration error across methods for ISCRJ.](figures/FigS6.png)

**Five trained instances on the same DEV256 scenes**

| Seed | $E_U$ | $D_S$ | $P_D$ (%) | Frame FA (%) |
| --- | --- | --- | --- | --- |
| 17 | 0.04312 | 0.05967 | 87.11 | 5.60 |
| 29 | 0.04588 | 0.06333 | 87.63 | 6.77 |
| 41 | 0.04078 | 0.05499 | 87.37 | 5.08 |
| 53 | 0.04158 | 0.05625 | 87.63 | 5.47 |
| 67 | 0.04289 | 0.05605 | 88.15 | 5.34 |

Across the five instances, the mean and standard deviation were 0.04285 ± 0.00195 for restoration error and 0.05806 ± 0.00343 for
target-increment distortion. The 48-cell comparison reused 128 parents per setting. In both extreme and ordinary SNR strata,
Hybrid had lower target distortion than frozen RSDR-Net and higher distortion than U-Net-Tail. Online Resource 1 reports the
twelve convolutional control families on the common development set.

### 4.5 Paired ablations and withheld families

**Refinement changed orthogonal shape and common complex gain in opposite directions.** On 2,048 scenes, orthogonal error fell
from 0.14030 to 0.04845, while gain error rose from 0.00051 to 0.00958. Their sum fell from 0.14081 to 0.05803. Refinement
improved shape fidelity while altering the component parallel to the target.

Table 3 compares seven retrained variants for repetitive retransmission. Differences are variant minus the full model trained with
the same seed. Table 4 restricts each holdout to its omitted family. Both tables give paired 95% bootstrap intervals over physical
scenes, conditional on seed 17.

**Table 3 Paired ablation effects for repetitive retransmission (percentage points)**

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

Removing the target-protection loss reduced frame false alarms but increased target distortion for all three families at ordinary
SNR. Withholding direct or repetitive retransmission increased false alarms on the respective unseen family. For cyclic
retransmission at extreme SNR, the false-alarm interval crossed zero. Supplementary table S10 gives all 576 contrasts across
waveform and detection measures.

![Fig. S7　Empirical distributions of refinement effects on DEV256. Differences are final minus first stage, averaged over five seeds within each physical scene.](figures/FigS7.png)

With the weights frozen and regularization set near zero, noise-only modification was 1.9%, 3.3%, 4.5% and 5.6% for $K=4,8,12,16$
. The corresponding order-statistic approximations were 1.6%, 2.8%, 4.0% and 5.1%. The fixed-dictionary noise bound requires
independence from the noise, whereas here the same noise determines the candidate peaks. Forcing the gate to one after training
tests a different intervention from retraining with that constraint in Table 3.

The numerical complex-scaling test gave a mean relative error of $2.33\times10^{-5}$ and a 95th percentile of $8.72\times10^{-5}$
. In a frozen graph-Laplacian screen, the strong graph reduced $E_U$ by 0.007472 relative to a permuted graph but increased it by
0.090604 relative to the original model. The ordering of edges carried information, while overall error exceeded the original
configuration.

### 4.6 Interference-free preservation and computational cost

**Noise power can remain close to its input level even when individual samples change.** Pooling energies over 16 physical scenes,
Hybrid gave an output-to-input noise-power ratio of 0.98634 and relative modification energy of 0.00007208. For Max-TF the
respective ratios were 0.99121 and 0.003492. On the separate 2,048-scene evaluation, $E_\epsilon$ was $7.23\times10^{-5}$ for
Hybrid seed 67 and ranged from $4.44\times10^{-7}$ to $1.34\times10^{-6}$ for the other four seeds. The actual correction depends
on the proposal magnitude as well as the gate.

**Table 5 Restoration time for eight pulses on the same RTX 4060**

| Model | Effective real parameters | Median (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 17.0 |
| U-Net-Tail | 59,714 | 1.5 |
| RSDR-Net | 3.02 M | 25.5 |
| CVED-Net | 11.02 M | 43.0 |

Both plain U-Net and U-Net-Tail have 59,714 effective real parameters. On this device Hybrid was slower than U-Net-Tail and faster
than the two historical models. The timing covers the eight-pulse restoration forward pass.

Across five DEV instances, detection on jammer-free target frames averaged 91.88% and frame false alarms on noise alone averaged
0.39%. These detector-level measurements use different denominators from the waveform errors.

## 5 Conclusions

ReCoVP-Hybrid applies structured estimation followed by complex residual refinement to restore a noisy waveform affected by
interrupted-sampling repeater jamming. A record-level decomposition identifies where refinement helps and what it costs.
Orthogonal distortion decreased, common complex-gain error increased and their sum decreased. For the selected epoch-256 instance,
the clearest difference from plain U-Net was fewer false alarms on interfered target-absent frames. Overall detection
probabilities at the common nominal setting were close. The earlier frozen RSDR-Net retained an advantage at the strict
low-false-alarm operating point.

The evidence is limited to single-target simulations under the stated scene distributions. The main grid and the retraining
comparisons each use one instance, and the historical comparators differ in training data and supervision. The separate
calibration evaluation tests threshold transfer. Independent confirmation on new scenes after freezing the model, endpoint and
reported outcomes, as well as measurements on recorded signals, remain open.

## Supplementary information

[Online Resource 1](Online_Resource_1_补充材料.md) provides condition-level measurements, paired intervals and evaluation protocols.

## Statements and declarations

**CRediT author contributions.** See the author-verification page.

**Acknowledgments and funding.** Awaiting author confirmation.

**Competing interests.** Awaiting confirmation by all authors.

**Data and code availability.** Condition-level summaries, plotting sources and a numerical provenance ledger accompany the
manuscript. The authors determine access arrangements for the original waveforms and weights.

**Use of generative tools.** OpenAI Codex assisted with organizing material, revising and translating text, preparing figures and
checking calculations. The authors take responsibility for the final manuscript.

## References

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

## Appendix A. Proofs

**Proof of Proposition 1.** Let $\boldsymbol A=\boldsymbol B\boldsymbol\Lambda^{-1/2}$. Then
$\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda=\boldsymbol\Lambda^{1/2}(\boldsymbol A^H\boldsymbol A+\boldsymbol I)\boldsymbol\Lambda^{1/2}$
and $$ \boldsymbol P=\boldsymbol A(\boldsymbol A^H\boldsymbol A+\boldsymbol I)^{-1}\boldsymbol A^H . $$ With the singular value
decomposition $\boldsymbol A=\boldsymbol U\boldsymbol\Sigma\boldsymbol V^H$,
$\boldsymbol P=\boldsymbol U\boldsymbol\Sigma(\boldsymbol\Sigma^H\boldsymbol\Sigma+\boldsymbol I)^{-1}\boldsymbol\Sigma^H\boldsymbol U^H$
, whose eigenvalues are $\sigma_k^2/(1+\sigma_k^2)\in[0,1)$ together with $N-K$ zeros. $\boldsymbol P$ is clearly Hermitian
positive semidefinite and its trace is the sum of its nonzero eigenvalues. Since all eigenvalues are strictly less than one,
$\|\boldsymbol P\boldsymbol y\|_2\le\frac{\sigma_1^2}{1+\sigma_1^2}\|\boldsymbol y\|_2$, and the eigenvalues of
$\boldsymbol I-\boldsymbol P$ lie in $(0,1]$, so it is nonexpansive. If some $\sigma_k>0$, the corresponding eigenvalue lies
strictly between 0 and 1 and is not equal to its square, hence $\boldsymbol P^2\neq\boldsymbol P$. ∎

**Proof of Proposition 2.** From $\widehat{\boldsymbol u}_1=(\boldsymbol I-\boldsymbol P)\boldsymbol y$ and
$\boldsymbol u=\boldsymbol s+\boldsymbol\epsilon$, $$ \widehat{\boldsymbol u}_1-\boldsymbol u=(\boldsymbol I-\boldsymbol
P)\boldsymbol j-\boldsymbol P(\boldsymbol s+\boldsymbol\epsilon). $$ Let $\boldsymbol c^\star$ be the least-squares coefficient of
$\boldsymbol j$ on $\operatorname{span}(\boldsymbol B)$ (the minimum-norm solution if $\boldsymbol B$ is rank deficient). Then
$\boldsymbol j_\perp=\boldsymbol j-\boldsymbol B\boldsymbol c^\star$ satisfies $\boldsymbol B^H\boldsymbol j_\perp=\boldsymbol0$
and hence $\boldsymbol P\boldsymbol j_\perp=\boldsymbol0$. Moreover, $$ (\boldsymbol I-\boldsymbol P)\boldsymbol B=\boldsymbol
B-\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol B^H\boldsymbol B =\boldsymbol B(\boldsymbol
B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol\Lambda, $$ and substitution gives (20). ∎

**Proof of Proposition 3.** Let $c=|c|e^{\mathrm j\varphi}\neq0$. (i) By (12), $r(c\boldsymbol y)=|c|r(\boldsymbol y)$ and
$\boldsymbol x'=e^{\mathrm j\varphi}\boldsymbol x$. (ii) In (13), $|x_n'|=|x_n|$, $a_n'=a_n$ and
$\ell_n'=x_n'x_{n-1}'^{*}=\ell_n$ ; hence the encoder output, the candidate positions (under the same tie-breaking rule), the
delays, the windows and $\boldsymbol B$ are unchanged. Also
$\rho_k'=|\boldsymbol b_k^He^{\mathrm j\varphi}\boldsymbol x|^2/\widehat\sigma'^2=\rho_k$, since the robust spread depends only
on distances and is unaffected by rotation, so $\boldsymbol\Lambda$ is unchanged. (iii) The right-hand side of the normal
equations is multiplied by $e^{\mathrm j\varphi}$, so $\widehat{\boldsymbol c}'=e^{\mathrm j\varphi}\widehat{\boldsymbol c}$,
$\widehat{\boldsymbol j}_1'=|c|r\boldsymbol Be^{\mathrm j\varphi}\widehat{\boldsymbol c}=c\widehat{\boldsymbol j}_1$ and
$\widehat{\boldsymbol u}_1'=c\widehat{\boldsymbol u}_1$. (iv) The second-stage inputs become
$e^{\mathrm j\varphi}\boldsymbol r_1$ and $e^{\mathrm j\varphi}\boldsymbol j_1$ ; the log magnitudes and conjugate products in
$\boldsymbol\psi$ are unchanged; bias-free complex convolution, complex linear interpolation and average pooling commute with
phase rotation; and the gate input $|\boldsymbol v|$ is unchanged, so every layer output is multiplied by $e^{\mathrm j\varphi}$.
The energy ratio and peak-to-average ratio in the scalar-gate input are unchanged, so $\alpha'=\alpha$. Hence
$\boldsymbol\delta_2'=|c|r\alpha e^{\mathrm j\varphi}\widetilde{\boldsymbol\delta}=c\boldsymbol\delta_2$ and
$F_\theta(c\boldsymbol y)=c\widehat{\boldsymbol u}_1-c\boldsymbol\delta_2=cF_\theta(\boldsymbol y)$. ∎
