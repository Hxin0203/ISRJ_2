# Target-response fidelity after structured estimation and complex residual refinement in ReCoVP-Hybrid

*Author names, affiliations and correspondence await author confirmation.*

## Abstract

Interrupted-sampling repeater jamming shares local waveform
structure with the target echo. Removing a component common
to both signals can improve reconstruction of the observation
while changing the amplitude or phase of the target. We
study ReCoVP-Hybrid, a two-stage complex-valued model that
obtains an initial estimate by regularized variable projection
and refines the residual using both the restored waveform
and the component already removed. To measure the response
to a target, we add it to a fixed realization of interference
and noise and compare the two outputs. We separate the
resulting distortion into a common complex-gain error and
an orthogonal shape error. In single-target simulations,
refinement reduced shape distortion but increased gain
error. At a fixed nominal threshold, the selected model
produced fewer false alarms on target-absent frames than
a convolutional baseline of similar size, with similar
overall detection probability. Under independent threshold
calibration, an earlier frozen model retained a detection
advantage at the strictest operating point examined here.
These results identify which aspect of the waveform benefits
from refinement and show why detection comparisons require
the measured false-alarm rate alongside the hit rate.

**Keywords**　Interrupted-sampling repeater jamming, waveform
restoration, variable projection, complex-valued networks,
target fidelity, paired evaluation

## 1 Introduction

Waveform restoration is often judged by the distance between
the output and a reference observation. When the target
accounts for little of the observed energy, that distance
can be small even if the target has been attenuated. Interrupted-sampling
repeater jamming is a revealing case because the target
and the interference share local structure inherited from
the transmitted waveform [1]. A single restored trace gives
little indication of how much of its apparent target response
comes from a change in the background.

Complex encoder–decoders have been used to reconstruct
a clean target in this setting [2]. Attenuating receiver
noise is consistent with that objective. Here the desired
output is the target together with the particular noise
realization that accompanied it. On noise alone, ideal
restoration would return the input sample for sample. A
method may therefore score well on clean-target reconstruction
and poorly on background preservation without any inconsistency
in the measurements.

The encoder–decoder representation of U-Net provides a
learned comparator of similar size [3]. Model-based learning
offers a second approach in which an estimation step remains
explicit [4]. Variable projection distinguishes coefficients
that enter linearly from the quantities that determine
the representation [5]. Residual learning allows a later
module to describe a correction to an initial estimate
[6]. Combining these ideas gives access to an intermediate
waveform as well as a final one, so that the effect of
refinement on the target can be measured directly.

In related work, Wei et al. examine component separation
in wideband waveforms using deep unfolding [7], whereas
Liu et al. study recovered scattering structure in high-resolution
range profiles [8]. Their different output domains illustrate
why the reference signal needs to be specified before comparing
recovery scores. Here the reference consists of complex
samples with their original noise, and the quantities of
interest are the shape and complex gain of the target increment.

We retain the same-noise reference and shared-background
evaluation of our earlier RSDR-Net manuscript. This study
makes three contributions. First, we examine structured
estimation followed by complex refinement and compare the
two outputs of the same trained instance. Second, we partition
target-response distortion exactly into complex-gain and
orthogonal shape terms to establish which term accounts
for the change in total error. Third, we evaluate fixed
thresholds, independently calibrated thresholds and variability
across training runs separately, including a comparison
with the frozen earlier model.

## 2 Signal model and target fidelity

### 2.1 Shared background and restoration reference

Let $S$, $J$ and $\epsilon$ denote complex arrays of target,
interference and noise samples of size $P\times N$. Rows
index coherent pulses and columns index within-pulse samples.
Within one physical scene, indicators $a,b\in\{0,1\}$ specify
the presence of the target and interference, respectively.
The observation $Y_{ab}$ and restoration reference $U_a$
are

<a id="E001"></a>

$$
Y_{ab}=aS+bJ+\epsilon,\qquad U_a=aS+\epsilon . \tag{1}
$$

Each row of Fig. 1 shares its background. Moving across
a row adds only the target, and moving down a column adds
only the interference. The noise samples in $Y_{11}$ and
$U_1$ are identical. Replacing the reference noise by an
independent draw would add the difference between two noise
realizations to the measured error even if the original
background had been restored exactly.

![Fig. 1 Four observations of a single physical scene. Horizontal arrows add the same target while holding the background in each row fixed.](figures/Fig1.png)

### 2.2 Response to a target added to the same background

Write the output as $\widehat U_{ab}=F(Y_{ab})$ and subtract
the target-absent output from the target-present output
on the same interfered background. Denote the resulting
increment by $\Delta$. Using $\langle A,B\rangle=\sum_{p,n} A_{pn}^{*} B_{pn}$
and assuming $\|S\|_F>0$, define its complex gain $g$ along
the target and the orthogonal remainder $Q$ by

<a id="E002"></a>

$$
\Delta=\widehat U_{11}-\widehat U_{01},\qquad g=\frac{\langle S,\Delta\rangle}{\|S\|_F^2},\qquad Q=\Delta-gS . \tag{2}
$$

The common gain $g$ describes a change in amplitude and
phase shared across the target waveform. The remainder
$Q$ retains changes that no single complex scalar can explain.
For a nonlinear processor, $\Delta$ is the finite change
elicited by the target on this particular background. Adding
the same target to another background can elicit a different
response.

### 2.3 Waveform restoration, target distortion and background preservation

The normalized waveform error $E_U$ and the target-increment
distortion $D_S$ correspond to $e_U$ and $e_S$ in the earlier
manuscript. Their denominators are the energy of the noisy
reference and the energy of the target, respectively. Orthogonality
of $S$ and $Q$ gives

<a id="E003"></a>

$$
E_U=\frac{\|\widehat U_{11}-U_1\|_F^2}{\|U_1\|_F^2},\qquad D_S=\frac{\|\Delta-S\|_F^2}{\|S\|_F^2}=|g-1|^2+\frac{\|Q\|_F^2}{\|S\|_F^2}. \tag{3}
$$

The two terms are computed per record and then averaged.
Averaging complex responses across scenes first would allow
phase errors of opposite signs to cancel. Two additional
quantities describe interference-free inputs. Within each
record, $E_0$ pools the noise-only and target-plus-noise
states, whereas $E_\epsilon$ measures modification of noise
alone.

<a id="E004"></a>

$$
E_0=\frac{\|\widehat U_{00}-U_0\|_F^2+\|\widehat U_{10}-U_1\|_F^2}{\|U_0\|_F^2+\|U_1\|_F^2},\qquad E_\epsilon=\frac{\|\widehat U_{00}-\epsilon\|_F^2}{\|\epsilon\|_F^2}. \tag{4}
$$

The ratios above are written for nonzero reference energy.
We report detection probability $P_D$ alongside the fraction
of interfered target-absent frames with at least one false
alarm. SJRIF denotes the improvement in signal-to-jamming
ratio in decibels. Tables retain the archived mean of record-level
decibel values.

## 3 Architecture and training of ReCoVP-Hybrid

### 3.1 Two stages of restoration

ReCoVP-Hybrid first explains part of the observation with
a finite local waveform representation, then applies a
learned correction to the remaining error. Figure 2 identifies
the two outputs available for comparison. The variable-projection
stage retains both a preliminary restoration and the estimated
component removed from the observation. The refinement
stage has access to both, distinguishing what remains in
the signal from what the first stage has already explained.
Both stages yield complex waveforms that can be assessed
against the same noisy reference.

![Fig. 2 Stages of ReCoVP-Hybrid. The first stage yields a preliminary restoration and a removed component. The second reads both. The intermediate and final restorations are evaluated separately.](figures/Fig2.png)

### 3.2 Interpretation of the conditional estimate

Once the representation is fixed, a positive-definite quadratic
penalty gives a unique coefficient estimate. The corresponding
linear fit $H$ is a positive semidefinite Hermitian contraction
whose range lies in the selected span. Shrinkage places
its nonzero eigenvalues below one, so the term projection
does not imply that $H$ is idempotent. The representation
itself depends on the observation. A contraction bound
within a fixed representation does not establish a contraction
between outputs obtained from two different inputs.

### 3.3 Complex refinement and competing sources of error

Write $Y=U+J$ for a given input. If the intermediate output
is $(I-H)Y$, its error relative to the reference obeys
the record-level identity

<a id="E005"></a>

$$
(I-H)Y-U=(I-H)J-HU . \tag{5}
$$

The first term is interference left by the representation
and its shrinkage. The second is the part of the desired
waveform removed by the initial estimate. Both contribute
to the same intermediate output. Complex refinement applies
a gated residual correction to that output. Equation (3)
then tests whether reduced shape error comes at a cost
in gain. The identity alone gives no guarantee that refinement
improves either term.

### 3.4 Shared-background supervision and units of comparison

Training used the four shared-background states, with terms
for the restored waveform, pulse-compressed response, target
increment and upper tail of target-absent residuals. The
intermediate output also received supervision. Reading
out intermediate and final waveforms from the same trained
instance measures a within-model change. Retraining a single-stage
model changes its weights and instead measures the response
of the whole training procedure to removing a component.
Section 4 treats these as separate comparisons.

## 4 Experiments and results

### 4.1 Experimental design and unit of analysis

**Each comparison has a defined population.** Table 1 lists
the scene sets. Development results retain the five originally
registered Hybrid runs at epoch 256 (seeds 17, 29, 41,
53 and 67). The main grid compares Hybrid seed 67, selected
on development data, with seed 17 of each convolutional
comparator. Retraining and leave-one-family-out experiments
use Hybrid seed 17 as their paired reference. The main
grid characterizes the selected instance on that grid.
Variability across training runs is estimated on the common
development set [9].

**Table 1  Scene reuse and endpoint identity**

| Population | Physical scenes | Instances or purpose |
| --- | --- | --- |
| Fixed development set | 256 | Hybrid 17, 29, 41, 53, 67 |
| Independent calibration protocol | 1,024 / 2,048 | Calibration, then evaluation |
| Controlled comparison | 128 | 48 conditions, multiple runs |
| Sparse main grid | 256 | 145 conditions, Hybrid 67 |
| Dense grid | 512 | 150 conditions, Hybrid 67 |
| Ablations and holdouts | 256 | 145 conditions, paired with Hybrid 17 |
| Waveform case studies | 16 | Shared across four conditions |

Detection and frame false alarms use target-present and
interfered target-absent frames as their respective denominators.
The common nominal cell-level constant false-alarm rate
(CFAR) setting is $10^{-6}$. Multiple detection cells share
background within a frame, so this setting does not specify
the frame false-alarm rate. A second protocol calibrates
each method on 1,024 separate scenes and records its operating
points on another 2,048 scenes. When calibrated thresholds
are transferred to the main grid, the resulting rates on
that grid are reported separately.

The main grid gives equal weight to its conditions and
interference families. All strengths, pulses, families
and model outputs that share a physical scene stay together
during resampling. The reported paired 95% bootstrap intervals
come from the archived joint resampling of physical scenes
[10], conditional on the trained weights and calibrated
thresholds. Dispersion across training runs is given as
a sample standard deviation (SD).

### 4.2 Paired waveforms and coherent response

**Refinement changed the composition of target distortion.**
We applied Eq. (3) to both outputs of the same trained
models on the 2,048 evaluation scenes in the independent
calibration protocol. Figure 3 shows means taken over records
and then over runs. Orthogonal shape error fell from 0.14030
to 0.04845, while common complex-gain error rose from 0.00051
to 0.00958. Their sum fell from 0.14081 to 0.05803. The
target more closely followed the reference shape, although
its response along the reference direction became less
accurate.

![Fig. 3 Orthogonal components of target-increment error. Total bar length gives mean $D_S$ on the same records. Both terms are dimensionless energy ratios.](figures/Fig3.png)

Pulse-compression and Doppler traces describe a single
scene, but a measurement on the full target-present output
differs from one on the paired increment. On the five-run
development set, the mean inter-pulse phase root-mean-square
error was 16.91° on the final output and 0.98° on the increment.
The former still contains background contributions. Differencing
cancels contributions shared by the two states. The latter
characterizes the target response identifiable with a shared
background, a quantity unavailable from a single observed
frame.

### 4.3 Signal-strength strata and grid coverage

**The overall mean conceals differences in difficulty.**
Figure 4 separates extreme ($-30\leq\mathrm{SNR}<-20$ dB),
ordinary ($-20\leq\mathrm{SNR}\leq0$ dB) and positive SNRs.
Hybrid detection probabilities on the main grid were 31.86%,
99.70% and 100.00%, respectively. The corresponding frame
false-alarm rates were 8.17%, 8.49% and 6.17%. Detection
was nearly saturated in the ordinary stratum, whereas many
targets were missed in the extreme stratum. Pooling them
assigns considerable weight to the near-saturated conditions.

![Fig. 4 Stratified results for the three learned restorers on the sparse grid. Each point equally weights conditions and families in its SNR stratum. The ordinary stratum includes −20 dB.](figures/Fig4.png)

The ranking by $D_S$ also depends on the stratum. Hybrid
and U-Net gave $D_S$ of 0.0232 and 0.0115 in the extreme
stratum, and 0.0450 and 0.0369 in the ordinary stratum.
The ordering in both strata differs from the overall ordering
on the main grid. In a separate comparison over 48 conditions
and 128 physical scenes, Hybrid had smaller $D_S$ than
frozen RSDR-Net and larger $D_S$ than U-Net-Tail in both
strata. The comparator and the weighting of conditions
matter.

### 4.4 Comparison with convolutional baselines and the earlier model

**Changes in waveform error, false alarms and detection
differed in size.** Figure 5 shows $E_U$ and $D_S$ for
each of the five development-set runs. Their means and
between-run SDs were 0.04285 ± 0.00195 and 0.05806 ± 0.00343.
Mean detection was 87.58% (SD 0.39 percentage points) and
the frame false-alarm rate was 5.65% (SD 0.65 points).
All five runs saw the same scenes at evaluation, so these
SDs characterize variation across trained instances.

![Fig. 5 Restoration error and target-increment distortion for five fixed training endpoints. The dashed lines denote means over runs. Both panels use the same vertical limits.](figures/Fig5.png)

Table 2 summarizes the six methods on the sparse main grid.
Hybrid and plain U-Net differed by 0.28 percentage points
in overall detection probability and by 6.24 points in
frame false alarms, with fewer false alarms for Hybrid
(differences from unrounded values). Their training seeds
differ, so training randomness is unpaired across the methods.
The result supports a reduction in background false alarms
at the selected endpoints on this grid. That comparison
alone cannot attribute the reduction to a particular module.

**Table 2  Six-method sparse main grid at the nominal threshold**

| Method | $P_D$ (%) | Frame FA (%) | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
| --- | --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 88.12 | 7.56 | 6.54 | 0.1331 | 0.0676 | 0.0137 |
| U-Net | 87.84 | 13.79 | 6.25 | 0.1685 | 0.0870 | 0.0447 |
| U-Net-Tail | 87.84 | 12.77 | 6.30 | 0.1677 | 0.0886 | 0.0445 |
| Max-TF | 83.80 | 52.61 | 3.64 | 2.0690 | 8.9567 | 0.1699 |
| GMM-OMP | 65.91 | 99.77 | -2.10 | 2.0662 | 5.9771 | 0.9702 |
| CVED-Net | 66.19 | 82.23 | 1.63 | 2.0789 | 0.6248 | 0.7910 |

**The same calibration target yielded different realized
rates.** Figure 6 compares the nominal setting and the
5% calibration target on the same sparse grid. Under the
latter, Hybrid, U-Net and U-Net-Tail gave measured frame
false-alarm rates of 7.54%, 5.07% and 4.52% and detection
probabilities of 88.11%, 84.79% and 84.98%, respectively.
The differences in detection must be read alongside these
measured rates.

![Fig. 6 Realized outcomes under two threshold policies on the sparse main grid. Circles use the common nominal setting, and diamonds use the separately calibrated thresholds for a 5% target.](figures/Fig6.png)

On the separate set of 2,048 evaluation scenes, Table 3
and Fig. 7 report the paired readings for four prespecified
frame-level targets. At the strict 1% calibration target,
Hybrid and frozen RSDR-Net had measured false-alarm rates
of 0.96% and 0.93% and detection probabilities of 56.38%
and 73.50%. The scene-paired detection difference was −17.12
percentage points (95% interval [−18.52, −15.76]). At the
10% target their mean detection probabilities coincided.
A single operating point cannot establish dominance along
the full curve.

**Table 3  Independent evaluation on 2,048 scenes. Entries are detection / measured frame false alarms (%)**

| Method (runs) | 1% | 2% | 5% | 10% |
| --- | --- | --- | --- | --- |
| ReCoVP-Hybrid (5) | 56.38 / 0.96 | 73.39 / 1.89 | 88.31 / 5.00 | 91.06 / 10.05 |
| U-Net (3) | 51.04 / 0.82 | 62.34 / 1.89 | 76.51 / 4.40 | 86.13 / 9.08 |
| U-Net-Tail (3) | 52.71 / 0.85 | 64.75 / 1.99 | 77.40 / 4.35 | 86.94 / 9.28 |
| RSDR-Net (1) | 73.50 / 0.93 | 81.25 / 1.90 | 88.72 / 5.09 | 91.06 / 10.04 |
| CVED-Net (1) | 91.78 / 0.94 | 92.99 / 1.81 | 95.67 / 4.95 | 97.44 / 9.67 |

![Fig. 7 Operating points on the separate evaluation set. The horizontal coordinate is the measured frame false-alarm rate. Segments join observations in calibration order and do not denote measurements between points.](figures/Fig7.png)

CVED-Net used one frozen epoch-320 instance trained on
earlier data with a noise-free target objective [2]. It
had high detection on the independent 1% calibration evaluation
and many false alarms at the nominal setting on the sparse
grid. The two measurements use different scenes and thresholds,
and the latter also reflects transfer across tasks. RSDR-Net
was likewise represented by one frozen instance. Neither
historical reference supplies a between-training variance
estimate or an equal-budget retraining comparison.

### 4.5 Paired retraining and withheld interference families

**Paired retraining exposed a trade-off between background
and target preservation.** All seven retrained ablations
and three leave-one-family-out models completed the 145-condition
evaluation against full Hybrid seed 17. In the ordinary
SNR stratum, removing the target-preservation term reduced
frame false alarms in all three families while increasing
$D_S$ in each. Recording only the reduction in false alarms
would overlook target damage in the very same comparison.
The target increment provides a check independent of event
counts.

The three holdouts omitted direct (ISDRJ), repetitive (ISRRJ)
and cyclic (ISCRJ) retransmission in turn. Figure 8 uses
only the actually withheld family for each variant and
compares it with the model trained on all families. Changes
in background false alarms differed across holdouts. For
the cyclic holdout in the extreme stratum, the interval
included zero. These intervals describe scene sampling
conditional on one training instance. An interval spanning
zero establishes neither equivalence nor the size of between-seed
variation.

![Fig. 8 Change in frame false alarms relative to full Hybrid seed 17. Points give withheld minus full model at the nominal setting. Horizontal lines are 95% intervals from joint resampling of physical scenes.](figures/Fig8.png)

### 4.6 Interference-free inputs and computational cost

**Preserving noise power and preserving the actual noise
samples are distinct requirements.** Table 4 compares noise-only
inputs and outputs on 16 physical scenes. Hybrid and Max-TF
both produced output-to-input power ratios near one, yet
Max-TF changed the samples more. Frozen CVED-Net substantially
reduced noise power, consistent with the distinction between
its noise-free target objective and the same-noise reference
used here. Table 4 pools energies before taking ratios
and therefore weights scenes differently from an arithmetic
mean of record-level errors.

**Table 4  Noise-only responses on 16 scenes, with energies pooled before division**

| Method | Output / input power | Relative modification energy |
| --- | --- | --- |
| ReCoVP-Hybrid | 0.98634 | 0.00007208 |
| Max-TF | 0.99121 | 0.003492 |
| GMM-OMP | 0.01804 | 0.99879 |
| CVED-Net | 0.00001793 | 0.99994 |

Run-to-run variation was particularly visible on noise
alone. On the 2,048 evaluation scenes, $E_\epsilon$ was
$7.23\times10^{-5}$ for Hybrid seed 67, compared with approximately
$4.44\times10^{-7}$ to $1.34\times10^{-6}$ for the other
four runs. The instance selected for the main grid could
still modify the original noise more than its peers. Reporting
only the across-run mean would obscure this observation.

Table 5 reports the time to restore eight pulses on one
machine. Hybrid had slightly fewer effective real parameters
than U-Net-Tail yet took longer. Timings cover forward
restoration and exclude construction of evaluation states
and detector postprocessing. They compare costs on the
measured device and do not establish end-to-end real-time
operation.

**Table 5  Eight-pulse restoration time on the same RTX 4060**

| Method | Effective real parameters | Median (ms) |
| --- | --- | --- |
| ReCoVP-Hybrid | 57,525 | 17.0 |
| U-Net-Tail | 59,714 | 1.5 |
| RSDR-Net | 3.02 M | 25.5 |
| CVED-Net | 11.02 M | 43.0 |

## 5 Conclusions

ReCoVP-Hybrid applies structured estimation followed by
complex residual refinement to restore a noisy waveform
affected by interrupted-sampling repeater jamming. A record-level
decomposition identifies where refinement helps and what
it costs. Orthogonal distortion decreased, common complex-gain
error increased and their sum decreased. For the selected
epoch-256 instance, the clearest difference from plain
U-Net was fewer false alarms on interfered target-absent
frames. Overall detection probabilities at the common nominal
setting were close. The earlier frozen RSDR-Net retained
an advantage at the strict low-false-alarm operating point.

The evidence is limited to single-target simulations under
the stated scene distributions. The main grid and the retraining
comparisons each use one instance, and the historical comparators
differ in training data and supervision. The separate calibration
evaluation tests threshold transfer. Independent confirmation
on new scenes after freezing the model, endpoint and reported
outcomes, as well as measurements on recorded signals,
remain open.

## Supplementary information

[Online Resource 1](Online_Resource_1_补充材料.md) contains individual-run results, stratified means, nominal calibration targets, measured operating points and machine-readable tables.

## Statements and declarations

**Author contributions, funding, acknowledgments and competing interests.** The authors are to confirm the byline, affiliations, corresponding author, CRediT roles, funding, acknowledgments and competing interests for this study.

**Data and code availability.** The aggregate results, figure source and numerical provenance accompany the manuscript. Availability of raw training data and weights is subject to author confirmation.

**Use of generative tools.** OpenAI Codex assisted with organizing research materials, drafting and revising the text, checking equations and aggregate results, translation and typesetting.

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

[(1) Observations and references](#E001) · [(2) Target increment, gain and shape](#E002) · [(3) Waveform and target-increment errors](#E003) · [(4) Interference-free errors](#E004) · [(5) Intermediate error](#E005)
