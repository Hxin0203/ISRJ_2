# Waveform restoration under interrupted-sampling repeater jamming by regularized variable projection and complex residual refinement

**Abstract** Interrupted-sampling repeater jamming and target echoes share local waveform structure. A small error over the restored noisy waveform can therefore conceal target attenuation. ReCoVP-Hybrid first estimates the component explained by a local dictionary and then corrects the preliminary restoration. The first fits a local dictionary derived from the transmit template and regularizes each complex coefficient according to the evidence for its atom. The second takes the preliminary restoration and the component already removed as inputs, and applies phase-invariant real gates to a complex residual. In single-target simulations, we added a target to an otherwise identical interference and noise background and measured its effect on each stage’s output. After refinement, mean shape error unexplained by a single complex gain decreased, as did the mean gain magnitude. Compared with a similarly sized U-Net-Tail, Hybrid had lower waveform error and fewer jammed-frame false alarms at the nominal detector setting, with slightly greater target-increment distortion. Compared with a frozen RSDR-Net, Hybrid had lower target-increment distortion but lower detection probability at a 1% frame false-alarm calibration target.

**Keywords** Complex-valued neural networks; Interrupted-sampling repeater jamming; Target fidelity; Variable projection; Waveform restoration

## 1. Introduction

Pulse compression concentrates the energy of a target echo, but fragments of a retransmitted waveform can also produce distinct peaks. Both originate from the transmitted waveform, so attenuating a strong peak can weaken a nearby target [1,2]. This raises a question that a reduction in interference energy alone cannot answer. If a target is added to an otherwise identical noise and interference background, how much of its complex echo survives in the output increment?

Time–frequency filtering exploits the local support of signal fragments, whereas Gaussian mixture modeling and sparse reconstruction distinguish usable samples from contaminated ones [3,4]. Sparse recovery in noise depends on the selection of candidate components [5]. Learned alternatives represent waveform variability through multidomain networks, residual encoders, and complex-valued attention [6–8]. End-to-end complex restoration, joint recognition and suppression, and complex autoencoders provide further receiver-side alternatives [9–11]. Across these architectures, one choice is independent of network depth: whether the desired output is a clean target or the target in its original noise background.

Our earlier RSDR-Net study[^rsdr] retained the original noise realization in the reference waveform and evaluated target fidelity on paired observations with the same background. We retain that task definition and change how the correction is represented. Model-based learning, optimization-inspired networks and variable projection offer different ways of incorporating explicit calculations into a network [12–14]. We estimate complex coefficients in an observation-dependent dictionary, retain the preliminary restoration, and then apply a residual correction. Retaining both outputs lets us ask how refinement changes the overall amplitude and phase of the target response, and how much distortion remains after accounting for that common change. Both measurements require isolating the part of the output induced by adding the target.

[^rsdr]: Huang X, Xiang H, Zhou B, Zeng X. *Reliability-guided selective waveform restoration against interrupted-sampling repeater jamming*. Author manuscript, 2026.

## 2. Same-noise reference and target fidelity

Let $\boldsymbol{S}$, $\boldsymbol{J}$, and $\boldsymbol{E}$ denote the target echo, interference, and noise. Four observations are formed from the same underlying components in each physical scene. The first subscript indicates target presence and the second indicates interference presence. Paired observations are available for training and evaluation. At inference, the restorer $F$ receives a single observation and uses the known transmit template.

$$\boldsymbol{Y}_{00}=\boldsymbol{E},\quad \boldsymbol{Y}_{10}=\boldsymbol{S}+\boldsymbol{E},\quad \boldsymbol{Y}_{01}=\boldsymbol{J}+\boldsymbol{E},\quad \boldsymbol{Y}_{11}=\boldsymbol{S}+\boldsymbol{J}+\boldsymbol{E}. \tag{1}$$

For target-present inputs the restoration reference is $\boldsymbol{S}+\boldsymbol{E}$. For target-absent inputs the reference is the same noise realization $\boldsymbol E$. In the absence of interference, the ideal output equals the input. When interference is present, the component removed by ideal processing is exactly $\boldsymbol{J}$. Retaining noise separates interference removal from denoising, but it does not guarantee target fidelity. A small overall error can conceal changes in the amplitude or phase of a weak echo. We therefore add the target to an unchanged $\boldsymbol{J}+\boldsymbol{E}$ background and define the paired response as $\boldsymbol{\Delta}_S=F(\boldsymbol{Y}_{11})-F(\boldsymbol{Y}_{01})$.

$$E_U=\frac{\|F(\boldsymbol{Y}_{11})-(\boldsymbol{S}+\boldsymbol{E})\|_F^2}{\|\boldsymbol{S}+\boldsymbol{E}\|_F^2},\qquad D_S=\frac{\|\boldsymbol{\Delta}_S-\boldsymbol{S}\|_F^2}{\|\boldsymbol{S}\|_F^2}. \tag{2}$$

Write $\boldsymbol e_{11}=F(\boldsymbol Y_{11})-(\boldsymbol S+\boldsymbol E)$ and $\boldsymbol e_{01}=F(\boldsymbol Y_{01})-\boldsymbol E$. Subtracting the paired observations in (1) gives $\boldsymbol\Delta_S-\boldsymbol S=\boldsymbol e_{11}-\boldsymbol e_{01}$. A residual common to the two states cancels, so the restoration error of either state alone cannot determine target-increment distortion. To distinguish a change in complex gain from a change in shape, project the response onto the nonzero target matrix $\boldsymbol S$. With $\langle A,B\rangle_F=\operatorname{tr}(A^H B)$, let $g=\langle\boldsymbol S,\boldsymbol\Delta_S\rangle_F/\|\boldsymbol S\|_F^2$ and $\boldsymbol Q=\boldsymbol\Delta_S-g\boldsymbol S$. Orthogonality gives

$$D_S=|g-1|^2+\frac{\|\boldsymbol Q\|_F^2}{\|\boldsymbol S\|_F^2}. \tag{3}$$

The first term measures the common amplitude and phase error across the target response. A phase shift contributes even when $|g|=1$. The second term measures the response energy left unexplained after the best complex gain has been fitted to the original target. We evaluate each term per record before averaging. We also report $E_0$, the sum of modification energies in the two interference-free states divided by their summed input energy, and $E_\epsilon$, the relative modification of noise alone. An identity mapping preserves both the target increment and the background while passing all the interference. We therefore examine $E_U$ alongside $D_S$. Retaining the output of each stage lets us measure both errors before and after refinement.

## 3. Structured estimation and complex refinement

### 3.1. Separating coefficient estimation from dictionary learning

Variable projection exploits the structure of separable least squares by eliminating linear coefficients conditional on the nonlinear parameters [15–17]. Here, the nonlinear part determines which local waveforms can explain the observation, and the linear coefficients determine their complex amplitudes. The transmit template supplies candidate shapes. Since both the target and retransmitted fragments can correlate with that template, a peak alone does not determine how much signal should be removed. A retransmitted fragment retains only part of the transmitted waveform. Its limited time support motivates a local representation, but the shape of an atom alone does not identify its physical source.

As shown in Fig. 1, the first stage selects candidates using matched-filter evidence and refines local delays and windows to form an observation-dependent complex dictionary. The regularization assigned to each candidate depends on the evidence supporting it, limiting the contribution of poorly supported atoms. The projection yields an initial interference estimate, which is subtracted from the observation. This provides a constrained starting point whose correction can be traced to local components in the dictionary. Overlapping target and interference structure can still lead to incorrect attribution, which is why the target-increment measurement remains necessary.

Let $\boldsymbol x=\boldsymbol y/r$ be the observation normalized by its pulse root-mean-square amplitude $r$. Each column of the local dictionary $\boldsymbol B$ is a windowed, delayed template. Its matching evidence $\rho_k$ enters the candidate-specific regularization strength. Given the dictionary and the positive diagonal matrix $\boldsymbol\Lambda$, the coefficient estimate solves

$$\widehat{\boldsymbol{c}}=\mathrm{arg\,min}_{\boldsymbol{c}}\left(\|\boldsymbol{x}-\boldsymbol{B}\boldsymbol{c}\|_2^2+\boldsymbol{c}^H\boldsymbol{\Lambda} \boldsymbol{c}\right). \tag{4}$$

Setting the derivative of (4) with respect to $\boldsymbol c^*$ to zero gives the normal equations. The quadratic form of the coefficient matrix is $\|\boldsymbol B\boldsymbol h\|_2^2+\boldsymbol h^H\boldsymbol\Lambda\boldsymbol h>0$ for every nonzero $\boldsymbol h$. The conditional solution is therefore unique even for correlated columns. Write $\boldsymbol P$ for its action in observation space. The resulting relations are

$$(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)\widehat{\boldsymbol c}=\boldsymbol B^H\boldsymbol x,\qquad \boldsymbol P=\boldsymbol B(\boldsymbol B^H\boldsymbol B+\boldsymbol\Lambda)^{-1}\boldsymbol B^H. \tag{5}$$

If $\sigma_i$ is a positive singular value of $\boldsymbol B\boldsymbol\Lambda^{-1/2}$, the gain of $\boldsymbol P$ along the corresponding left singular vector is $\sigma_i^2/(1+\sigma_i^2)$. The gain is zero outside the column space. The fit thus shrinks even the components it can represent. Uniqueness of the coefficient estimate does not identify the physical source of an atom.

The fixed-representation argument also has a statistical condition. For a fixed fit of rank at most $K$ evaluated on independent white noise, expected fitted noise energy divided by expected input energy is at most $K/T$. Selecting candidates and evaluating the fit on the same record favors large random peaks, so this independent-noise bound no longer applies. An order-statistic approximation gives a modification of about 5.1% under adaptive selection. At the frozen checkpoint, the measured first-stage change to noise alone was 5.6% when the regularization was replaced by a near-zero constant. The former assumes nearly independent matching energies and nearly orthogonal atoms. The latter is a measurement. Their comparable scale illustrates the distinction between fixed and adaptive representations.

This distinction matters when the target changes the dictionary. Let $\boldsymbol y_0$ be a target-free background and $\boldsymbol y_1=\boldsymbol y_0+\boldsymbol s$. Estimate $\boldsymbol P_i$ separately on each input and write $F_1(\boldsymbol y_i)=(\boldsymbol I-\boldsymbol P_i)\boldsymbol y_i$ for the single-pulse first-stage output. Subtraction gives

$$F_1(\boldsymbol y_1)-F_1(\boldsymbol y_0)-\boldsymbol s=-\boldsymbol P_1\boldsymbol s-(\boldsymbol P_1-\boldsymbol P_0)\boldsymbol y_0. \tag{6}$$

The first term is the part of the added target removed by the current operator. The second is the change in the processing of the same background when that operator changes. The terms can cancel. Fixed-dictionary shrinkage describes one fit, while the paired outputs measure the total effect of refitting the dictionary. Equation (6) describes the first stage. The second can alter that estimate, so the gain and shape errors must also be measured at the final output.

![Fig. 1. Two-stage recovery in ReCoVP-Hybrid. The upper traces show the in-phase component of the jammed input, the signal-plus-noise reference and the model estimate for the same simulated pulse. Reference and estimate share a time window and an amplitude scale. The middle trace serves only as a visual reference. The lower-left trace is the known clean linear frequency-modulated template used at inference.](figures/overview_en.png)

### 3.2. Refinement conditioned on both intermediate estimates

A finite dictionary cannot capture every waveform mismatch. The preliminary restoration indicates what remains in the observation, while the initial interference estimate records what the projection has already removed. The second stage receives both, preserving information about the first-stage decomposition. Its encoder and decoder exchange features through same-resolution skip connections, drawing on U-Net and residual learning [18–20]. Complex processing retains the relationship between in-phase and quadrature components, which matters when distinguishing a common amplitude error from a change in waveform shape [21,22]. Prior-guided processing and dilated convolutions have also been studied for interference restoration in other radar modalities [23,24].

A four-level complex encoder–decoder processes the normalized input pair. Bias-free complex convolutions carry amplitude and phase, while a real branch computes radial gates from phase-invariant quantities such as feature magnitude. A common phase rotation therefore rotates the complex features and leaves the gates unchanged. A separate scalar gate controls the amplitude of the proposed correction for an entire pulse. Under homogeneous normalization, consistent tie breaking and exact arithmetic, multiplying the whole observation by a nonzero complex scalar $c$ multiplies the output by $c$. This result concerns the ideal map. Numerical deviations in the implementation require a separate measurement. Changing the target alone alters its amplitude relative to the background and falls outside this symmetry. The waveform network shares weights across pulses. Eight pulses enter the training losses and evaluation together.

Let $r$ denote the normalization scale, $\widetilde{\boldsymbol{\delta}}$ the refinement proposal, and $\alpha$ the pulse-level gate. The outputs are related by

$$\widehat{\boldsymbol{u}}_1=\boldsymbol{y}-\widehat{\boldsymbol{j}}_1,\qquad \widehat{\boldsymbol{u}}=\widehat{\boldsymbol{u}}_1-r\alpha\widetilde{\boldsymbol{\delta}}. \tag{7}$$

Equation (7) distinguishes the size of a proposed correction from the amount applied. Only the product of the gate and the proposal determines the final correction. We supervise the first-stage and final corrections $C_1$ and $C_f$ with the joint loss

$$\mathcal L=\ell(C_f)+0.25\,\ell(C_1). \tag{8}$$

The four terms in $\ell$ measure waveform error, pulse-compression error, distortion of the paired target increment and the upper tail of the range–Doppler residual. They have weights 1, 0.1, 1 and 0.05, respectively. The first two terms constrain the waveform and its correlation response. The other two address distortion revealed by adding a target and the small number of cells with large residuals. The auxiliary term gives the intermediate output its own restoration objective during joint training. The tail loss measures residual peak size. Whether a target-absent frame triggers a false alarm also depends on the detector threshold. Section 4 reports results at the nominal setting and after independent calibration.

## 4. Simulation study

### 4.1. Comparisons and statistical units

The training set comprised 512 physical scenes, split equally between ordinary and very low signal-to-noise conditions. The multi-instance comparisons retain the original five epoch-256 Hybrid checkpoints (seeds 17, 29, 41, 53 and 67) evaluated on the same development, calibration and condition sets. Supplementary Table S1 gives the membership and ranking for a separate eight-seed screen. The U-Net family used three epoch-256 instances (17, 29 and 41). Hybrid and U-Net-Tail have 57,525 and 59,714 active real parameters, respectively. RSDR-Net and CVEDNet used their respective frozen checkpoints. The CVEDNet checkpoint came from a single 320-epoch run on the first study’s data. These are system comparisons with different training references, capacities and budgets.

We first compared intermediate and final outputs from each checkpoint on 256 development scenes and compared final outputs across models. We then varied the signal-to-noise ratio (SNR) and jamming-to-signal ratio (JSR) on a fixed set of 128 physical scenes to examine whether the rankings persisted. Twelve SNRs (−30, −28, −26, −25, −24, −22, −20, −18, −15, −10, −5 and 0 dB) and four JSRs (0, 10, 20 and 30 dB) gave 48 equally weighted conditions. Direct, repetitive and cyclic retransmission variants shared the target and noise within each scene. Paired 95% intervals for the condition comparisons used 4,000 bootstrap draws of physical scenes, retaining all conditions and variants together [25]. Standard deviations across training instances are reported separately. Finally, we calibrated frame-level thresholds for each checkpoint on 1,024 independent scenes and measured detection and achieved false-alarm rates on a further 2,048 scenes. We also used these 2,048 scenes to evaluate the two terms in (3).

All methods use common pulse compression, slow-time processing, and detection definitions. Detection probability is the fraction of target-present frames with a hit at the target. Jammed-frame false-alarm probability is the fraction of jammed target-absent frames containing at least one false alarm. The nominal cell probability refers to individual detection cells. Frame-level calibration sets a target rate. The achieved rate is the fraction of jammed target-absent frames with a false alarm in the evaluation set. The signal-to-jamming ratio improvement factor (SJRIF) is the change, in decibels, in the ratio of target-bin power to the strongest nontarget-bin power after pulse compression. The latter bin can also contain noise or sidelobes.

### 4.2. Refinement reduces waveform error while changing target gain

Across 256 development scenes and five instances, refinement reduced mean $E_U$ from 0.3958 to 0.0428 and $D_S$ from 0.1247 to 0.0581. SJRIF rose from 10.467 to 11.127 dB. Mean $|g|$, however, fell from 0.9861 to 0.9217. After averaging the five instances within each scene, the target gain magnitude $|g|$ fell in all 256 scenes, while $D_S$ improved in only 31.6%. The median within-scene change in $D_S$ (final minus preliminary) was +0.0055. Larger gains in a minority of scenes were sufficient to lower the mean.

To examine how target-increment distortion could fall despite the lower gain magnitude, we decomposed the error record by record using (3) on a separate set of 2,048 scenes. Refinement increased the complex-gain error from 0.00051 to 0.00958 and reduced the orthogonal shape error from 0.14030 to 0.04845. Their sum fell from 0.14081 to 0.05803 on this set (Supplementary Table S3). The reduction in shape error thus accounted for the mean improvement.

We next compared final outputs across models. Fig. 2 illustrates three scenes selected by the difference in target distortion between Hybrid and U-Net-Tail. Table 1 summarizes all 256 development scenes. Relative to U-Net-Tail, Hybrid reduced overall restoration error, jamming-free modification, and jammed-frame false alarms, but target-increment distortion increased from 0.04883 to 0.05806. Relative to RSDR-Net, it had lower target distortion and higher overall restoration error. The different rankings reflect different references. One metric compares the entire restored noisy waveform, while the other isolates the complex response induced by introducing a target into the same background.

![Fig. 2. Time-domain amplitude, pulse compression, and range–Doppler power under repetitive retransmission. Rows are near the 10th, 50th, and 90th percentiles of the Hybrid minus U-Net-Tail distortion difference. Selection used instance means; traces use Hybrid seed 67, U-Net-Tail seed 17, and frozen RSDR-Net.](figures/waveforms.png)

**Table 1. Restoration, fidelity, and detection on 256 development scenes. FA denotes the jammed target-absent frame probability. Detection and FA use the common nominal detector setting.**

| Model | $E_U$ | $D_S$ | $E_0$ | Detection (%) | FA (%) | SJRIF (dB) |
| --- | --- | --- | --- | --- | --- | --- |
| ReCoVP-Hybrid | 0.04285 | 0.05806 | 1.77 × 10⁻⁵ | 87.58 | 5.65 | 11.127 |
| U-Net-Tail | 0.05364 | 0.04883 | 8.56 × 10⁻⁵ | 86.63 | 10.63 | 10.670 |
| RSDR-Net | 0.03343 | 0.09470 | 1.35 × 10⁻⁵ | 86.98 | 5.08 | 11.338 |

Table 1 uses U-Net-Tail to illustrate the trade-off between waveform error and target fidelity. Across the original 12 convolutional comparison groups of similar size, including one retrained control, Hybrid had lower waveform error, smaller changes to interference-free inputs, fewer jammed-frame false alarms and higher SJRIF. The nominal frame false-alarm rate ranged from 9.1% to 16.5% across the comparison groups, versus 5.65% for Hybrid. All 48 individual paired intervals for these four outcomes excluded zero, without adjustment for multiple comparisons (Supplementary Table S6). Target-increment distortion followed a different pattern, with U-Net-Tail retaining the advantage shown in Table 1.

### 4.3. Dependence on signal-to-noise ratio and retransmission scheme

Fig. 3 shows near-saturation of detection probability at ordinary SNRs and a steep decline at very low SNRs. Table 2 separates the two ranges, assigning −20 dB to the ordinary group. Hybrid yielded lower target distortion than RSDR-Net in 47 of 48 conditions. Mean paired differences were −0.02386 (95% interval −0.02708 to −0.02072) in the very-low-SNR group and −0.04062 (−0.04629 to −0.03509) in the ordinary group. RSDR-Net nevertheless had a lower mean frame false-alarm probability in both groups. A consistent advantage in target preservation therefore does not determine the false-alarm or detection ranking.

![Fig. 3. Detection probability by SNR at four JSRs on the same 128 physical scenes per condition. The right panel expands the weak-signal range. Shading denotes the range across Hybrid training instances.](figures/conditions.png)

**Table 2. Equal-weight condition means. Very low denotes −30 ≤ SNR < −20 dB and ordinary denotes −20 ≤ SNR ≤ 0 dB, with 24 conditions per group. Detection and FA use the nominal setting in Table 1.**

| SNR group | Model | $E_U$ | $D_S$ | Gain magnitude | Detection (%) | FA (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Very low | ReCoVP-Hybrid | 0.01788 | 0.00875 | 0.9872 | 33.36 | 6.22 |
| Very low | U-Net-Tail | 0.02808 | 0.00580 | 0.9891 | 32.71 | 11.60 |
| Very low | RSDR-Net | 0.01421 | 0.03261 | 0.9633 | 33.27 | 3.37 |
| Ordinary | ReCoVP-Hybrid | 0.05042 | 0.03098 | 0.9501 | 99.48 | 7.88 |
| Ordinary | U-Net-Tail | 0.06257 | 0.02435 | 0.9623 | 99.30 | 15.63 |
| Ordinary | RSDR-Net | 0.04778 | 0.07160 | 0.9127 | 99.37 | 5.71 |

At ordinary SNRs, Hybrid yielded $E_U$ and $D_S$ of approximately 0.020 and 0.019 for direct retransmission, compared with 0.083 and 0.042 for repetitive retransmission. Cyclic retransmission lay between these cases. False alarms followed a different ordering: direct retransmission produced a jammed-frame false-alarm rate of about 9.0%, higher than the other two. The shared base scenes allow a within-scene comparison of sensitivity to retransmission scheme. Supplementary Table S4 gives the stratum means for individual seeds, and Table S5 gives five-seed means for all 48 conditions.

### 4.4. Background preservation and low-false-alarm operation

The common nominal setting in Table 2 yielded different frame false-alarm rates across methods. We therefore compared detection at thresholds calibrated separately for each checkpoint. At a 1% calibration target for frame false alarms, detection probabilities for Hybrid, U-Net, U-Net-Tail and RSDR-Net were 56.38%, 51.0%, 52.71% and 73.50%. Their achieved false-alarm rates were 0.96%, 0.82%, 0.85% and 0.93%, respectively (Fig. 4). Hybrid exceeded U-Net-Tail by 3.67 percentage points (paired 95% scene interval, 3.15 to 4.21) and trailed RSDR-Net by 17.12 points (Hybrid minus RSDR-Net, −18.52 to −15.76). At a 2% calibration target, Hybrid exceeded U-Net-Tail by 8.64 percentage points (paired 95% interval, 7.71 to 9.54). At calibration targets of 5% and 10%, the differences from RSDR-Net were −0.41 and 0.00 points. These comparisons share calibration targets. Each method attained a slightly different false-alarm rate on evaluation.

![Fig. 4. Detection after independent threshold calibration. The horizontal axes show the target calibration rate (left) and the achieved evaluation frame false-alarm rate (right).](figures/calibration.png)

At the 1% frame false-alarm calibration target, detection probabilities for Max-TF, GMM-OMP, and the complex encoder–decoder CVEDNet were 18.7%, 21.6%, and 91.8%, with achieved false-alarm rates of 1.11%, 0.98%, and 0.94%. For CVEDNet, $E_\epsilon$ was approximately one and $D_S$ was 0.646. A system trained against a noise-free target can attain a high detection probability at this operating point while substantially altering target-absent inputs. Its detection rate cannot be read as accuracy against a same-noise waveform reference. Capacity and training procedures also differ across these systems.

When the thresholds calibrated to 1% were applied to the ordinary-SNR group in Section 4.3, the mean achieved frame false-alarm rate across the five Hybrid instances was 1.83%. This rate measures how often a jammed target-absent frame crosses a fixed threshold. To assess preservation of the original noise in interference-free frames, we compared input and output samples directly. In Table 3, seed 67 had about 72 times the mean relative noise-only modification energy of the other four instances. It also had the highest detection probability of the five. These observations concern noise-only and jammed target-present inputs, respectively, and do not establish that the larger background change caused the higher detection rate.

We also compared the noise-only input and output on 16 physical scenes shared across four completed conditions. The output-to-input mean-power ratios were 0.98634 for Hybrid (seed 67) and 0.99121 for Max-TF. Max-TF came closer to unity, but the pooled modification energies relative to the original noise were 0.00007208 and 0.003492, respectively. Hybrid modified the waveform less. A power ratio near unity can thus conceal a larger samplewise change. Table 3 averages the relative change per record. Here the energies are pooled across the 16 scenes before taking the ratio. Reusing a background under another condition leaves the physical sample size at 16. Supplementary Table S2 gives the pooling rule and all four methods.

**Table 3. Five epoch-256 instances. The first three measures use the development set, with FA at the nominal detector setting. The last two use the independent evaluation set. Noise-only modification is computed from the waveforms. Only the detection column uses the threshold calibrated to a 1% frame false-alarm target. SD is the between-instance standard deviation.**

| Seed | $E_U$ | $D_S$ | FA (%) | $E_\epsilon$ | Detection at 1% (%) |
| --- | --- | --- | --- | --- | --- |
| 17 | 0.04312 | 0.05967 | 5.60 | 1.02 × 10⁻⁶ | 52.75 |
| 29 | 0.04588 | 0.06333 | 6.77 | 1.34 × 10⁻⁶ | 57.13 |
| 41 | 0.04078 | 0.05499 | 5.08 | 4.44 × 10⁻⁷ | 57.34 |
| 53 | 0.04158 | 0.05625 | 5.47 | 1.20 × 10⁻⁶ | 56.04 |
| 67 | 0.04289 | 0.05605 | 5.34 | 7.23 × 10⁻⁵ | 58.66 |
| Mean | 0.04285 | 0.05806 | 5.65 | 1.5 × 10⁻⁵ | 56.38 |
| SD | 0.00195 | 0.00343 | 0.65 | 3.2 × 10⁻⁵ | 2.23 |

## 5. Discussion

A restored waveform can approach its reference while the response to an added target more closely matches the original shape at a smaller gain. Equation (3) explains how these observations can coexist. The U-Net-Tail comparison shows that even the ordering of two models can change with the choice of error measure. Comparing two outputs of one checkpoint isolates the net change during refinement. Comparing final outputs across models measures the performance of the complete systems.

Section 3.1 established that the coefficient estimate is unique even for correlated columns. The graph-Laplacian screen asked a different question. If waveform similarity also implied similar coefficients, coupling adjacent atoms might improve the estimate. The data-fit term already accounts for correlations among dictionary columns. A graph penalty adds a preference for agreement between neighboring coefficients. With the refiner and seed-17 epoch-256 checkpoint fixed across four conditions, the strong similarity graph gave $E_U=0.11983$, below the permuted-graph (0.12731) and diagonal (0.13465) controls, but above the uncoupled baseline (0.02923). The weak graph gave 0.10430. In this frozen comparison, the strong graph outperformed its two controls, while the uncoupled model had the lowest restoration error (paired intervals in Supplementary Section S3). This result concerns the similarity constraint at the checkpoint tested.

The similar parameter counts conceal a difference in runtime. On the same RTX 4060, median restoration time for eight pulses was 17.0 ms for Hybrid and 1.5 ms for U-Net-Tail. These timings cover the complete restoration and exclude detector postprocessing. They do not isolate the contribution of the linear solve to the latency difference.

At a fixed repetition count, the jammed-frame false-alarm rate rose under the two narrow-window conditions. Window width and the number of fragments per pulse varied together. This scan therefore identifies a boundary under the tested conditions but cannot isolate dictionary capacity as the cause.

The experiments use single-target simulations. The 48-condition mean assigns equal weight to each condition, and the scene intervals are conditional on fitted checkpoints and thresholds. A separate ranking of all eight epoch-256 checkpoints used development-set detection at a predeclared 5% calibration target and ranked seed 67 first. The subsequent single-instance grid characterizes that selected checkpoint. Comparing the intermediate and final outputs measures the net change within a jointly trained model. The independent contributions of retrained modules and generalization to a retransmission mechanism absent from training each require separate evidence.

## 6. Conclusions

In these single-target simulations, the intermediate output of ReCoVP-Hybrid allowed us to track how one further correction changed the target response. Averaged across scenes, refinement reduced orthogonal shape error and further attenuated the gain along the target waveform. On the development set, the fall in mean target-increment distortion did not extend to most scenes. The final output had lower waveform error than U-Net-Tail and lower target-increment distortion than frozen RSDR-Net. The latter advantage did not extend to detection probability at a 1% frame false-alarm calibration target. Assessing target preservation therefore requires specifying which aspect of the echo was retained and the false-alarm operating point at which detection was evaluated.

**Supplementary material** Checkpoint-level results, the paired noise-only audit, condition-level statistics and mathematical notes are provided in the [bilingual supplement](Supplement.md).

## References
[1] X. Wang, J. Liu, W. Zhang, et al., Mathematic principles of interrupted-sampling repeater jamming (ISRJ), Science in China Series F: Information Sciences 50 (1) (2007) 113–123. https://doi.org/10.1007/s11432-007-2017-y

[2] Y. Zhang, B. Jiu, X. Peng, et al., A new scheme of target detection for pulse Doppler radar in interrupted sampling repeater jamming environment, IET Radar, Sonar & Navigation 16 (11) (2022) 1836–1850. https://doi.org/10.1049/rsn2.12300

[3] J. Chen, W. Wu, S. Xu, et al., Band pass filter design against interrupted‐sampling repeater jamming based on time‐frequency analysis, IET Radar, Sonar & Navigation 13 (10) (2019) 1646–1654. https://doi.org/10.1049/iet-rsn.2018.5658

[4] Z. Liu, W. Liang, N. Fu, et al., Interrupted sampling repeater jamming suppression based on Gaussian mixture model and sparse reconstruction, Digital Signal Processing 161 (2025) 105132. https://doi.org/10.1016/j.dsp.2025.105132

[5] T.T. Cai, L. Wang, Orthogonal Matching Pursuit for Sparse Signal Recovery With Noise, IEEE Transactions on Information Theory 57 (7) (2011) 4680–4688. https://doi.org/10.1109/TIT.2011.2146090

[6] X. He, K. Liao, S. Peng, et al., Interrupted-Sampling Repeater Jamming-Suppression Method Based on a Multi-Stages Multi-Domains Joint Anti-Jamming Depth Network, Remote Sensing 14 (14) (2022) 3445. https://doi.org/10.3390/rs14143445

[7] H. Wang, B. Chen, Q. Ye, et al., MREDNet: A Multi-Residual Encoder-Decoder Network for recovering LFM interfered by intra-pulse retransmission interferences, Signal Processing 217 (2024) 109329. https://doi.org/10.1016/j.sigpro.2023.109329

[8] Y. Wang, Y. Li, Z. Zhou, et al., An Attention-Guided Complex-Valued Transformer for Intra-Pulse Retransmission Interference Suppression, Remote Sensing 16 (11) (2024) 1989. https://doi.org/10.3390/rs16111989

[9] G. Dai, X. Yang, S. Huan, et al., End-to-End Interrupted Sampling Repeater Jamming Countermeasure Network Under Low Signal-to-Noise Ratio, Sensors 25 (13) (2025) 3925. https://doi.org/10.3390/s25133925

[10] Y. Wu, L. Duan, L. Yang, et al., Fine-Grained Recognition and Suppression of ISRJ Based on UNet-A, IEEE Geoscience and Remote Sensing Letters 21 (2024) 1–5. https://doi.org/10.1109/LGRS.2024.3448611

[11] Y. Meng, L. Yu, Y. Wei, Interrupted sampling repeater jamming suppression based on multiple extended complex‐valued convolutional auto‐encoders, IET Radar, Sonar & Navigation 18 (8) (2024) 1274–1290. https://doi.org/10.1049/rsn2.12568

[12] N. Shlezinger, J. Whang, Y.C. Eldar, et al., Model-Based Deep Learning, Proceedings of the IEEE 111 (5) (2023) 465–499. https://doi.org/10.1109/JPROC.2023.3247480

[13] J. Zhang, B. Ghanem, ISTA-Net: Interpretable Optimization-Inspired Deep Network for Image Compressive Sensing, 2018 IEEE/CVF Conference on Computer Vision and Pattern Recognition (2018) 1828–1837. https://doi.org/10.1109/CVPR.2018.00196

[14] P. Kovács, G. Bognár, C. Huber, et al., VPNET: Variable Projection Networks, International Journal of Neural Systems 32 (01) (2022) 2150054. https://doi.org/10.1142/S0129065721500544

[15] G.H. Golub, V. Pereyra, The Differentiation of Pseudo-Inverses and Nonlinear Least Squares Problems Whose Variables Separate, SIAM Journal on Numerical Analysis 10 (2) (1973) 413–432. https://doi.org/10.1137/0710036

[16] G. Golub, V. Pereyra, Separable nonlinear least squares: the variable projection method and its applications, Inverse Problems 19 (2) (2003) R1–R26. https://doi.org/10.1088/0266-5611/19/2/201

[17] D.P. O’Leary, B.W. Rust, Variable projection for nonlinear least squares problems, Computational Optimization and Applications 54 (3) (2013) 579–593. https://doi.org/10.1007/s10589-012-9492-9

[18] O. Ronneberger, P. Fischer, T. Brox, U-Net: Convolutional Networks for Biomedical Image Segmentation, Lecture Notes in Computer Science (2015) 234–241. https://doi.org/10.1007/978-3-319-24574-4_28

[19] K. He, X. Zhang, S. Ren, et al., Deep Residual Learning for Image Recognition, 2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR) (2016) 770–778. https://doi.org/10.1109/CVPR.2016.90

[20] K. Zhang, W. Zuo, Y. Chen, et al., Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising, IEEE Transactions on Image Processing 26 (7) (2017) 3142–3155. https://doi.org/10.1109/TIP.2017.2662206

[21] A. Fuchs, J. Rock, M. Toth, et al., Complex-valued Convolutional Neural Networks for Enhanced Radar Signal Denoising and Interference Mitigation, 2021 IEEE Radar Conference (RadarConf21) (2021) 1–6. https://doi.org/10.1109/RadarConf2147009.2021.9455296

[22] N.C. Ristea, A. Anghel, R.T. Ionescu, Estimating the Magnitude and Phase of Automotive Radar Signals Under Multiple Interference Sources With Fully Convolutional Networks, IEEE Access 9 (2021) 153491–153507. https://doi.org/10.1109/ACCESS.2021.3128151

[23] J. Wang, R. Li, Y. He, et al., Prior-Guided Deep Interference Mitigation for FMCW Radars, IEEE Transactions on Geoscience and Remote Sensing 60 (2022) 1–16. https://doi.org/10.1109/TGRS.2022.3211605

[24] J. Wang, R. Li, X. Zhang, et al., Interference Mitigation for Automotive FMCW Radar Based on Contrastive Learning With Dilated Convolution, IEEE Transactions on Intelligent Transportation Systems 25 (1) (2024) 545–558. https://doi.org/10.1109/TITS.2023.3306576

[25] B. Efron, Bootstrap Methods: Another Look at the Jackknife, The Annals of Statistics 7 (1) (1979) 1–26. https://doi.org/10.1214/aos/1176344552
