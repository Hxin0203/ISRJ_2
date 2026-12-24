# Supplementary review checks completed on December 24, 2026

The revised supplement uses the registered ReCoVP-Hybrid seed-97 epoch-512 endpoint, SHA-256 `432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed`. The supervision experiment retains seeds 17, 41 and 97 at epoch 256. The author's original manuscript and December 23 supplementary package retain their recorded digests.

## Completed measurements

Fourteen post-training jobs completed in a separate persistent server-B queue. Nine jobs compared clean, independent-noise and shared-noise references across the three seeds. The other five jobs covered the MREDNet grid, its component-error check, development-set regularizer perturbations, previously trained loss ablations and cross-method timing. Each completion receipt binds its input registration, source, checkpoint and output digests. Admission records satisfy GPU utilization below 85 percent and physical RAM utilization below 90 percent.

The peak experiment uses 12 SNR/JSR conditions, 256 physical scenes and three replay mechanisms. The distance estimate is the range coordinate of the largest power over eight Doppler cells and valid range cells 36 through 1164. Every target-present frame contributes, including frames that fail the detector threshold. Correct-bin and within-one-bin probabilities have separate columns. A new peak on a target-absent jammed frame is a threshold-crossing local maximum whose original input neighborhood remains below the same CA threshold of 14.0367. The denominator includes all jammed target-absent frames in the condition.

The inference checks, measurements and aggregation are complete. This revision introduces no new training run.

## Recomputing the author package

The local author package contains `data/source`, `data/derived`, `data/paired`, `data/review` and the required inference model definition. From a working copy of its `作者核查与复算` directory, run

```powershell
python -B -X utf8 scripts/derive.py
python -B -X utf8 scripts/review_statistics.py
```

```matlab
addpath(fullfile(pwd,'scripts'))
render_supplement(pwd)
```

The first analysis rebuilds 23 archived summaries and 36 numeric plotting arrays. The second rebuilds 12 additional CSVs from scene-level metrics and measurement provenance. MATLAB R2021a exports seven vector PDFs and seven 600 dpi PNGs. Independent replay reproduces every numeric array, all 35 recomputed CSV files, the PNG pixels and rasterizations of the vector PDFs.

The distributed `infer.py` checks the exact primary checkpoint digest before loading it. It accepts a finite complex pulse array with 1,800 samples on the last axis and writes a new complex64 array. Testing eight development pulses against the existing inference entry point gives zero maximum absolute difference. A zero input also passes.

The server-side measurement files in this directory use the established `common`, `receiver` and baseline modules from the registered server workspace. `review_inputs.py` assembles verified exports and checks physical parent alignment. They retain the measured versions. The author package provides the files needed for its offline statistical and figure replay.

## Statistical scope

Additional intervals use 4,000 paired physical-scene bootstrap draws with NumPy seed 20261224. Seeds, mechanisms and repeated conditions remain together when a physical scene is resampled. Intervals describe scene variability conditional on the fixed trained instances. Condition-wise intervals are unadjusted. Grid win counts describe the evaluated coverage.

The five-method grid intervals cover 145 equally weighted conditions and 256 shared physical scenes. The separate matched-budget comparison uses 2,048 independent scenes and three trained seeds per model. Its distribution and estimand are identified separately in the supplement.

## Findings retained in the revision

- At SNR −22 dB and JSR 20 dB, shared-noise supervision increases within-one-bin localization from 55.21 to 77.30 percent relative to clean supervision. The paired difference is 22.09 percentage points, with a 95 percent interval of [19.01, 25.26]. New-peak frame frequency decreases from 17.97 to 3.60 percent.
- At SNR −22 dB and JSR 35 dB, the localization difference is 0.65 percentage points, with an interval of [−0.44, 1.74]. Mean absolute range error increases by 10.03 cells. At SNR −26 dB and JSR 35 dB, localization decreases by 4.12 percentage points and mean absolute error increases by 73.40 cells. Figure S6 shows the measured error tails.
- At epoch 512, Hybrid and PlainUNet have mean target-increment damage of 0.0742 and 0.0864 on the main grid. Their independent-set means are 0.0559 and 0.0467. Both rankings are reported.
- Removing the pulse-compression loss reduces target damage by 0.00575 in the registered ordinary-SNR ablation while increasing waveform error by 0.00953 and residual peak power ratio by 2.177. Other objectives and uncertainty accompany each ablation.
- Frozen-model perturbations cover the regularizer floor and reference strength. Existing independent loss-removal runs are also evaluated. Sensitivity claims are limited to those interventions.

## Timing and operation counts

Historical `controls*/WAVE2A_LATENCY.csv` files label repetition factors of an eight-pulse input as `pulses`. Their labels 1, 8 and 64 correspond to actual batch sizes 8, 64 and 512. Those archived files retain their original bytes. The independent alternating timing record and the new timing experiment use explicitly counted pulse rows.

The new experiment times 12 receivers on the same RTX 5060 Ti or, for the classical receivers, the recorded CPU. The Hybrid batch medians for 1, 8 and 64 pulses are 27.87, 29.67 and 44.87 ms. The 64-pulse allocated-tensor peak is 721.4 MiB. The separate alternating five-round timing record gives an eight-pulse latency of 28.47 ms. Its acquisition budget is 0.24 ms. The current implementation serves offline analysis and post-processing.

The supplement distinguishes neural multiply-accumulate counts, analytic counts for FFTs and non-network operations, device-level module timings and end-to-end latency. Separate-device solver speedups remain labeled with their device and measurement context.

## Document and numerical checks

Chinese and English full versions each have 41 pages, 41 sequential tables, 34 preserved display equations and seven figures. Chinese and English selected-result versions each have 10 pages. The selected versions explicitly retain the full-version table, figure and equation numbering for cross-reference. Bookmark destinations, figure assets and local links resolve. Compilation has no missing-glyph, unresolved-reference or overfull-box diagnostics. Every PDF has vector figures.

The 108 bundled source assets match the archived index. Scene-level metrics have SHA-256 `c91190894268ac31f31b6b29d902196c1109ec3ba8cd9358f20c14d0b8861eba`. Newly computed error tails sum to the corresponding mean absolute range errors at integer tolerances. Offline prose inspection found zero suspicious characters after protecting mathematics, values, citations, code and paths.

Reaggregated historical files show small numerical differences. The largest peak-audit difference is `7.164984932445106e-08`. The largest grid SJRIF difference is `0.0004177640321074705` dB for GMM-OMP. Hybrid grid target-damage differences reach `7.675003637776234e-06`. Each comparison retains its original source and precision, and the provenance file records these discrepancies.

The reference check covers transcription, numbering and use against the manuscript's 24-entry bibliography. The supplement uses 15 of those entries. This revision's bibliographic audit has that scope. Expanded waveform families, multiple independent jammer sources, INT8 deployment and controlled target-separation experiments remain outside the completed measurements.

The source synchronization includes the analysis, inference and MATLAB programs and this verification summary. The manuscript, author package, model weights, raw arrays and full logs stay in the author's local archive.
