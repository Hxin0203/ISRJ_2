# ReCoVP-Hybrid supplementary analysis

The package uses seed 97 at epoch 512 as the primary model. Its checkpoint SHA-256 is `432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed`. The supervision comparisons use seeds 17, 41, and 97 at epoch 256. Architecture comparisons use the same three seeds at epoch 512.

## Recomputing the aggregates

Run the following commands from the repository root. Set `bundle` to the author's local delivery folder containing `data/source/`. The analysis uses NumPy, pandas and SciPy. The plot export uses MATLAB R2021a.

```powershell
python -B manuscript/supplement_1223/derive.py $bundle
```

```matlab
addpath('manuscript/supplement_1223')
render_supplement(bundle)
```

For an author-side audit, the two locally archived collections below provide the individual evaluation shards and the corresponding receipts.

```powershell
python -B manuscript/supplement_1223/check_scores.py `
  outputs/rev_supp_local_20261207/WP12A_hybrid_8seed_eval `
  "$bundle/data/derived/S3_pure_noise.csv" `
  --comparison-archive outputs/rev_supp_local_20261207/WP01_roc_contrast
```

## Verification results

- The five primary methods cover 725 method-condition pairs. Counting strict wins against the strongest alternative in each of 145 cells gives 140 for waveform error, 132 for target damage, and 106 for SJRIF. Each cell reuses 256 physical scenes.
- The four control series contain 19, 24, 17 and 30 verified evaluations. Repeated reference endpoints retain their series identifiers. The supervision analysis uses the registered supervision series for PlainUNet and the modern-baseline series for MREDNet.
- The evaluation audit compared 13 aggregate archives with 1,664 checksummed shards. The input order, physical parent IDs, component measures, and per-record damage identity were checked. Each archive contains 2,048 physical scenes with three mechanism variants. `e0_modification` in this archive measures the pure-noise input only.
- The supplement export passed numeric checks against 90 entries in the five manuscript tables and 53 results in the surrounding text. The common points of the waveform and detection slices agreed with the registered grid in all 70 and 170 comparisons, respectively.
- The six MATLAB plots have vector PDF versions and 600 dpi PNG versions. Recomputing from the distributed source tables reproduced all 36 numerical arrays in the plotting file, including the missing independent-noise arm for MREDNet.

The manuscript, simulation inputs, model weights, evaluation archives and numerical delivery package are retained in the author's local workspace.

## MREDNet implementation in Section S2.5

Table S4a uses **MREDNet-1D** for the `MultiResidualED` class registered as `mred_receiver` in `tools/rev_supp_20261207/wave2a_models.py`. The archived tables and the legend in Fig. S4 abbreviate this name to `MREDNet`.

Wang et al. (Signal Processing 217, 109329, DOI `10.1016/j.sigpro.2023.109329`, Sections 3.2–3.3, Table 1, Fig. 8 and Eqs. 14–20) describe joint processing of 64 pulses with 800 samples per pulse in the illustrated configuration. The model uses 2D convolutions, channel-wise min–max scaling, a transposed convolution decoder and a clean LFM waveform target with an RMSE loss.

The local receiver processes each of eight pulses separately. It scales the two I/Q channels by a common RMS, applies a 1D encoder with widths 24, 40 and 56, three residual convolutions and a decoder with linear interpolation and additive skip connections. Its 18 trainable tensors contain 60,962 real parameters. The receiver subtracts the predicted correction from each 1,800-sample observation before coherent processing. Both training arms use waveform, pulse-compression and target-increment losses with weights 1, 0.1 and 1.

The 870 equally weighted mechanism summaries cover 145 conditions, two supervision targets and three seeds (17, 41 and 97) at epoch 256. Recomputing from `controls13/WAVE2A_MAIN145_BY_SEED.csv` gives mean target-increment damage of 0.3128 with clean targets and 0.1988 with shared-noise targets. The shared-noise run for seed 97 gives 0.2052. The within-architecture comparison measures the effect of the reference on this adapted receiver. The original multi-pulse network would require a separate evaluation.
