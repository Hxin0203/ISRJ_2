# WP-13 receiver baseline source and formula audit

The identifiers below name local budget-matched receiver adaptations. They use the frozen 512-parent training data and the same downstream receiver evaluation. Author checkpoints and published headline performance are additional sources of evidence outside this comparison.

## CV-FISTA-Net-inspired matched receiver

The bibliographic record and available abstract establish a complex-valued CNN in place of the shrinkage operator and a residual learning path. The available record did not establish enough implementation details to claim an exact reproduction of the authors' network. [IEEE publication](https://doi.org/10.1109/TAES.2025.3646182) · [Indexed abstract](https://admin.eurekamag.com/research/102/973/102973495.php)

The local variant has learned complex analysis and synthesis operators `A` and `D`, two shared complex residual proximal blocks `P`, and a trainable bounded scalar step per layer. It computes `z_next = P(u - step * A(D(u) - y))`. The extrapolation uses `t_next = (1 + sqrt(1 + 4 * t²)) / 2` and `u_next = z_next + (t - 1) / t_next * (z_next - z)`. The analysis operator is learned independently of the synthesis operator. The update is a learned FISTA-style iteration, so the comparison does not establish classical FISTA convergence. Step counts 4, 8 and 12 use independently trained frozen endpoints for seed 17.

## MREDNet-inspired receiver

The paper and the author's locally available reference describe a multi-residual, symmetric encoder-decoder processing a two-dimensional multi-pulse input. Its published layer table starts with a 64-pulse input and uses transposed convolutions in the decoder. [Signal Processing publication](https://www.sciencedirect.com/science/article/pii/S0165168423004036)

The local adaptation uses a pulse-wise real I/Q encoder, strided downsampling, three residual bottleneck blocks and interpolating decoder stages with additive skips. It predicts an I/Q correction on the common receive grid. The clean and same-noise reference arms share the architecture and optimizer. This comparison estimates performance within the local pulse-wise protocol.

## CV-Attn-UNet

The cited AGCT uses a complex-valued encoder, mask estimator and decoder, with input stacking across pulses. [Remote Sensing publication](https://www.mdpi.com/2072-4292/16/11/1989)

The local variant uses bias-free complex convolutions, within-pulse pooled tokens and `softmax(Re(Q Kᴴ) / sqrt(d)) V`. It projects attention back into the original resolution and adds it to the encoder skip. A residual complex decoder predicts the waveform correction. The local architecture uses a single attention interaction and omits the original cross-pulse mask estimator.

## Classical controls

The local verification authenticates the archived DEV-only grid before recomputing the original default and any distinct archived finalist on DEV256. Selection uses the existing registered rule. A method that fails the DEV constraint retains its historical default and carries the failed-constraint indicator into its summary. Oracle BCS takes the exact frozen non-interference support. Its comparison is an upper-information reference with side information unavailable to blind methods. Existing classical receiver latency is reported on the local CPU. The four downstream CFAR detectors use the common local evaluation implementation.
