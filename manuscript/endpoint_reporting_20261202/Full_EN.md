# Detection and observed frame false alarms after waveform restoration: a matched-scenario comparison of six methods

## Abstract

Mean restoration error and detector decisions describe different properties of a recovered waveform. We compared six frozen method endpoints on shared simulated scenes and measured detection, false alarms on target-absent frames, and waveform fidelity. ReCoVP-Hybrid and U-Net achieved similar aggregate detection rates at a fixed nominal threshold, while fewer background frames triggered false alarms with ReCoVP-Hybrid. Calibrating thresholds separately changed the ordering of observed false-alarm rates among the three principal learned endpoints. Detection comparisons therefore depend on the operating points realized on the evaluation scenes.

## Study design

The main comparison crossed 29 signal-to-noise ratios with five jammer-to-signal ratios and evaluated three interference mechanisms. Each cell reused the same 256 physical parent scenes. Cell means received equal weight across conditions and mechanisms. Detection was measured on target-present observations and frame false alarms on target-absent interfered frames. Repeated conditions expanded coverage while the physical sample size remained 256.

SJRIF denotes the improvement in signal-to-jammer ratio in decibels. The three error measures quantify recovery error on target-present inputs, damage to the target increment, and preservation error on interference-free inputs, respectively. Lower values indicate better fidelity.

## Results

Table 1. Aggregate means for six endpoints at the fixed nominal threshold.

| Method | Pd (%) | Frame FA (%) | SJRIF (dB) | $E_U$ | $D_S$ | $E_0$ |
|---|---:|---:|---:|---:|---:|
| ReCoVP-Hybrid | 88.12 | 7.56 | 6.54 | 0.1331 | 0.0676 | 0.0137 |
| U-Net | 87.84 | 13.79 | 6.25 | 0.1685 | 0.0870 | 0.0447 |
| U-Net-tail | 87.84 | 12.77 | 6.30 | 0.1677 | 0.0886 | 0.0445 |
| Max-TF | 83.80 | 52.61 | 3.64 | 2.0690 | 8.9567 | 0.1699 |
| GMM-OMP | 65.91 | 99.77 | -2.10 | 2.0662 | 5.9771 | 0.9702 |
| CVED-Net | 66.19 | 82.23 | 1.63 | 2.0789 | 0.6248 | 0.7910 |

At the fixed nominal threshold, aggregate detection differed by only 0.28 percentage points between Hybrid and ordinary U-Net. The larger difference concerned target-absent frames, with false alarms on 13.79% for U-Net and 7.56% for Hybrid. Hybrid also had lower aggregate target-increment damage. The direction reversed in the ordinary signal-to-noise group, where damage was 0.0450 for Hybrid and 0.0369 for U-Net.

![Operating points](operating_points.png)

Figure 1. Observed operating points on shared scenes under two threshold protocols. Circles show detection and open squares show frame false alarms. Both panels use the same percentage scale.

With thresholds calibrated separately to a 5% frame false-alarm target, evaluation detection rates were 88.11%, 84.79%, and 84.98% for Hybrid, U-Net, and U-Net-tail. Their observed frame false-alarm rates were 7.54%, 5.07%, and 4.52%, respectively. Hybrid detected more targets at a higher realized false-alarm rate. These three points alone do not determine the detection difference at equal observed false-alarm rates.

### Training duration and evaluation coverage

The paired snapshot at 19:23 PST on 2 December included seven seeds with epoch-256 and epoch-384 results. Mean recovery error fell from 0.042746 to 0.042657 and decreased slightly for every seed. Detection changed from 87.6302% to 87.6488%, with one additional detection for seed 97. Frame false alarms remained at 5.8036%. Among the six seeds with all three endpoints in that snapshot, mean recovery error relative to epoch 256 decreased by 0.000087 and 0.000153 at epochs 384 and 512. The two comparisons cover different seed sets. The development set contained 243 ordinary-SNR and 13 positive-SNR parent scenes and no extreme-SNR scenes.

## Discussion and conclusion

The cross-method table uses one endpoint per method. Hybrid uses seed 67 and the two U-Net models use seed 17, all at epoch 256. CVED-Net uses historical weights trained for 320 epochs on the first study’s data. These observations describe the evaluated endpoints. They do not estimate between-seed variance or isolate architecture effects.

For the endpoints examined, the clearest fixed-threshold advantage of Hybrid was a lower frequency of false alarms on background frames. After independent calibration, operating-point shifts were large enough to change the false-alarm ranking. Each reported detection rate should therefore be accompanied by the frame false-alarm rate measured on the same evaluation scenes.
