# ISRJ_2: target-response-constrained restoration

**当前论文主模型：[ReCoVP-Hybrid，seed 97，第 512 轮](manuscript/mainline97_512/README.md)。** 2026-12-03 全量复跑已结项：[实验报告](reports/mainline97_replay_20261203/CLOSEOUT.md) · [完成清单](reports/mainline97_replay_20261203/STATUS.md)。

<!-- HYBRID_5SEED_RESULTS_START -->
## 实验结果与文件存放说明（固定入口）

请阅读根目录固定说明报告：[实验结果与文件存放说明.md](handoff/实验结果与文件存放说明.md)。其中列出项目与交接备份的完整路径、报告与图表用途、五种子结论及未完成项。

以后每次实验或交接内容变更，直接更新这份固定说明报告及项目镜像；本 README 保留入口，不另建新的根目录说明报告。
<!-- HYBRID_5SEED_RESULTS_END -->


This repository contains the controlled source and evidence snapshot for the second ISRJ paper. The active server-only U-Net comparison and four ablations are specified in [PAPER2_UNET_ABLATION_PLAN_20261115.md](PAPER2_UNET_ABLATION_PLAN_20261115.md). Read [PAPER2_PROGRESS_CHECK_20261115.md](PAPER2_PROGRESS_CHECK_20261115.md) for the completed original training and TEST audit, and [PAPER2_RSDR_UNIFIED_COMPARISON_20261115.md](PAPER2_RSDR_UNIFIED_COMPARISON_20261115.md) for the additive comparison with the first-paper RSDR-Net. [ISRJ_2_CURRENT_STATE_REPORT_20261113.md](ISRJ_2_CURRENT_STATE_REPORT_20261113.md) preserves the earlier project history, model structure and mathematical formulation. Results concern the stated simulation distributions; novelty and field performance remain unestablished.

The 1103-aligned execution is documented in [PAPER2_1103_PROGRESS_20261114.md](PAPER2_1103_PROGRESS_20261114.md) and [PAPER2_1103_NEAR_TERM_PLAN_20261114.md](PAPER2_1103_NEAR_TERM_PLAN_20261114.md). The independent original TEST completed with the frozen seed-29/epoch-128 checkpoint: 2,237 method-condition receipts and 103,826 audited parent blocks. The additive RSDR-Net comparison has its own 564-condition freeze and completion receipts under `evidence/outputs/RSDR_UNIFIED_20261115/`; read its current report for audited coverage. Both models use the same second-paper TEST parents, pulse compression, Doppler processing and CFAR. This is one frozen seed per model with different training budgets; Pd must be interpreted alongside empirical false alarms. MCA-ADMM-Net and FNet remain paused. The user authorized the new U-Net comparison and structural/loss ablations on 2026-11-15.

The follow-up specified in [PAPER2_256_EPOCH_8_SEED_PLAN_20261114.md](PAPER2_256_EPOCH_8_SEED_PLAN_20261114.md) has completed: seeds 17, 29, 41, 53, 67, 79, 97 and 109 all reached epoch 256, with 64 immutable 32-epoch milestones, 64 DEV evaluations and 2,048 epoch metric rows. Earlier checkpoints and recovery archives are retained. Convergence data and figures are under `evidence/outputs/CONVERGENCE_256_8SEED_20261114/` and `evidence/outputs/PROGRESS_CHECK_20261115/`. These expanded-model results are DEV evidence; they do not replace the frozen epoch-128 TEST or justify TEST-based model reselection.

`PAPER2_EXPERIMENT_ROADMAP_20261114.md` records the earlier broader roadmap. The active addition uses seeds 17, 29 and 41, each trained for 256 epochs, for an ordinary U-Net and four interventions: no dechirp, no RMS, no pulse-compression loss, and no target-damage loss. The U-Net has exactly 59,714 active parameters, matching the full model's active graph. The full model also registers 53,042 unused parameters, which are excluded from capacity matching. Original full epoch-256 checkpoints are reused. Every new epoch retains a complete recovery checkpoint; every 32 epochs retains a milestone and DEV evaluation. Fresh independent confirmation follows all 15 training runs.

Read PAPER2_GO_NO_GO.md and PAPER2_PILOT_RESULTS.md for the initial pilot, and PAPER2_DEV_CONFIRMATION.md for its subsequent failed frozen confirmation. FAMILY_STUDY_CONTRACT.md and FAMILY_STUDY_FREEZE.json define the separate target-family experiment; its completed development results are in PAPER2_FAMILY_RESULTS.md and evidence/family/RESULTS.json. PAPER2_NEAREST_WORK_COMPARISON.md records literature access limits.

All long training runs only on server B (`rsdr-b`, `DESKTOP-RFFERM3`) in `D:/code/Xin/ISRJ_222`, on physical GPU 1. Python and PowerShell entry points reject local training. From this local workspace, inspect and retrieve server evidence with:

```powershell
python -m tools.deploy_unet_ablation status
python -m tools.update_unet_ablation_handoff
```

The queue is already running under a hidden launcher independent of SSH lifetime. Do not redeploy or prepare over its frozen sources. `PAUSE` and `STOP` files in the server run directory act at saved boundaries; no historical checkpoint is discarded. Local CPU engineering regression checks are available with:

```powershell
python -m pytest tests/test_unet_ablation.py tests/test_train_1103.py tests/test_evaluation_1103_v4.py tests/test_long_pipeline.py -q
```

The first pilot and its confirmation are complete and immutable. Do not rerun their evaluators to replace the updated go/no-go decision. Historical family-study commands and sources are retained as evidence; they are not the active training queue. Completed family results are preserved rather than automatically reselected.

Observed-only waveform restoration is available through `python -m tools.restore_waveform --help`. It accepts complex observations and a fixed checkpoint/global gain; it never accepts true target/jammer components. Do not describe these development weights as a validated production or field model.

The engineering command freezes training length from measured cost. Completed runs are preserved and source/config/checkpoint hashes must match. A partial scientific run deliberately requires investigation before restart. The evaluation wrapper checks supplemental dataset bindings, all six run identities, identical per-seed initialization and minibatches, then performs DEV-only analysis. Do not bypass it by calling paper2.evaluate directly.

Historical local data, weights and raw outputs stay in ignored data/ and outputs/. New training data, weights, raw arrays and full logs stay in the dedicated server project; only lightweight JSON evidence is fetched. Only screened source, contracts and small derived evidence belong in Git. No old held-out Gate arrays are read. The original pipeline and RSDR comparison are complete; current training progress is tracked in `handoff/RUNNING_EXPERIMENTS.json` and `evidence/outputs/unet_ablation_3seed_256_20261115/SERVER_STATUS.json`. Known waveforms and all old source snapshots have origin hashes in SOURCE_MANIFEST.json. Push this work only to the dedicated `paper2` remote (`Hxin0203/ISRJ_2`).

The user explicitly suspended codex-with-chatgpt for this task; Codex performs and labels its own checks. No historical ChatGPT review or PASS is fabricated.
