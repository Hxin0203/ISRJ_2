## 2026-12-03 第二篇论文主模型：ReCoVP-Hybrid seed 97／512 轮

- 用户指定唯一主端点为 `recovp_hybrid_512_seed97/seed_97/epoch_512.pt`，SHA-256 为 `432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed`。新论文主模型身份以 `manuscript/PRIMARY_ENDPOINT.json` 为准。原 seed 67／256 为历史对照，256 版投稿稿原样封存。
- 本次授权是在服务器 B 上以已冻结权重重跑此前 seed 67／256 的评价，不重训主模型。新产物一律写入 `outputs/mainline_seed97_epoch512_20261203/`。同名根目录下已部署 core、archive、publication 持久队列；重连时先查对应 `QUEUE_STATUS.json`、分块和完成回执，勿重复启动。旧 seed 17／256 的配对重训练消融、留一和图约束筛查保留其原始身份；多 seed 均值不替换成单 seed 结果。
- 主线图表必须从本次完成回执绑定的文件生成，独立 2,048 评价与 145 格／150 格网格区分，校准目标与实际帧虚警并列。附加同卡耗时标注为服务器 B 实测，不能沿用工作站 RTX 4060 的旧耗时当作新测值。

## 2026-12-02 seed 97 单次改绑

- 用户明确允许仅将待恢复的 seed 97 改绑物理 GPU 1，自已验证的第 279 轮检查点继续至 512 轮。其他运行中的任务沿用各自设备。
- 原 CONFIG 与检查点身份保留。实际设备以服务器 `outputs/recovp_hybrid_512_seed97/GPU_REBIND_20261202.json` 为准。调度与恢复均校验该回执。部署和恢复证据见 `reports/Hybrid_seed97_gpu1_rebind_20261202.md`。

## 2026-12-01 512完成后选一个稳健seed复测

- 用户明确授权：八seed完成512轮后选择稳定且相对优秀的一个seed，复跑既有实验。新后继控制器为 `tools/run_hybrid512_selected_suite.py`，启动器为 `tools/start_hybrid512_selected_suite.ps1`，目录 `outputs/hybrid512_selected_suite_20261201/`；不要重复启动。
- 等全部八seed512及固定DEV评价完成后，按预冻结六指标、六机制/SNR组的综合名次和最差组bootstrap稳健准则选一个seed，固定SELECTION.json。不得依据后续测试改选。规则和范围见 `reports/Hybrid512_selection_and_retest_20261201.md`。
- 新授权只新增所选512端点的校准、主表、150格检测、专题和宽度复测；复用原对照结果，256配对消融仍单独保留。其他seed重复网格、CVED-Net重训及512消融重训不因此恢复。原投稿核心就绪任务优先，资源与GPU恢复身份规则不变。

## 2026-12-01 用户明确要求接续512轮训练

- 12月1日17:45 PST复查：seed29/53已完成512轮并核验全部257个续训恢复点及里程碑。已部署独立后继评价队列 `tools/run_hybrid_endpoint_dev512.py`（启动器 `tools/start_hybrid_endpoint_dev512.ps1`），在原八seed的512端点完成后自动配对评价256/512固定DEV256，目录 `outputs/hybrid_endpoint_dev512_20261202/`。复用现有CFAR并报告实际Pfa，不称等实际虚警或独立确认；不扩展重复检测网格。不得重复启动此队列。记录见 `reports/Hybrid_progress_20261201_1745PST.md`。
- 用户本次明确要求检查512轮续训并在中断时接续，覆盖下方历史暂停要求。沿用八个既有seed及原检查点、优化器/RNG、学习率2e-6和冻结GPU身份，不扩展训练范围。
- 使用现有 `tools/run_recovp_hybrid_continue512_after_submission.py` 协调器及 `tools/run_recovp_hybrid_continue512_memory_aware.py`，不得重复启动控制器。授权收据为 `evidence/outputs/recovp_hybrid_continue512_after_submission_20261130/USER_RESUME_20261201.json`（服务器）。
- 已派发的投稿核心任务继续运行；有依赖已满足但尚未运行的核心GPU任务时，暂缓新增512 worker，优先让主流水线派发。仅等待未完成依赖的评价不再阻塞所有续训。每次新派发仍须GPU利用率<85%、物理内存占用<90%，允许共享，保留已冻结设备。
- 11月28日暂停前续训已保存326/355/325/326/280/280/279/256轮（seed17/29/41/53/67/79/97/109）；这是历史状态，实际进展以新回执为准。不要将历史训练STATUS中的RUNNING当作存活证据。
- 本轮记录见 `reports/Hybrid_resume512_20261201.md` 和 `evidence/outputs/resume512_20261201/`。原epoch256及逐轮归档保留；seed109原preflight缺失的历史追溯限制保留。CVED-Net重训等其他范围不因本次授权恢复。

## 2026-11-28 近期投稿核心实验优先级

- 每次ISRJ_2实验先读 `C:/Users/admin/.codex/memories/extensions/ad_hoc/notes/2026-11-28T13-49-02Z-isrj2-submission-critical-priority.md`。该记录包含用户最新单seed检测网格、CVED-Net重训等待明确通知、Hybrid其他四seed暂缓、传统方法仅核心评价，以及Hybrid必要消融和留一机制实验要求。它优先于下方早期全量扩展安排。

- 当前执行入口为 `reports/Original_paper_replication_256/SUBMISSION_CRITICAL_PLAN_20261128.md` 和 `tools/submission_critical_pipeline.py`。主检测seed67，配对消融seed17。其余四seed重复网格与CVED-Net重训为 `WAITING_USER_MESSAGE`，即使有空闲算力也等待用户明确通知。当前7项Hybrid消融和3项留一机制训练已经获准执行，512续训暂停。

# ISRJ_2 workspace rules

## 2026-11-28 user override for server experiments and unattended pipelines

- Before every experiment, read the user-level AGENTS.md and `C:/Users/admin/.codex/memories/SERVER_EXPERIMENT_RULES.md`. This rule supersedes historical single-GPU, exclusive-use, task-lock and resource-admission restrictions below.
- Run experiments on server B through `ssh rsdr-b`, using `D:/code/Xin/ISRJ_222` for this project. Both physical GPUs may run experiments concurrently, including multiple experiments on each GPU.
- Before each new dispatch, query both GPU utilization values and server physical RAM usage. Dispatch a ready task when the selected GPU utilization is strictly below 85 percent and server physical RAM usage is strictly below 90 percent. Compute RAM usage as `(total - available) / total * 100`. Recheck resources before each subsequent dispatch.
- Do not add task locks, GPU exclusivity, per-GPU single-task limits, reserved devices or extra admission thresholds. Use separate output directories and task identities. Preserve active runs' frozen device and recovery identities.
- For multiple tasks, use a persistent server-side pipeline that survives SSH disconnection, terminal closure and the Codex chat ending. Automatically dispatch ready tasks by dependencies, priority and current resources. Persist queue state, process identities, checkpoints, failures and completion receipts. Verify completion and proceed to subsequent tasks without routine user intervention. Reconcile existing processes and outputs before recovery to avoid duplicate dispatch.
- When resources are above the limits, retain the queue and automatically recheck. Record recoverable failures and resume from verified checkpoints while independent ready work continues. Normal execution must advance the full queue unattended.
- Current user authorization controls experiment scope, pauses and priorities. Carry this rule into task handoffs and periodic reviews.

- 2026-11-26 user pause: ReCoVP-Hybrid seeds 79, 97, and 109 are deferred until the user explicitly requests continuation. Seed 79 is saved through epoch 75 and seed 97 through epoch 139; seed 109 has not started. All three queue controllers and the waiting launchers were stopped. Do not restart the 8-seed/split/recovery pipelines or these seeds merely because a GPU becomes available. Preserve the original run folders and the verified server backup `D:/code/Xin/ISRJ_222/backups/recovp_hybrid_user_pause_20261127/`. Before an explicitly authorized resume, validate source/data/config/preflight/checkpoint SHA, optimizer/RNG recovery, and the frozen GPU binding; do not blindly rerun a wrapper that rewrites preflight/config. See `handoff/Hybrid_pause_20261127/PAUSE_REPORT.md` and `evidence/outputs/recovp_hybrid_user_pause_20261127/`.

- Long training for this project must run on server B (`ssh rsdr-b`), never on this local workstation. The U-Net/ablation study uses the separate server directory `D:/code/Xin/ISRJ_222` and physical GPU 1. Its Python entry points and PowerShell launcher enforce the host, path and device. Do not bypass these checks or silently fall back to local execution.
- 2026-11-25 user override for GPU scheduling (latest clarification): autonomously consider both physical GPUs; do not reserve one GPU, require exclusive device use, or force the next task onto GPU 0. Before each new training dispatch, select a GPU whose utilization is below 85%; if one GPU is at or above 85%, use another below 85%, and wait only when neither qualifies. Concurrent experiments on one GPU are allowed; do not impose extra memory/CPU/idle-only admission thresholds. Never stop unrelated jobs or migrate an active run mid-run. Let the active ReCoVP-Hybrid seed-17 GPU-1 run finish. Preserve host/root/device UUID and source/data/checkpoint bindings for each run; implement flexible placement for new dispatches without rewriting a running experiment's frozen sources. This overrides historical single-GPU scheduling assumptions. This scheduling preference does not authorize extra seeds or expanded experiment scope; seed 17 still proceeds to fixed DEV evaluation and the task-book review point.
- On 2026-11-17 the user additionally authorized parallel independent experiments on otherwise idle server GPUs. The independent normalization screen has its own server/root/physical-GPU-0 and UUID guard in `tools/unet_norm_screen/`; the frozen GPU-1 guards and running experiment sources remain unchanged. Check resource admission, preserve unrelated jobs, and keep factors separate until screening finishes. This authorization supersedes historical handoff instructions requiring every independent factor to wait for the tail-loss screen.
- All second-paper assets remain in this workspace or its dedicated server counterpart. First-paper directories and existing frozen sources/checkpoints are read-only. Do not modify or stop unrelated server jobs.
- Only push the `paper2` remote (`Hxin0203/ISRJ_2`); `origin` belongs to the first paper. Stage exact paths. Do not upload training data, weights, raw arrays, caches, credentials or full logs.
- The user authorized U-Net comparison and structural/loss ablations on 2026-11-15. This supersedes older handoff statements prohibiting ablations. Do not start MCA-ADMM or FNet work. ChatGPT collaboration remains disabled; do not use `codex-with-chatgpt` or equivalent alternate collaboration flows.
- Preserve every completed epoch recovery point and every 32-epoch milestone, including prior models. Validate source, data and checkpoint SHA before resume or evaluation. Report saved epochs and dated status snapshots, not just process existence.
- Apply the user's `clean-user-facing-text` preference when writing scientific reports: offline audit, backup and SHA, protected formulas/values/paths, no indiscriminate whole-document rewrite or claims of authorship detection evasion.
- Mandatory GitHub sync after each completed task: commit and push the task's key, reviewable source/report/evidence summaries to the `paper2` remote (`Hxin0203/ISRJ_2`), then verify and record the remote commit SHA. Stage exact paths only; never upload training datasets, weights/checkpoints, raw arrays, caches, credentials, or full logs. If a task has no new durable content, state that explicitly instead of creating a meaningless commit. Never push this workspace to `origin`.


## 2026-11-27 fixed condition benchmark and reporting

- User requires future results to be reported separately for extreme SNR `-30 <= SNR < -20 dB` and ordinary SNR `-20 <= SNR <= 0 dB`. Put the shared -20 dB endpoint in the ordinary group. Also give per-SNR/per-JSR results and the individual training seeds alongside their mean and dispersion.
- Select subsequent characterization experiments from `data/hybrid_condition_master_20261127/` using its saved components, registered amplitude transforms, parent IDs and structural labels. Record the exact subset, source/checkpoint/data SHA and threshold policy before evaluation. Register any added coverage as a new dataset version. Keep final independent confirmation separate.
- Repeated SNR/JSR conditions, jammer variants and pulses share physical parents. Resample physical parent IDs jointly for uncertainty, and report physical sample size separately from the logical condition count.
- User explicitly requested continuation of seeds 79/97/109 after the historical pause. Their authorized resume pipeline is active. Preserve its recovery identity and current GPU bindings. The earlier pause paragraph documents historical state.

## 2026-11-27 user-authorized Hybrid continuation to epoch 512

- After all eight existing Hybrid seeds (17, 29, 41, 53, 67, 79, 97, 109) finish epoch 256, continue each seed through epoch 512. The successor controller is `tools/run_recovp_hybrid_continue512.py`, launched on server B with `tools/start_recovp_hybrid_continue512.ps1`.
- Preserve each original `outputs/recovp_hybrid_seed{seed}/` directory and its epoch 0..256 recovery history. Separately copy the complete epoch-256 endpoint, optimizer/RNG state, config, preflight and frozen sources to `backups/recovp_hybrid_256_before512_20261127/seed_{seed}/`, with SHA manifests.
- Write continuation runs to `outputs/recovp_hybrid_512_seed{seed}/` and their evidence to the matching evidence directory. Restore the full parent state and start at epoch 257. Preserve every continuation epoch and every 32-epoch milestone through 512.
- The continuation uses the original architecture, objective, training data and Adam state, with constant learning rate `2e-6` after epoch 256. This is a separately recorded extension schedule. Both GPUs remain eligible under the existing below-85-percent utilization policy. A continuation's first dispatch freezes its physical GPU UUID for recovery.
- The user will select among the retained models. Keep the 256-epoch results and the 512-epoch continuation identities explicit in subsequent comparisons.

## 2026-11-27 user priority for original-paper replication at epoch 256

- The latest user request prioritizes `reports/Original_paper_replication_256/MASTER_PLAN.md`, its `TASKS.json`, and `STATUS.md`. Review this plan every two hours and advance its six experiment groups using server-B evidence and verified completion receipts.
- The 512-epoch controller and its workers were paused at UTC 2026-11-28 07:51. Saved epochs for seeds 17/29/41/53/67/79/97/109 are 326/355/325/326/280/280/279/256. The full recovery audit and priority-pause receipt are under `evidence/outputs/recovp_hybrid_continue512_20261127/`. Recovery backups are under `backups/recovp_hybrid_512_priority_pause_20261128T075130Z/` on server B.
- Pending executable GPU tasks from the new plan take priority. Resume 512 only when those priority tasks have received resources and spare capacity remains, preserving each continuation's existing identity, GPU UUID, optimizer and complete RNG state after SHA validation.
- Select five Hybrid seeds from all eight epoch-256 endpoints using the predeclared uniform DEV ranking in the plan. Evaluate the three jammer mechanisms, four comparison methods, original figure protocols, expanded slice-width/JSR conditions, four original-paper topics and module/loss/U-Net/U-Net-tail ablations. Register extensions and save experimental arrays and figure sources according to the plan.
- The existing sealed CVED-Net checkpoint was trained on first-paper data through epoch 320. Its historical reference identity must be recorded. The current comparison reuses this sealed checkpoint and discloses its training-data, single-seed and epoch320 identity. The same-data three-seed epoch256 retraining was an additional design choice in the prior plan and is supplementary under MASTER_PLAN v1.3.
- Keep seed109's missing original preflight artifact and exact-hash recovery bridge disclosed. The prior continuation authorization remains available under the new priority ordering.
