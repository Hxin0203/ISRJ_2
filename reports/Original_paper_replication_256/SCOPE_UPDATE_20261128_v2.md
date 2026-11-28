# 对比模型稀疏条件再确认与旧任务封存回执

生效时间为 2026-11-28 16:13 UTC。本文承接 `SCOPE_UPDATE_20261128.md`，记录用户对对比实验范围的最终收窄。

## 执行口径

- 只有 ReCoVP-Hybrid 的 seed67 保留原论文式高密度检测网格。该网格作为主模型检测图单独运行。
- Max-TF、GMM-OMP、CVED-Net、U-Net 和 U-Net-tail 的检测、Pd、Hits、FA、SJRIF、E_U、D_S/e_S、E_0、切片宽度和其他方法比较指标，统一使用稀疏条件。
- SNR 取 `-30..20 dB` 每 2 dB 一点与 `-20..10 dB` 每 5 dB 一点的并集，共 29 个唯一点。JSR 取 `0, 10, 20, 30, 35 dB`，每个比较模型共 145 个条件格。重复的 -20、-10、0 和 10 dB 只保留一次。
- GMM-OMP 仅参加共同评价，不进行检测高密度网格、模型消融或其他超出该条件集的扩展。
- Hybrid17 旧的比较注册属于历史配对任务，不再作为当前任务派发。Hybrid 自身的已授权模块消融与三项留一机制训练继续执行。
- CVED-Net 直接复用封存 epoch320 权重。CVED-Net 重训、Hybrid 其他四个 seed 网格、512 epoch 续训和范围外扩展继续等待用户明确通知。

## 封存处理

本次现场核对服务器 `outputs/submission_critical_20261128/QUEUE_STATUS.json` 中的旧登记。`classical_main`、`grid_GMM-OMP_*`、`grid_Max-TF_*`、`widths_GMM-OMP_*` 和 `widths_Max-TF_*` 已从当前派发范围封存。原队列快照及日志保存在服务器 `outputs/submission_critical_20261128/archive/scope_update_20261128T171911Z/`，队列SHA-256为 `fa9bb4c1f4cdce73009feda464a33978d4db1c8a9b9644b5ed87d58becff764b`。新版队列的封存计数和当前流水线状态见 `evidence/outputs/Original_paper_replication_256/SUBMISSION_CRITICAL_CONTROLLER_RECOVERY_20261128T174303Z.json`。归档原始输出和日志不再作为当前稀疏范围的完成证据。

## 流水线更新

持久控制器 `tools/submission_critical_pipeline.py` 已移除 Hybrid17 的主表和切片派发，只保留 Hybrid67、封存 CVED-Net、Max-TF、GMM-OMP、U-Net、U-Net-tail 的稀疏比较任务，以及已授权的 Hybrid 消融和留一机制训练。控制器启动时继续把队列中不属于当前任务注册的旧记录标记为 `ARCHIVED_USER_SCOPE`，不重复派发。每个新的 GPU 任务仍需重新读取两卡利用率和物理内存，按 GPU 利用率低于 85%、物理内存低于 90% 准入。
