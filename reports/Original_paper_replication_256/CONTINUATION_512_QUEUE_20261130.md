# ReCoVP-Hybrid 512 epoch续训流水线

记录时间为2026年11月30日06时56分PST。用户授权将已有8个ReCoVP-Hybrid训练seed从各自已保存进度继续训练到epoch512。

## 保留与恢复

256 epoch模型、逐轮恢复点、里程碑、训练配置及父端点归档保存在`backups/recovp_hybrid_256_before512_20261127/seed_{seed}/`。续训只写入`outputs/recovp_hybrid_512_seed{seed}/`和对应的`evidence/outputs/`目录。续训工作进程载入父模型、Adam状态和完整RNG状态，并从已核验的最新512续训checkpoint继续。

派发前的服务器检查已核对8份父端点归档清单。seed17、29、41、53、67、79、97的最新续训epoch分别为326、355、325、326、280、280、279。每个最新checkpoint SHA均匹配同名回执。seed109当前没有续训epoch，使用已保存的epoch256父端点开始。

| GPU | seed | 冻结GPU UUID |
| --- | --- | --- |
| GPU0 | 17、41、79、97 | `GPU-f12e73b1-3bed-5a1e-bcb0-f9726dd1621d` |
| GPU1 | 29、53、67、109 | `GPU-bb60dd3a-738e-2398-908f-7f77ac05549b` |

seed109此前只有父状态恢复校验，没有512续训配置。协调器会在屏障放行后核对已保存父审计和归档清单，再为seed109生成GPU1续训配置。训练工作进程仍会重新执行完整父检查、checkpoint校验和GPU/物理内存准入。

## 启动屏障

独立的服务器协调器由`tools/start_recovp_hybrid_continue512_after_submission.ps1`持久启动，并运行`tools/run_recovp_hybrid_continue512_after_submission.py`。它持续检查以下两项前置条件。

1. `tools/submission_critical_pipeline.py`登记的全部GPU任务都达到`COMPLETED_VERIFIED`或`ARCHIVED_USER_SCOPE`，并且队列登记的工作进程全部退出。
2. 用户授权的seed97补充检测网格有150/150条件的`DONE.json`完成回执，并由其队列标为`COMPLETED_VERIFIED`。

CPU型GMM-OMP任务不属于GPU屏障，可在续训期间继续运行。当前状态快照为2026年11月30日14时46分UTC。seed97检测网格完成19/150条件和635个父场景分块，投稿GPU消融任务仍运行，因此续训控制器尚未启动。

屏障满足后，协调器启动`tools/run_recovp_hybrid_continue512_memory_aware.py`。该控制器沿用原有续训训练入口和独立输出目录，逐次检查GPU UUID、利用率和服务器物理内存，再派发下一项。GPU0绑定seed17/41/79/97，GPU1绑定seed29/53/67/109。每张卡内部的四个seed按冻结绑定和当前资源逐个接续，满足条件时允许同卡多任务并行。

历史512配置记录的准入辅助模块SHA为`c4bfa33a4440cc15f8f47c89c801875ec7616f8193d991ed888352c39318d563`。当前资源准入模块SHA为`ff53e5e3cb5f6631f9b687d3c957070c56c2c6e8db7c3c62285755a0b19577f2`，它增加了物理内存低于90%的门槛。兼容执行器在重建原512配置时保留历史辅助模块SHA和其余配置字段，使既有checkpoint身份保持一致。实际运行使用当前辅助模块的双重资源检查，并在每个seed的证据目录写入`ADMISSION_SOURCE_BRIDGE.json`记录差异。原模型、训练算法、训练数据、恢复点和256 epoch父端点均通过原有身份校验。

## 续训执行参数

- 目标epoch为512，接续epoch257至512。
- 固定续训学习率为`2e-6`。
- 保留原有模型结构、优化目标和训练数据。
- 每个epoch保存恢复点，每32个epoch保存里程碑。
- 每个seed保留独立配置、GPU UUID、checkpoint SHA、Adam状态、RNG状态和完成回执。
- seed109原始preflight文件缺失的历史限制沿用已审计的恢复桥接记录，并在最终报告中披露。

协调队列状态文件为`evidence/outputs/recovp_hybrid_continue512_after_submission_20261130/STATUS.json`，续训派发状态保存在`evidence/outputs/recovp_hybrid_continue512_memory_aware_20261130/STATUS.json`。协调器每60秒复查前置任务，派发控制器每30秒复查恢复状态与资源。两者均以持久服务器进程运行，不增加GPU独占或任务锁。主任务书在`TASKS.json`中的R7记录追踪本续训任务。
