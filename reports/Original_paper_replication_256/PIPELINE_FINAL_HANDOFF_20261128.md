# 投稿核心实验流水线收尾核验

核验时间为 2026-11-28T21:30:48Z。当前对象为 ISRJ_2 ReCoVP-Hybrid，流水线运行于服务器 B 的 `D:/code/Xin/ISRJ_222`。

## 已生效的范围

- Hybrid 检测密网格只保留 epoch256 的 seed67，其他四个 Hybrid seed、512 epoch 续训和 CVED-Net 重训均保持暂停。
- CVED-Net 直接复用已封存 epoch320 权重。Max-TF、GMM-OMP、U-Net 和 U-Net-tail 只进入用户指定的稀疏对照条件。GMM-OMP 不进入 Hybrid 检测密网格，也不做消融。
- Hybrid17 只作为配对消融基线。消融和留一机制训练保留在队列中，依赖完整基线和资源准入。
- 已超出当前投稿范围的旧平均 worker、四 seed 密网格和传统方法密集网格已归档，不能由控制器重启。

## 服务器控制器

持久控制器为 `tools.submission_critical_pipeline`，状态文件为 `outputs/submission_critical_20261128/QUEUE_STATUS.json`。最后核验时控制器心跳持续更新，状态为 `RUNNING`。Hybrid67 检测网格已完成 82 个优先格，目标优先范围为 150 格。GMM-OMP 稀疏切片分片 `sparse_widths_GMM-OMP_3` 已从恢复耗尽状态重新登记，兼容旧分片绑定后正在继续计算，最后观察到 19/362 个条件。

旧分片失败由两部分组成。早期分片使用了切片分块改进前的 runner 绑定，另有瞬时 `ArrayMemoryError`。评价入口现在允许仅 runner 版本变化且模型、校准、父数据和范围完全一致的旧绑定继续复用原分片 SHA。该处理保留已有结果身份，没有覆盖已完成分片。

## 资源与无人值守状态

最后现场查询显示 GPU0 利用率 99%，GPU1 利用率 84%，主机物理内存占用约 90.3%。控制器在新任务派发前继续执行 GPU 利用率低于 85% 和物理内存低于 90% 的严格准入。当前内存达到阈值时，任务进入等待状态，资源释放后由同一控制器自动恢复。未添加任务锁、独占限制或固定 GPU 保留。

## 可追溯入口

- 范围执行收据：`SCOPE_ENFORCEMENT_20261128.md`
- 最新范围更新：`SCOPE_UPDATE_20261128_v2.md`
- 任务登记：`TASKS.json`
- 持久队列：`outputs/submission_critical_20261128/QUEUE_STATUS.json`
- 最新提交优先级收据：`evidence/outputs/Original_paper_replication_256/SUBMISSION_PRIORITY_PAUSE_20261128.json`

本轮只完成范围收敛、控制器恢复、绑定兼容和队列续接核验。实验结果、图件最终视觉 QA 及完整汇总仍由服务器流水线继续产生。
