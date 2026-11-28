# 投稿核心流水线实时核验

核验时间：2026-11-28 18:05:18 UTC

服务器B上的投稿核心控制器仍在运行，最近心跳为 2026-11-28 18:04:05 UTC，队列状态为 RUNNING。控制器错误文件存在性为 False。控制器源码 SHA-256 为 `D763484AFBAD3C322140D274FE06191EB4F1427A3BB6F85D684657B8D8FC72E4`，队列 SHA-256 为 `CEC9F54CB11F9FC7E7725F7779A5884E3C7C2FCB5F0C74EFA008770A6171BB9B`。

## 队列

任务登记总数为 95。

- WAITING_DEPENDENCIES: 10
- RUNNING: 8
- WAITING_MEMORY: 38
- COMPLETED_VERIFIED: 5
- ARCHIVED_USER_SCOPE: 34

当前正在运行的实验任务如下。

- train_stage1_only
- train_refiner_only
- train_alpha_one
- train_no_damage
- train_no_pc
- train_leave_ISDRJ
- train_leave_ISCRJ
- sparse_main_CVEDNet

## 当前核心网格

- ReCoVP-Hybrid seed67 已完成 25 / 150 个优先格，完整登记为 310 格。
- 最近一次 seed67 分块更新为 2026-11-28 15:30:47 UTC。
- 其他 Hybrid seed、CVED-Net 重训、512 epoch 续训和范围外对比仍按用户范围保持暂停或封存。

## 资源

- GPU0: 99% (9009/16311 MiB)
- GPU1: 99% (10742/16311 MiB)
- 物理内存占用：99.28%
- 新任务派发：waiting_for_resource_threshold。满足 GPU 利用率低于 85% 且物理内存低于 90% 后，控制器会自动复查并继续队列。

## 控制器进程

- PID 18388, parent 6604, powershell.exe
- PID 3912, parent 18388, python.exe
- PID 34932, parent 3912, python.exe

该快照记录当前运行状态，不代表实验已经完成。