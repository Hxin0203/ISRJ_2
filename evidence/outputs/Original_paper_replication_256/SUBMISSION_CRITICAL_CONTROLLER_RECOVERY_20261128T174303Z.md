# Submission-critical pipeline recovery receipt

核验时间为 2026-11-28 17:43:03 UTC。服务器B上的新版持久控制器仍存活，根目录控制器进程 3912 及其关联解释器进程 34932 正在运行，队列心跳推进至 17:42:46 UTC，队列状态为 RUNNING，控制器无 CONTROLLER_LAST_ERROR.json。部署后的 Python 源码编译检查通过，控制器源码 SHA-256 为 D763484AFBAD3C322140D274FE06191EB4F1427A3BB6F85D684657B8D8FC72E4。

当前队列包含 34 项 ARCHIVED_USER_SCOPE、5 项 COMPLETED_VERIFIED、8 项 RUNNING、10 项 WAITING_DEPENDENCIES 和 38 项 WAITING_MEMORY。Hybrid seed67 检测网格已保存 25 个格，当前优先目标为 150 个格，总登记为 310 个格。Hybrid 其他四个 seed、CVED-Net 重训、512 轮续训、超出 150 格的扩展及旧版密集对照均保持暂缓或封存。

17:43:03 UTC 资源核验为 GPU0 98%、GPU1 99%、物理内存 96.95%。新任务继续等待用户设定的 GPU 利用率低于 85% 且物理内存低于 90% 条件，控制器会自动周期复查并在资源恢复后衔接任务。

服务器临时诊断文件 .tmp_remote_diag.ps1、_diag_sha.py、.tmp_remote_check.py 已删除并复核不存在。旧队列现场归档时间为 17:19:11 UTC，旧队列 SHA-256 为 a9bb4c1f4cdce73009feda464a33978d4db1c8a9b9644b5ed87d58becff764b。
