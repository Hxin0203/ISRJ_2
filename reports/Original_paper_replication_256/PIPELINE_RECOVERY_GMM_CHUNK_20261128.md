# 投稿核心流水线恢复记录

核验时间为 2026-11-28T22:32:27Z。当前实验对象为 ISRJ_2 ReCoVP-Hybrid，流水线运行在服务器 B 的 `D:/code/Xin/ISRJ_222`。

## 生效范围

- Hybrid 原论文式检测网格只保留 epoch256 的 seed67。已完成 86/150 个优先条件格，当前从相同恢复目录等待资源。
- Max-TF、GMM-OMP、CVED-Net、U-Net 和 U-Net-tail使用用户指定的稀疏比较条件。GMM-OMP只作为评价对象，不进入消融和高密度网格。
- CVED-Net复用已有封存权重，队列中仅保留对照评价。CVED-Net重训、Hybrid其余seed和512 epoch续训仍处于等待用户通知或暂停状态。
- 旧的比较密网格已登记为 `ARCHIVED_USER_SCOPE`，控制器重启不会重新派发。

## 可恢复故障处理

GMM-OMP稀疏主评价曾在16个父场景的雷达指标批处理中触发 `ArrayMemoryError` 和 CPU allocator 内存不足。已将传统方法主评价块改为4个父场景，保留数据、条件网格、模型、阈值校准和绑定身份。修改文件为 `tools/submission_critical_eval.py`，本地与服务器 SHA256 均为 `B641897D7A01E3571E7B8E08ED2AC0BAA8A35819F22791C483DB3C65AF018CC8`。

控制器已停止后重新启动，GMM-OMP主任务已重置为可恢复的 `WAITING_MEMORY`，不会重复使用旧的失败输出。资源恢复后由同一持久控制器自动重试。

## 当前现场

- 控制器 PID为39612，队列状态为 `RUNNING`，最近心跳为2026-11-28T22:32:10Z。
- `sparse_main_CVEDNet`、`sparse_postprocessing`、`sparse_widths_GMM-OMP_1`和`sparse_widths_GMM-OMP_3`保持运行登记。
- `sparse_main_GMM-OMP`、`sparse_main_Max-TF`和`grid_Hybrid67`等待主机内存准入。
- 末次资源快照显示主机物理内存使用率为97.64%，低于85%的GPU准入采样不能绕过主机内存90%的门槛，因此控制器当前只等待，不追加任务。

该记录用于后续复查。流水线继续独立于SSH和聊天会话运行。
