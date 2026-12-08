# 本机补充实验交接

Wave 0–1 按 v1.1 在 `DESKTOP-RHKS2SI` 的 RTX 4060 上运行。任务状态和回执路径记在 `TASKS_STATE.json`。`PROGRESS_LOG.md` 记录任务状态变化，`WATCHDOG_LOG.md` 每 30 分钟检查进程、资源和回执。巡检与控制器均为独立本机进程，实验目录、缓存和日志位于 `G:`。

控制器在每次派发前查询物理内存和显卡实时利用率，分别采用严格低于 85% 和 90% 的准入值。遇到 OOM 会保存错误和资源快照、降低微批次并重试。`PARTIAL_VERIFIED` 表示已有可验证产物，同时存在未完成的子项或未通过的验收。`COMPLETED_VERIFIED` 才对应 `DONE.json`。

WP-00 的只读传输共 14,709,734 字节。14 个导入端点均通过独立历史 SHA-256 核验。冻结 DEV256 的检出率为 88.28%，帧虚警率为 6.38%，与历史记录一致。历史宽度实验的父场景交集按冻结主库和原执行代码登记。

WP-23 的 RTX 4060 基准采用 256 条记录、每 32 条记录一次优化器更新。B0 用时 27.06 秒，B1 用时 24.20 秒。B1 与 B0 的 DEV256 五项汇总指标完全一致。B1 的 FP64 前向最大相对误差为 `3.29e-15`，端到端参数梯度最大相对误差为 `3.08e-5`，超过 `1e-10` 的训练验收阈值。完整 1,536 条记录的轮次时长只能由该测试外推。

WP-17 的欺骗干扰变体复现与 WP-19 的欺骗干扰变换已延期。WP-18 使用冻结的双目标数据，WP-19 继续运行接收端模板、I/Q 和 ADC 失配实验。WP-08 的本机冻结数据支持通用 `K` 扫描，缺少 `0.10 μs` 专题所需的宽度组件。

Wave 1 进入终态后，控制器将写入 `outputs/rev_supp_local_20261207/GATE_1_REPORT.md`，并同步可审阅摘要。Wave 2–4 等待用户确认。巡检在本轮 Gate 1 到达后结束。

Wave 1 的 Codex「ISRJ_2 本机流水线两小时巡检」在 Gate 1 结束时关闭，原任务 ID 为 `80f10e07-d44d-4e39-9266-7238be1fa7aa`。`outputs/rev_supp_local_20261207/TWO_HOUR_AUDIT_SCHEDULE.json` 记录迁移状态，`TWO_HOUR_AUDIT_LOG.md` 保存旧的本机核验回执。

2026-12-07 晚间追加三项 Wave 1 补充评测。WP-02C 按冻结数据的原生 SNR 和 JSR 对理论能量分解分层。WP-06C 从冻结的背景得分计算尾部统计和经拟合校准的检验。WP-23C 补测本机 CUDA 分模块耗时和单核、多核 CPU 耗时。本轮追加任务与 WP-12A 共用原队列。登记回执位于 `outputs/rev_supp_local_20261207/WAVE1_SUPPLEMENT_ENQUEUE.json`。

## Wave 2A 路线 I

用户已确认 Gate 1 并授权 WP-10、WP-12B、WP-15 和 WP-13。`start_local_queue.ps1 -Wave2A` 登记这四个工作包，启动同一套本机控制器和 30 分钟巡检。本轮巡检记录写入 `outputs/rev_supp_local_20261207/WATCHDOG_LOG.md`。`outputs/rev_supp_local_20261207/wave2a/REGISTRY.json` 固定作业身份，`QUEUE_STATE.json` 记录各作业状态，`MICROBATCH_PROBE.json` 保存 B0 探测回执。每轮恢复目录同时提交检查点和哈希回执，恢复时核验模型、优化器和随机数状态。每 32 轮另存里程碑。

训练使用 B0。历史 256 轮学习率曲线用于前 256 轮，512 轮对照从第 257 轮开始使用固定学习率 `2e-6`。独立噪声参考以冻结 TRAIN 噪声功率及固定种子构造，输入波形仍来自冻结 TRAIN。若本机缺少 Plain U-Net seed 97 的历史 256 轮同噪声权重，WP-10 等待复用 WP-12B 的对应 256 轮里程碑，并记录权重来源。

WP-13 的现代基线采用统一输入和预算下的本地适配，具体公式和与发表实现的差异见 `tools/rev_supp_20261207/SOURCE_AND_FORMULA_AUDIT.md`。旧 BCS 作为非盲支持上界参照并标明侧信息。输出按独立校准、独立评价和 145 格主表保留父场景计数。Gate 2A 由控制器生成，Wave 2B 等待用户确认。
