# 投稿核心实验周期复查与修复

本次复查于2026年11月29日00时UTC进行，实验对象为ISRJ_2 ReCoVP-Hybrid。服务器B的主机物理内存已回落，两个GPU均有计算负载。流水线继续按所选GPU利用率低于85%、主机物理内存使用率低于90%的准入条件派发。

## 两项实际故障

Hybrid67检测网格自86/150格起未继续推进。`register()`的正常入口稳定复现`R5 registration identity changed`，唯一在运行期间变化的依赖是`paper2/radar_eval.py`中的SJRIF数值稳定性实现。复核代码差异和1000组有限输入后，公式输出的最大差异为2.2737367544323206e-13 dB。新增的精确源码兼容记录位于原数据目录的`ACTIVE_SCOPE_BRIDGE.json`，既有`REGISTRATION.json`、模型/阈值/父数据绑定和原始分块字节继续用于恢复。当前源码只允许seed67及150个优先格，其他seed调用会在GPU初始化前被拒绝。

第二项故障来自传统方法适配器的批处理修改。`out[:, st].reshape(...)`在多个父场景时产生副本，向该副本赋值没有填充返回数组。真实调用入口的恒等恢复检查失败，回归测试为8失败、4通过。部分重试同时留下16父场景和4父场景重叠块，冲突结果使汇总器在重复parent检查处停止。

已将适配器改为连续缓冲区计算后显式赋回`out[:, st]`。近期Max-TF/GMM-OMP的稀疏主表、切片和专题，以及派生图表和汇总CSV已一并封存到服务器`outputs/submission_critical_20261128/archive/restore_copy_failure_20261129T002241Z/`。12项相关任务按修正源码重新入队，新绑定记录`restorer_sha256`。这些被封存的结果不计入当前完成进度。

既有E6等帧阈值产生于11月26日直接赋值版本，早于本次批处理缺陷。修正后的实际Max-TF和GMM-OMP恢复与该版本的逐状态调用逐元素一致，因此沿用已冻结阈值。该处理涉及评价适配器恢复与重算。

## 训练完成后的自动衔接

修正了三个目录引用，使Hybrid消融评价从真实训练目录加载epoch256检查点，并使控制器在`sparse_v2/ablations/`读取完成和错误收据。16项服务器回归检查全部通过，其中两项覆盖训练目录和完成收据的正常调用路径，一项核对原稿能量JSR切片页的55个条件。已有训练配置、Adam、RNG与逐轮恢复历史按各自绑定恢复。

汇总器原来在每个机制、每项指标中重新读取同一个完成收据计算SHA。回归测试复现6行输出进行6次哈希，修复后每个完成格只计算一次。该改动减少汇总I/O，逐行记录继续引用同一完成收据SHA。

控制器启动后等待评价状态时也已使用`sparse_v2`的真实状态目录，消融评价采用自身状态入口。退出的子任务先登记为`RETRY_PENDING`，使等待重试状态与存活计算进程有据可查。

另已补齐此前只在计划中登记的原稿M2能量JSR20复现页执行任务。该任务使用Hybrid67、5种原稿宽度及SNR -20至0 dB每2 dB一点，共55格，通过既有组件生成、恢复、逐父场景评价和绘图入口自动衔接。四个比较模型继续使用既定29×5稀疏条件。

SNR分组继续采用`[-30,-20)`极端组、`[-20,0]`普通组，正SNR补充点单列。每两小时检查提示也已更新至用户指定的29×5稀疏对照范围，并包含本次故障恢复入口。

## 已核验的进度

00时26分UTC的落盘快照中，U-Net和U-Net-tail主评价各完成145/145格，完整Hybrid17消融参考完成145/145格。Hybrid67主评价为38/145格，CVED-Net为44/145格。四种方法专题中Hybrid67、CVED-Net各完成4/4个固定条件，传统方法专题开始重新生成。

以下训练轮次已核对最新检查点与JSON回执SHA，均以256轮为终点。

|变体|已保存epoch|
|---|---:|
|refiner_only|79|
|stage1_only|40|
|alpha_one|35|
|no_damage|34|
|no_pc|29|
|no_tail|4|
|leave_ISDRJ|30|
|leave_ISCRJ|22|

完整实验与图件视觉验收继续按任务书核对，原稿M2能量JSR20页已入队等待资源。后续检查应同时查看实际分块、已保存epoch、汇总更新时间和错误记录。

## 证据入口

00时41分UTC收尾快照确认，R5已从2753个分块增加至2756个，保存86个完整格后继续计算下一格。Hybrid67/CVED-Net主表分别46/145、47/145格，修正后的Max-TF主表9/145格，GMM-OMP切片12格。refiner_only保存至84轮、no_pc至32轮、no_tail至6轮。控制器PID为14556，双卡利用率99%/100%，物理内存使用率36.63%。汇总器正在从完成分块重建首轮快照，完整汇总收据仍待产出。

- `evidence/outputs/Original_paper_replication_256/HEARTBEAT_STATUS_20261129.json`保存资源、进度与恢复点SHA。
- `evidence/outputs/Original_paper_replication_256/HEARTBEAT_REPAIR_VALIDATION_20261129.json`保存公式差分和实际恢复一致性检查。
- `evidence/outputs/Original_paper_replication_256/HEARTBEAT_R5_SCOPE_BRIDGE_20261129.json`保存检测网格的精确兼容来源。
- `evidence/outputs/Original_paper_replication_256/HEARTBEAT_CLASSICAL_ARCHIVE_20261129.json`保存受影响任务的封存收据。
