# ReCoVP-Hybrid投稿核心实验周期核验

服务器B队列快照为2026年11月30日09时00分UTC。本轮依据活动任务队列、已保存结果分块和训练恢复收据核对进展。

## GMM-OMP稀疏主表

GMM-OMP完成79/145格，较06时46分UTC的74格增加5格。当前正在计算SNR=-4 dB、JSR=35 dB条件，已保存到第104/256个父场景。145格中还剩66格未完成。传统方法主表之外的GMM-OMP宽度比较1450/1450格、专题条件4/4格均已完成。旧的GMM-OMP检测网格任务仍为封存状态。

06时46分至09时00分UTC期间，已完成5格，并将当前格推进至26/64个父场景块。按这一观察窗口计算约2.4格等效量/小时，剩余时间估计为27至29小时。这次估算覆盖当前稀疏主表，不包含已完成的宽度和专题实验。先前按较早速度估算的19.3小时已不再适用。

## 其他关键任务

四方法稀疏主表完成514/580格，Hybrid67、Max-TF和CVED-Net均为145/145格，GMM-OMP为79/145格。U-Net17和U-Net-tail17的主表均为145/145格。

六方法宽度比较完成8338/8700格，未完成的362格属于U-Net17。no_pc训练已到256轮，配对评价完成123/145格。stage1_only和refiner_only已完成256轮训练、校准及145格配对评价。

10项消融与留一机制训练合计已保存1665/2560轮。当前活动恢复点分别为alpha_one 205轮、no_tail 189轮、no_aux 91轮、leave_ISRRJ 138轮和leave_ISCRJ 210轮。no_damage保留34轮，leave_ISDRJ保留30轮，两项等待其已绑定的GPU恢复到资源准入范围。5个活动训练端点的最新恢复文件SHA均与LATEST.json一致。

## 流水线与身份核验

持久控制器PID14556仍在运行，GMM-OMP任务PID26676及其计算进程PID13304仍在运行，任务启动次数为1。后处理器处于WATCHING_NEW_RESULTS，跳过格为0，警告为空。近24小时未发现新的错误或失败文件。

08时58分UTC资源快照中，GPU0利用率为99%，GPU1为80%，服务器物理内存使用率为31.03%。GMM-OMP使用CPU。已运行任务沿用其设备和恢复身份。

GMM-OMP的注册runner SHA为`553eca3cae59aaffe02fb17f6b96e3b431b5f1728b67c52363acfc546ecc927d`，当前服务器文件SHA为`616283197633566f43388fdcf08dd20ff505c0bac303e1dd8c59884e50f85a73`。这两者不相同。传统方法适配器SHA、校准阈值行SHA以及主数据组件SHA与绑定记录一致，控制器没有重启该任务。本轮保留该版本差异，后续恢复继续执行现有绑定校验。

详细机器可读核验见[evidence/outputs/Original_paper_replication_256/HEARTBEAT_AUDIT_20261130T0900Z.json](../../evidence/outputs/Original_paper_replication_256/HEARTBEAT_AUDIT_20261130T0900Z.json)。
