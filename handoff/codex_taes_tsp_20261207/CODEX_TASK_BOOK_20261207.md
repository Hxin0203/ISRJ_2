# Codex 独立执行任务书（v1.1）：ReCoVP-Hybrid 面向 IEEE TAES / IEEE TSP 的接收端选择性波形恢复补充实验与训练

- **任务书编号**：`ISRJ2-CODEX-TB-TAES-TSP-20261207-V1_1`（2026-12-07 06:24 PST 修订）
- **v1.1 修订要点（直接回应用户最新调度指令与重启需求）**：
  1. **动态并发阈值更新 & 禁用硬件锁**：按用户明确指令，**禁止添加硬件资源锁、GPU 独占或单任务上限**；采用持久流水线动态派发，**物理内存使用率 `< 85%` 且 GPU 利用率 `< 90%`** 即可继续添加就绪任务以最大化利用本机资源。
  2. **新增定时巡检（Watchdog）要求**：强制建立周期性定时巡检任务（记录至 `WATCHDOG_LOG.md`），持续核查流水线是否按规划推进、资源占用、心跳与断点自动恢复。
  3. **纯接收端冻结张量重组声明（零新波形生成器）**：全套实验严格属于**防御性接收端信号恢复与抗干扰算法评测**；**不编写、不运行任何新的干扰/欺骗波形合成器**。`WP-04, 17, 18, 19, 20, 21` 全部改用对仓库**既有冻结分离分量张量 `(s, j, epsilon)` 的纯线性代数重组、跨父场景重配对、慢时间复制/相移、与接收机前端失配注入**（ADC 量化、I/Q 不平衡、模板标定误差、背景杂波/有色噪声），不仅零新波形生成，而且严格保持冻结测试集的边际分布与 SHA-256 锚定！
  4. **单子项不可阻断原则（Fail-Soft）**：若个别子项受限于环境/工具无法执行，**仅将该单个子项标记为 `DEFERRED_FOR_USER` 并写明原因，严禁中止或阻塞其余就绪工作包**。
- **交接日期**：2026-12-07（`America/Los_Angeles`）
- **目标投稿档次**：*IEEE Transactions on Aerospace and Electronic Systems (TAES)*（首选）/ *IEEE Transactions on Signal Processing (TSP)*（备选，一套实验双兼容）
- **配套机器可读文件**（同目录）：
  - [TASKS_STATE.json](TASKS_STATE.json)（全部 27 个可执行工作包状态机与依赖图，含 `WP-12A/12B` 拆分，Codex 每完成一项须原子更新）
  - [USER_OVERRIDE_LOCAL_EXEC_20261207.json](USER_OVERRIDE_LOCAL_EXEC_20261207.json)（本地执行授权覆盖回执）
- **关联稿件与历史审计**：
  - 精简中文稿：`g:\Files\Markdown\ReCoVp精简稿.md`
  - `v16` 双语终稿：`g:\Files\Markdown\ISRJ_2\草稿\论文终稿_v16_融合版_seed97_512_20261204\`（仓库镜像：`manuscript/v16_merged_seed97_512/`）
  - `v16` 三方独立审阅报告：`reports/v16_final_review_20261204/FINAL_REVIEW_ZH.md`、`reviewer_1.md`、`reviewer_2.md`、`reviewer_3d.md`
  - 历史结项报告：`reports/mainline97_replay_20261203/CLOSEOUT.md`
  - Opus 5.5 补充建议源：`g:\Files\Markdown\ISRJ_2补做实验opus5.5_1207.md`
  - 主模型身份登记：`manuscript/PRIMARY_ENDPOINT.json`

---

## 1. 最高优先级：2026-12-07 用户最新覆盖授权（本地运行，禁止干扰第一篇论文）

> **用户明确指令（2026-12-07）**：
> “如果有训练我需要放在当前电脑上，暂时不要影响第一篇论文的实验；……给 codex 一份任务书，让他根据任务书进行实验，尽量不要丢失信息，……尽量保证任务的完整性，做好任务交接。”

请 Codex 在启动任何脚本前务必确认并遵守以下授权边界（结构化回执见 `USER_OVERRIDE_LOCAL_EXEC_20261207.json`）：

1. **计算全部在当前本地工作站 `DESKTOP-RHKS2SI` 运行**：
   - 本授权**针对本套补充实验（`rev_supp_local_20261207`）临时覆盖** `AGENTS.md` 中“禁止本地长训练、必须在服务器 B 运行”的历史限制。
   - **严禁修改历史冻结脚本**（如 `tools/vp_1103_recovp_hybrid_train.py` 内含 `require_server_and_gpu()`、`ProcessLock` 和硬编码 `CUDA_VISIBLE_DEVICES=1`）。所有新训练/评测/控制器脚本一律**新建**在 `tools/rev_supp_20261207/` 下。
2. **服务器 B（`ssh rsdr-b`）计算零打扰原则**：
   - **严禁**在 `rsdr-b` 上启动任何训练、推理、数据生成、Python 计算或耗时扫描进程。
   - **严禁**停止、重启或修改 `rsdr-b` 上正在运行的任何进程（尤其是第一篇论文的实验）。
   - **唯一允许的跨机操作**：在 `WP-00` 阶段执行**一次性只读 `scp`**，拉取本地缺失的极少数冻结 `.pt` 权重文件（总计 `< 15 MB`，几乎零带宽/零 GPU/零 CPU 影响）并立即校验 SHA-256。若 `rsdr-b` 不可达或用户暂停跨机读取，先使用本地已有权重推进不受阻塞的任务并显式记录。
3. **绝对禁止写入 `C:` 盘**：
   - 本机 `C:` 盘仅余 **10.7 GB**，而 `G:` 盘空闲 **2,310.8 GB（2.31 TB）**。
   - 必须在启动器与控制器中强制设置环境变量：`TMP`、`TEMP`、`TORCH_HOME`、`MPLCONFIGDIR`、`HF_HOME` 全部指向 `G:\Project Code\ISRJ_222\outputs\rev_supp_local_20261207\_tmp\`。

---

## 2. 本机软硬件实测环境与现有资产盘点

### 2.1 本地工作站实测规格（2026-12-07 06:05 PST 核验）

| 项目 | 实测值 |
| :--- | :--- |
| 主机名 | `DESKTOP-RHKS2SI`（Windows / PowerShell） |
| 工程根目录 | `G:\Project Code\ISRJ_222` |
| GPU | `0: NVIDIA GeForce RTX 4060`（**8,188 MiB VRAM**，UUID：`GPU-d23ab9c1-073a-1ae7-92a6-7690b8f578d3`） |
| CPU | `12th Gen Intel(R) Core(TM) i5-12600KF`（10 核 / 16 线程） |
| 物理内存 | **31.82 GB**（核验时可用 15.63 GB） |
| 磁盘空闲 | **`G:` 2,310.8 GB** / `D:` 145.4 GB / **`C:` 10.7 GB（严禁写入！）** |
| Python & PyTorch | `C:\Users\admin\AppData\Local\Programs\Python\Python313\python.exe`；`torch 2.9.1+cu126`；`CUDA available = True` |
| Git 远端 | `paper2 -> https://github.com/Hxin0203/ISRJ_2.git`（**唯一允许推送远端**）；`origin -> RGSSR-ISRJ.git`（**严禁推送！**） |
| 当前 HEAD | `cabd61d`（注意工作区存在约 20 个历史未提交脏文件，**严禁 `git add -A` 或改动无关脏文件**） |

### 2.2 本地资产精确盘点（已核实）

| 资产 | 状态 | 本地路径 / 远端只读拉取路径 | 备注 / SHA-256 |
| :--- | :---: | :--- | :--- |
| 训练集 & 开发集 | `[OK]` | `data/paper2_1103/{train,dev}.npz` + `.receipt.json` | 512 训练父场景 / 256 DEV 父场景；`dev.npz` SHA：`0e71bf9ddb43a0a89f62ce3e09e741d9ea20c19596ab75aebc787cd1e7796dc1` |
| 独立校准集（1,024 父场景） | `[OK]` | `data/unet_ablation_3seed_256_20261115/equal_pfa/calibration/test.npz` | `452.14 MB`，种子 `2026111601` |
| 独立评价集（2,048 父场景） | `[OK]` | `data/unet_ablation_3seed_256_20261115/equal_pfa/evaluation/test.npz` | `904.63 MB`，种子 `2026111602` |
| 固定工况主基准资产 | `[OK]` | `data/hybrid_condition_master_20261127/` | 含 `components`、`validation`、`DATA_MANIFEST.json`、`STRUCTURAL_METADATA.json.gz` |
| 既有双目标验证集 | `[OK]` | `data/dev_confirmation_two_target.npz` + `.manifest.json` | 96 场景（单脉冲 schema v2.1.0，供 `WP-18` 参照/扩展至 8 脉冲 CPI） |
| `CVED-Net` 封存权重（e320） | `[OK]` | `outputs/wp7_external/cvednet_e320.pt` | 官方 `chai-xuan/CVEDNet @1f1dbf3`，核验 SHA：`8cbdad0225b315ba34d0f2b3ed8d456995760eba0d2498b515087f7da923663a` |
| `U-Net-Tail` 256 轮权重（3 seed） | `[OK]` | `outputs/unet_mf_tail_screen_20261117_v2/tail/seed_{17,29,41}/epoch_256.pt` | 各 `0.74 MB` |
| `Hybrid` 256 轮权重（5 seed） | `[OK]` | `outputs/recovp_hybrid_seed{17,29,41,53,67}/seed_*/epoch_256.pt` | `seed 17/29/41/53/67` 已在本地 |
| 历史冻结结果表（18 CSV） | `[OK]` | `manuscript/v14_seed97_512/tables/*.csv` + `Online_Resource_1.md` | 核对基准数值来源 |
| **主模型 `Hybrid seed 97 / 512`** | **`[NEED_SCP]`** | 远端 `D:/code/Xin/ISRJ_222/outputs/recovp_hybrid_512_seed97/seed_97/epoch_512.pt` | **必拉！** SHA-256：`432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed` |
| 其余 7 个 `Hybrid` 512 轮权重 | **`[NEED_SCP]`** | `D:/code/Xin/ISRJ_222/outputs/recovp_hybrid_512_seed{17,29,41,53,67,79,109}/seed_*/epoch_512.pt` | 供 `WP-09` 与 `WP-12A` 8-seed 全评测 |
| 其余 3 个 `Hybrid` 256 轮权重 | **`[NEED_SCP]`** | `D:/code/Xin/ISRJ_222/outputs/recovp_hybrid_seed{79,97,109}/seed_*/epoch_256.pt` | 供 `WP-09` 256 vs 512 横向诊断 |
| `PlainUNet` 256 轮权重（3 seed） | **`[NEED_SCP]`** | `D:/code/Xin/ISRJ_222/outputs/unet_ablation_3seed_256_20261115/unet/seed_{17,29,41}/epoch_256.pt` | 供 `WP-01/06/12B`（本地目前仅 json，缺 `.pt`；若含 optimizer 也可一并拉取用于续训） |

> **只读拉取目标位置**：统一放入 `G:\Project Code\ISRJ_222\outputs\rev_supp_local_20261207\_frozen_imports\`（不改动原 `outputs/` 目录），生成 `_frozen_imports/IMPORT_SHA256.json` 记录每份文件的远端路径、字节数与本地 SHA-256。

---

## 3. 不可违背的硬性红线

1. **只读保护**：严禁修改、删除或覆盖任何历史权重、历史 `outputs/` 目录、历史 `data/` 文件、一作目录、`v14/v16` 冻结稿件及历史训练脚本。所有新输出写入 `outputs/rev_supp_local_20261207/<WP_ID>/`，新数据写入 `data/rev_supp_local_20261207/<DATASET_ID>/`，新证据写入 `evidence/outputs/rev_supp_local_20261207/<WP_ID>/`。
2. **禁止方法**：依据 `AGENTS.md`，**严禁启动 `MCA-ADMM`、`MCA-ADMM-Net` 或 `FNet` 相关代码与实验**（即使 Opus 5.5 建议书提到 `MCA-ADMM-Net` 作次选，也不得执行）。
3. **耗时设备严禁混写**：本机为 **RTX 4060 (8 GB)**，原稿表 7 为服务器 B **RTX 5060 Ti (16 GB)**。凡本机新测耗时必须在表题、CSV 字段与正文中显式标注 `RTX 4060 (local workstation, DESKTOP-RHKS2SI)`，**所有参与横向耗时对比的方法必须在同一张 RTX 4060 上同协议轮流重测**，绝不可把 4060 的数字与 5060 Ti 的旧数字放进同一列直接比大小。
4. **受控授权项**：
   - `WP-14`（`CVED-Net` 11.02M 同数据重训）：状态 `WAITING_USER_AUTH`，**未经用户明确回复授权不得启动**；
   - `WP-22`（实测 / 半实物注入）：状态 `WAITING_DATA`，待用户确认数据源或公开半实测杂波数据集方案；
   - `WP-24`（`ReCoVP-Hybrid v2` 架构/分布升级）：状态 `WAITING_GATE_1`，须在 Wave 1 结束提交 `GATE_1_REPORT.md` 并获确认后再启动。
5. **与第一篇 `RSDR-Net` 的隔离**：`v16` 与 `ReCoVp精简稿.md` 已移出 `RSDR-Net` 正文对比；本套补充实验默认保持不含 `RSDR-Net`（不主动把 `RSDR-Net` 写回主表，除非用户后续明确要求）。
6. **GitHub 同步红线**：只向 `paper2`（`Hxin0203/ISRJ_2`）推送可审阅的代码、JSON/CSV 汇总、报告与任务状态；**严禁推送 `origin`**；**严禁上传 `.pt/.pth/.npz/.npy`、原始波形数组、全量训练日志、缓存或凭据**；只使用 `git add <exact paths>`。

---

## 4. 完整背景：双源建议融合与 5 项源码级关键发现（防信息丢失）

本任务书融合了 **Opus 5.5 建议（`T1`–`T10`）**、**Antigravity 建议（`EXP-00`–`EXP-17`）** 及 **源码二次深度审计**，针对当前论文的 **7 大审稿短板** 逐一封口：

- **G1（核心卖点缺因果对照）**：目前用 `CVED-Net`（11.02M + 旧数据 + 320 轮 + 无噪监督）反衬 `Hybrid`（57.5k + 新数据 + 512 轮 + 同噪声），且表 5 独立校准后 `CVED-Net` 全四档 $P_D$（`91.78%–97.44%`）高于 `Hybrid`（`58.97%–91.26%`）。→ 用 **`WP-10`（同架构三参考）** +（授权后）**`WP-14`** 彻底解耦。
- **G2（深度基线偏弱且预算不公）**：`Hybrid` 是 8 seed × 512 轮（24,576 步）择优，`U-Net` / `U-Net-Tail` 仅 `seed 17` × 256 轮（12,288 步）且 `tools/unet_ablation/models.py:25-49` 中 `PlainUNet` 是**实值 2-ch I/Q U-Net（无复卷积、无模板特征）**；引言引用的 2024–2026 模型驱动展开与现代网络无一对比。→ 用 **`WP-12A` + `WP-12B`（含 `TC-EqCUNet` 黄金对照）+ `WP-13`（`CV-FISTA-Net` / `MREDNet` / `CV-Attn`）** 补齐。
- **G3（CFAR 噪声统计缺分布级检验）**：仅有纯噪声 $E_\epsilon=2.12\times 10^{-6}$ 和名义受扰帧 FA `7.48%`（理论 $p_0=10^{-6}$ 对应 9,032 有效单元约 `0.90%`）。→ 用 **`WP-06`**（CCDF/Q-Q/K-S/A-D/自相关 + 4 种 CFAR）补齐。
- **G4（场景过于理想 + 2 项新增物理缺口）**：见下方发现 #4 和 #5。→ 用 **`WP-17`–`WP-22`** 补齐。
- **G5（消融预算错位 + 单阶段未独立重训 + 粒度偏粗）**：表 6 仅 `seed 17/256` 单 seed 且正文只讨论 `ISRRJ`；表 5 “仅第一阶段”是同权重关 Stage 2 而非独立参数匹配重训；两个已知短板（`0.10 μs` 虚警 `99.22%`、正 SNR $E_0=0.12847$）未归因。→ 用 **`WP-08, 09, 15, 16`** 补齐。
- **G6（物理可解释性无图无真值误差 + `SJRIF` 主瓣限幅）**：→ 用 **`WP-01, 02, 04, 05`** 补齐。
- **G7（耗时反差大且存在 `1800×` 冗余求解）**：→ 用 **`WP-23`** 补齐。

### 必须保留的 5 项源码级关键发现

1. **零重训动态扩充原子数 $K$**（`tools/vp_1103_recovp_hybrid.py:168-355`）：Stage 1 的 `refine_head`、`window_head`、`shared_precision_head` 全部在原子维度**共享权重**，Stage 2 仅接收 `(B, 2, T)`，**无任何可学习权重依赖 `ANCHOR_COUNT = 16`**。可在推理期不改权重直接扫描 $K \in \{4, 8, 12, 16, 20, 24, 32, 48, 64\}$！
2. **闭式求解存在 `1800×` 冗余右端矩阵**（`tools/vp_1103_recovp_hybrid.py:218-219`）：
   - 原实现：`right = torch.linalg.solve(normal, basis.mH)`（解 `[B, 16, 1800]` 矩阵方程）再 `right @ yd[..., None]`；
   - **代数等价 `B1` 实现**：`coeff = torch.linalg.solve(normal, basis.mH @ yd[..., None])`（仅解 `[B, 16, 1]` 向量方程），再 `correction_norm = (basis @ coeff)[..., 0]`。
   - **RTX 4060 极其重要**：消费级 Ada GPU 的 FP64 吞吐极低（约为 FP32 的 1/64），消去 `1800×` 冗余 `complex128` 回代列对推理**与**反向训练速度至关重要！务必在 Wave 1 最先运行 `WP-23` 核验前向/梯度等价性！
3. **主瓣外假峰抑制比已内置于源码**（`paper2/radar_eval.py:139-170`）：`sjrif()` 已返回 `false_peak_suppression_db`（按 `mainlobe_guard()` 屏蔽 2× 过采样下 `−3.92 dB` 主瓣肩部）。
4. **【评测缺口 #1】既有冻结数据中目标与干扰分量同址耦合**（`paper2/data_1103.py:120-121`）：既有基准中 `j` 与 `s` 共享同一基准时延与多普勒（$\tau_j = \tau_q, f_{d,j} = f_d$）。**`WP-17` Set A** 直接通过**跨父场景重配对冻结张量 `y = s_{i'} + j_i + epsilon_i`**（零新波形生成）完成时延/多普勒解耦检验。
5. **【评测缺口 #2】既有冻结数据中各脉冲干扰分量独立变化**（`paper2/data_1103.py:116-123`）：每脉冲 `j` 的支撑与相位各异。**`WP-17` Set B** 直接通过**复制冻结单脉冲 `j_p0` 并乘以慢时间线性相位 `exp(j 2π f_ref p T_r)`**（零新波形生成）完成接收端残余脉间相参累加检验。

### 3 处已确认的口径校正（避免踩坑）

- 文献 `[14]` 是 *Chen Lei et al., IET RSN 2026*（逐点时域分类 + 稀疏信号重构），不是“MCA+YOLO”。
- `data/paper2_1103/dev.npz` 未保存 `jmeta` 字段（`data_1103.py:125-128`），`WP-04` 优先读取既有 `data/hybrid_condition_master_20261127/STRUCTURAL_METADATA.json.gz`，并直接从冻结分量 `j` 计算支撑掩膜 `|j| > 0` 与匹配滤波峰值 `|j ⋆ p_tilde|`（无需重生成波形）。
- `tools/vp_1103_recovp_hybrid.py:118-119` 中 `window_head` 为 `kernel_size=3` 的 1D 卷积（不是 `1×1` 逐点卷积）；`L345, L350` 中标量门后两项输入 `physical1, physical2` 经过 `torch.log(...)` 变换。

---

## 5. 本地 RTX 4060（8 GB VRAM / 31.8 GB RAM）流水线并发调度、防 OOM 与定时巡检规范

1. **无硬件资源锁、流水线最大化并发（用户 2026-12-07 明确要求）**：
   - **严禁添加硬件资源锁（`ProcessLock`）、GPU 独占锁或“每卡仅允许 1 个进程”的硬性上限**。
   - **每次派发新任务前的实时准入条件（严格小于）**：
     - 本机物理内存使用率 `(TotalPhysical - AvailablePhysical) / TotalPhysical × 100% < 85%`；
     - 本地 GPU（`RTX 4060`, `GPU-d23ab9c1-073a-1ae7-92a6-7690b8f578d3`）实时利用率 `< 90%`。
   - 满足上述两项且任务依赖已满足时，持久流水线控制器**应继续并行添加下一个就绪任务**（例如 `WP-01/02/03/04/06/07` 等评测任务与轻量 `CPU/GPU` 任务交错流水推进），每次派发后稍作间隔（如 15–30 秒）待新进程分配好内存与显存后**重新查询实时资源**，再决定是否继续追加。
   - 若本机物理内存 `≥ 85%` 或 GPU 利用率 `≥ 90%`，**保留队列并定时自动复查**，不强杀已健康运行的任务。
2. **显存与微批次安全值（自动降载而非加锁）**：
   - `ReCoVP-Hybrid` 沿用有效批量 `RECORD_BATCH = 32`（`48 steps/epoch`）；默认 `MICROBATCH_RECORDS = 8`，若并发导致单个任务触发 `CUDA OutOfMemoryError`，捕获异常、记录显存快照与 traceback，自动退避等待显存回落或将 `MICROBATCH_RECORDS` 降为 `4 / 2`（保持梯度累积总和精确等于 32 条记录，记录于 `CONFIG.json`）后从最近校验检查点自动重试。
   - `WP-14`（若获授权重训 11M `CVED-Net`）默认 `microbatch = 2` 或 `4` + 梯度累积。
3. **31.8 GB 物理内存流式读取**：
   - `evaluation/test.npz`（904.6 MB 压缩包）禁止全量一次性转为 `complex128` 常驻内存。所有评测脚本按父场景**分块流式推理**（如 `chunk = 16` 或 `32` 父场景），及时释放中间张量，降低并发时的峰值内存占用。
4. **独立持久流水线与断点续训**：
   - 编写独立于聊天窗口/终端存活的持久控制器 `tools/rev_supp_20261207/local_queue_controller.py` + PowerShell 启动器 `start_local_queue.ps1`（独立日志与输出目录，互不覆盖，实时持久化 `QUEUE_STATUS.json` 与 PID）。
   - 训练任务**每轮原子保存最新恢复点**（模型权重 + Adam + Python/NumPy/Torch CPU&CUDA RNG 状态）及**每 32 轮不可变里程碑**（`epoch_032.pt, ..., epoch_256.pt, ..., epoch_512.pt`），恢复前先核对存活进程与 `DONE.json` SHA-256，防止重复派发同一任务。
   - 沿用原稿确定性精度口径（`highest`, `allow_tf32=False`, `cudnn.deterministic=True`）；若启用 `B1` 单右端等价求解，须先通过 `WP-23` 回归检验并在 `CONFIG.json` 中显式记录。
5. **定时巡检任务（用户 2026-12-07 明确要求）**：
   - 建立周期性定时检查任务（推荐每 **30 分钟**一次：优先使用 Windows 计划任务 `schtasks` 或独立后台 PowerShell watchdog，以及 Codex 支持的定时巡检工具），执行 `tools/rev_supp_20261207/watchdog_check.py`。
   - 每次巡检核查并追加记录到 `handoff/codex_taes_tsp_20261207/WATCHDOG_LOG.md`：① 控制器与各 worker PID 是否存活；② 实时 GPU 利用率 / 显存与物理内存百分比；③ `C:` 与 `G:` 剩余空间；④ `TASKS_STATE.json` 中各 WP 状态、最新保存 epoch、已完成 `DONE.json` 数；⑤ 若控制器意外退出或有僵尸任务且资源 `< 85% RAM / < 90% GPU`，自动清理僵死记录并拉起控制器接续流水线（严禁重复启动健康任务）。

---

## 6. 统一实验、指标与回执口径

### 6.1 防泄漏与 SNR 分层
- **划分单位**：严格按物理父场景 `scene_id` 隔离（同一父场景的 8 脉冲、3 机制、4 状态、强度变换永不跨集）。
- **SNR 三分层（强制统一）**：
  - 极端 SNR：`[-30, -20) dB`（**不含 `-20 dB`**）；
  - 普通 SNR：`[-20, 0] dB`（**含 `-20 dB`**）；
  - 正 SNR：`> 0 dB`（单列）。
- **机制报告**：除专门单机制专题外，所有主表与消融必须输出 **`ISDRJ`、`ISRRJ`、`ISCRJ` 各自读数 + 三机制等权均值**。

### 6.2 标准 2D CA-CFAR 几何（锚定 `paper2/radar_eval.py:90-136`）
- 波形：$B=30\text{ MHz}, f_s=60\text{ MHz}, T_p=10\ \mu\text{s}, N_p=600, N=1800, P=8, \mathrm{PRI}=30\ \mu\text{s}, \mathrm{PRF}=33.333\text{ kHz}$；
- 有效脉压延迟：$0\le k\le 1200$（`1,201` 距离单元）；
- 2D CA-CFAR：距离保护 `12`、距离参考 `24`（`r_outer = 36`），多普勒保护 `1`、多普勒参考 `2`（周期卷绕），参考单元数 $N_r = (73\times 7) - (25\times 3) = 436$，名义单元 $p_0=10^{-6}$（$q_0 = 10\log_{10}[N_r(p_0^{-1/N_r}-1)] \approx 11.47\text{ dB}$）；
- 有效检测格：`valid[:, 36:1165]`，每帧 `1,129 × 8 = 9,032` 个有效单元（独立白噪理论帧虚警 $1-(1-10^{-6})^{9032} \approx 0.90\%$）；
- **目标命中容许区**：从既有评测脚本（`tools/paper2_baseline_suite/equal_pfa_suite.py` / `paper2/evaluation_1103_v4.py`）精确读取并固化到 `WP00_protocol/PROTOCOL_SPEC.json`，全套新实验 100% 沿用一致口径。

### 6.3 统一核心指标字典
- **检测**：名义 `(P_D, FA_frame)` + 独立校准 `(target_FA ∈ {1%, 2%, 5%, 10%}, P_D, realized_FA_frame)` + 半对数 ROC & `pAUC@[0, 0.10]` + 精确等实测 FA 插值 $P_D$；
- **对比度与误差**：$E_U$、`SJRIF`（保留原口径）+ **`FPSR`**（`false_peak_suppression_db`，主瓣外假峰抑制比）+ **`PSLR` / `ISLR`** + 干扰能量抑制比 `JSR_imp`；
- **目标增量保真（Eq. 8）**：总 $D_S$ = 公共复增益误差 $|g-1|^2$（拆幅度 $(r_g-1)^2$ + 相位 $2r_g(1-\cos\vartheta)$）+ 正交形状误差 $\|\mathbf Q\|_F^2/\|\mathbf S\|_F^2$；**均值与中位数（及改善父场景占比）并报**；
- **透明性与背景**：纯噪声 $E_\epsilon$、干净含目标 $E_{10}$、合并 $E_0$、残差功率相对 $\mathrm{Exp}(1)$ 的 K-S / A-D 统计量；
- **不确定度**：单 seed 值 + 多 seed **均值 ± SD**；父场景联合 bootstrap（`4,000` 次）95% CI + 层次 bootstrap（跨 seed + 跨父场景）+ **Holm–Bonferroni** 多重比较校正。

### 6.4 统一 `DONE.json` 回执格式
每个 `WP` 完成后必须在各自 `output_dir/DONE.json` 原子写入：
```json
{
  "wp_id": "WP-XX",
  "state": "COMPLETED_VERIFIED",
  "host": "DESKTOP-RHKS2SI",
  "gpu_name": "NVIDIA GeForce RTX 4060",
  "gpu_uuid": "GPU-d23ab9c1-073a-1ae7-92a6-7690b8f578d3",
  "started_utc": "...",
  "completed_utc": "...",
  "elapsed_seconds": 0.0,
  "git_head": "cabd61d...",
  "source_sha256": {},
  "input_sha256": {},
  "output_sha256": {},
  "key_metrics": {},
  "acceptance_checks": {"check_name": true},
  "notes": ""
}
```

---

## 7. 全套 27 个可执行工作包逐项规格（`WP-00` – `WP-25`，含 `WP-12A/12B`）

### Wave 0：环境、资产同步与协议锁定

#### `WP-00` 协议锁定、缺失权重只读拉取与源码审计 `[P0 | CPU+SCP | ~0.5 h]`
- **脚本**：`tools/rev_supp_20261207/wp00_protocol_audit.py`
- **输出**：`outputs/rev_supp_local_20261207/WP00_protocol/`
- **步骤**：
  1. 创建 `_tmp/` 并验证 `TMP/TEMP/TORCH_HOME` 均在 `G:`；检查 `C:` 未被占用。
  2. 执行一次性只读 `scp`（仅拷贝第 2.2 节 `[NEED_SCP]` 列表的 `.pt` 文件，总计 `< 15 MB`）至 `outputs/rev_supp_local_20261207/_frozen_imports/`，核验 `seed_97/epoch_512.pt` 的 SHA-256 严格等于 `432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed`，核验本地 `dev.npz` 与 `cvednet_e320.pt` SHA-256。
  3. 自动从源码导出 `PROTOCOL_SPEC.json`（含训练 512 父场景全部采样范围、CFAR 窗几何、`9,032` 有效单元、目标命中容许窗精确代码与数值示例）、`MODEL_IDENTITY_TABLE.csv`（六方法历史端点身份）、`PARENT_OVERLAP_MATRIX.csv`（train / dev / cal / eval / main145 / dense150 / width55 / width1450 / topic4 / controlled48 父 ID 交集矩阵）、`ENV_SNAPSHOT.json`。
  4. 核验 `window_head` 核宽为 `3` 及 `alpha` 后两项为 `log(...)`，写入 `SOURCE_VS_MANUSCRIPT_DIFF.md`。
- **验收**：所有已有/导入冻结权重 SHA 100% 匹配；`PROTOCOL_SPEC.json` 可独立还原检测掩膜与 `9,032` 单元计数；在 `seed_97/epoch_512.pt` 上跑一次 `DEV256` 冒烟复核，与 `v16` 记录（`P_D=88.28%, FA=6.38%, SJRIF=11.1907, D_S=0.05112, E_U=0.04020`）一致！

---

### Wave 1：零重训全景诊断、物理摸底与求解提速（全部约 10–13 h，馈送 `Gate-1`）

#### `WP-23`（**Wave 1 首个运行！**）分模块耗时 Profiling、`B1` 单右端等价求解加速、FLOPs & 显存 `[P0 | ~0.5 h | Opus T10 + EXP-05]`
- **脚本**：`tools/rev_supp_20261207/wp23_profiling_and_solver.py`
- **输出**：`outputs/rev_supp_local_20261207/WP23_profiling/`
- **内容**：
  1. 对比 5 种 Stage 1 求解后端（冻结 `seed 97 / 512` 权重）：
     - `B0`（原版）：`complex128` `solve(normal, basis.mH)`（`16×1800` RHS）；
     - **`B1`（代数等价单右端）**：`complex128` `solve(normal, basis.mH @ yd[..., None])`（`16×1` RHS）；
     - `B2`：`complex128` Cholesky（`linalg.cholesky_ex` + `cholesky_solve`）；
     - `B3`：`complex64` 单右端 + 1 步混合精度迭代精化；
     - `B4`：`complex64` 纯单右端（无迭代精化）。
  2. 在 `DEV256` 上检验 `B1`–`B4` 相对 `B0` 的：**前向输出最大相对误差**（fp64 内部 & fp32 输出）、**端到端反向传播全参数梯度最大相对误差**（用于批准 `B1` 加速 Wave 2–4 训练！）、**单轮 256-record 训练吞吐（`s/epoch` 实测！）**。
  3. 在本机 **RTX 4060** 上按 5 轮随机顺序（每轮 5 预热 + 40 计时，`torch.cuda.synchronize()`）测 **1 / 8 / 64 脉冲**中位耗时、分模块耗时（特征 U-Net、选峰、FFT 模板生成、去斜窗、Gram、Solve、Stage 2）、MACs/FLOPs 与峰值显存 `max_memory_allocated()`（附单核/多核 CPU 耗时）。*Wave 3 完成后追加新 SOTA 基线同卡重测。*
- **验收**：`B1` vs `B0` fp64 前向相对误差 `< 1e-11`、梯度相对误差 `< 1e-10`、DEV256 指标完全一致；明确标注 `RTX 4060 (local)` 绝不混入旧 `RTX 5060 Ti` 表。

#### `WP-01` 完整半对数 ROC、精确等虚警插值、pAUC 与主瓣外对比度 `[P0 | ~0.8 h | EXP-01]`
- **脚本**：`tools/rev_supp_20261207/wp01_roc_and_contrast.py`
- **内容**：
  1. 在 `evaluation/test.npz`（2,048 父场景 × 3 机制）保存冻结 `Hybrid (97/512)`、`Stage 1 of Hybrid`、`PlainUNet (17/256)`、`U-Net-Tail (17/256)`、`CVED-Net (e320)`、`Max-TF`、`GMM-OMP` 的逐帧最大 RD-CFAR 检验统计量（`y11` 目标窗、`y01` 无目标有效区）。
  2. 扫描密集门限生成半对数 ROC（实测帧 FA `1e-3 -> 0.25`），计算 **`pAUC@[0, 0.10]`** 及**精确等实测 FA = `1%, 2%, 5%, 10%`** 处的插值 $P_D$ 与 4,000 次父场景配对 bootstrap CI。
  3. 同步计算 `SJRIF`、**`FPSR`（`false_peak_suppression_db`）**、`PSLR`、`ISLR`、脉压 `SIR_out` 与时域 `JSR_imp`，定量说明 `−3.92 dB` 主瓣肩部限幅效应。
- **交付**：`ROC_2048.csv`、`EQUAL_FA_INTERP.csv`、`CONTRAST_METRICS.csv`、图 `Fig_ROC_2048.{png,pdf}`（600 DPI）。

#### `WP-02` 理论界紧性、Gram 条件数与互补误差/算子切换分解 `[P0 | ~0.5 h | TSP 必杀]`
- **脚本**：`tools/rev_supp_20261207/wp02_theory_tightness.py`
- **内容**：
  1. **式 (19) 上界紧性**：在 `DEV256` 与 `evaluation`（四状态 $\mathbf y_{00},\mathbf y_{10},\mathbf y_{01},\mathbf y_{11}$）计算 `LHS = ||j_hat_1||^2 / ||y||^2` 与 `RHS = (K * sigma_hat^2 / (N * lambda_min^2)) * sum(rho_k)`，断言零违背（`max(LHS/RHS) <= 1 + 1e-12`），输出分位数比值（P50/P90/P99/Max）与双对数散点图。
  2. **Gram 条件数改善**：统计 $\kappa(\mathbf B^H\mathbf B)$ vs $\kappa(\mathbf B^H\mathbf B+\boldsymbol\Lambda)$ 的 CDF 与分位数。
  3. **式 (20) 两式精确能量分解**：
     - 第一式 $\widehat{\mathbf u}_1 - \mathbf u = \mathbf e_{\mathrm{shrink}} + \mathbf j_\perp - \mathbf P(\mathbf s+\boldsymbol\epsilon)$：校验代数重构残差 `< 1e-10`，统计三项能量占比，并计算 Stage 2 修正 $\boldsymbol\delta_2$ 在 $\operatorname{span}(\mathbf B)$ 内（抵消收缩偏差）与 $\operatorname{span}(\mathbf B)^\perp$（抵消 $\mathbf j_\perp$）的投影占比！
     - 第二式 $\boldsymbol\eta_1 = -\mathbf P_1\mathbf s - (\mathbf P_1 - \mathbf P_0)\mathbf y_{01}$：校验精确成立，按 SNR/JSR 统计**直接削减 $-\mathbf P_1\mathbf s$** 与**算子切换 $-(\mathbf P_1-\mathbf P_0)\mathbf y_{01}$** 的能量比及交叉项分布。
- **交付**：`BOUND_TIGHTNESS.csv`、`GRAM_COND.csv`、`EQ20_DECOMP.csv`、四联图 `Fig_theory_verify.{png,pdf}`。

#### `WP-03` 160 dB 动态范围复数缩放等变性扫描 `[P1 | ~0.3 h | TSP 必杀]`
- **脚本**：`tools/rev_supp_20261207/wp03_equivariance_sweep.py`
- **内容**：在 `DEV256` 上对输入施加 $c=|c|e^{j\varphi}$，$|c|\in\{10^{-4},10^{-3},10^{-2},10^{-1},1,10,10^2,10^3,10^4\}$、随机 $\varphi\sim\mathcal U[0,2\pi)$，对比 `Hybrid`、`PlainUNet`、`U-Net-Tail`、`CVED-Net`（Wave 4 补入 `stage2_biased_crelu` 与 `TC-EqCUNet`）的相对等变误差 `||F(cy) - cF(y)||_2 / (|c| ||F(y)||_2)`（均值/P95/Max）与检测稳定性。
- **验收**：`Hybrid` 在全 160 dB 范围内均保持单精度舍入量级（`~1e-6`）。

#### `WP-04` 候选时延 $\tau_k$ 与局部窗 $\mathbf m_k$ 相对冻结真值分量的对齐统计 `[P0 | ~0.6 h | Opus T6 | 零新波形生成]`
- **脚本**：`tools/rev_supp_20261207/wp04_delay_window_matching.py`
- **内容**（**直接读取已冻结数据，不编写新波形生成器**）：
  1. 优先读取 `data/hybrid_condition_master_20261127/STRUCTURAL_METADATA.json.gz` 中已存档的结构元数据；对 `data/paper2_1103/dev.npz`，**直接从冻结分量张量 `j` 提取**真实干扰支撑掩膜 `|j| > 0` 与无噪纯分量匹配滤波峰值延迟 `|j ⋆ p_tilde|`（自动包含频偏等效偏移 $-\nu_j/\mu$；若 `STRUCTURAL_METADATA` 含名义延迟参数则同步报双口径）。
  2. 对 `DEV256` 全部受扰脉冲提取冻结 `Hybrid` 的整数锚点 $n_k$、微调后连续时延 $\tau_k$、窗 $\mathbf m_k(t)$、证据比 $\rho_k$、正则 $\lambda_k$、复系数 $|\widehat c_k|$。
  3. 筛选活跃原子（报告多种阈值：`top-M_active` / $|\widehat c_k|$ 能量累计 90% / $\lambda_k < \lambda_{\mathrm{th}}$），统计最近邻时延误差直方图与 CDF（均值/中位数/P95），并对比 **微调前 $n_k$ vs 微调后 $\tau_k$** 的亚采样误差改善。
  4. 统计聚合窗 $\max_k \mathbf m_k(t)$ 与能量加权窗相对真实干扰支撑 `|j| > 0` 的 **IoU / Dice / Precision / Recall / ROC-AUC**（按 ISDRJ / ISRRJ / ISCRJ 与 JNR 分层）。
- **交付**：`DELAY_MATCH_STATS.csv`、`WINDOW_IOU_STATS.csv`、图 `Fig_delay_window_cdf.{png,pdf}`。

#### `WP-05` 物理可解释性全景图 + 2D RD 对比 + ISDRJ/ISCRJ 全机制补图 `[P0 | ~0.5 h | EXP-03]`
- **脚本**：`tools/rev_supp_20261207/wp05_interpretability_figs.py`
- **内容**：
  1. **Stage 1 字典解剖四联图**：按确定性规则（`ISDRJ/ISRRJ/ISCRJ` 各自按 SJRIF 排序取中位父场景，绝不主观挑图）绘制：① 时域 I/Q & STFT 时频图（`y, j, j_hat_1, delta_2, u_hat, u`）；② $K=16$ 时间窗热图 $\mathbf m_k(t)$ 叠加真实切片边框；③ 逐原子 $(\rho_k, \lambda_k, |\widehat c_k|)$ 气泡图（标色：真干扰 / 噪声 / 目标重叠原子）；④ 脉压残留对比。
  2. **脉冲级标量门 $\alpha$ 四状态分布图**：$\mathbf y_{00},\mathbf y_{10},\mathbf y_{01},\mathbf y_{11}$ 小提琴图 + SNR×JSR 热图。
  3. **2D 距离–多普勒（RD）伪彩全景对比图**（统一 dB 色标、标出真实目标窗与 CFAR 虚警点）。
  4. 补齐 **`ISDRJ` 与 `ISCRJ`** 的检测热图、恢复误差与帧虚警曲线（与原 `ISRRJ` 共标尺；直接复用 `manuscript/v14_seed97_512/tables/` 中的 `FRESH_CONDITIONS_512.csv` / `MAIN_SIX_METHODS.csv` 即可）。

#### `WP-06` CFAR 背景噪声统计保真度检验与 4 种 CFAR 即插即用 `[P0 | ~0.9 h | EXP-02 + R1-M1]`
- **脚本**：`tools/rev_supp_20261207/wp06_noise_stats_multicfar.py`
- **内容**：
  1. 分离 $\Omega_{\mathrm{clean}}$（未受扰区）、$\Omega_{\mathrm{jam}}$（受扰无目标 `y01`）、纯噪 `y00`，统计原始噪声 vs `Hybrid` vs `Stage 1` vs `U-Net` vs `U-Net-Tail` vs `CVED-Net`：
     - I/Q 实虚部圆对称性（方差比、相关系数）；
     - RD 功率相对理想 $\mathrm{Exp}(1)$ 的 **CCDF 尾部（$10^0\to 10^{-5}$）**、Q-Q 分位数、**K-S 与 A-D 统计量及 p 值**、偏度、峰度；
     - 脉内快时间归一化自相关 $|R[\Delta n]|$（$\Delta n = 1..16$，检验白化度）。
  2. 将同一恢复输出零修改接入 **4 种 2D CFAR**：**CA-CFAR、GO-CFAR、SO-CFAR、OS-CFAR（$k=\lfloor 0.75 N_r\rfloor$）**，在 2,048 场景双报名义门限（对应 $p_0=10^{-6}$）与独立 1,024 校准（`1%, 2%, 5%, 10%`）工作点。
- **交付**：`NOISE_DIST_STATS.csv`、`NOISE_ACF.csv`、`MULTI_CFAR_2048.csv`、四联图 `Fig_noise_cfar.{png,pdf}`。

#### `WP-07` 下游雷达参数估计精度（测距/测速 RMSE、积累损失）与 CRLB `[P1 | ~0.7 h | TAES 必杀]`
- **脚本**：`tools/rev_supp_20261207/wp07_param_estimation_crlb.py`
- **内容**：在 `SNR ∈ [-25, +15] dB`（代表性步长）× `JSR ∈ {0, 20, 35} dB`（256 父场景/格，三机制），测：① 亚采样测距 RMSE（零填充/抛物线插值，m）；② 8 脉冲多普勒峰频 RMSE（Hz，并列单帧输出与配对增量 $\mathbf D$）；③ 相参积累 SNR 损失（dB，相对理想 $36.81\text{ dB}$）；叠加**同噪声无干扰参考**与 **LFM 高 SNR CRLB 参考线**。

#### `WP-08` 零重训 $(T_w, K)$ 正交解耦扫描（复用冻结宽度组件） `[P0 | ~1.2 h | Opus T4 + EXP-04a]`
- **脚本**：`tools/rev_supp_20261207/wp08_tw_k_sweep.py`
- **内容**：**直接复用既有冻结组件 `data/hybrid_condition_master_20261127/` 中的切片宽度评测分量**（与原稿 55 格 / 1,450 格完全同源，零新波形生成），利用 Stage 1 原子共享权重特性构造不修改冻结权重的动态 `K` 推理器（使用 `B1` 单右端提速），扫描：
  - 既有注册宽度 $T_w \in \{0.10, 0.30, 0.60, 0.90, 1.20\}\ \mu\text{s}$（若组件含更多档位一并覆盖）
  - $K \in \{4, 8, 12, 16, 20, 24, 32, 48, 64\}$
  - 既有注册重复次数 $M$（如 $M=2$ 等）、能量口径 `JSR = 20 dB`、`SNR ∈ {-20, -10, 0} dB`（三机制）
  - 记录 $P_D$、FA、$E_U$、$D_S$、`FPSR`、纯噪声 $E_\epsilon$、冻结分量 `|j|>0` 连通段数 $N_{\mathrm{seg}}$、字典外残余比 $\|\mathbf j_\perp\|_2^2/\|\mathbf j\|_2^2$、单脉冲耗时。
- **验收**：定量检验“$K$ 增大能否单调压低 `0.10–0.30 μs` 虚警与 $\|\mathbf j_\perp\|^2$，且纯噪声 $E_\epsilon$ 保持极低”。

#### `WP-09` 正 SNR 干净目标 $E_0=0.12847$ 阶段与 8-Seed 归因拆解 `[P0 | ~0.5 h | EXP-04b]`
- **脚本**：`tools/rev_supp_20261207/wp09_pos_snr_e0_decomp.py`
- **内容**：在干净含目标态 $\mathbf y_{10}$ 沿 `SNR ∈ [-20, +20] dB`（步长 2 dB，256 父场景）分别统计 `Stage 1 only` 与 `Stage 1+2` 的 $E_{10}$、$D_S$（幅/相/形）、$\max_k \rho_k$、对应原子窗占空比 `masks.mean(-1)`、$\min_k \lambda_k$ 与标量门 $\alpha$；并横向对比 **全部 8 个 512 轮 seed 与 8 个 256 轮 seed**（解释 `seed 67/256` 为 `0.03605` 而 `seed 97/512` 为 `0.12847` 的精确成因）。

#### `WP-12A` 全部 8 个冻结 512 轮 Hybrid Seed 全评测（消 8 选 1 偏差） `[P0 | ~2.0 h | R2-M1]`
- **脚本**：`tools/rev_supp_20261207/wp12a_hybrid_8seed_eval.py`
- **内容**：对冻结的 `seed ∈ {17, 29, 41, 53, 67, 79, 97, 109}` 第 512 轮权重（均用 `B1` 等价加速），统一评测 `1,024 校准 + 2,048 独立评价` 与 `145 格主表`（分层报极端/普通/正 SNR），输出**逐 seed 读数 + 8-seed 均值 ± SD + `seed 97` 排名分位**。

#### `WP-17`（**Wave 1 零样本摸底，核心 Gate-1 输入！零新波形生成**）冻结分量跨场景重配对（解耦时延/多普勒）与脉间平稳/相参残余检验 `[P0 | ~1.0 h | 源码新发现]`
- **脚本**：`tools/rev_supp_20261207/wp17_frozen_repairing_cpi.py`
- **纯线性重组方法**（**严禁编写新干扰波形生成器！**直接读取已冻结 `evaluation/test.npz` 与 `dev.npz` 中分离保存的 `(s, j, epsilon)` 张量，在保持原始分量边际分布与 SHA-256 严格不变的前提下做受控重配对）：
  - **Set A — 跨父场景重配对（等效异址 / 解耦目标与干扰到达时间及多普勒）**：保持父场景 `i` 的冻结分量 `j_i` 与 `epsilon_i` 原样不变，按确定性错位排列与**另一独立父场景 `i'` 的冻结目标回波 `s_{i'}`** 线性叠加 `y = s_{i'} + j_i + epsilon_i`（目标参考 `u = s_{i'} + epsilon_i`），按两者脉压主峰相对位置分为 3 个子区：**干扰超前目标**、**重度交叉重叠**、**干扰滞后分离**（每区统计 $P_D$、FA、$E_U$、$D_S$、`FPSR`），验证接收端恢复器是否依赖“目标与干扰同址/同多普勒”的统计捷径。
  - **Set B — 脉间平稳/相参残余累加检验**：保持冻结 `j` 中首个非零受扰脉冲 `j_p0` 原样不变，沿 8 脉冲慢时间维复制并乘以单位模线性相位因子 `exp(j 2π f_ref p T_r)`（保持逐脉冲能量严格不变，区分 `f_ref` 靠近/远离目标多普勒两档），检验接收端逐脉冲残余经 8 脉冲慢时间 FFT 相参累加后的 2D CFAR 虚警与目标保真表现。
  - **Set C — 受扰脉冲占比分层**：直接在冻结 `(s, j, epsilon)` 上保留 `k ∈ {1, 2, 4, 6, 8}` 个受扰脉冲（其余脉冲置 `j = 0`），按受扰占比分层统计。
- **测试对象**：Wave 1 测冻结 `Hybrid (97/512)`、`PlainUNet`、`U-Net-Tail`、`CVED-Net`、`Max-TF`、`GMM-OMP`；Wave 4 结束后追加所有新训模型。

#### `WP-18` 多目标线性叠加（强弱遮蔽）与支撑重叠率分层 `[P1 | ~1.0 h | Opus T8 + EXP-10 | 零新波形生成]`
- **脚本**：`tools/rev_supp_20261207/wp18_multitarget_overlap.py`
- **内容**（**仅复用既有冻结张量**）：
  1. 直接评测既有冻结 `data/dev_confirmation_two_target.npz`（单脉冲波形保真指标）。
  2. 在冻结 `evaluation/test.npz` 上将 2 个或 3 个不同父场景的**冻结目标回波按幅度比线性叠加**（`s_multi = s_i + α s_{i'}`），固定弱目标 SNR 分桶（约 `−22 / −18 dB`），扫描强目标相对强弱比 `ΔSNR ∈ {0, 10, 20, 30} dB` 与自然/分层距离间隔 `ΔR`（`0.1` 至 `4.0 T_p`），独立统计**弱目标 $P_D$ 与 $D_S$**、强目标保留率、帧 FA。
  3. **支撑重叠率精确分层**：按实测重叠比 `|supp(s) ∩ supp(j)| / |supp(s)|` 将冻结场景与 `WP-17` 重配对场景分为 5 档（`0%, (0,25%], (25,50%], (50,75%], (75,100%]`），输出各档 $P_D$、FA、$D_S$（幅/相/形）。

#### `WP-19` 接收端前端失配（对比 `U-Net-Tail` 衰减率）、频率失谐、ADC 量化与冻结分量叠加 `[P1 | ~1.5 h | Opus T7 + EXP-11 | 零新波形生成]`
- **脚本**：`tools/rev_supp_20261207/wp19_receiver_impairments.py`
- **内容**（全部为对冻结 `(s, j, epsilon)` 与接收机匹配模板 `p_tilde` 的纯接收端扰动）：
  1. **接收端模板幅相标定误差（重点与 `U-Net-Tail` 对比衰减速率！）**：幅度纹波 `±1, ±2, ±3 dB`；调频斜率标定误差 `0.2%, 0.5%, 1%, 2%, 5%`；二/三次非线性相位误差（RMS `5°, 10°, 20°, 30°`）；加性模板噪声 `SNR_tpl ∈ {15, 20, 30} dB`。
  2. **频率失谐鲁棒性**：对冻结干扰分量施加单位模载频旋转 `j * exp(j 2π Δν t)`（`Δν ∈ {0, ±0.1, ±0.2, ±0.5, ±1.0, ±2.0, ±5.0} MHz`），测接收端在频偏超出训练范围时的退化拐点。
  3. **接收机硬件非理想性**：I/Q 通道幅相不平衡（幅度 `0.5/1/2 dB`，正交相位 `2°/5°/10°`）；ADC 均匀量化 **`4/6/8/10/12 bit`** + **`3σ/5σ` 饱和限幅**。
  4. **多分量归一化线性叠加**：将两个不同模式/不同父场景的冻结 `j` 张量按等能量叠加 `j_mix = (j_a + j_b) / sqrt(2)`（`ISDRJ+ISRRJ`、`ISRRJ+ISCRJ`、双 `ISRRJ`）。

#### `WP-20` 接收机背景噪声与杂波模型失配（K / Weibull 杂波 & AR(1) 有色噪声） `[P2 | ~1.0 h | EXP-12]`
- **脚本**：`tools/rev_supp_20261207/wp20_clutter_colored_noise.py`
- **内容**：保持冻结 `s, j` 不变，仅替换接收机背景噪声 `epsilon` 为标准 **K 分布**（$\nu\in\{0.5, 1, 2, 5\}$, `CNR ∈ {0, 10, 20} dB`）、**Weibull 杂波**或 **AR(1) 有色复高斯噪声**（$\rho\in\{0, 0.3, 0.6, 0.85\}$），记录稳健噪声底 $\widehat\sigma^2$ 估计偏差与 `CA-CFAR` vs `OS-CFAR` 性能。

---

### `GATE-1` 决策检查点（Wave 1 结束后必出报告！）
- 生成 `outputs/rev_supp_local_20261207/GATE_1_REPORT.md`，汇报 4 项实测结论：
  1. `WP-23`：`B1` 单右端是否通过误差验收？本机 RTX 4060 单轮训练实测耗时（`s/epoch`）及 Wave 2–4 **精确重估总小时数**；
  2. `WP-17`：冻结 `Hybrid` 在 **SOJ 异址** 与 **脉间全相参 CPI** 下是否严重掉点（如 `ΔFA > +15 pp` 或 `ΔP_D < -10 pp`）？
  3. `WP-08`：推理期 $K$ 扩容至 `24/32/48/64` 后，`0.10 μs` 极窄切片虚警从 `99.22%` 降到了多少？
  4. `WP-09`：正 SNR $E_0=0.12847$ 是 Stage 1 还是 Stage 2 主导？跨 8 seed 范围如何？
- **动作**：若无严重崩溃且 `B1` 验收通过，自动/经确认进入 Wave 2；若 SOJ/全相参崩溃严重，向用户建议是否在 `WP-24` 扩充训练分布。

---

### Wave 2：核心因果性与 512 轮公平主对照训练

#### `WP-10` 同架构三参考监督范式受控实验 `[P0 | 训练 | EXP-06 + R2-M2]`
- **脚本**：`tools/rev_supp_20261207/wp10_supervision_control.py`
- **配置**：同 512 父场景训练集（`data/paper2_1103/train.npz`）、同 Adam 与余弦调度、**3 seed（`17, 41, 97`）× 256 轮**（`seed 97` 可选延至 512 轮核验平台）：
  - 架构：`ReCoVP-Hybrid`（57.5k）与 `PlainUNet`（59.7k）；
  - 3 种监督参考：① `ref_clean`（无噪 $\mathbf S$）；② `ref_indep`（独立噪声 $\mathbf S+\mathbf E'$，验证 2.2 节退化定理）；③ `ref_same`（同噪声 $\mathbf U=\mathbf S+\mathbf E$，复用已有同 seed 256 轮权重免重复训）；
  - 附加 **未加权纯 `L_wav` 组**（`Hybrid` `seed 17`，区分 Eq. 5 理论 MMSE 与 Eq. 24 加权多损失）。
- **评测**：145 格主表 + 独立 2,048 ROC（1/2/5/10%）+ 背景 K-S 距离 + $D_S$（幅/相/形）+ `WP-18` 双目标弱目标存活率。

#### `WP-12B` 512 轮多 Seed 公平对照 + `TC-EqCUNet` 黄金对照 `[P0 | 训练 | EXP-07 + R2-M1]`
- **脚本**：`tools/rev_supp_20261207/wp12b_fair_cnn_controls.py`
- **配置**：统一 **3 seed（`17, 41, 97`）× 512 轮（24,576 步，同步保留 256 轮快照）**，与 `Hybrid` 同 seed（`17, 41, 97`）一一配对，形成完整能力阶梯：
  1. `PlainUNet`（~59.7k，实值 2-ch I/Q，无尾峰损失，无模板）；
  2. `PlainUNet-Tail`（~59.7k，加 $\mathcal L_{\mathrm{tail}}$，若导入 optimizer 可从 256 续训至 512）；
  3. **`PlainUNet-Template`（~59k）**：在 `PlainUNet-Tail` 输入拼接 4 路相位不变匹配特征 $\boldsymbol\phi_n$（隔离“模板特征”对实值 CNN 的收益）；
  4. **`TC-EqCUNet`（~58k，黄金对照）**：与 `Hybrid` 相同的**无偏置复数等变 U-Net + 相位不变幅度门 $\mathbf g$ + 脉冲标量门 $\alpha$ + 4 路匹配特征 $\boldsymbol\phi_n$，唯一去掉闭式 VP 投影**（严格校验有效实参数 `≤ 59,700`）。
- **评测**：145 格主表 + 独立 2,048 ROC + 55 格宽度 + `WP-06` 噪声统计 + RTX 4060 同卡耗时；输出单 seed + 3-seed 均值 ± SD + 与 `Hybrid` 的配对差。

---

### Wave 3：现代 SOTA 基线与 512 轮对称单阶段消融

#### `WP-13` 现代 SOTA 基线复现与公平对比 `[P0 | 训练 | Opus T1 + EXP-09]`
- **严格禁令**：**禁止实现或运行 `MCA-ADMM / MCA-ADMM-Net / FNet`！**
- **脚本**：`tools/rev_supp_20261207/wp13_sota_baselines.py`（模型实现放 `tools/rev_supp_20261207/baselines/`，附 `SOURCE_AND_FORMULA_AUDIT.md` 逐项核对公式与偏离）。
- **必做基线**（同 512 父场景训练集、3 seed `17, 41, 97`、256 轮 + 主变体延至 512 轮）：
  1. **`CV-FISTA-Net` [12]**（*IEEE TAES 2026*，最高优先）：复值 FISTA 迭代展开网络。做 **参数匹配版（~60k）** + **标准版**，并在 `seed 17` 上扫迭代步数 **$L \in \{4, 8, 12, 16\}$**（绘“步数 vs FA/PD/延迟”对比一步闭式 VP！）。
  2. **`MREDNet` [9]**（*Signal Processing 2024*）：多残差编解码器（**同噪声监督 + 原无噪监督双报**）。
  3. **`CV-Attn-UNet` [10]**（*Remote Sensing 2024* 思路）：复值注意力 / 轻量 Transformer 编解码（~60k 匹配版）。
  4. **传统基线强化**：`Max-TF` [4] 与 `GMM-OMP` [6] 在 `DEV256` 做超参网格调优确认 + 已有 **`Oracle BCS`**（`paper2/vendor/baselines_1103/bcs.py`，**显式标注非盲支撑上界**）。
- **可选加分基线**（时间充裕时追加）：`CV-LISTA-CP`（~60k 轻量展开第二对照）、波形域自适应匹配滤波 `WAMF` [7]（*IEEE TAES 2024* 思路）、逐点分类+稀疏重构 [14]。

#### `WP-15` 512 轮核心两阶段对称消融 & 参数匹配独立单阶段 `[P0 | 训练 | Opus T2 + T3]`
- **脚本**：`tools/rev_supp_20261207/wp15_symmetric_512_ablation.py`
- **配置**：**3 seed（`17, 41, 97`）× 512 轮**（保留 256 轮快照直接对比 256→512 是否漂移！）：
  1. `stage1_only_29k`：独立从头训练原宽 Stage 1（28,948 参数，仅最小化 $\mathcal L_{\mathrm{stage}}(C_1)$，无 Stage 2）；
  2. **`stage1_only_matched_58k`**：独立从头训练**加宽/扩容至 ~58k 参数**的纯 Stage 1（回答“把 Stage 2 预算全给 Stage 1 能否替代两阶段”）；
  3. `refiner_only_29k`：独立从头训练原宽 Stage 2（28,577 参数）；
  4. 与 `stage1_of_full`（完整模型同权重关 Stage 2）及 `WP-12B` 的 `TC-EqCUNet`（~58k 匹配版 Stage 2）**五者并列**更新表 5 与表 6，揭示“联合训练对 Stage 1 是反哺还是依赖”。

---

### Wave 4：样本效率、细粒度内部消融与外部跨波形验证

#### `WP-11` 训练数据规模 / 样本效率学习曲线 `[P1 | 训练 | Opus T5]`
- **脚本**：`tools/rev_supp_20261207/wp11_sample_efficiency.py`
- **内容**：从 512 训练父场景按 **Main/Extreme 1:1 分层嵌套采样**固定 5 档子集：**`12.5% (64)、25% (128)、50% (256)、75% (384)、100% (512)`**（保存 `SUBSET_INDICES.json` + SHA）。在 3 seed（`17, 41, 97`）× 256 轮（固定总 epoch，并附 1 组固定总更新步数敏感性检查）上训练 **`Hybrid`、`U-Net-Tail`、`TC-EqCUNet`、`CV-FISTA-Net (~60k)`**，绘学习曲线（带跨 seed 误差带）。

#### `WP-16` 细粒度内部消融、损失帕累托与留一机制（**三机制全报！**） `[P1 | 训练 | EXP-08]`
- **脚本**：`tools/rev_supp_20261207/wp16_fine_ablations.py`
- **硬要求**：每个变体必须报告 **`ISDRJ`、`ISRRJ`、`ISCRJ` 分机制 + 等权均值**（极端/普通/正 SNR 分层）。先跑 `seed 17` 256 轮，核心项补 `seed 41, 97` 达 3 seed（关键项续至 512 轮）：
  - **Stage 1 内部**：① `vp_fixed_ridge`（固定 $\lambda\mathbf I$, 扫 $\lambda\in\{10^{-2}, 1, 10\}$）；② `vp_learned_no_rho`（去掉物理证据比 $\rho_k$ 仅留 $v_k$）；③ `vp_nonrobust_var`（普通方差替 IDW 中位数 $\widehat\sigma^2$）；④ `vp_int_delay`（$\Delta_\tau=0$）；⑤ `vp_no_dechirp_win`（去掉去斜特征）；⑥ `vp_fixed_rect_win`（固定矩形模板窗）；⑦ `vp_fp32_solve`（训练全程 `complex64` solve）；⑧ **$K_{\mathrm{train}}\in\{8, 16, 24, 32\}$**（对比 `WP-08` 零重训扩容）。
  - **Stage 2 内部**：⑨ `stage2_single_in`（仅输入 $\widehat{\mathbf u}_1$）；⑩ `stage2_biased_crelu`（加偏置 + CReLU 破坏等变性）；⑪ `stage2_real_gated`（同参数实值残差 U-Net）；⑫ `alpha_one`（固定 $\alpha=1$，512 轮核验）；⑬ `no_dilation`（瓶颈膨胀率 `1/1/1`）。
  - **损失与帕累托**：⑭ `no_damage / no_pc / no_tail / no_aux` 补齐 3 seed；⑮ **$\omega_{\mathrm{tar}}\in\{0, 0.1, 0.3, 1.0, 3.0, 10.0\}$** 与 **$\omega_{\mathrm{tail}}\in\{0, 0.01, 0.05, 0.2, 0.5\}$** 帕累托前沿（`FA vs D_S`）。
  - **留一机制（3 机制 × 3 seed × 512 轮核验）**：留出 `ISDRJ / ISRRJ / ISCRJ`，**横向对比 `Hybrid` vs `TC-EqCUNet` vs `U-Net-Tail` vs `CV-FISTA-Net`** 的跨机制退化幅度！

#### `WP-21` 跨 CPI 长度（冻结脉冲拼接）与接收端采样率/带宽缩放迁移 `[P1 | ~8 h | Opus T9 + EXP-13 + R1-M4]`
- **脚本**：`tools/rev_supp_20261207/wp21_cross_cpi_and_scaling.py`
- **内容**（优先零新波形生成）：
  1. **Part A — 冻结脉冲跨 CPI 长度与重采样缩放（必做，零生成）**：
     - 截取/拼接既有冻结 `evaluation/test.npz` 脉冲验证 CPI 脉冲数 **$P \in \{4, 8, 16, 32\}$** 下的相参积累增益与检测稳健性；
     - 对既有冻结 `(s, j, epsilon)` 与匹配模板 `p_tilde` 同步施加多相/FFT **时频尺度重采样**（缩放因子对应等效带宽/脉宽变化如 `0.75×, 1.0×, 1.25×, 1.5×`），同步更新 Stage 1 模板缓冲区，对比 `Hybrid` vs `U-Net-Tail` vs `TC-EqCUNet` vs `CV-FISTA-Net` 的**零样本迁移**与 **10% 少样本微调**。
  2. **Part B — 跨模板参数独立检验（可选，Fail-Soft）**：若环境或策略限制独立波形合成，仅将 Part B 标记为 `DEFERRED_FOR_USER`，**不得阻塞 Part A**。
- 同时用 `WP-12B/13` 新训模型**复跑 `WP-17~20` 冻结重组与接收端失配测试**完成横向对比表！

---

### Wave 5：受控可选顶刊冲刺项 + 最终统计与复现封包

#### `WP-14` `[WAITING_USER_AUTH]` `CVED-Net`（11.02M）同数据双监督重训 `[P1]`
- **须用户明确授权后启动**。在同 512 父场景训练集上分别用无噪 $\mathbf S$ 与同噪声 $\mathbf U$ 训练 3 seed（`17, 41, 97`）× 256/320 轮（microbatch 控制 8 GB VRAM），保留旧封存 e320 对照。

#### `WP-22` `[WAITING_DATA]` 实测 / 半实物回环 / 公开杂波半实测注入验证 `[P1/P2]`
- 待用户确认是否有 SDR / AWG-ADC 实验室数据；若无，可按用户授权采用公开实测杂波/雷达背景做半实测注入（≥64 CPI），严格声明口径。

#### `WP-24` `[WAITING_GATE_1]` 条件触发：`ReCoVP-Hybrid v2` 痛点定向升级 `[P2]`
- 仅在 `Gate-1` 暴露明显瓶颈且用户授权后启动（独立目录，原 `v1` 不变）：① 训练数据增广严格通过**既有 `train.npz` `(s, j, epsilon)` 的跨父场景重配对与慢时间复制**实现（零新波形生成）；② `shared_precision_head` 增加全脉冲匹配宽度 / 边缘跳变比特征压低正 SNR $E_0$；③ 更大/自适应 $K(y)$ 改善极窄切片；④ 可选逐原子频偏微调 $\widehat\nu_k$。

#### `WP-25` 双层统计检验、统一 600 DPI 矢量图件与独立可复现封包 `[P0 | CPU ~2.5 h]`
- **脚本**：`tools/rev_supp_20261207/wp25_stats_and_package.py`
- **内容**：
  1. 计算**双层不确定度**（跨训练 seed 方差 + 父场景 bootstrap 层次抽样）与 **Holm–Bonferroni 多重比较校正**（预指定 `2% FA` 为确认性主工作点，其余标明校正后 $p$ 值）。
  2. 生成完整自包含 `Online_Resource_1.md` + 全部表/图 `source_data/*.csv` + 最小可运行推理/评测/CFAR/重绘脚本 + `SHA256SUMS.txt`。
  3. **空白目录离线验收**：复制交付包至独立空目录，验证零断链、零跨目录引用、全部图件可一键重绘。
  4. **文稿协同清单**：重绘 `Fig2`（修 `T→N`、`16→K`、删“见图 2”）；修补 `ReCoVp精简稿.md` 第 5 节与参考文献、清口语备注、统一命题编号、修表 2 实现描述、统一双语数据可用性声明与作者确认栏。

---

## 8. 推荐 RTX 4060 本地推进节奏与时间提醒

> **实测速度提醒**：RTX 4060 的 FP32 与显存带宽约为 RTX 5060 Ti 的 `~50%–65%`，FP64 更慢；在历史 RTX 5060 Ti 上旧 `16×1800` RHS 版 `Hybrid` 约为 `100 s/epoch`。因此：
> - **Wave 0 + Wave 1 零重训诊断（含 `WP-23` 的 `B1` 提速测试）只需约 10–13 小时**（1 个白天+夜间即可全部完成！）；
> - **Wave 2–4 全套 ~80–96 个训练实例在单张 RTX 4060 上体量较大**（若 `B1` 提速显著，全套约 **10–18 天**连续运行；若未提速，建议先跑完核心 `P0` 项 `WP-10, 12B, 13(主), 15` 约 **6–10 天**，或等第一篇论文在服务器 B 释放空闲后再迁移剩余 `P1` 训练！）。
> - **`WP-23` 跑完后，Codex 必须立即根据本机 RTX 4060 实测 `s/epoch` 更新 `TASKS_STATE.json` 中每个 WP 的 `est_hours_rtx4060` 并在 `GATE_1_REPORT.md` 中向用户汇报精确耗时！**

---

## 9. 论文最终 13 图 / 8 表产出映射

- **图**：`Fig.1` ISRJ 时序；`Fig.2` 修正后架构图；`Fig.3` Stage 1 字典解剖四联图（`WP-05`）；`Fig.4` 理论紧性/条件数/Eq.20 算子切换/时延误差 CDF（`WP-02,04`）；`Fig.5` 2D RD 伪彩全景（`WP-05`）；`Fig.6` CFAR 噪声 CCDF/Q-Q/自相关/$\alpha$ 分布（`WP-06,05`）；`Fig.7` 150 格检测热图（含 `ISDRJ/ISCRJ` 配套）；`Fig.8` 独立 2,048 半对数 ROC + 配对 CI（`WP-01,12,13`）；`Fig.9` 测距/测速 RMSE & 积累损失 vs CRLB（`WP-07`）；`Fig.10` $(T_w, K)$ 解耦热图 + 正 SNR $E_0$ 归因（`WP-08,09`）；`Fig.11` 样本效率学习曲线 + $\omega_{\mathrm{tar}}$ 帕累托前沿（`WP-11,16`）；`Fig.12` 实战压力测试矩阵（SOJ/全相参/双目标/模板失配对比/大频偏/量化/杂波，`WP-17~20`）；`Fig.13` 跨波形迁移 + 实测注入（`WP-21,22`）。
- **表**：`Tab.1` 完整仿真与 CFAR 几何协议（`WP-00`）；`Tab.2` 超参 + 全基线端点身份（`WP-00`）；`Tab.3` 同架构三参考监督对照（`WP-10`）；`Tab.4` 145 格全 SOTA 主表（多 seed 均值±SD，`SJRIF`+`FPSR`，`WP-12,13,14`）；`Tab.5` 独立 2,048 工作点 + 三口径 Stage 1 + 4 种 CFAR（`WP-01,06,15`）；`Tab.6` 512 轮对称消融 + 细粒度内部消融 + 留一机制（**三机制全报**，`WP-15,16`）；`Tab.7` 复杂实战场景汇总（`WP-17~20,21`）；`Tab.8` 复杂度、FLOPs、显存与同卡 RTX 4060 耗时 + `B0–B4` 求解对比（`WP-23`）。

---

## 10. Codex 执行纪律、定时巡检与交接汇报要求

1. **启动第一步（边干边问，不空转）**：先读取本文件、`TASKS_STATE.json`、`USER_OVERRIDE_LOCAL_EXEC_20261207.json` 与 `AGENTS.md`；核对本机是否已有残留子进程与部分产物（切勿重复启动健康任务）；立即部署**无硬件锁持久流水线**与**定时巡检任务（每 30 分钟写入 `WATCHDOG_LOG.md`）**，按 **物理内存 `< 85%`、GPU 利用率 `< 90%`** 准入规则启动 **`WP-00` → `WP-23` → 其余 Wave 1 任务**。
2. **单子项 Fail-Soft（永不卡死整条流水线）**：若个别子项因环境、缺少文件或策略原因无法执行，**仅把该单个子项标记为 `DEFERRED_FOR_USER` 并记录精确原因**，立即继续推进所有其余依赖已满足的 WP，绝不因此中止整个波次。
3. **状态机实时更新**：每开始/完成/失败一个 WP，原子更新 `TASKS_STATE.json` 的 `status`、`started_utc`、`completed_utc`、`done_receipt` 与关键数值，并追加一行到 `handoff/codex_taes_tsp_20261207/PROGRESS_LOG.md`。
4. **Gate-1 必须停顿汇报**：Wave 1 全部完成后生成 `outputs/rev_supp_local_20261207/GATE_1_REPORT.md`（同步摘要至 `PROGRESS_LOG.md`），用 3 句大白话 + 核心数值表汇报 `B1` 提速、跨场景重配对/平稳 CPI、$K$ 扩容、正 SNR $E_0$ 与精确 RTX 4060 耗时重估，等用户确认后再进入 Wave 2–4 训练（或按用户后续指令直接续跑）。
5. **异常处理**：遇到 OOM / 数值 NaN / 单任务失败时，保存完整错误现场 JSON（含 traceback、显存快照、最后有效检查点 SHA），自动退避/降微批次重试（保持 `RECORD_BATCH=32`，**不加全局硬件锁**），不可恢复则标记 `FAILED_NEEDS_REVIEW` 并继续其他就绪任务。
6. **GitHub 同步**：每完成一个重要波次，**仅 `git add` 本次新增的可审阅脚本、JSON/CSV 汇总、报告与任务状态**（严禁碰工作区既有未提交脏文件、严禁 `.pt/.npz`、严禁推 `origin`），提交并推送至 `paper2`（`Hxin0203/ISRJ_2`），记录远端 commit SHA。
7. **无异常中文文本**：撰写报告与论文更新时保持干净 UTF-8，无不可见 Unicode（如 `U+3000`、零宽字符），保留公式、路径、数值与 SHA 原样。
