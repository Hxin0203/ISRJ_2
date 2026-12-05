# ReCoVP-Hybrid `v16` 终极融合版审校与变更日志（`seed 97 / epoch 512`）

- **生成日期**：2026-12-04
- **主交付目录**：`g:\Files\Markdown\ISRJ_2\草稿\论文终稿_v16_融合版_seed97_512_20261204\`
- **仓库镜像目录**：`manuscript/v16_merged_seed97_512/`（同步远端：`paper2` → `Hxin0203/ISRJ_2`，严禁推送 `origin`）
- **唯一冻结主端点**：`recovp_hybrid_512_seed97/seed_97/epoch_512.pt`
- **主端点 SHA-256**：`432bef570d09f9fd87668b504d312d6840319d1afbc6020e73301141c7ac48ed`
- **历史对照说明**：`seed 67 / epoch 256`、`v14` 稿件、Antigravity `v15`、Codex `v15`、`ReCoVp精简稿.md`、`波形紧凑中英双版_v9` 及服务器 B 运行状态均未修改。

---

## 1. 融合来源对照（Antigravity `v15` 骨架 + Codex `v15` 六项精华）

| 模块 / 维度 | 主来源 | 具体融合内容 |
| :--- | :--- | :--- |
| 标题、三层痛点与三点贡献引言 | Antigravity `v15` | 顶刊问题驱动结构；全文彻底删除前期 `RSDR-Net`（原参考文献 `[16]` 移除），剩余 `[1]`–`[24]` 按首次出现严格单调递增；摘要与第 1 章零实验数值。 |
| 署名与单位栏 | Codex `v15` | 补齐真实署名与单位信息（`Xin Huang^1, Houhong Xiang^{1,*}, Bilei Zhou^2, Xiaolu Zeng^3`，HFUT / AFEWA / BIT，`hhxiang@hfut.edu.cn`，标注待作者最终确认）。 |
| 精炼双语摘要 | 融合定稿 | 在零实验数值与完整突出核心创新（物理变量投影 + 噪声感知门控 + 双阶段协同）的前提下收紧篇幅：中文 **469 字**（由 601 字收紧）、英文 **253 词**（由 262 词收紧）。 |
| 第 2 章信号模型与图 1 | Antigravity `v15` | 完整 LFM 回波与 ISDRJ / ISRRJ / ISCRJ 统一时域推导、Eq. (3) 叠加式、Fourier 谐波系数 $H_k$ 与假目标距离间隔推导；嵌入用户指定时序示意图 `Fig1_isrj_timing.png`（$T_s = 4T_w,\ \tau_f = T_g = 0$）；零实验参数泄漏。 |
| 第 3 章方法与图 2 | Antigravity `v15` + Codex `v15` 数学细节 | 采用 `波形紧凑中英双版_v9` 双语矢量架构图 `Fig2_overview_{zh,en}.{png,pdf}`（置于 3.1 节）；保留去斜、20 维脉冲门控、双精度线性求解与 $O(KN_{\mathrm{fft}}\log N_{\mathrm{fft}})$ 复杂度；吸收 3 项数学精细化：$\operatorname{tr}(\mathbf P^2)/N < K/N$ 条件期望白噪声比、Eq. (8) 在 $g=0$ 处的连续性说明、显式单位 $\tau_q = 3\text{ dB}$ 及精确值 `36.81 dB` / `λ_k ≈ 78.51`（`v_k = ρ_k = 0`）。零实验参数泄漏。 |
| 第 4 章统计严谨性与证据升级 | Antigravity `v15` + Codex `v15` 统计/表格精华 | 保留完整四专题相干性表 3（Hz 保留两位小数）与分层表 4；吸收 4 项因果审慎说明（见第 2 节）与 3 项证据升级：`wp8` $K=4\to 16$ 近零正则噪声放大 `2.15% → 6.34%` 与学习正则 $E_U$ 下降 `1.77024 → 0.38494`；**表 6 补全全部 10 行 `seed 17 / 256` × 5 列（`Ord ΔFA`, `Ord ΔE_U`, `Ord ΔD_S`, `Ext ΔFA`, `Ext ΔD_S`）**；**表 7 新增 `Per pulse (64-batch)` 列**区分吞吐均摊（`0.70 ms`，较 `CVED-Net` 快 `8.65×`）与单次调用延迟（`27.09 ms`）；4.6 节续训区间保留 3 位小数（`[0.000, +0.114]`、`[−0.049, +0.081]`）。 |
| 图 9（无 `RSDR-Net` 重绘） | 重建产物 | 基于 `source_data/figure9_paired.csv`（摘自 `INDEPENDENT_PAIRED_CI.csv` 且剔除 `RSDR-Net` 的 16 条精确记录）重绘 600 DPI PNG 与矢量 PDF，展示 `Hybrid − U-Net` 与 `Hybrid − U-Net-Tail` 及其内联差值标注。 |
| 参考文献 `[14]` 修正与体例 | Codex `v15` | 修正 `[14]` 作者姓名倒置为 `Chen Lei, Wang Ke, Pan Xiaoyi, Gu Zhaoyu, Xiao Shunping (2026)`（核对原 PDF 题头）；统一 24 篇参考文献页码 en-dash `–` 与 DOI 核查表 `REFERENCE_CHECK.md`；全文统一基线拼写 `CVED-Net`（零 `CVEDNet`）。 |
| XeLaTeX 双语 PDF 校样 | 升级版 `render_proofs.py` | 输出可编辑 `source/main_{zh,en}.tex` 并双遍编译为中文 20 页 / 英文 18 页 PDF，零 `Overfull/Underfull` 版面告警。 |

---

## 2. 吸收的四项审慎因果与统计声明

1. **Eq. (5) 与实际训练目标的区分**：明确指出闭式 Ridge 投影对应无权 MMSE 目标，而端到端训练采用加权多损失联合优化，两者分工清晰。
2. **4.3 节切片宽度扫描（`0.10 μs`）限制**：说明该扫描未独立改变候选原子数 $K$，避免把耦合效应归因为单一参数变化。
3. **4.4 节 JNR 脊线与 2% 虚警档区间解释**：声明 JNR 脊线为相关性观测而非因果证明；明确标注 2% 目标虚警档的 95% 置信区间（`[-0.34, +0.28]`、`[-0.52, +0.08]`）跨越零点——检测概率增益确立，但虚警率差值方向不确定。
4. **4.6 节正 SNR $E_0 = 0.12847$ 归因边界**：注明该单一汇总指标未单独拆解模板匹配误差与第二阶段子空间外残差修正的各自贡献。

---

## 3. 数据舍入与图表内嵌标签说明

- **`refiner_only` 普通组 `ΔFA` 95% CI**：核对 `v14/tables/HISTORICAL_ABLATION_CI.csv`，双语正文与表 6 均统一为 **`+20.83 [+17.85, +23.93]`**（非正 SNR 组上限 `23.98`）。
- **`leave_ISCRJ` 极端组 `ΔFA` 95% CI 下限**：原始 CSV 精确值为 `-0.00625`（即 `-0.625%`）。Python `f"{x:.2f}"` 采用银行家舍入（half-to-even）得 `−0.62`，而常规学术四舍五入（round-half-away-from-zero，与 `v14` 一致）得 **`−0.63`**。`v16` 表 6 保持 **`−0.63`** 并在此留痕说明。
- **`Fig2_overview_{zh,en}` 两处原始矢量内嵌标签**：按用户要求原样（字节一致）复用 `波形紧凑中英双版_v9` 中的双语总览图。其内部矢量标签包含 `B ∈ C^{T×16}`（图中 `T` 对应正文脉宽采样点数 $N$）以及历史交叉引用 `四级，见图 2` / `4 levels, Fig. 2`。已在双语图 2 题注中作透明说明；最终向期刊提交前，作者亦可通过 `v9/draw_overview.py` 可选微调重绘该两处字符。

---

## 4. `clean-user-facing-text` 文本审计与结构验收

### 4.1 `v14` 基线 vs `v16` 终稿对照

| 检查项 | `v14` 中文 | `v16` 中文 | `v14` 英文 | `v16` 英文 |
| :--- | :---: | :---: | :---: | :---: |
| 可疑不可见 Unicode (`suspicious_total`) | 9 (`U+3000`×9) | **0** | 9 (`U+3000`×9) | **0** |
| 全角空格 (`U+3000`) | 9 | **0** | 9 | **0** |
| 中文双破折号 (`double_emdash`) | — | **0** | — | **0** |
| 破折号 (`emdash`) | — | **3**（仅 `距离—多普勒`） | — | **0** |
| 摘要长度（零实验数值） | — | **469 字** | — | **253 词** |
| `RSDR-Net` 残留次数 | — | **0** | — | **0** |
| `CVEDNet` 非连字符残留 | — | **0** | — | **0** |
| 公式数 / 图片数 / 参考文献数 | — | **24 / 9 / 24** | — | **24 / 9 / 24** |
| 2–3 章实验参数泄漏 | — | **0** | — | **0** |
| 句长变异系数 (`burstiness_cv`) | 1.0142 | **1.0697** | 0.6873 | **0.7738** |
| 词汇多样性 (`lexical_diversity`) | 0.7457 | **0.7373** | 0.7895 | **0.8079** |
| 模板短语密度 (`ai_ngram_density`) | 0.0 | **0.0** | 0.0 | **0.0** |
| 本地启发式风格分 (`score` / `density_tier`) | 0.0625 (`low`) | **0.0625 (`low`)** | 0.0325 (`low`) | **0.0325 (`low`)** |

> 修订记录：初版 `v16` 英文稿检出 1 处低严重度过渡词 `Moreover,`（`ai_ngram_density = 0.0048`, `score = 0.1225`），已改写为 `"Spectral terms also add..."`，复检降至 `ai_ngram_density = 0.0`、`score = 0.0325`。

### 4.2 证据分层声明（Verifiable / Best-effort / Not established）

- **可验证（Verifiable）**：不可见字符清零（`suspicious_total = 0`、`U+3000 = 0`）、零 `RSDR-Net` 与 `CVEDNet` 残留、24 条公式与 9 幅插图引用完整（零缺图）、24 条参考文献首次出现严格单调递增、第 2–3 章零具体实验参数泄漏、所有数值锚定冻结 `seed 97 / epoch 512` 与 `v14/tables/*.csv`、XeLaTeX 双遍编译零告警。
- **尽力而为（Best-effort）**：学术文风精炼、双语逐段对齐、摘要收紧及 `stylometry` 本地启发式指标复检（`quality/text_audit.json`）。
- **未确立（Not established）**：本审计中的本地 `stylometry` 分值仅作可读性与套话密度参考，**不构成**人类作者身份证明、水印移除声明或对任何外部 AI 检测器通过率的保证；署名顺序、单位与通信邮箱仍需作者最终确认。

---

## 5. XeLaTeX PDF 校样编译与视觉复检

- **编译引擎**：MiKTeX `xelatex.exe`（2 passes each，源码 `source/render_proofs.py`）
- **中文校样**：`ReCoVP_Hybrid_终稿_v16_中文版.pdf` — **20 页**，`698,412 B`，`layout_warnings: []`
- **英文校样**：`ReCoVP_Hybrid_终稿_v16_英文版.pdf` — **18 页**，`515,289 B`，`layout_warnings: []`
- **关键排版修复**：
  1. 移除 MiKTeX 缺失宏包 `enumitem`，在 `enumerate`/`itemize` 内直接设置紧凑间距。
  2. 在表 4 脚注 `\vspace{3pt}\parbox` 前补 `\par`，消除 `Overfull \hbox`（433pt / 459pt）。
  3. 长度 ≥ 24 的十六进制哈希/路径改用 `{\footnotesize\nolinkurl{...}}`（`xurl`），消除 64 位 SHA-256 导致的 `Overfull \hbox`（159pt）。
  4. 仅在 TeX 导出阶段修复英文题注直引号 `"`（Markdown 源码不变）。
  5. 中文主标题字号调至 `13.2pt / 18.5pt` 实现单行平衡排版，加 `\pagestyle{plain}` 将页码居中置底。
  6. 仅对含 `_`、`/` 或文件扩展名的代码/文件名保留 `\texttt`，基线名（`U-Net`、`CVED-Net`）与数值区间按常规正文字体渲染；表 6 堆叠置信区间行末增加 `\\[2.2pt]` 呼吸间距。
- **人工视觉抽检页面**：中文 v2 第 1、6、17 页；英文第 3、6、12 页及 v2 第 15、16 页，标题、公式、矢量图、表 4 分层线与脚注、图 9 及表 6 10×5 堆叠区间均清晰无裁切。

---

## 6. 交付清单与完整性

完整文件哈希见 `quality/SHA256SUMS.txt`（共 34 个业务与审计文件，不含清单自身）。核心产物：

- `ReCoVP_Hybrid_终稿_v16_中文版.md` / `.pdf`
- `ReCoVP_Hybrid_终稿_v16_英文版.md` / `.pdf`
- `source/render_proofs.py`、`source/main_zh.tex`、`source/main_en.tex`
- `figures/`（21 个文件：`Fig1_isrj_timing.png`、`Fig2_overview_{zh,en}.{png,pdf}`、`Fig3–Fig8.{png,pdf}`、`Fig9_independent_ci_{zh,en}.{png,pdf}`）
- `source_data/figure9_paired.csv`
- `REFERENCE_CHECK.md`
- `AUDIT_AND_CHANGELOG_v16.md`
- `quality/proof_zh.json`、`quality/proof_en.json`、`quality/text_audit.json`、`quality/SHA256SUMS.txt`
