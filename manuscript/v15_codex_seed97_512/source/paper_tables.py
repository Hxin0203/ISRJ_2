"""Format the seven short-paper tables from the archived receiver study."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V14 = ROOT.parent / "v14_seed97_512"
DATA = V14 / "tables"
METHODS = [
    ("Hybrid seed97 epoch512", "ReCoVP-Hybrid"),
    ("UNet17", "U-Net"),
    ("UNetTail17", "U-Net-Tail"),
    ("Max-TF", "Max-TF"),
    ("GMM-OMP", "GMM-OMP"),
    ("CVEDNet", "CVED-Net"),
]


def read_table(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def block(n, zh, title, cols, rows):
    label = "表" if zh else "Table"
    lines = [f"**{label} {n}. {title}**", "", " | ".join(["", *cols, ""]).strip(),
             "| " + " | ".join("---" for _ in cols) + " |"]
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    return "\n".join(lines)


def format_pair(row, a, b):
    return " / ".join(f"{100 * float(row[x]):.2f}" for x in (a, b))


def paper_tables(zh):
    def t(a, b):
        return a if zh else b

    table = {}
    protocol = [
        (t("单脉冲与组长", "Waveform and group"),
         t("带宽 30 MHz，采样率 60 MHz，脉宽 10 μs，模板 600 点。每组 8 脉冲，每脉冲 1,800 点。", "Bandwidth 30 MHz, sampling rate 60 MHz, duration 10 μs and template length 600 samples. Each group contains 8 pulses of 1,800 samples.")),
        (t("脉压读数", "Compressed waveform"),
         t("有效延迟 0–1,200 点。采样率为带宽的两倍，矩形包络的理想 sinc 近似给出相邻样点功率约 −3.92 dB。理想相参增益相对于单个输入噪声样点为 36.81 dB。", "Valid lags 0–1,200. At twice the bandwidth, the rectangular-envelope sinc approximation gives an adjacent-sample power of about −3.92 dB. Ideal coherent gain relative to a single input noise sample is 36.81 dB.")),
        (t("检测与分层", "Detection and strata"),
         t(r"名义单元虚警 $p_0=10^{-6}$，436 个参考单元。极端 SNR 为 $[-30,-20)$ dB，普通为 $[-20,0]$ dB，正 SNR 单列。", r"Nominal cell false-alarm probability $p_0=10^{-6}$ with 436 reference cells. Extreme SNR is $[-30,-20)$ dB, ordinary SNR is $[-20,0]$ dB, and positive SNR is reported separately.")),
        (t("开发与选择", "Development and selection"),
         t("256 个父场景。相同开发集用于八个训练实例的端点比较。", "256 parents. All eight training runs use the same development set for endpoint comparisons.")),
        (t("主网格与密集网格", "Main and dense grids"),
         t("每种机制分别有 145 和 150 个强度组合，分别复用 256 和 512 个父场景。三种机制等权。", "145 and 150 intensity combinations per family, reusing 256 and 512 parents, respectively. The three families carry equal weight.")),
        (t("宽度与受控专题", "Width and controlled studies"),
         t("能量口径 55 格，支撑口径 1,450 格，各用 128 个父场景。波形专题为 4 组 × 16 个父场景，受控网格为 48 格 × 128 个父场景。", "55 energy-defined and 1,450 support-defined width settings with 128 parents each. Four waveform conditions reuse 16 parents. A controlled grid uses 48 settings and 128 parents.")),
        (t("独立工作点", "Independent operating points"),
         t("1,024 个父场景供校准，另 2,048 个供评价。帧虚警校准目标为 1%、2%、5%、10%。", "1,024 calibration parents and 2,048 disjoint evaluation parents. Frame false-alarm targets are 1%, 2%, 5% and 10%.")),
    ]
    table[1] = block(1, zh, t("观测、抽样与检测协议", "Observation, sampling and detection protocols"),
                     [t("项目", "Item"), t("设置与统计单位", "Settings and sampling units")], protocol)
    setup = [
        (t("参数预算", "Effective real parameters"), t("第一阶段 28,948，第二阶段 28,577，合计 57,525。", "28,948 in the first stage and 28,577 in the second, for a total of 57,525.")),
        (t("共享编码器", "Shared encoder"), t("三级实值 U-Net，通道 4 → 13 → 26 → 44，解码输出 13 通道。", "Three levels, widths 4 → 13 → 26 → 44, and 13 decoded channels.")),
        (t("候选与时延头", "Candidates and delay head"), t(r"13 点池化，索引 $[2,N-3]$，最小间隔 6 点，$K=16$。时延头 59 → 64 → 1，细化范围 ±2 点，FFT 长度 4,096。", r"Pooling width 13, index range $[2,N-3]$, minimum separation 6 and $K=16$. The 59 → 64 → 1 head refines delays by up to ±2 samples. FFT length 4,096.")),
        (t("窗与字典", "Window and dictionary"), t(r"5、15、31 点滑动平均，窗网络 22 → 12 → 1，3 点平滑。峰归一化分母下限 0.05，列归一化加数 $\varepsilon_b=10^{-12}$。", r"Moving averages of 5, 15 and 31 samples, a 22 → 12 → 1 window and three-sample smoothing. Peak-normalization floor 0.05 and column-normalization offset $\varepsilon_b=10^{-12}$.")),
        (t("证据正则", "Evidence regularization"), t(r"稳健中心迭代 3 次，正则头 61 → 16 → 1。$\kappa_r=2,\ \rho_0=8,\ z_{\max}=30,\ \lambda_0=10^{-4}$。当 $v_k=\rho_k=0$ 时，$\lambda_k\approx78.51$。", r"Three robust-center iterations and a 61 → 16 → 1 head. $\kappa_r=2,\ \rho_0=8,\ z_{\max}=30,\ \lambda_0=10^{-4}$. At $v_k=\rho_k=0$, $\lambda_k\approx78.51$.")),
        (t("纯噪声参照", "Noise-only reference"), t(r"固定独立子空间的上限尺度 $K/N=0.89\%$。独立指数能量极值的近似尺度为 $5.09\%$。", r"Fixed noise-independent span bound $K/N=0.89\%$. Independent exponential order-statistic approximation $5.09\%$.")),
        (t("复值精修", "Complex refinement"), t(r"四级，通道 9/13/17/21，膨胀率 1/2/4。六路条件，脉冲门 20 → 4 → 1。幅值平方根内加 $10^{-14}$，对数内加 $10^{-3}$。", r"Four levels of widths 9/13/17/21, dilations 1/2/4, six conditioning channels and a 20 → 4 → 1 pulse gate. Add $10^{-14}$ inside the magnitude square root and $10^{-3}$ inside the logarithm.")),
        (t("目标函数", "Objective"), t(r"$(\omega_{\rm pc},\omega_{\rm tar},\omega_{\rm tail},\omega_{\rm aux})=(0.1,1,0.05,0.25)$。训练分母下限 $10^{-12}$，评价下限 $10^{-24}$。尾部取前 8 个单元，有效距离 $[36,1165)$，$\tau_\ell=3$ dB。", r"$(\omega_{\rm pc},\omega_{\rm tar},\omega_{\rm tail},\omega_{\rm aux})=(0.1,1,0.05,0.25)$. Training denominator floor $10^{-12}$ and evaluation floor $10^{-24}$. The tail uses the largest 8 cells, valid range $[36,1165)$ and $\tau_\ell=3$ dB.")),
        (t("名义尾部基准", "Nominal tail reference"), r"$q_0=10\log_{10}[N_r(p_0^{-1/N_r}-1)],\quad N_r=436,\ p_0=10^{-6}$."),
        (t("优化与续训", "Optimization and continuation"), t(r"Adam，批量 32，每轮 48 次更新。首轮预热至 $10^{-3}$，余弦计划在第 128、256 轮分别达到 $2\times10^{-5}$、$2\times10^{-6}$，此后恒定至 512 轮，共 24,576 次更新。", r"Adam with batch size 32 and 48 updates per epoch. Warm-up to $10^{-3}$ in the first epoch, cosine schedule reaching $2\times10^{-5}$ at epoch 128 and $2\times10^{-6}$ at 256, then constant through 512. Total 24,576 updates.")),
        (t("实例", "Training runs"), t("种子 17、29、41、53、67、79、97、109。主评价使用 seed 97／512 轮。", "Seeds 17, 29, 41, 53, 67, 79, 97 and 109. The primary evaluation uses seed 97 at epoch 512.")),
    ]
    table[2] = block(2, zh, t("冻结实例的结构与训练设置", "Architecture and training of the frozen endpoint"),
                     [t("项目", "Component"), t("设置", "Settings")], setup)
    main = {(r["method"], r["stratum"]): r for r in read_table("MAIN_STRATA")}
    mains = []
    for key, label in METHODS:
        r = main[key, "all"]
        mains.append([label, format_pair(r, "pd", "frame_pfa_jammer"),
                      format_pair(r, "pd_eq_0.05", "fa_eq_0.05"), f"{float(r['sjrif_db']):.2f}",
                      *[f"{float(r[m]):.5f}" for m in ("E_U", "D_S", "E_0")]])
    table[3] = block(3, zh, t("主网格六方法比较。两列工作点均为检测率 / 实测受扰帧虚警率（%）",
                              "Six methods on the main grid. Operating points give detection / measured jammed-frame false alarms (%)"),
                     [t("方法", "Method"), t("共同名义", "Nominal"), t("5% 校准", "5% calibrated"), "SJRIF (dB)", "$E_U$", "$D_S$", "$E_0$"], mains)
    strata = []
    for key, label in [("extreme", t("极端", "Extreme")), ("ordinary", t("普通", "Ordinary")), ("positive", t("正值", "Positive"))]:
        r = main[METHODS[0][0], key]
        e0 = float(r["E_0"])
        small = r"$%.2f\times10^{%d}$" % (float(f"{e0:.2e}".split("e")[0]), int(f"{e0:.2e}".split("e")[1]))
        strata.append([label, *[format_pair(main[m, key], "pd", "frame_pfa_jammer") for m, _ in METHODS[:3]],
                       f"{float(r['sjrif_db']):.2f}", small if e0 < 0.0001 else f"{e0:.5f}"])
    table[4] = block(4, zh, t("共同名义门限下的 SNR 分层。三个方法列为检测率 / 实测受扰帧虚警率（%），后两列仅列 Hybrid",
                              "SNR strata at the common nominal threshold. Method columns give detection / measured jammed-frame false alarms (%). The final two columns refer to Hybrid"),
                     ["SNR", "Hybrid", "U-Net", "U-Net-Tail", "SJRIF (dB)", "$E_0$"], strata)
    points = {(r["model"], float(r["target_frame_pfa"])): r for r in read_table("OPERATING_POINTS")}
    op_rows = [[label, *[format_pair(points[model, p], "eval_pd", "eval_frame_pfa_jammer") for p in (.01,.02,.05,.10)]]
               for model, label in [("ReCoVP-Hybrid", "ReCoVP-Hybrid"), ("Stage1", t("第一阶段输出", "First-stage output")),
                                    ("U-Net seed17","U-Net"), ("U-Net-Tail seed17","U-Net-Tail"), ("CVED-Net","CVED-Net")]]
    table[5] = block(5, zh, t("独立评价集的检测率 / 实测受扰帧虚警率（%）。列名为校准目标",
                              "Detection / measured jammed-frame false alarms (%) on the disjoint evaluation set. Column headings give calibration targets"),
                     [t("方法", "Method"), "1%", "2%", "5%", "10%"], op_rows)
    abl = {(r["variant"], r["interference_family"], r["metric"]): r for r in read_table("HISTORICAL_ABLATION_CI")
           if r["snr_stratum"] == "ordinary" and r["training_seed"] == "17" and r["epoch"] == "256"}
    names = [("refiner_only",t("仅精修", "Refiner only")), ("stage1_only",t("仅第一阶段", "First stage only")),
             ("alpha_one",r"$\alpha=1$"), ("no_damage",t("无目标保护", "No target loss")), ("no_pc",t("无脉压损失", "No PC loss")),
             ("no_tail",t("无尾部损失", "No tail loss")), ("no_aux",t("无辅助损失", "No auxiliary loss"))]
    names.extend(("leave_" + f, t("留出 ", "Hold out ") + f) for f in ("ISDRJ", "ISRRJ", "ISCRJ"))
    abl_rows = []
    for key, label in names:
        family = key[6:] if key.startswith("leave_") else "ISRRJ"
        cells = [label, family]
        for metric in ("jammed_frame_false_alarm_rate", "E_U", "D_S"):
            r = abl[key, family, metric]
            scale, digits = (100, 2) if metric == "jammed_frame_false_alarm_rate" else (1, 4)
            val, lo, hi = [f"{scale * float(r[c]):+.{digits}f}".replace("-", "−") for c in
                           ("variant_minus_full_delta", "parent_joint_bootstrap_ci95_low", "parent_joint_bootstrap_ci95_high")]
            cells.append(f"{val} [{lo}, {hi}]")
        abl_rows.append(cells)
    table[6] = block(6, zh, t("同预算重训的配对差与逐项 95% 区间。普通 SNR，变体减完整模型，seed 17／256 轮",
                              "Paired matched-retraining differences with pointwise 95% intervals. Ordinary SNR, variant minus full model, seed 17 at epoch 256"),
                     [t("变体", "Variant"), t("评价机制", "Family"), t("虚警差 (百分点)", "FA difference (pp)"), r"$\Delta E_U$", r"$\Delta D_S$"], abl_rows)
    times = {(r["model"], int(r["pulses"])): float(r["median_ms"]) for r in read_table("LATENCY")}
    latency = [[label, param, *[f"{times[m, p]:.2f}" for p in (1,8,64)], f"{times[m,64]/64:.2f}"]
               for m,label,param in [("ReCoVP-Hybrid","ReCoVP-Hybrid","57,525"), ("UNet-Tail","U-Net-Tail","59,714"), ("CVEDNet","CVED-Net","11.02 M")]]
    table[7] = block(7, zh, t("同一 RTX 5060 Ti 的恢复前向中位耗时（ms），末列为 64 脉冲批次的每脉冲均摊值",
                              "Median forward restoration time (ms) on the same RTX 5060 Ti. The last column divides the 64-pulse batch latency by 64"),
                     [t("模型","Model"), t("有效实参数","Parameters"), t("1 脉冲","1 pulse"), t("8 脉冲","8 pulses"), t("64 脉冲","64 pulses"), t("每脉冲","Per pulse")], latency)
    return table
