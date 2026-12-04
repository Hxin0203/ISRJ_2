"""Build submission tables from signed, completed aggregates. No training or evaluation."""
from pathlib import Path
import csv, hashlib, io, json, subprocess, sys, zipfile

D=Path(__file__).resolve().parents[1]; R=D.parents[1]; S=R/'reports/mainline97_replay_20261203'; H=R/'reports/Hybrid512_final_comparison_20261203'; O=D/'tables'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p): return json.loads(p.read_text('utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as fh:return list(csv.DictReader(fh))
def write(p,s):p.write_bytes((s.strip()+'\n').encode('utf8'))
def tablewrite(name,values):
    with (O/name).open('w',encoding='utf8',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(values[0]),lineterminator='\n');w.writeheader();w.writerows(values)
def core(p,expected):
    assert sha(p)==expected
    groups={}
    fields=['pd','frame_pfa_jammer','sjrif_db','E_U','D_S','E_0','pd_eq_0.05','fa_eq_0.05']
    for r in rows(p):
        if r['stage']=='main' and r['method']!='Hybrid67 epoch256': k='main'
        elif r['stage']=='comparison_widths' and r['method']=='Hybrid seed97 epoch512':k='width'
        else:continue
        if r['metric'] not in fields:continue
        g=groups.setdefault((k,r['method'],r['cell'],r['mechanism']),{s:r[s] for s in ['stage','method','cell','mechanism','snr_db','jsr_db','width_samples','jsr_definition','physical_parents']})
        assert r['metric'] not in g;g[r['metric']]=float(r['mean'])
    return [[v for key,v in sorted(groups.items()) if key[0]==group] for group in ('main','width')]
def make():
    T=js(S/'FINAL_512_TABLES.json');A=js(S/'CLOSEOUT_AUDIT.json');Q=js(O/'EDITORIAL_AGGREGATES.json')
    assert Q['core_csv_sha256']==T['repeatability']['fresh_csv_sha256']
    copies={name:S/name for name in ['FRESH_CONDITIONS_512.csv','FIGURE_SOURCE_ISRRJ.csv','INDEPENDENT_PAIRED_CI.csv']}
    copies.update({name:H/name for name in ['DEV_AGGREGATES.csv','DEV_ENDPOINTS.csv','DEV_PAIRED.csv','MAIN_PAIRED.csv']})
    copies['HISTORICAL_ABLATION_CI.csv']=R/'manuscript/final_delivery_20261203/esm_csv/S10_ablation_effects.csv'
    for name,src in copies.items():tablewrite(name,rows(src))
    for name,key in [('WIDTH_ENERGY.csv','width'),('TOPIC_COHERENCE.csv','topic'),('CONTROLLED_48.csv','conditions48'),('FIGURE_FRAME_FA.csv','isrrj_fa')]:tablewrite(name,Q[key])
    for k,n in [('main','MAIN_STRATA.csv'),('grid','DENSE_STRATA.csv')]:tablewrite(n,[dict(method=m,stratum=g,**v) for m,groups in T['grid_summary'][k].items() for g,v in groups.items()])
    tablewrite('OPERATING_POINTS.csv',[dict(model=k,**r) for k,rs in T['independent2048'].items() for r in rs])
    tablewrite('LATENCY.csv',[dict(model=r['model'],pulses=r['pulses'],median_ms=r['median_ms'],**{f'round{i}_ms':v for i,v in enumerate(r['round_medians_ms'],1)}) for r in T['same_device_latency']])
    if '--archived-core' in sys.argv:
        remote=Path(__file__).read_text('utf8').split('def make():')[0].replace('D=Path(__file__).resolve().parents[1]; R=D.parents[1]; S=R/\'reports/mainline97_replay_20261203\'; H=R/\'reports/Hybrid512_final_comparison_20261203\'; O=D/\'tables\'','')
        remote+='\nprint(json.dumps(core(Path("D:/code/Xin/ISRJ_222/outputs/mainline_seed97_epoch512_20261203/core/CORE_METRICS.csv"),'+repr(Q['core_csv_sha256'])+'),separators=(",",":")))\n'
        res=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','rsdr-b','python','-'],input=remote.encode(),capture_output=True,timeout=90,check=True)
        main,width=json.loads(res.stdout);assert (len(main),len(width))==(2610,1450)
        for name,data in [('MAIN_SIX_METHODS.csv',main),('WIDTH_SUPPORT.csv',width)]:tablewrite(name,data)
    assert len(rows(O/'MAIN_SIX_METHODS.csv'))==2610 and len(rows(O/'WIDTH_SUPPORT.csv'))==1450
    index=[
      ('MAIN_SIX_METHODS','主表：六种方法、三种机制、145 格','Six methods × three families × 145 conditions; 256 parents per cell.'),
      ('FRESH_CONDITIONS_512','主模型主表及密集网格','Primary model only; 435 main and 450 dense cells.'),
      ('MAIN_STRATA','主表分组及历史实例','Condition-weighted summaries; the row for seed 67 is historical.'),
      ('DENSE_STRATA','密集网格分组','Different grid and weights from the main comparison.'),
      ('MAIN_PAIRED','主表配对差','Model minus comparator; probability differences in fractions.'),
      ('OPERATING_POINTS','独立工作点','Achieved probabilities on 2,048 evaluation parents.'),
      ('INDEPENDENT_PAIRED_CI','独立工作点的配对区间','Differences and marginal 95% intervals in percentage points.'),
      ('TOPIC_COHERENCE','专题四种读数','Four conditions × input, same-noise reference, output and paired increment; 16 parents each.'),
      ('CONTROLLED_48','48 格受控评价','128 physical parents per cell.'),
      ('WIDTH_ENERGY','固定能量口径的宽度扫描','55 cells, 128 parents each; width in samples.'),
      ('WIDTH_SUPPORT','支撑区强度口径的宽度扫描','1,450 cells, 128 parents each; distinct strength convention.'),
      ('FIGURE_SOURCE_ISRRJ','图 6、7 绘图数值','Figure 6 detection and Figure 7 restoration; six methods.'),
      ('FIGURE_FRAME_FA','图 8 绘图数值及历史实例','Frame false alarms; Figure 8 uses six of the seven available instances.'),
      ('DEV_ENDPOINTS','八个 seed 的逐实例记录','Each row is one seed at one of three epochs on the shared DEV256.'),
      ('DEV_AGGREGATES','跨 seed 的均值与样本标准差','Across-seed sample SD; not a confidence interval.'),
      ('DEV_PAIRED','同一 seed 跨轮数的配对差','Paired epoch contrasts on the shared development scenes.'),
      ('HISTORICAL_ABLATION_CI','历史消融及留一机制','Variant minus full seed 17/256 only. Intervals conditional on that training instance.'),
      ('LATENCY','同卡恢复前向耗时','Server B, RTX 5060 Ti; missing configurations were not timed.')]
    lines=['# 在线资源 1 / Online Resource 1','## 数据表与统计单位 / Data tables and units','正文中的 ReCoVP-Hybrid 指 seed 97、第 512 轮的冻结实例。概率在 CSV 中用 0–1 的比例表示，独立配对差值表例外：其中组内率用百分数，差和区间用百分点。SJRIF 以 dB 表示；同噪声波形误差为无量纲相对误差。','The experimental unit is a physical parent scene. Its pulses, interference families and repeated intensity conditions are dependent. The main and dense grids average over different conditions. The boundary −20 dB belongs to the ordinary stratum: extreme [−30, −20), ordinary [−20, 0], positive > 0 dB.','| 表 / CSV | 内容 | 行数 | Interpretation |','| --- | --- | ---: | --- |']
    lines += [f'| [{key}](tables/{key}.csv) | {zh} | {len(rows(O/(key+".csv"))):,} | {en} |' for key,zh,en in index]
    lines+=['','## 训练轮数与实例选择 / Checkpoint selection','在同一 256 个开发场景上，按训练实例计算均值与样本标准差。表中检测与帧虚警的标准差为百分点；同一场景在三个轮数反复出现。八个 seed 只用于表征训练离散性，不是主网格的八次重复。','| Epoch | Detection (%), mean ± SD | Frame FA (%), mean ± SD | $E_U$, mean ± SD | $D_S$, mean ± SD |','| ---: | ---: | ---: | ---: | ---: |']
    agg={(int(r['epoch']),r['metric']):r for r in rows(O/'DEV_AGGREGATES.csv')}
    for ep in [256,384,512]:
        cells=[]
        for k in ['pd','frame_pfa_jammer','u_nmse','damage']:
            r=agg[ep,k];scale=100 if k in ['pd','frame_pfa_jammer'] else 1;dec=2 if scale==100 else 5;cells.append(f"{scale*float(r['seed_mean']):.{dec}f} ± {scale*float(r['seed_sample_sd']):.{dec}f}")
        lines.append('| '+str(ep)+' | '+' | '.join(cells)+' |')
    lines+=['','## 解读三个比较 / Reading the comparisons','**同一门限与单独校准。** 固定名义门限回答同一检测设置下各方法有何差别；校准评价则先在 1,024 个父场景上为每个方法拟合门限，再在另外 2,048 个父场景上测量实际帧虚警和检测。4,000 次 bootstrap 逐父场景配对抽样，各方法、机制和工作点共用抽样权重。区间以已选权重和已拟合门限为条件，未校正多重比较。没有预设等效界限。','**误差分解。** 独立评价中，公共复增益误差从 0.00053 增至 0.00770，正交形状误差从 0.14367 降至 0.04486。两项分别舍入，表内相加与先相加后舍入的总数可能相差末位。纯噪声上的改动不能代表无干扰但含强目标的改动。','**消融。** 七种消融、三种留一机制均属于原 seed 17／256。区间以同条件重训练的完整模型为参照，不把 512 轮实例与 256 轮变体相减。重复计数的 576 项是指标／分层／机制的区间，不是 576 次独立训练。','**Scope.** These are simulated, single-target, paired observations. The 2,048 parents are disjoint from threshold fitting; the established benchmark was reused. Neither disjoint calibration nor replay establishes prospective external validation. Forward time excludes subsequent radar processing. For the archived oracle-residual diagnostic only 29 of 62 frames had a defined denominator; the remaining 33 were not imputed.','数值来源及文件校验见 [数值溯源](NUMBERS_PROVENANCE.md)。']
    text=''
    for line in lines:
        if not line:continue
        text+=('' if not text else '\n' if line.startswith('|') and text.splitlines()[-1].startswith('|') else '\n\n')+line
    write(D/'Online_Resource_1.md',text)
    english=['# Online Resource 1: data accompanying the waveform-restoration study',
      'The primary checkpoint is ReCoVP-Hybrid, seed 97, epoch 512. A physical parent scene, not an individual pulse or repeated condition, is the unit of replication. Conditions share parents. In a nominal-threshold comparison, evaluate detection and observed jammed-frame false alarms together. For independently calibrated comparisons the 1,024 calibration parents are disjoint from the 2,048 evaluation parents. The benchmark itself is not an untouched external confirmation set.',
      'Probabilities are fractions unless a field is suffixed `_pct` (percent) or `_pp` (percentage points). SJRIF is in decibels. E_U is normalized waveform error; D_S measures distortion of the target increment on a shared background; E_0 pools modifications to the two unjammed input states. Shape and common complex-gain errors measure distinct components of the target-increment distortion.',
      'In the paired bootstrap, each sampled parent retains all of its methods and families. The 4,000 replicates for the independent operating points condition on fixed checkpoints and fitted thresholds; intervals are marginal. The papers did not prespecify an equivalence margin. Across-seed variability on the development set has a different interpretation from a paired test-scene interval.',
      '| File | Data rows | Contents |','| --- | ---: | --- |']
    english += [f'| [{k}](tables/{k}.csv) | {len(rows(O/(k+".csv"))):,} | {en} |' for k,_,en in index]
    eng='\n\n'.join(english[:4])+'\n\n'+'\n'.join(english[4:])+'\n'
    with zipfile.ZipFile(D/'Online_Resource_1_EN.zip','w',zipfile.ZIP_DEFLATED) as pack:
        pack.writestr('README.md',eng.encode('utf8'))
        for k,_,_ in index:pack.write(O/(k+'.csv'),'tables/'+k+'.csv')
    source_files=[S/'FINAL_512_TABLES.json',S/'CLOSEOUT_AUDIT.json',S/'DELIVERY_AUDIT.json',S/'SERVER_SNAPSHOT.json',R/'manuscript/PRIMARY_ENDPOINT.json',O/'EDITORIAL_AGGREGATES.json',*copies.values()]
    src=['# 数值溯源 / Provenance','','正式主端点为 ReCoVP-Hybrid，seed 97，第 512 轮。服务器 B 的完成回执、主表和编辑摘录使用同一个 SHA-256；没有重训或重选。输入来源的路径相对于第二篇论文仓库。','','| 身份 / receipt | SHA-256 |','| --- | --- |',f"| 冻结主权重 | `{T['primary']['sha256']}` |",f"| 选种记录 | `{js(R/'manuscript/PRIMARY_ENDPOINT.json')['selection_sha256']}` |",f"| 核心评价回执 | `{T['core_receipt_sha256']}` |",f"| 诊断回执 | `{T['diagnostics_receipt_sha256']}` |",f"| 服务器核心逐指标汇总 | `{Q['core_csv_sha256']}` |",f"| 校准数据标识 | `{A['calibration_data_sha256']}` |",f"| 评价数据标识 | `{A['evaluation_data_sha256']}` |",'','| 本地来源 | SHA-256 |','| --- | --- |']
    src +=[f'| `{f.relative_to(R).as_posix()}` | `{sha(f)}` |' for f in source_files]
    src +=['','| 论文位置（精简／完整） | 原记录或核对方法 |','| --- | --- |','| 表 1／3：协议及分母 | 主表 145、密集 150、宽度 55 和 1,450、专题 4，共 1,804 个协议内条件；不同协议不共用一个统计分母。 |','| 表 2／5、完整表 7；图 4、6–8 | 六方法主表逐格表、分层表、主模型密集网格；同门限和按 5% 校准后迁移到主表的读数分列。 |','| 表 3／6；图 9 | 独立工作点表及 32 行配对区间；基于 2,048 个共同父场景，不是主网格。 |','| 图 3、S1、S2 和完整表 4 | 四组专题每组 16 个场景的四类读数；单例按登记的排序选取；零填充不增加独立多普勒样本。 |','| 图 5 | 固定能量口径 55 格；不能与支撑区口径 1,450 格直接拼接。 |','| 表 4／8 | 原 576 项区间逐字段复制；只有配对 seed 17／256。 |','| 完整表 9；跨轮数表述 | DEV_ENDPOINTS、DEV_AGGREGATES、DEV_PAIRED；八个训练实例，不是六个。 |','| 表 5／10 | FINAL_512_TABLES.same_device_latency，报告八脉冲，完整计时见 LATENCY。 |','| 阶段误差 | FINAL_512_TABLES.stage1_diagnostics / final_stage_diagnostics；DEV 上逐场景变化来自 EDITORIAL_AGGREGATES.stage_distribution。 |','', '完整回放有 32 项完成回执。相同端点前后两次回放的 57,648 项工况指标均值逐项相同；此核对不表示独立获取了新的场景，也不要求所有原始文件逐字节相同。']
    write(D/'NUMBERS_PROVENANCE.md','\n'.join(src))
if __name__=='__main__':make()
