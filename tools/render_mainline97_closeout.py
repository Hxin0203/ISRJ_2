"""Render a human-readable closeout from verified aggregate artifacts, without changing frozen manuscripts."""
import csv, json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import markdown

ROOT=Path(__file__).resolve().parents[1];D=ROOT/'reports/mainline97_replay_20261203';M=ROOT/'manuscript/mainline97_512';F='Hybrid seed97 epoch512';O='Hybrid67 epoch256'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,s):p.write_text(s.rstrip()+'\n',encoding='utf8')
def tbl(h,rows):return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [h,['---']*len(h),*rows])
def loc(s):return datetime.fromisoformat(s).astimezone(ZoneInfo('America/Los_Angeles')).strftime('%Y-%m-%d %H:%M PST')
def pr(v):return f'{v*100:.2f}'
def diff(x):return f'{x:+.2f}'.replace('-','−')
def signed(r):return f"{diff(r['difference_pp'])} [{diff(r['ci95_low_pp'])}, {diff(r['ci95_high_pp'])}]"
def main():
    t=read(D/'FINAL_512_TABLES.json');a=read(D/'CLOSEOUT_AUDIT.json');s=read(D/'SERVER_SNAPSHOT.json');assert all(l['state']=='COMPLETE' and all(r['state']=='COMPLETED_VERIFIED' for r in l['tasks'].values()) for l in s['lanes'].values());assert t['primary']['sha256']==a['checkpoint_sha256'] and t['repeatability']['rows']==57648 and not any(t['repeatability']['nonidentical_rows_by_metric'].values());v=t['grid_summary']['main'];g=t['grid_summary']['grid'];c={(r['comparator'],r['target'],r['metric']):r for r in a['contrasts']};N=a['wp12'];assert N['defined']+N['undefined']==N['frames'];fig='../../manuscript/mainline97_512/figures/';timing={x['model']:x['median_ms'] for x in t['same_device_latency'] if x['pulses']==8};h1=t['stage1_diagnostics'];h2=t['final_stage_diagnostics'];
    MD=['# Seed 97／512 轮：实验结项与论文主结果',f"ReCoVP-Hybrid 第 512 轮、seed 97。服务器 B 于 **{loc(t['created_utc'])}** 生成最终表。核心实验、扩展实验与出表任务共 32 项，全部有完成回执。",
    '**结论。** 在论文固定名义门限下，Hybrid 相对普通 U-Net 的主要收益是减少受扰无目标帧的误报。单独校准各模型的门限后，读取的是另一组工作点。对冻结的第一篇 RSDR-Net，1% 校准目标仍有明确的检测差距；在 5% 目标附近，两者检测率接近。',
    '## 一、完成范围与复现性',tbl(['评价内容','完成量','每个条件的统计单位'],[['稀疏主表','145 / 145 个强度组合，三种干扰机制','256 个物理父场景'],['密集检测网格','150 / 150 个强度组合，三种机制','512 个物理父场景'],['固定能量 JSR 切片扫描','55 / 55 格','128 个物理父场景'],['支撑区 JSR 扩展扫描','1,450 / 1,450 格','128 个物理父场景'],['波形与相参专题','4 / 4 组','16 个物理父场景'],['独立门限评价','1,024 个校准场景与另 2,048 个评价场景','同一父场景的三种机制联合统计'],['其余已登记任务','固定 DEV、48／32／35 格对照、7 格宽度、两阶段、数值与计时诊断','按各自原协议保留']]),
    '五组核心协议合计 1,804 个工况。重跑与上一次同一权重的 57,648 项工况指标均值逐项相同，覆盖数和分母也一致。这一结论仅针对已核对的汇总量，不表示所有原始文件逐字节相同，也不构成新数据上的独立确认。不同强度、脉冲与干扰机制复用物理父场景。',
    '## 二、固定名义门限下的比较',tbl(['模型','检测率 (%)','受扰帧虚警 (%)','SJRIF (dB)','整体误差 E_U','目标损伤 D_S','无干扰改动 E_0'],[[name,pr(v[id]['all']['pd']),pr(v[id]['all']['frame_pfa_jammer']),f"{v[id]['all']['sjrif_db']:.3f}",*[f"{v[id]['all'][k]:.5f}" for k in ['E_U','D_S','E_0']]] for id,name in [(F,'Hybrid，97／512'),(O,'历史 Hybrid，67／256'),('UNet17','U-Net，17／256'),('UNetTail17','U-Net-Tail，17／256'),('Max-TF','Max-TF'),('GMM-OMP','GMM-OMP'),('CVEDNet','CVED-Net，历史封存')]]),
    'Hybrid 比 U-Net 少 6.31 个百分点的虚警，多 0.29 个百分点的检测；它也有较低的 E_U 和略低的 D_S，但 E_0 较高。与 seed 67／256 比较，主表检测率几乎没有变化，D_S 和 E_0 则较高。它们是两个不同训练实例，不能将这些差异归因于训练轮数。',
    tbl(['SNR 分层','主表：检测 / 实际帧虚警 (%)','密集网格：检测 / 实际帧虚警 (%)'],[[name,pr(v[F][k]['pd'])+' / '+pr(v[F][k]['frame_pfa_jammer']),pr(g[F][k]['pd'])+' / '+pr(g[F][k]['frame_pfa_jammer']) if k in g[F] else '未覆盖'] for k,name in [('extreme','极端 [−30, −20) dB'),('ordinary','普通 [−20, 0] dB'),('positive','正 SNR')]]),
    '两套网格的 SNR、JSR 取值及条件权重不同。普通组接近饱和，不能据总体近 90% 的检测率推断极端组同样可靠。每种机制、每一对 SNR／JSR 的 885 条主模型汇总记录见 [逐条件表](FRESH_CONDITIONS_512.csv)。[训练随机性及各 seed 的均值、离散性](../Hybrid512_final_comparison_20261203/REPORT.md)另报。',
    '## 三、独立校准：与 RSDR-Net 的差距取决于工作点',
    '同一批 2,048 个物理场景用于各模型评价；各自门限由另一批 1,024 个场景拟合。下表的差值均为 Hybrid 减对照。采用 4,000 次父场景配对 bootstrap，每次共同重采所有机制及方法。区间以冻结模型和已拟合门限为条件，是各项单独的 95% 区间。',
    tbl(['对照及校准目标','Hybrid：检测 / 虚警 (%)','对照：检测 / 虚警 (%)','检测差 [95% 区间] (pp)','虚警差 [95% 区间] (pp)'],[[name+f' · {rate:.0%}',f"{c[name,rate,'detection']['primary_pct']:.2f} / {c[name,rate,'jammed_frame_false_alarm']['primary_pct']:.2f}",f"{c[name,rate,'detection']['comparator_pct']:.2f} / {c[name,rate,'jammed_frame_false_alarm']['comparator_pct']:.2f}",signed(c[name,rate,'detection']),signed(c[name,rate,'jammed_frame_false_alarm'])] for name in ('RSDR-Net','U-Net') for rate in (.01,.05)]),
    '在 1% 目标下，Hybrid 的检测率比 RSDR-Net 低 14.53 个百分点；在 5% 目标下，差为 −0.18 个百分点，区间跨零。没有预设等效界限，这一结果不能表述为两模型等效。在独立评价相同的 5% 校准目标下，Hybrid 对 U-Net 的检测率优势伴随略高的实际帧虚警，不能称为等实际虚警下的增益。',
    f'![独立评价的检测与虚警配对差值，横线为物理父场景 95% 区间。]({fig}independent_paired.png)',
    '## 四、波形保真与计算代价',f"在同一 2,048 个场景上，第一阶段到最终输出的正交形状误差从 **{h1['orth_error']:.5f}** 降至 **{h2['orth_error']:.5f}**，公共复增益误差从 **{h1['gain_error']:.5f}** 升至 **{h2['gain_error']:.5f}**。两项之和从 {h1['orth_error']+h1['gain_error']:.5f} 降至 {h2['orth_error']+h2['gain_error']:.5f}。精修的主要收益是波形形状保真；它没有同时改善所有幅相读数。",
    tbl(['服务器 B，同一 RTX 5060 Ti','八脉冲完整前向中位耗时 (ms)'],[[k,f'{timing[k]:.2f}'] for k in ['UNet-Tail','CorrectionNet-Tail','ReCoVP-Hybrid','RSDR-Net','CVEDNet']]),
    '表中为五轮随机顺序计时的轮中位数之中位数，每个配置每轮预热 5 次、计时 40 次。Hybrid 的实测耗时短于 RSDR-Net，明显长于参数量相近的 U-Net-Tail。这是当前设备上的恢复前向耗时，不能直接外推系统实时性；不与旧稿 RTX 4060 的数值混合。',
    '## 五、诊断修复与图件审查',f"WP12 的 {N['frames']} 帧均保留。逐帧回查发现，{N['undefined']} 帧至少含一个干扰能量为零的脉冲，原先按全部八脉冲求平均的相对残差在这些帧无定义；另外 {N['defined']} 帧的该指标有效。无定义项在 JSON 中记为 `null`，相关类别单列，未填零、未改变分母。原文件、修复后文件及各自 SHA-256 均已保留。本次修复只针对这一历史诊断；主表、独立检测、WP12b 的独立结果和冻结权重均未改动。",
    '74 张服务器归档图均通过文字字号、面板对齐及碰撞自动检查，并通过 7 张联系表逐图查看。部分历史对照子图纵轴范围独立、标签为程序字段名，因此计算图与正文图分开保留。以下是根据本次新表重绘的重复转发图，六种方法使用共同纵轴；另附可编辑矢量版本。',
    f'![重复转发六方法检测；各面板共用概率纵轴。]({fig}ISRRJ_detection.png)',f'![重复转发六方法整体误差；各面板共用对数纵轴。]({fig}ISRRJ_restoration.png)',
    '[服务器最终表](FINAL_512_TABLES.json) · [独立工作点差值和修复记录](CLOSEOUT_AUDIT.json) · [新图源数据](FIGURE_SOURCE_ISRRJ.csv) · [完整队列快照](SERVER_SNAPSHOT.json) · [中英论文结果段落](../../manuscript/mainline97_512/MAINLINE_RESULTS.md)。本报告使用 seed 97／512 的仿真结果；seed 17／256 的重训消融仍为原始预算下的补充证据。'];text='\n\n'.join(MD)+'\n';write(D/'CLOSEOUT.md',text)
    markup=markdown.markdown(text,extensions=['tables','sane_lists']);write(D/'CLOSEOUT.html','<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>ReCoVP-Hybrid 实验结项</title><style>body{max-width:1040px;margin:46px auto;padding:0 24px;color:#19303b;font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif}h1{font-size:1.95rem}h2{margin-top:2.1em;border-bottom:1px solid #c6d6dc}table{display:block;overflow-x:auto;border-collapse:collapse;font-size:.9em}th,td{padding:.4em .85em;border-bottom:1px solid #d7e1e4;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#e7eef1}img{max-width:100%;height:auto}a{color:#185b77}</style><main>'+markup+'</main></html>')
    rows=a['contrasts'];
    with (D/'INDEPENDENT_PAIRED_CI.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
    launch=s['lanes'];status=['# Seed 97／512 主模型复跑：已结项',f"服务器 B 出表时间：**{loc(t['created_utc'])}**。核心 14/14、扩展 16/16、出表 2/2；32 个登记任务全部通过，三个队列均已退出或进入 COMPLETE。",'[阅读最终实验报告（HTML）](CLOSEOUT.html) · [Markdown 版](CLOSEOUT.md) · [服务器原始汇总表](FINAL_512_TABLES.json) · [本次逐条件汇总](FRESH_CONDITIONS_512.csv)。',tbl(['协议','最终状态'],[['论文主表','145 / 145'],['密集检测网格','150 / 150'],['参考宽度扫描','55 / 55'],['扩展宽度扫描','1,450 / 1,450'],['波形专题','4 / 4'],['独立校准与评价','1,024 / 2,048 物理场景，已核验'],['服务器同卡计时','5 个模型同一 RTX 5060 Ti，已核验']]),'复测的 57,648 项工况均值与前次同端点评价逐项一致。WP12 的 33 个零分母项已单列为未定义；没有删除任何帧或重训模型。上午快照仅作进度历史，当前完成状态以 [服务器完成快照](SERVER_SNAPSHOT.json) 为准。','[新主线写作入口](../../manuscript/mainline97_512/README.md) · [提交前的统计与图件核查](CLOSEOUT_AUDIT.json)。'];write(D/'STATUS.md','\n\n'.join(status))

if __name__=='__main__':main()
