import csv, json, hashlib, shutil
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
d=Path('manuscript/endpoint_reporting_20261202')
src=Path('evidence/outputs/core_closeout_20261202/SNAPSHOT.json')
main=json.loads(src.read_text(encoding='utf-8-sig'))['comparisons']['main']
names={'Hybrid67':'ReCoVP-Hybrid','UNet17':'U-Net','UNetTail17':'U-Net-tail','Max-TF':'Max-TF','GMM-OMP':'GMM-OMP','CVEDNet':'CVED-Net'}
keys=['pd','frame_pfa_jammer','sjrif_db','E_U','D_S','E_0','pd_eq_0.05','fa_eq_0.05']
def values(k):
    return main[k]['all']['all']
with (d/'aggregate.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(['method',*keys])
    for k,n in names.items():
        w.writerow([n,*[values(k)[m] for m in keys]])
fig,axs=plt.subplots(1,2,figsize=(8,3.4),sharey=True,layout='constrained')
for ax,(p,q,title) in zip(axs,[(keys[0],keys[1],'(a) Fixed nominal threshold'),(keys[-2],keys[-1],'(b) Calibrated to 5%')]):
    for i,k in enumerate(names):
        v=values(k)
        ax.plot(v[p]*100,i+.1,'o',color='#205783',label='Detection' if i==0 else None)
        ax.plot(v[q]*100,i-.1,'s',markerfacecolor='white',color='#a44929',label='Frame false alarm' if i==0 else None)
    ax.set_xticks([0,25,50,75,100]);ax.set_xlim(-3,103);ax.set_xlabel('Observed rate (%)');ax.set_title(title,fontsize=10);ax.grid(axis='x',alpha=.2)
axs[0].set_yticks(range(6),names.values());axs[0].invert_yaxis()
fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
for ext in ['png','pdf','svg']: fig.savefig(d/('operating_points.'+ext),dpi=600)
for en in [False,True]:
    def t(zh,eng): return eng if en else zh
    title=t('波形恢复模型的检测率与实测虚警：六种方法的配对场景比较','Detection and observed frame false alarms after waveform restoration: a matched-scenario comparison of six methods')
    abstract=t('波形恢复的平均误差与检测器给出的判决衡量不同性质。本文在重复使用同一批物理场景的仿真评价中，比较六个已冻结的方法端点，同时考察检测率、受扰背景的帧虚警率以及波形保持误差。固定名义门限时，ReCoVP-Hybrid 与 U-Net 的总体检测率接近，前者在背景帧上的虚警较少。分别校准门限后，三种主要学习方法的实测虚警次序发生变化。模型间的检测差异因而需要连同评价集上的实际工作点一起解释。','Mean restoration error and detector decisions describe different properties of a recovered waveform. We compared six frozen method endpoints on shared simulated scenes and measured detection, false alarms on target-absent frames, and waveform fidelity. ReCoVP-Hybrid and U-Net achieved similar aggregate detection rates at a fixed nominal threshold, while fewer background frames triggered false alarms with ReCoVP-Hybrid. Calibrating thresholds separately changed the ordering of observed false-alarm rates among the three principal learned endpoints. Detection comparisons therefore depend on the operating points realized on the evaluation scenes.')
    design=t('主比较在 29 个信噪比与 5 个干信比的组合上评价三类干扰。每格复用同一批 256 个物理父场景。先在格内求均值，再对工况与机制等权汇总。检出率的分母为含目标观测，帧虚警率的分母为受扰无目标帧。重复改变同一父场景的条件会增加覆盖范围，物理样本数仍为 256。','The main comparison crossed 29 signal-to-noise ratios with five jammer-to-signal ratios and evaluated three interference mechanisms. Each cell reused the same 256 physical parent scenes. Cell means received equal weight across conditions and mechanisms. Detection was measured on target-present observations and frame false alarms on target-absent interfered frames. Repeated conditions expanded coverage while the physical sample size remained 256.')
    table='| '+t('方法','Method')+' | Pd (%) | '+t('帧虚警','Frame FA')+' (%) | SJRIF (dB) | '+r'$E_U$ | $D_S$ | $E_0$ |'+'\n|---|---:|---:|---:|---:|---:|'
    for k,n in names.items():
        v=values(k);table+='\n| '+n+' | '+' | '.join([f'{100*v[keys[0]]:.2f}',f'{100*v[keys[1]]:.2f}',f'{v[keys[2]]:.2f}',*[f'{v[m]:.4f}' for m in keys[3:6]]])+' |'
    result=t('固定名义门限下，Hybrid 与普通 U-Net 的总体检测率仅相差 0.28 个百分点。差异主要出现在无目标帧，U-Net 的虚警率为 13.79%，Hybrid 为 7.56%。目标增量损伤的总体均值也较低，但分层后方向发生变化。在普通信噪比组，Hybrid 和 U-Net 的目标增量损伤分别为 0.0450 和 0.0369。总体平均不能代替对各组目标保持效果的判断。','At the fixed nominal threshold, aggregate detection differed by only 0.28 percentage points between Hybrid and ordinary U-Net. The larger difference concerned target-absent frames, with false alarms on 13.79% for U-Net and 7.56% for Hybrid. Hybrid also had lower aggregate target-increment damage. The direction reversed in the ordinary signal-to-noise group, where damage was 0.0450 for Hybrid and 0.0369 for U-Net.')
    cap=t('图 1. 同一批场景在两种门限协议下的实测工作点。圆点表示检测率，空心方块表示受扰帧虚警率。两幅图使用相同的百分比刻度。','Figure 1. Observed operating points on shared scenes under two threshold protocols. Circles show detection and open squares show frame false alarms. Both panels use the same percentage scale.')
    cal=t('各方法以独立校准集上的 5% 帧虚警为目标时，Hybrid、U-Net 和 U-Net-tail 在评价集上分别取得 88.11%、84.79% 和 84.98% 的检测率，对应实测帧虚警为 7.54%、5.07% 和 4.52%。Hybrid 在这一协议下检出较多目标，同时接受了更高的实际虚警。仅凭这三对观测，无法估计相同实际虚警率下的检测差值。','With thresholds calibrated separately to a 5% frame false-alarm target, evaluation detection rates were 88.11%, 84.79%, and 84.98% for Hybrid, U-Net, and U-Net-tail. Their observed frame false-alarm rates were 7.54%, 5.07%, and 4.52%, respectively. Hybrid detected more targets at a higher realized false-alarm rate. These three points alone do not determine the detection difference at equal observed false-alarm rates.')
    lim=t('横向主表各取一个端点。Hybrid 使用 seed 67，两个 U-Net 端点均使用 seed 17，三者均训练 256 轮。CVED-Net 是在第一篇论文的数据上训练 320 轮的历史权重。主表支持对这些端点的描述性比较，不能据此估计跨训练种子的方差，或将全部差异归因于网络结构。','The cross-method table uses one endpoint per method. Hybrid uses seed 67 and the two U-Net models use seed 17, all at epoch 256. CVED-Net uses historical weights trained for 320 epochs on the first study’s data. These observations describe the evaluated endpoints. They do not estimate between-seed variance or isolate architecture effects.')
    for full in [True,False]:
        blocks=['# '+title,'## '+t('摘要','Abstract'),abstract,'## '+t('评价设计','Study design'),design]
        if full: blocks += [t('表中 SJRIF 表示信干比改善量，单位为 dB。三个误差量依次描述含目标输出的恢复误差、目标增量损伤和无干扰输入的保持误差。三者均以较小值表示较好保持。','SJRIF denotes the improvement in signal-to-jammer ratio in decibels. The three error measures quantify recovery error on target-present inputs, damage to the target increment, and preservation error on interference-free inputs, respectively. Lower values indicate better fidelity.')]
        blocks+=['## '+t('实验结果','Results'),t('表 1. 固定名义门限下的六方法总体均值。','Table 1. Aggregate means for six endpoints at the fixed nominal threshold.'),table,result,'![Operating points](operating_points.png)',cap,cal]
        if full: blocks+=['### '+t('训练轮次与评价集覆盖','Training duration and evaluation coverage'),t('12 月 2 日 19:23 的配对记录包含七个有 256 和 384 轮结果的种子。平均恢复误差从 0.042746 降至 0.042657，七个种子的误差均略降。平均检测率仅从 87.6302% 变为 87.6488%，新增一次检出来自 seed 97，帧虚警率均为 5.8036%。同期具备三个端点的六个种子中，384 轮和 512 轮相对 256 轮的平均恢复误差分别下降 0.000087 和 0.000153。两个比较的种子集合不同。该开发集含 243 个普通信噪比和 13 个正信噪比父场景，缺少极端信噪比场景。','The paired snapshot at 19:23 PST on 2 December included seven seeds with epoch-256 and epoch-384 results. Mean recovery error fell from 0.042746 to 0.042657 and decreased slightly for every seed. Detection changed from 87.6302% to 87.6488%, with one additional detection for seed 97. Frame false alarms remained at 5.8036%. Among the six seeds with all three endpoints in that snapshot, mean recovery error relative to epoch 256 decreased by 0.000087 and 0.000153 at epochs 384 and 512. The two comparisons cover different seed sets. The development set contained 243 ordinary-SNR and 13 positive-SNR parent scenes and no extreme-SNR scenes.')]
        blocks+=['## '+t('讨论与结论','Discussion and conclusion'),lim,t('在所评估的端点上，Hybrid 的固定门限收益主要体现为较少背景帧触发虚警。独立校准后，实际工作点的偏移足以改变虚警排序。因此，报告中每个检测率都应对应同批评价场景上测得的帧虚警率。','For the endpoints examined, the clearest fixed-threshold advantage of Hybrid was a lower frequency of false alarms on background frames. After independent calibration, operating-point shifts were large enough to change the false-alarm ranking. Each reported detection rate should therefore be accompanied by the frame false-alarm rate measured on the same evaluation scenes.')]
        (d/(('Full' if full else 'Short')+('_EN.md' if en else '_ZH.md'))).write_text('\n\n'.join(blocks)+'\n',encoding='utf-8')
(d/'SOURCES.md').write_text('# 数据来源\n\n主表与图 1 取自 core_closeout_20261202/SNAPSHOT.json 中 comparisons.main 各方法的 all.all 记录。源文件 SHA-256 为 '+hashlib.sha256(src.read_bytes()).hexdigest()+'。aggregate.csv 保留原始精度。\n\n轮次比较使用 2026-12-02 19:23 PST 的历史配对快照，见 reports/Hybrid_DEV256_epoch256_vs384_20261202.md。23:53 PST 的后继队列记录显示 512 轮已选定 seed 97，校准尚在运行。\n',encoding='utf-8')
