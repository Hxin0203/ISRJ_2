"""Align the bilingual observation model and its link to the paired evaluation."""
import re
from pathlib import Path


def edit(text, zh, full):
    def l(a,b): return a if zh else b
    start = text.index('### 2.1')
    stop = text.index('### 2.2', start) if full else text.index('<a id="E004">',start)
    def eq(n, s=None):
        if s is None:
            return re.search(fr'<a id="E{n:03}"></a>\n\n\$\$\n.*?\\tag\{{{n}\}}\n\$\$',text[text.index(f'<a id="E{n:03}">'):],re.S).group()
        return f'<a id="E{n:03}"></a>\n\n$$\n{s} \\tag{{{n}}}\n$$'
    b=[l('### 2.1 同一物理场景中的观测','### 2.1 Observations of the same physical scene'),
       l(r'发射脉宽为 $T_p$，带宽为 $B$，$\mu=B/T_p$ 为调频斜率。已知的复基带发射波形为',
         r'The known complex baseband pulse has duration $T_p$, bandwidth $B$ and chirp slope $\mu=B/T_p$:'),
       eq(1),l(r'这里矩形窗的支撑为 $0\le t<T_p$。一组脉冲共享同一运动目标，$a_0$、$\tau_q$、$f_d$ 分别为其复幅度、往返时延和多普勒频率，$T_r$ 为脉冲重复间隔。',
              r'The rectangular window has support $0\le t<T_p$. The pulses share one moving target with complex amplitude $a_0$, round-trip delay $\tau_q$ and Doppler frequency $f_d$; $T_r$ denotes the pulse repetition interval.')]
    if full: b += [eq(2)]
    b += [l('仿真分别保留直接、重复和循环转发三类工况（ISDRJ、ISRRJ、ISCRJ）。它们在波形上均只占据部分脉冲支撑，但一次观测中目标、干扰和噪声相加，接收器无法分别读出这些分量。为界定可供评价的参考，记第 $p$ 个脉冲的目标、干扰和噪声为 $s_p$、$j_p$ 和 $e_p$。同场景无干扰观测为',
            'The simulations distinguish direct, repetitive and cyclic retransmission (ISDRJ, ISRRJ and ISCRJ). Each can occupy part of the pulse. The receiver observes a sum rather than separate target, interference and noise components. Let $s_p$, $j_p$ and $e_p$ denote these components at pulse $p$. The interference-free reference for that scene is'),
          eq(3 if full else 2,r'u_p(t)=s_p(t)+e_p(t).'),
          l('参考中保留这一次噪声实现。固定同一场景并加入干扰后，两次观测之差恰为干扰：',
            'The reference retains the noise realized in that observation. Adding interference while holding the scene fixed gives'),
          eq(4 if full else 3,r'y_p(t)-u_p(t)=j_p(t).')]
    if full:b += [l('不含目标的配对观测允许独立核对这一约定。下标的第一位表示目标存在，第二位表示干扰存在；同一父场景的两项差应相同：',
                       'A target-absent pair provides a separate check on this convention. The first subscript indicates target presence and the second interference presence. The two contrasts on a common parent must agree:'),
                   eq(5,r'y_{11,p}(t)-y_{10,p}(t)=y_{01,p}(t)-y_{00,p}(t)=j_p(t).')]
    caption=l('同一物理父场景的四种观测。行内只改变目标，列内只改变干扰，四个状态复用同一次噪声实现。',
              'Four observations of one physical parent. Moving across a row changes only the target; moving down a column changes only the interference. All states share the same realized noise.')
    b += [('![图 1　' if zh else '![Fig. 1　')+caption+'](figures/Fig1.png)\n\n'+('图 1. ' if zh else 'Fig. 1. ')+caption,
          l('图 1 中的配对仅用于监督和评价。推理时每次只给一个观测；同一接收器也可能对同背景的两个输入作出不同修正。干扰可随脉冲改变，不假设它在脉间必然相参或非相参。',
            'The paired observations in Fig. 1 are available for supervision and evaluation. At inference the receiver sees a single observation and can apply different corrections to two inputs sharing a background. Interference can vary across pulses; neither coherence nor incoherence across pulses is assumed.')]
    if not full:b += [l('将三项合并，第 $p$ 个脉冲的观测为','Combining the three terms gives the observation in pulse $p$:')]
    text=text[:start]+'\n\n'.join(b)+'\n\n'+text[stop:]
    return (text.replace('因此，真实目标保持慢时间相参，干扰在脉间非相参。','组内目标按同一多普勒演化。')
            .replace('根据式（3），ISRJ 的主体分量可由有限个','为估计式（3）中的干扰，第一阶段用有限个').replace('原子线性张成，而发射 LFM 模板对雷达接收端完全已知。','原子的线性组合近似表示它；接收端已知发射 LFM 模板。')
            .replace('依据式（5），ISRJ 的主体分量可表示为','第一阶段将观测中的干扰近似表示为')
            .replace('第一阶段必然在输出中留下','第一阶段可能在输出中留下')
            .replace('第一阶段必然留下','第一阶段可能留下')
            .replace('命题 1 保证了 $','对非零观测，命题 1 保证了 $')
            .replace('同背景四状态范式[^rsdr]','同背景四状态范式').replace('同背景四状态评价与监督范式[^rsdr]','同背景四状态评价与监督范式')
            .replace('所有结果限于单目标仿真。','独立评价的 95% 区间基于 4,000 次配对重采样，以已选权重和已拟合门限为条件。各区间单独报告，未作多重比较校正。所有结果限于单目标仿真。')
            .replace('All measurements concern single-target simulations.','For the independent evaluation, 95% intervals use 4,000 paired resamples conditional on the selected checkpoints and fitted thresholds. These are individual intervals without multiplicity adjustment. All measurements concern single-target simulations.')
            .replace('| 0.02197 | 0.00000 |','| 0.02197 | $2.23\\times 10^{-6}$ |')
            .replace('的有界限制保证微调仅吸收非整数时延及频偏峰移，而不致将一个候选拉移至其他无关峰位；被池化漏掉的弱片段则交由第二阶段残差精修补偿。','的限制把微调约束在候选附近。它不能保证局部峰对应真实分量；后续精修也不保证恢复每个遗漏片段。')
            .replace('A target-free reference does not reward removal of that same noise.','Because the reference retains the realized noise, removing that noise is counted as an error.')
            .replace('Adam[12] 状态','优化器状态').replace('Adam[46] 状态','优化器状态')
            .replace('Adam [12] states','optimizer states').replace('Adam [46] states','optimizer states'))


def study_figure(directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(7.0,2.9))
    ax.set(xlim=(0,10),ylim=(0,4));ax.axis('off')
    for x,t in [(4,'Target absent'),(7.8,'Target present')]:ax.text(x,3.56,t,ha='center',va='center',weight='bold',color='#253743')
    for y,t in [(2.5,'Interference\nabsent'),(1.1,'Interference\npresent')]:ax.text(.15,y,t,va='center',color='#253743')
    for x,y,state,label in [(4,2.5,'00',r'$E$'),(7.8,2.5,'10',r'$S+E$'),(4,1.1,'01',r'$J+E$'),(7.8,1.1,'11',r'$S+J+E$')]:
        ax.add_patch(FancyBboxPatch((x-1.37,y-.48),2.74,.96,boxstyle='round,pad=0.04,rounding_size=0.08',facecolor='#eef4f5' if x==4 else '#e7eff4',edgecolor='#718a96',linewidth=.9))
        ax.text(x,y,'$Y_{'+state+'}$ = '+label,ha='center',va='center',fontsize=14)
    fig.subplots_adjust(left=.02,right=.995,bottom=.03,top=.98)
    for ext in ['png','pdf','svg']:fig.savefig(Path(directory)/f'Fig1.{ext}',dpi=220,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
