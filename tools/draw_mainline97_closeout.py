"""Render the mainline figures from frozen, aggregate-only CSV and JSON records."""
import csv,json,sys
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1];D=ROOT/'reports/mainline97_replay_20261203';OUT=ROOT/'manuscript/mainline97_512/figures';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT));from tools import submission_figure_export as qa
if not (qa.SCRIPTS/'audit_panel_alignment.py').is_file():qa.SCRIPTS=Path.home()/'.codex/skills/nature-figure/scripts'
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','font.size':9,'axes.linewidth':.7,'svg.fonttype':'none','pdf.fonttype':42,'axes.unicode_minus':True})
colors=['#3E7299','#68A0AE','#BA5148','#C0872C','#746499'];markers=['o','s','^','D','P'];lines=['-','--','-.',':',(0,(5,2,1,2))];methods=['Hybrid seed97 epoch512','UNet17','UNetTail17','Max-TF','GMM-OMP','CVEDNet'];pretty=['ReCoVP-Hybrid','U-Net','U-Net-Tail','Max-TF','GMM-OMP','CVED-Net']
def export(fig,name):
    qa.export(fig,OUT/name);plt.close(fig);check=json.loads((OUT/(name+'.qa.json')).read_text());assert all(c['exit_code']==0 for c in check['checks'].values()),name
    svg=OUT/(name+'.svg')
    svg.write_bytes(('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf8').splitlines())+'\n').encode('utf8'))

def compare():
    with (D/'FIGURE_SOURCE_ISRRJ.csv').open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==870
    for key in ('pd','E_U'):
        fig,axes=plt.subplots(2,3,sharex=True,sharey=True,figsize=(8.2,4.7));fig.subplots_adjust(left=.095,right=.983,top=.916,bottom=.19,wspace=.10,hspace=.39)
        for i,(ax,m) in enumerate(zip(axes.flat,methods)):
            for z,jsr in enumerate([0,10,20,30,35]):
                g=sorted([r for r in rows if r['method']==m and int(r['jsr_db'])==jsr],key=lambda r:int(r['snr_db']));assert len(g)==len({r['snr_db'] for r in g})==29;assert all(r['mechanism']=='ISRRJ' for r in g)
                ax.plot([int(r['snr_db']) for r in g],[float(r[key]) for r in g],ls=lines[z],marker=markers[z],ms=3.4,color=colors[z],mec='#26353D',mew=.35,lw=.95,label=f'{jsr} dB')
            ax.set_title(f'({chr(97+i)}) {pretty[i]}',loc='left',fontsize=9.5);ax.spines[['right','top']].set_visible(False);ax.grid(axis='y',color='#d4dce0',lw=.55);ax.set_axisbelow(True);ax.set_xticks([-30,-20,-10,0,10,20]);
            if key=='pd':ax.set_ylim(-.035,1.045)
            else:ax.set_yscale('log')
            if i%3==0:ax.set_ylabel(r'$P_D$' if key=='pd' else r'$E_U$')
            if i>=3:ax.set_xlabel('SNR (dB)')
        fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.012),ncol=5,frameon=False);export(fig,'ISRRJ_detection' if key=='pd' else 'ISRRJ_restoration')

def calibrated():
    rows=json.loads((D/'CLOSEOUT_AUDIT.json').read_text(encoding='utf-8-sig'))['contrasts'];fig,axes=plt.subplots(1,2,figsize=(7.6,3.05),sharey=True);fig.subplots_adjust(left=.14,right=.975,top=.86,bottom=.29,wspace=.21)
    for i,(ax,metric) in enumerate(zip(axes,['detection','jammed_frame_false_alarm'])):
        for k,(peer,color,mk) in enumerate(zip(['RSDR-Net','U-Net'],[colors[0],colors[2]],['o','s'])):
            subset=sorted([r for r in rows if r['comparator']==peer and r['metric']==metric],key=lambda r:r['target']);assert len(subset)==4
            x=np.array([r['difference_pp'] for r in subset]);lo=np.array([r['ci95_low_pp'] for r in subset]);hi=np.array([r['ci95_high_pp'] for r in subset]);ax.errorbar(x,np.arange(4)+(k-.5)*.23,xerr=[x-lo,hi-x],fmt=mk,ms=4,mec='#333',mew=.5,color=color,lw=1.1,capsize=2.7,label='Hybrid minus '+peer)
        ax.axvline(0,ls=':',lw=.8,color='#555');ax.set_xlabel('Difference (percentage points)');ax.set_title(['(a) Detection','(b) Measured frame false alarms'][i],loc='left',fontsize=9.5);ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',color='#d7dee1',lw=.55);ax.set_axisbelow(True)
    axes[0].set(yticks=range(4),yticklabels=['1%','2%','5%','10%'],ylabel='Calibration target',ylim=(3.45,-.45));fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',bbox_to_anchor=(.5,.005),frameon=False);export(fig,'independent_paired')

if __name__=='__main__':compare();calibrated()
