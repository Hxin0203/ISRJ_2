"""Render the fixed 256-epoch condition tables. Run from the edition source directory."""
from pathlib import Path
import json,csv,sys
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE.parents[1]))
from tools import submission_figure_export as qa
if not (qa.SCRIPTS/'audit_panel_alignment.py').exists(): qa.SCRIPTS=Path.home()/'.codex/skills/nature-figure/scripts'
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix','axes.linewidth':.6,'font.size':8.8,'pdf.fonttype':42,'svg.fonttype':'none'})
def read(name):
    with (HERE/'esm_csv'/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def export(f,name):
    qa.export(f,HERE/'figures'/name);plt.close(f)
colors=['#3E7299','#6FA8B5','#D15B52','#E5B559','#7E6FA8'];marks=['o','s','^','D','P'];styles=['-','--','-.',':',(0,(4,2,1,2))]
def line(a,x,y,i,label):
    return a.plot(x,y,color=colors[i],ls=styles[i],marker=marks[i],ms=3.8,mec='#262626',mew=.35,lw=1,label=label)[0]
def axes(a):
    a.spines[['top','right']].set_visible(False);a.grid(axis='y',color='#d9dfe1',lw=.5);a.set_axisbelow(True)
sparse=read('S11_sparse_main_by_condition.csv');dense=read('S12_dense_grid_by_condition.csv');d=json.loads((HERE/'manuscript_sources/SCENE_AND_WIDTH_SUMMARIES.json').read_text());core=json.loads((HERE/'PAPER2_VERIFIED_DATA.json').read_text());ab=read('S10_ablation_effects.csv')
def heat():
    cm=LinearSegmentedColormap.from_list('slate',['#F4F7F9','#BDD7DC','#5E93A6','#233B4D']);f,ax=plt.subplots(1,2,figsize=(9,4.1),gridspec_kw={'width_ratios':[7,11]});f.subplots_adjust(left=.075,right=.91,bottom=.16,top=.88,wspace=.20)
    vals={(int(r['snr_db']),int(r['jsr_db'])):float(r['detection_probability']) for r in dense if r['interference_family']=='ISRRJ'}
    for i,(a,snrs) in enumerate(zip(ax,[range(-30,1,5),range(-30,-19)])):
        jsrs=list(range(-10,36,5)); mat=np.array([[vals[s,j] for s in snrs] for j in jsrs]); im=a.pcolormesh(np.arange(len(snrs)+1)-.5,np.arange(11)-.5,mat,vmin=0,vmax=1,cmap=cm,edgecolors='#444',linewidth=.33)
        for row,col in np.ndindex(mat.shape): a.text(col,row,f'{mat[row,col]:.3f}',ha='center',va='center',color='white' if mat[row,col]>.69 else '#12232c',fontsize=6.3)
        a.set(xticks=range(len(snrs)),xticklabels=list(snrs),yticks=range(10),yticklabels=jsrs if i==0 else [],xlabel='SNR (dB)');a.set_title(['(a) Full SNR range','(b) Weak-signal transition'][i],loc='left');
    ax[0].set_ylabel('JSR (dB)'); bar=f.colorbar(im,cax=f.add_axes([.93,.16,.014,.72]));bar.set_label(r'$P_D$');export(f,'Fig4')
def widths():
    f,aa=plt.subplots(1,2,figsize=(7.5,3.2));f.subplots_adjust(left=.085,right=.98,top=.87,bottom=.28,wspace=.28)
    for i,(a,key) in enumerate(zip(aa,['pd','sjrif_db'])):
        for j,w in enumerate([6,18,36,54,72]):
            rr=sorted([r for r in d['reference'] if r['metric']==key and int(r['width_samples'])==w],key=lambda r:int(r['snr_db']));assert len(rr)==11;line(a,[int(r['snr_db']) for r in rr],[float(r['mean']) for r in rr],j,f'{w/60:.1f} μs')
        a.set(xlabel='SNR (dB)',ylabel=[r'$P_D$','SJRIF (dB)'][i]);a.set_title(['(a) Detection','(b) Interference reduction'][i],loc='left');axes(a)
    f.legend(*aa[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False);export(f,'Fig5')
methods=['ReCoVP-Hybrid (seed 67)','U-Net (seed 17)','U-Net-Tail (seed 17)','Max-TF','GMM-OMP','CVED-Net']
def comparison(mech,key,name):
    f,aa=plt.subplots(2,3,sharex=True,sharey=True,figsize=(8.1,4.75));f.subplots_adjust(left=.09,right=.98,bottom=.20,top=.92,wspace=.09,hspace=.37)
    for i,(a,method) in enumerate(zip(aa.flat,methods)):
        for j,jsr in enumerate([0,10,20,30,35]):
            rr=sorted([r for r in sparse if r['interference_family']==mech and r['method']==method and int(r['jsr_db'])==jsr],key=lambda r:int(r['snr_db']));assert len(rr)==29;line(a,[int(r['snr_db']) for r in rr],[float(r[key]) for r in rr],j,f'{jsr} dB')
        a.set_title('('+chr(97+i)+') '+method.split(' (')[0],loc='left',fontsize=9);axes(a);a.set_xticks([-30,-20,-10,0,10,20]);
        if key=='E_U':a.set_yscale('log')
        else:a.set_ylim(-.04,1.05)
        if i%3==0:a.set_ylabel(r'$E_U$' if key=='E_U' else r'$P_D$')
        if i>=3:a.set_xlabel('SNR (dB)')
    f.legend(*aa.flat[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False);export(f,name)
def synthesis():
    f,(a,b)=plt.subplots(1,2,figsize=(8.25,4.4));f.subplots_adjust(left=.22,right=.98,top=.88,bottom=.24,wspace=.38)
    variants=list(dict.fromkeys(r['variant'] for r in ab));
    for i,v in enumerate(variants):
        family=v[6:] if v.startswith('leave_') else 'ISRRJ'
        for j,g in enumerate(['extreme','ordinary']):
            r=next(r for r in ab if r['variant']==v and r['interference_family']==family and r['snr_stratum']==g and r['metric']=='jammed_frame_false_alarm_rate');m,l,h=[float(r[k])*100 for k in ['variant_minus_full_delta','parent_joint_bootstrap_ci95_low','parent_joint_bootstrap_ci95_high']];a.errorbar(m,i+(j-.5)*.29,xerr=[[m-l],[h-m]],fmt=['o','s'][j],ms=3,color=colors[[0,2][j]],capsize=2,lw=.8,label=['Extreme SNR','Ordinary SNR'][j] if i==0 else None)
    a.set(yticks=range(len(variants)),yticklabels=[v.replace('_',' ') for v in variants],xlabel='Frame false-alarm difference (pp)');a.invert_yaxis();a.axvline(0,ls=':',color='gray');axes(a);a.set_title('(a) Paired retraining effects',loc='left');a.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,frameon=False,fontsize=8)
    for j,m in enumerate(['ReCoVP-Hybrid','U-Net-Tail','RSDR-Net','CVED-Net']):
        rr=[r for r in core['cal'] if r['method']==m];line(b,[100*r['frame_pfa'] for r in rr],[100*r['pd'] for r in rr],j,m)
    b.set(xlabel='Measured frame false alarms (%)',ylabel=r'$P_D$ (%)');axes(b);b.set_title('(b) Independent evaluation',loc='left');b.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=2,frameon=False,fontsize=7.5);export(f,'Fig8')
if __name__=='__main__':
    heat();widths();synthesis()
    for family,ns in [('ISRRJ',('Fig6','Fig7')),('ISDRJ',('FigS3','FigS4')),('ISCRJ',('FigS5','FigS6'))]:
        for key,name in zip(['detection_probability','E_U'],ns):comparison(family,key,name)
