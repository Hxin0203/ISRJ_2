"""DEV256 paired differences, aggregated across seeds at the physical-parent level."""
from draw_registered_grids import HERE,plt,np,export,axes
from pathlib import Path
import json,hashlib
wp=HERE.parents[1]/'evidence/outputs/paper2_baseline_suite_20261126/WP6'; source=wp/'FIG6_INPUT.npz';stats=json.loads((wp/'FIG6_STATS.json').read_text(encoding='utf-8-sig'));f,aa=plt.subplots(1,2,figsize=(7.25,2.8));f.subplots_adjust(left=.11,right=.98,bottom=.24,top=.84,wspace=.3)
with np.load(source,allow_pickle=False) as z:
    for a,key,k,lab in zip(aa,['u_nmse','damage'],['dE_U','dE_S'],[r'$E_U$',r'$D_S$']):
        delta=np.mean([z[f's{s}__final_K16_learned__{key}']-z[f's{s}__stage1_K16_learned__{key}'] for s in stats['seeds']],axis=0); assert abs(delta.mean()-stats[k]['mean'])<1e-6
        a.step(np.sort(delta),np.arange(1,len(delta)+1)/len(delta),where='post',color='#3E7299');a.axvline(0,ls=':',lw=1,color='k');a.set_xscale('symlog',linthresh=.005);a.set(xlabel='Final minus first stage, '+lab,ylabel='Cumulative fraction',ylim=(0,1.03));axes(a);a.set_xticks([-1,-.1,-.01,0,.01,.1],labels=['−1','−0.1','−0.01','0','0.01','0.1']);a.tick_params(axis='x',labelsize=7.4)
export(f,'FigS7')
