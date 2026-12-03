"""Conceptual timing diagram and paired states. Time slots are schematic."""
from draw_registered_grids import plt,export
from matplotlib.patches import Rectangle,FancyBboxPatch
f,(a,b)=plt.subplots(1,2,figsize=(8.05,2.86),gridspec_kw={'width_ratios':[1.42,1]});f.subplots_adjust(left=.02,right=.98,bottom=.09,top=.86,wspace=.08)
for ax in (a,b):ax.set_axis_off()
a.set(xlim=(-3.5,10),ylim=(-.46,4.0));a.set_title('(a) Sampling and replay',loc='left',fontsize=10);b.set_title('(b) Shared-background states',loc='left',fontsize=10)
for y,label,segs in [(3,'Sample windows',[(.2,'A'),(3.2,'B'),(6.2,'C')]),(2,'Direct',[(1.2,'A'),(4.2,'B'),(7.2,'C')]),(1,'Repetitive',[(1.2,'A'),(2.2,'A'),(4.2,'B'),(5.2,'B'),(7.2,'C'),(8.2,'C')]),(0,'Cyclic',[(1.2,'A'),(4.2,'A'),(5.2,'B'),(7.2,'A'),(8.2,'B'),(9.2,'C')])]:
    a.text(-.18,y+.22,label,ha='right',va='center',fontsize=8.4);a.plot([0,9.98],[y,y],color='#70818b',lw=.6,zorder=0)
    for x,l in segs:
        a.add_patch(Rectangle((x,y),.72,.47,facecolor='#EDD596' if y==3 else {'A':'#83A7BE','B':'#A5CDD0','C':'#E0A39C'}[l],edgecolor='#53636b',lw=.6));a.text(x+.36,y+.24,l,va='center',ha='center',fontsize=7)
b.set(xlim=(0,1),ylim=(0,1));
for x,t in [(.44,'Target absent'),(.82,'Target present')]:b.text(x,.90,t,ha='center',fontsize=8.5)
for y,label,left,right,c in [(.65,'Noise',r'$\epsilon$',r'$S+\epsilon$','#e0eaf0'),(.31,'Interference\nand noise',r'$J+\epsilon$',r'$S+J+\epsilon$','#d7ebea')]:
    b.text(0,y,label,va='center',fontsize=8.1)
    for x,t in [(.44,left),(.82,right)]:
        b.add_patch(FancyBboxPatch((x-.12,y-.075),.24,.15,boxstyle='round,pad=.018',facecolor=c,edgecolor='#52636d',lw=.6));b.text(x,y,t,ha='center',va='center',fontsize=9)
    b.annotate('',xy=(.68,y),xytext=(.58,y),arrowprops=dict(arrowstyle='->',color='#576973',lw=.8))
export(f,'Fig1')
