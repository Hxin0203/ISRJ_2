"""Original-paper-style plots, with the selected seed/epoch shown explicitly."""
import numpy as np
from tools.durable_io import atomic_json


def draw(rows, seed, base):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tools.submission_figure_export import export
    from paper2.radar_eval import FS_HZ, pulse_compress, doppler_process, target_peak_range
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],
                         'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    label=f'Hybrid seed{seed} epoch512';colors=('#4477aa','#66aabb','#cc6677','#aa8844','#8877aa')
    mechanisms=('ISDRJ','ISRRJ','ISCRJ')
    for panel,methods in [('four_method',(label,'Max-TF','GMM-OMP','CVEDNet')),
                          ('unet',(label,'UNet17','UNetTail17'))]:
        for mechanism in mechanisms:
            for metric in ('pd','frame_pfa_jammer','E_U','D_S','E_0','sjrif_db','pd_eq_0.05','fa_eq_0.05'):
                fig,axes=plt.subplots(1,len(methods),figsize=(2.7*len(methods),2.8),squeeze=False)
                fig.subplots_adjust(left=.09,right=.9,bottom=.2,top=.83,wspace=.4)
                for ax,method in zip(axes[0],methods):
                    for color,jsr in zip(colors,(0,10,20,30,35)):
                        selected=sorted((r for r in rows if r['stage']=='main' and r['method']==method and
                            r['mechanism']==mechanism and r['metric']==metric and r['jsr_db']==jsr),key=lambda r:r['snr_db'])
                        if len(selected)!=29:raise RuntimeError(f'Missing comparator cells: {method}/{mechanism}/{metric}')
                        y=[max(r['mean'],1e-15) if metric in ('E_U','D_S','E_0') else r['mean'] for r in selected]
                        ax.plot([r['snr_db'] for r in selected],y,color=color,marker='o',ms=2.5,lw=1,label=f'{jsr} dB')
                    ax.set_title(method);ax.set_xlabel('SNR (dB)');ax.grid(alpha=.2)
                    if metric in ('E_U','D_S','E_0'):ax.set_yscale('log')
                    if metric.startswith(('pd','fa_','frame_')):ax.set_ylim(0,1.02)
                axes[0,0].set_ylabel(metric);axes[0,-1].legend(title='JSR',frameon=False,loc='center left',bbox_to_anchor=(1.02,.5))
                path=base/f'figures/{panel}/{mechanism}_{metric}';path.parent.mkdir(parents=True,exist_ok=True)
                export(fig,path);plt.close(fig)
    for mechanism in mechanisms:
        lookup={(r['snr_db'],r['jsr_db']):r['mean'] for r in rows if r['stage']=='grid' and r['method']==label and r['metric']=='pd' and r['mechanism']==mechanism}
        if len(lookup)!=150:raise RuntimeError('Incomplete selected512 detection grid')
        fig,axes=plt.subplots(1,2,figsize=(10.8,4),layout='constrained');jsrs=list(range(-10,36,5))
        for ax,snrs in zip(axes,(list(range(-30,1,5)),list(range(-30,-19)))):
            data=np.array([[lookup[(snr,jsr)] for snr in snrs] for jsr in jsrs])
            ax.pcolormesh(np.arange(len(snrs)+1),np.arange(len(jsrs)+1),data,vmin=0,vmax=1,cmap='Blues',edgecolors='black',linewidth=.5)
            ax.set_xticks(np.arange(len(snrs))+.5,snrs);ax.set_yticks(np.arange(len(jsrs))+.5,jsrs)
            ax.set_xlabel('SNR (dB)');ax.set_ylabel('JSR (dB)')
            for iy in range(len(jsrs)):
                for ix in range(len(snrs)):
                    v=data[iy,ix];ax.text(ix+.5,iy+.5,f'{v:.3f}',ha='center',va='center',fontsize=7.5,color='white' if v>.6 else 'black')
        fig.suptitle(label);path=base/f'figures/detection/{mechanism}';path.parent.mkdir(parents=True,exist_ok=True)
        export(fig,path);plt.close(fig)
    widths=[r for r in rows if r['method']==label and r['stage'] in ('reference_widths','comparison_widths')]
    for stage,m,jsr,definition in sorted({(r['stage'],r['M'],r['jsr_db'],r['jsr_definition']) for r in widths}):
        fig,axes=plt.subplots(1,2,figsize=(7.2,2.9));fig.subplots_adjust(left=.1,right=.98,bottom=.19,top=.77,wspace=.35)
        for width,color in zip((6,18,36,54,72),colors):
            for ax,metric in zip(axes,('pd','sjrif_db')):
                data=sorted((r for r in widths if (r['stage'],r['M'],r['jsr_db'],r['jsr_definition'],r['width_samples'],r['metric'])==(stage,m,jsr,definition,width,metric)),key=lambda r:r['snr_db'])
                ax.plot([r['snr_db'] for r in data],[r['mean'] for r in data],color=color,marker='o',ms=2.5,lw=1,label=f'{width/60:.1f} us')
                ax.set_xlabel('SNR (dB)');ax.set_ylabel(metric);ax.grid(alpha=.2)
        axes[0].set_ylim(0,1.02);fig.legend(*axes[1].get_legend_handles_labels(),loc='upper center',ncol=5,frameon=False)
        path=base/f'figures/widths/{stage}_M{m}_{definition}_JSR{jsr}';path.parent.mkdir(parents=True,exist_ok=True)
        export(fig,path);plt.close(fig)
    for cell in sorted((base/'topics/Hybrid512').glob('*/DONE.json')):
        with np.load(next(cell.parent.glob('parents_*.npz')),allow_pickle=False) as z:
            observed=z['observed'][0];restored=z['restored'][0];s=z['s'][0];j=z['j'][0];e=z['epsilon'][0]
        for k,mechanism in enumerate(mechanisms):
            pulse=int(np.flatnonzero(np.any(j[k]!=0,axis=-1))[0])
            waves={'Input':observed[3,k],'S + noise':s[k]+e[k],'Target S':s[k],'Output':restored[3,k]}
            target=int(target_peak_range(s[k]));reference=max(float(np.abs(pulse_compress(s[k])[0]).max()),1e-24)
            fig,axes=plt.subplots(2,3,figsize=(10.8,5.8));fig.subplots_adjust(left=.08,right=.98,bottom=.1,top=.87,wspace=.35,hspace=.35)
            last_rd=None
            for (name,wave),color in zip(waves.items(),('#999999','#66aabb','#aa8844','#4477aa')):
                pc,lags=pulse_compress(wave);rd,fd=doppler_process(pc);t=np.arange(1800)/FS_HZ*1e6
                axes[0,0].plot(t,wave[pulse].real,color=color,label=name,lw=.9)
                axes[0,1].plot(t,wave[pulse].imag,color=color,lw=.9)
                axes[0,2].plot(t,np.abs(wave[pulse]),color=color,lw=.9)
                axes[1,0].plot(lags,20*np.log10(np.maximum(np.abs(pc[pulse])/reference,1e-12)),color=color,lw=.9)
                axes[1,1].plot(fd/1e3,20*np.log10(np.maximum(np.abs(rd[:,target])/(reference*8),1e-12)),color=color,lw=.9)
                last_rd=rd
            axes[1,2].imshow(20*np.log10(np.maximum(np.abs(last_rd)/(reference*8),1e-12)),origin='lower',aspect='auto',extent=(lags[0],lags[-1],fd[0]/1e3,fd[-1]/1e3),vmin=-60,vmax=0,cmap='cividis')
            for ax,title in zip(axes.flat,('In-phase','Quadrature','Magnitude','Pulse compression (dB)','Target Doppler (dB)','Output RD (dB)')):ax.set_title(title)
            for ax in axes[0]:ax.set_xlabel('Fast time (us)')
            axes[1,0].set_xlabel('Range lag (sample)');axes[1,1].set_xlabel('Doppler (kHz)')
            axes[1,2].set_xlabel('Range lag (sample)');axes[1,2].set_ylabel('Doppler (kHz)')
            fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
            path=base/f'figures/topics/{cell.parent.name}_{mechanism}';path.parent.mkdir(parents=True,exist_ok=True)
            export(fig,path);plt.close(fig)
    atomic_json(base/'figures/MANIFEST.json',{'state':'RENDERED_AWAITING_VISUAL_REVIEW','seed':seed,'epoch':512,
                  'log_floor':1e-15,'waveform_parent':'first of16 prespecified parents, unchanged from prior protocol',
                  'warning':'Machine rendering does not replace final visual review; calibration target is not guaranteed empirical testPfa.'})
