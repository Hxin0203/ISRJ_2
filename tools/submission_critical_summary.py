"""Incremental tables and full-view figures for the submission-critical queue."""
from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path

import numpy as np

from tools.durable_io import atomic_json, atomic_write
from tools.stable_hash import sha

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/submission_critical_20261128/sparse_v2'
OLD=ROOT/'outputs/original_paper_replication_256_v1'
GRID=OLD/'R5_detection'
METRICS=('pd','pd_no_jammer','Hits','FA_cells','cell_pfa_jammer','cell_pfa_noise','frame_pfa_jammer',
         'frame_pfa_noise','sjrif_db','E_U','D_S','e_S','E_0','amplitude','phase_deg',
         'pd_eq_0.01','pd_eq_0.05','pd_eq_0.1','fa_eq_0.05','noise_nmse','h0_nmse',
         'nmse_to_S','si_snr_to_S_db','output_energy_ratio')
VARIANTS=('ISDRJ','ISRRJ','ISCRJ')
_CACHE={}
_LAST_WARNINGS=[]
COLLECT_RETRIES=4
COLLECT_RETRY_DELAY=0.75


def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def _load_cell_chunks(cell):
    """Read a completed cell while a cleanup worker may be rotating chunks.

    A DONE receipt can briefly coexist with an older, overlapping chunk set
    while a repair worker archives redundant files.  Retry that transient
    state, then leave the cell out of this summary pass so a partial merge is
    never published as a valid result.
    """
    last_reason=None
    for attempt in range(COLLECT_RETRIES):
        chunks=sorted(cell.glob('parents_*.npz'))
        if not chunks:
            last_reason='no parent chunks'
        else:
            try:
                parts=[];ids=[]
                for path in chunks:
                    with np.load(path,allow_pickle=False) as z:
                        parts.append({name:z[name].copy() for name in METRICS if name in z.files})
                        ids.append(z['parent_id'].copy())
                parents=np.concatenate(ids)
                if len(np.unique(parents))==len(parents):
                    return parts,parents,None
                last_reason=f'duplicate parent ids across {len(chunks)} chunks'
            except (FileNotFoundError, OSError, ValueError) as exc:
                last_reason=f'chunk changed during read: {type(exc).__name__}: {exc}'
        if attempt+1<COLLECT_RETRIES:
            time.sleep(COLLECT_RETRY_DELAY)
    return None,None,last_reason


def sources():
    rows=[]
    for stage in ('main','comparison','ablation_reference','comparison_widths','reference_widths','grid','widths','topics','ablations'):
        for folder in (BASE/stage).glob('*'):
            if not folder.is_dir():continue
            if stage in ('main','comparison') and folder.name not in ('Hybrid67','CVEDNet','Max-TF','GMM-OMP','UNet17','UNetTail17'):continue
            if stage=='ablation_reference' and folder.name!='Hybrid17':continue
            if stage=='grid' and folder.name!='Hybrid67':continue
            if stage=='widths' and folder.name!='Hybrid67':continue
            rows.append((stage,folder.name,folder))
    rows.append(('grid','Hybrid67',GRID/'seed_67'))
    return rows


def restore_summary_cache():
    """Reuse saved aggregates whose completion receipt still has the same SHA."""
    path=BASE/'CORE_METRICS.csv'
    if not path.exists():return
    folders={(stage,method):folder for stage,method,folder in sources()}
    grouped={}
    with path.open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            folder=folders.get((row['stage'],row['method']))
            if folder is None:continue
            for name in ('snr_db','jsr_db','M','width_samples','physical_parents','cell_fa_denominator'):
                row[name]=int(row[name]) if row[name] else None
            for name in ('mean','sum'):
                row[name]=float(row[name])
                if not np.isfinite(row[name]):raise RuntimeError('nonfinite saved aggregate')
            done_path=folder/row['cell']/'DONE.json'
            grouped.setdefault(done_path,[]).append(row)
    for done_path,records in grouped.items():
        if not done_path.exists():continue
        stamp=done_path.stat().st_mtime_ns
        digest=sha(done_path)
        if (all(row['source_done_sha256']==digest for row in records)
                and done_path.stat().st_mtime_ns==stamp):
            _CACHE[str(done_path)]=(stamp,records)


def collect():
    global _LAST_WARNINGS
    _LAST_WARNINGS=[]
    rows=[];coverage={}
    for stage,method,folder in sources():
        count=0
        for done_path in sorted(folder.glob('*/DONE.json')):
            done=read(done_path);cell=done_path.parent
            stamp=done_path.stat().st_mtime_ns
            key=str(done_path)
            if key in _CACHE and _CACHE[key][0]==stamp:
                record=_CACHE[key][1]
            else:
                parts,parents,warning=_load_cell_chunks(cell)
                if warning:
                    _LAST_WARNINGS.append({'stage':stage,'method':method,'cell':cell.name,
                                           'reason':warning,'done':str(done_path)})
                    continue
                merged={name:np.concatenate([part[name] for part in parts]) for name in parts[0]}
                if any(not np.isfinite(value).all() for value in merged.values()):raise RuntimeError('nonfinite summary values')
                description=done.get('cell',{})
                tokens=cell.name.split('_')
                snr=description.get('snr',done.get('snr_db'))
                jsr=description.get('jsr',done.get('jsr_db'))
                if snr is None and 'snr' in tokens:snr=int(tokens[tokens.index('snr')+1])
                if jsr is None and 'jsr' in tokens:jsr=int(tokens[tokens.index('jsr')+1])
                # Width names have numeric values adjacent to the field label.
                if snr is None:snr=int(next(t.removeprefix('snr') for t in tokens if t.startswith('snr')))
                if jsr is None:jsr=int(next(t.removeprefix('jsr') for t in tokens if t.startswith('jsr')))
                mechanism_names=('ISRRJ',) if merged['pd'].shape[1]==1 else VARIANTS
                done_sha=sha(done_path)
                record=[]
                for index,mechanism in enumerate(mechanism_names):
                    for metric,value in merged.items():
                        per_parent=value[:,index]
                        record.append({'stage':stage,'method':method,'cell':cell.name,'mechanism':mechanism,
                                       'snr_db':snr,'jsr_db':jsr,
                                       'snr_group':'extreme' if snr<-20 else ('ordinary' if snr<=0 else 'positive'),
                                       'M':description.get('M'),'width_samples':description.get('width'),
                                       'jsr_definition':description.get('definition','support'),
                                       'metric':metric,'mean':float(per_parent.mean()),
                                       'physical_parents':len(parents),'sum':float(per_parent.sum()),
                                       'cell_fa_denominator':len(parents)*9032,'source_done_sha256':done_sha})
                _CACHE[key]=(stamp,record)
            rows.extend(record);count+=1
        coverage[f'{stage}/{method}']=count
    return rows,coverage


def draw_main(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    methods=('Hybrid67','Max-TF','GMM-OMP','CVEDNet')
    names={'Hybrid67':'ReCoVP-Hybrid (seed 67)','CVEDNet':'CVED-Net','Max-TF':'Max-TF','GMM-OMP':'GMM-OMP'}
    primary=[]
    # All comparison curves use the user-registered sparse set.  The overlap
    # at -20, -10, 0 and 10 dB is retained once, yielding 29 SNR points.
    sparse_snrs=tuple(sorted(set(range(-30,21,2)) | set(range(-20,11,5))))
    for method in methods:
        primary.extend(r for r in rows if r['method']==method and r['stage'] in ('main','comparison')
                       and r['snr_db'] in sparse_snrs and r['jsr_db'] in (0,10,20,30,35))
    signature=tuple(sorted({(r['method'],r['cell']) for r in primary}))
    marker=BASE/'figures/main/MANIFEST.json'
    if len(signature)!=4*29*5:return
    if marker.exists() and read(marker).get('condition_signature')==[list(row) for row in signature]:return
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],'font.size':8,
                         'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':7.5,'pdf.fonttype':42,'svg.fonttype':'none'})
    colors=('#4477aa','#66aabb','#cc6677','#aa8844','#8877aa')
    out=marker.parent;out.mkdir(parents=True,exist_ok=True)
    for mechanism in VARIANTS:
        for metric,ylabel in (('pd','Detection probability'),('E_U','E_U'),('D_S','D_S (original e_S)'),
                              ('sjrif_db','SJRIF (dB)'),('frame_pfa_jammer','Frame false-alarm rate'),('E_0','E_0')):
            fig,axes=plt.subplots(1,4,figsize=(10.8,2.6),layout='none',sharex=True)
            # Keep the three gutters equal even when the four y tick formats differ.
            fig.subplots_adjust(left=.08,right=.91,bottom=.19,top=.86,wspace=.38)
            for ax,method in zip(axes,methods):
                for color,jsr in zip(colors,(0,10,20,30,35)):
                    selected=sorted((r for r in primary if r['method']==method and r['mechanism']==mechanism and r['metric']==metric and r['jsr_db']==jsr),key=lambda r:r['snr_db'])
                    ax.plot([r['snr_db'] for r in selected],[max(r['mean'],1e-15) if metric in ('E_U','D_S','E_0') else r['mean'] for r in selected],marker='o',markersize=2.5,linewidth=1,color=color,label=f'{jsr} dB')
                ax.set_title(names[method]);ax.set_xlabel('SNR (dB)');ax.grid(alpha=.2)
                if metric in ('E_U','D_S','E_0'):ax.set_yscale('log')
                if metric=='pd':ax.set_ylim(0,1.02)
            axes[0].set_ylabel(ylabel)
            axes[-1].legend(title='JSR',frameon=False,loc='center left',bbox_to_anchor=(1.04,.5))
            name=out/f'{mechanism}_{metric}'
            from tools.submission_figure_export import export
            export(fig,name)
            geometry={'axes_bounds':[list(ax.get_position().bounds) for ax in axes],'figure_inches':list(fig.get_size_inches())}
            atomic_json(name.with_suffix('.layout.json'),geometry);plt.close(fig)
    atomic_json(marker,{'condition_signature':signature,'state':'RENDERED_AWAITING_FINAL_VISUAL_QA',
                        'data':'CORE_METRICS.csv','zero_log_floor':1e-15,'at_unix':time.time()})


def draw_topics():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from paper2.radar_eval import FS_HZ,pulse_compress,doppler_process,target_peak_range
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],'font.size':8,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    for method in ('Hybrid67','CVEDNet','Max-TF','GMM-OMP'):
        folder=BASE/'topics'/method
        for done in folder.glob('*/DONE.json'):
            output=BASE/'figures/waveforms'/method/done.parent.name
            alignment_reports=list(output.glob('*.alignment.json'))
            qa_reports=list(output.glob('*.qa.json'))
            if ((output/'MANIFEST.json').exists() and len(alignment_reports)==6 and len(qa_reports)==6):
                reports=[read(path) for path in qa_reports]
                checks_passed=all(report['checks']['pdf_text']['exit_code']==0
                                  and report['checks']['pdf_collisions']['exit_code']==0
                                  for report in reports)
                if checks_passed:
                    continue
            paths=sorted(done.parent.glob('parents_*.npz'))
            if not paths:continue
            with np.load(paths[0],allow_pickle=False) as z:
                observed=z['observed'][0];restored=z['restored'][0];s=z['s'][0];j=z['j'][0];e=z['epsilon'][0]
            output.mkdir(parents=True,exist_ok=True)
            diagnostics={}
            for mechanism_index,mechanism in enumerate(VARIANTS):
                first=int(np.flatnonzero(np.any(j[mechanism_index]!=0,axis=-1))[0])
                waves={'Input':observed[3,mechanism_index],'S + noise':s[mechanism_index]+e[mechanism_index],
                       'Target S':s[mechanism_index],'Output':restored[3,mechanism_index]}
                pc={name:pulse_compress(value)[0] for name,value in waves.items()}
                rd={name:doppler_process(value)[0] for name,value in pc.items()}
                lags=pulse_compress(waves['Target S'])[1];fd=doppler_process(pc['Target S'])[1]
                target=int(target_peak_range(s[mechanism_index]))
                jam_pc=pulse_compress(j[mechanism_index])[0]
                peak=int(np.argmax(np.mean(np.abs(jam_pc)**2,axis=0)))
                reference=max(float(np.max(np.abs(pc['Target S']))),1e-24)
                styles={'Input':('#999999',.75),'S + noise':('#66aabb',.8),'Target S':('#aa8844',.9),'Output':('#4477aa',1.0)}
                fig,axes=plt.subplots(2,3,figsize=(10.8,5.8),layout=None)
                fig.subplots_adjust(left=.08,right=.985,bottom=.10,top=.88,wspace=.35,hspace=.32)
                for name,wave in waves.items():
                    color,width=styles[name];t=np.arange(1800)/FS_HZ*1e6
                    axes[0,0].plot(t,wave[first].real,color=color,lw=width,label=name)
                    axes[0,1].plot(t,wave[first].imag,color=color,lw=width)
                    axes[0,2].plot(t,np.abs(wave[first]),color=color,lw=width)
                    axes[1,0].plot(lags,20*np.log10(np.maximum(np.abs(pc[name][first])/reference,1e-12)),color=color,lw=width)
                    axes[1,1].plot(lags,20*np.log10(np.maximum(np.sqrt(np.mean(np.abs(pc[name])**2,axis=0))/reference,1e-12)),color=color,lw=width)
                    axes[1,2].plot(fd/1e3,20*np.log10(np.maximum(np.abs(rd[name][:,target])/(reference*8),1e-12)),color=color,lw=width)
                for ax,label in zip(axes[0],('In-phase','Quadrature','Magnitude')):ax.set_xlabel('Fast time (us)');ax.set_ylabel(label)
                legend_handles,legend_labels=axes[0,0].get_legend_handles_labels()
                fig.legend(legend_handles,legend_labels,loc='upper center',
                           bbox_to_anchor=(.53,.98),ncol=4,frameon=False,fontsize=7.5)
                axes[1,0].set_xlabel('Range lag (sample)');axes[1,0].set_ylabel('First-pulse PC (dB)')
                axes[1,1].set_xlabel('Range lag (sample)');axes[1,1].set_ylabel('Mean-pulse PC (dB)')
                axes[1,2].set_xlabel('Doppler (kHz)');axes[1,2].set_ylabel('Target-range spectrum (dB)')
                for ax in axes.flat:ax.grid(alpha=.2)
                from tools.submission_figure_export import export
                export(fig,output/f'{mechanism}_full_view')
                plt.close(fig)
                fig,axes=plt.subplots(1,2,figsize=(7.2,2.6),layout=None)
                fig.subplots_adjust(left=.10,right=.94,bottom=.18,top=.77,wspace=.35)
                for name in waves:
                    color,width=styles[name]
                    axes[0].plot(fd/1e3,20*np.log10(np.maximum(np.abs(rd[name][:,peak])/(reference*8),1e-12)),color=color,lw=width,label=name)
                axes[0].set_xlabel('Doppler (kHz)');axes[0].set_ylabel('Jammer-range spectrum (dB)')
                legend_handles,legend_labels=axes[0].get_legend_handles_labels()
                fig.legend(legend_handles,legend_labels,loc='upper center',
                           bbox_to_anchor=(.53,.98),ncol=4,frameon=False,fontsize=7.5)
                axes[1].imshow(20*np.log10(np.maximum(np.abs(rd['Output'])/(reference*8),1e-12)),origin='lower',aspect='auto',extent=(lags[0],lags[-1],fd[0]/1e3,fd[-1]/1e3),vmin=-60,vmax=0,cmap='cividis')
                axes[1].set_xlabel('Range lag (sample)');axes[1].set_ylabel('Doppler (kHz)')
                export(fig,output/f'{mechanism}_doppler_RD')
                plt.close(fig)
                diagnostics[mechanism]={'first_jammed_pulse':first,'target_range':target,'jammer_range':peak,'target_PC_normalization':reference}
            atomic_json(output/'MANIFEST.json',{'state':'RENDERED_AWAITING_FINAL_VISUAL_QA','source':str(paths[0]),'diagnostics':diagnostics})


def draw_detection_and_widths(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tools.submission_figure_export import export
    methods=('Hybrid67',)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','STIXGeneral'],
                         'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'})
    for method in methods:
        for mechanism in VARIANTS:
            records=[r for r in rows if r['stage']=='grid' and r['method']==method
                     and r['mechanism']==mechanism and r['metric']=='pd']
            priority_snrs=set(list(range(-30,-19))+[-15,-10,-5,0])
            records=[r for r in records if r['snr_db'] in priority_snrs
                     and r['jsr_db'] in range(-10,36,5)]
            if len(records)!=150:continue
            prefix=BASE/'figures/detection'/f'{method}_{mechanism}'
            if prefix.with_suffix('.complete.json').exists():continue
            prefix.parent.mkdir(parents=True,exist_ok=True)
            lookup={(r['snr_db'],r['jsr_db']):r['mean'] for r in records}
            fig,axes=plt.subplots(1,2,figsize=(10.8,4.0),layout='constrained')
            jsrs=list(range(-10,36,5))
            for ax,snrs in zip(axes,(list(range(-30,1,5)),list(range(-30,-19)))):
                array=np.array([[lookup[(snr,jsr)] for snr in snrs] for jsr in jsrs])
                ax.pcolormesh(np.arange(len(snrs)+1),np.arange(len(jsrs)+1),array,
                              vmin=0,vmax=1,cmap='Blues',edgecolors='black',linewidth=.5)
                ax.set_xticks(np.arange(len(snrs))+.5,snrs);ax.set_yticks(np.arange(len(jsrs))+.5,jsrs)
                ax.set_xlabel('SNR (dB)');ax.set_ylabel('JSR (dB)')
                for y in range(len(jsrs)):
                    for x in range(len(snrs)):
                        value=array[y,x]
                        ax.text(x+.5,y+.5,f'{value:.3f}',ha='center',va='center',fontsize=7.5,
                                color='white' if value>.6 else 'black')
            export(fig,prefix);plt.close(fig)
            atomic_json(prefix.with_suffix('.complete.json'),{'method':method,'mechanism':mechanism,
                        'physical_parents':512,'cell_probability_range':[0,1],'source':'CORE_METRICS.csv',
                        'state':'RENDERED_AWAITING_FINAL_VISUAL_QA'})
    width_records=[r for r in rows if r['stage'] in ('widths','comparison_widths','reference_widths')]
    groups=sorted({(r['stage'],r['method'],r['M'],r['jsr_db'],r['jsr_definition']) for r in width_records})
    for stage,method,repeats,jsr,definition in groups:
        selected=[r for r in width_records if (r['stage'],r['method'],r['M'],r['jsr_db'],r['jsr_definition'])
                  ==(stage,method,repeats,jsr,definition)]
        expected=55 if stage in ('widths','reference_widths') else 145
        if len({r['cell'] for r in selected})!=expected:continue
        prefix=BASE/'figures/widths'/f'{stage}_{method}_M{repeats}_{definition}_JSR{jsr}'
        qa_path=prefix.with_suffix('.qa.json')
        if prefix.with_suffix('.complete.json').exists() and qa_path.exists():
            checks=read(qa_path)['checks']
            if all(checks[name]['exit_code']==0 for name in ('pdf_text','pdf_collisions')):
                continue
        prefix.parent.mkdir(parents=True,exist_ok=True)
        fig,axes=plt.subplots(1,2,figsize=(7.2,2.9),layout='none')
        fig.subplots_adjust(left=.10,right=.98,bottom=.18,top=.78,wspace=.35)
        for width,color in zip((6,18,36,54,72),('#4477aa','#66aabb','#cc6677','#aa8844','#8877aa')):
            for ax,metric,ylabel in zip(axes,('pd','sjrif_db'),('Detection probability','SJRIF (dB)')):
                series=sorted((r for r in selected if r['width_samples']==width and r['metric']==metric),key=lambda r:r['snr_db'])
                ax.plot([r['snr_db'] for r in series],[r['mean'] for r in series],color=color,
                        marker='o',markersize=2.5,linewidth=1,label=f'{width/60:.1f} us')
                ax.set_xlabel('SNR (dB)');ax.set_ylabel(ylabel);ax.grid(alpha=.2)
        axes[0].set_ylim(0,1.02)
        handles,labels=axes[1].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,.98),
                   ncol=5,frameon=False,fontsize=7.5)
        export(fig,prefix);plt.close(fig)
        atomic_json(prefix.with_suffix('.complete.json'),{'method':method,'M':repeats,'jsr_db':jsr,
                    'jsr_definition':definition,'physical_parents':128,'source':'CORE_METRICS.csv',
                    'stage':stage,
                    'state':'RENDERED_AWAITING_FINAL_VISUAL_QA'})


def summarize():
    rows,coverage=collect()
    signature=tuple(sorted(coverage.items()))
    prior=BASE/'SUMMARY_STATUS.json'
    if not prior.exists() or read(prior).get('signature')!=[list(value) for value in signature]:
        stream=io.StringIO(newline='')
        fields=list(rows[0]) if rows else ['stage','method','cell','mechanism','metric','mean','physical_parents']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        atomic_write(BASE/'CORE_METRICS.csv',lambda file:file.write(stream.getvalue().encode('utf-8')))
        atomic_json(prior,{'signature':signature,'coverage':coverage,'rows':len(rows),'at_unix':time.time(),
                           'seed_policy':'Hybrid67 main; Hybrid17 isolated ablation reference; four other grids deferred'})
    draw_main(rows);draw_topics();draw_detection_and_widths(rows)
    from tools.submission_critical_analysis import analyze
    analyze()


if __name__=='__main__':
    import argparse
    import traceback
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    restore_summary_cache()
    while True:
        try:
            summarize()
            atomic_json(BASE/'POSTPROCESSING_STATUS.json',{'state':'WATCHING_NEW_RESULTS','at_unix':time.time(),
                        'skipped_cells':len(_LAST_WARNINGS),'warnings':_LAST_WARNINGS[:32]})
            error_path=BASE/'POSTPROCESSING_LAST_ERROR.json'
            if error_path.exists():
                history=BASE/'history'
                history.mkdir(parents=True,exist_ok=True)
                error_path.replace(history/f'postprocessing_recovered_{time.time_ns()}.json')
        except Exception:
            import matplotlib.pyplot as plt
            plt.close('all')
            atomic_json(BASE/'POSTPROCESSING_LAST_ERROR.json',{'error':traceback.format_exc(),'at_unix':time.time()})
            if not args.watch:raise
        if not args.watch:break
        time.sleep(30)
