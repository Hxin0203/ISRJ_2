from __future__ import annotations

import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt

from common import CODE, DEV, ROOT, csv_rows, write
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, source_paths, variant
from wp00_protocol_audit import EVAL
from wp02_theory_tightness import math_block

CONDITIONS = ('Y00','Y10','Y01','Y11')
SNR_BINS = (-np.inf,-30,-25,-20,-15,-10,-5,0,np.inf)
JSR_BINS = (-np.inf,-10,0,10,20,30,40,np.inf)
EQ20_KEYS = ('direct_energy','switch_energy','direct_switch_cross','shrink_energy_over_first',
             'perp_energy_over_first','clean_removal_energy_over_first','refiner_parallel_share',
             'refiner_orthogonal_share','eq20_1_relative_residual','eq20_2_relative_residual')


def interval_labels(snr_mean, jsr_mean):
    snr_bins = np.digitize(snr_mean, SNR_BINS[1:-1])
    # The prescribed ordinary-SNR interval includes exactly zero.
    snr_bins = np.where(snr_mean == 0, len(SNR_BINS)-3, snr_bins)
    return snr_bins, np.digitize(jsr_mean, JSR_BINS[1:-1])


def summaries(name, data, values):
    count, mechanisms, _ = values['bound_0'].shape
    snr = data['snr_db'].mean(axis=1)
    jsr = data['jsr_db'].mean(axis=2)
    if snr.shape != (count,) or jsr.shape != (count, mechanisms) or not np.isfinite(snr).all():
        raise ValueError('Invalid frozen condition metadata')
    sb, jb = interval_labels(snr, jsr)
    rows=[]
    for mechanism, label in enumerate(data['jam_types']):
        for left, right in sorted(set(zip(sb, jb[:,mechanism],strict=True))):
            keep=(sb==left)&(jb[:,mechanism]==right)
            joined = {key:values[key][keep,mechanism].mean(axis=1) for key in EQ20_KEYS}
            joined['direct_share_no_cross']=np.divide(joined['direct_energy'],
                (joined['direct_energy']+joined['switch_energy']).clip(1e-30))
            for key,vector in joined.items():
                rows.append(dict(dataset=name,mechanism=str(label),snr_lower=str(SNR_BINS[left]),
                                 snr_upper=str(SNR_BINS[left+1]),jsr_lower=str(JSR_BINS[right]),
                                 jsr_upper=str(JSR_BINS[right+1]),physical_parents=int(keep.sum()),metric=key,
                                 mean=float(vector.mean()),median=float(np.median(vector)),
                                 p95=float(np.quantile(vector,.95))))
    return rows


def collect(model, data, pulse_batch, name):
    parts={}
    for lo in range(0,len(data['parent_id']),8):
        block=[data[key][lo:lo+8] for key in ('s','j','epsilon')]
        shape=block[0].shape
        values=math_block(model,*[value.reshape(-1,*shape[2:]) for value in block],
                          min(24,pulse_batch),capture_sides=True)
        for key,value in values.items():
            parts.setdefault(key,[]).append(value.reshape(shape[:3]))
        if (lo+8)%256==0:
            print(f'WP-02C {name}: {lo+8} parents',flush=True)
    return {key:np.concatenate(value) for key,value in parts.items()}


def plot(folder, values):
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    axes=axs.ravel()
    rng=np.random.default_rng(20261207)
    for index,name in enumerate(CONDITIONS):
        lhs,rhs=(values[f'{key}_{index}'].ravel() for key in ('lhs','rhs'))
        valid=np.flatnonzero((lhs>0)&(rhs>0))
        ix=rng.choice(valid,min(1000,len(valid)),replace=False)
        axes[0].loglog(rhs[ix],lhs[ix],linestyle='none',marker='.',markersize=2,alpha=.35,label=name)
        bound=np.sort(values[f'bound_{index}'].ravel()).clip(1e-20)
        axes[1].semilogx(bound,(np.arange(len(bound))+1)/len(bound),label=name)
    left,right=axes[0].get_xlim()
    axes[0].loglog([left,right],[left,right],'k:',label='Equality')
    axes[0].set(xlabel='Expression on the right of Eq. (19)',ylabel='Observed normalized energy')
    axes[1].set(xlabel='Observed energy / upper bound',ylabel='Empirical CDF')
    axes[0].legend(frameon=False,fontsize=8)
    axes[1].legend(frameon=False,fontsize=8)
    for key,label in [('gram_3','Original Gram'),('normal_3','Regularized normal')]:
        value=np.sort(values[key].ravel())
        axes[2].semilogx(value,(np.arange(len(value))+1)/len(value),label=label)
    axes[2].set(xlabel='Spectral condition number in Y11',ylabel='Empirical CDF')
    axes[2].legend(frameon=False,fontsize=8)
    for key,label in [('direct_energy','Direct'),('switch_energy','Operator change')]:
        value=np.sort(values[key].ravel()).clip(1e-20)
        axes[3].semilogx(value,(np.arange(len(value))+1)/len(value),label=label)
    axes[3].set(xlabel='Eq. (20) component energy',ylabel='Empirical CDF')
    axes[3].legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    for ext in ('png','pdf'):
        fig.savefig(folder/f'Fig_theory_verify.{ext}',dpi=600)
    plt.close(fig)


def run(folder,pulse_batch):
    configure()
    model,checkpoint,digest=load_model()
    backend=evaluation_backend()
    variant(model,backend,capture=True)
    inputs={checkpoint.relative_to(ROOT).as_posix():digest}
    rows,counts,bound_check,residual_check=[],{},[],[]
    for name,path in [('dev',DEV),('independent_evaluation',EVAL)]:
        inputs.update(frozen_data(path))
        data=load_data(path)
        values=collect(model,data,pulse_batch,name)
        counts[name]=len(np.unique(data['parent_id']))
        rows.extend(summaries(name,data,values))
        bound_check.append(max(float(values[f'bound_{i}'].max()) for i in range(4)))
        residual_check.append(max(float(values[f'eq20_{i}_relative_residual'].max()) for i in (1,2)))
        if name=='independent_evaluation':
            plot(folder,values)
    csv_rows(folder/'EQ20_BY_NATIVE_SNR_JSR.csv',rows)
    summary=dict(physical_parents=counts, rows=len(rows), inference_solver=backend,bound_ratio_max=max(bound_check),
                 decomposition_residual_max=max(residual_check),
                 aggregation='Average pulses within each physical parent and mechanism before tabulating grouped moments.',
                 snr_intervals='Ordinary includes -20 dB and 0 dB. Positive SNR excludes zero.')
    write(folder/'THEORY_CONDITION_SUMMARY.json',summary)
    return dict(files=[folder/name for name in ('EQ20_BY_NATIVE_SNR_JSR.csv','THEORY_CONDITION_SUMMARY.json',
                'Fig_theory_verify.png','Fig_theory_verify.pdf')],inputs=inputs,sources=[*source_paths(),CODE/'wp02_theory_tightness.py'],
                metrics=summary,checks={'bound_observed':max(bound_check)<=1+1e-12,'decomposition_algebra':max(residual_check)<1e-10},
                skipped={})
