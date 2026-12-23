"""Recompute supplement tables and MATLAB plot inputs from the supplied CSV summaries."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.io import savemat


def compare_supervision(supervision, save):
    """Match the same architecture, training seed, and condition before differencing."""
    columns = ['E_U', 'D_S', 'damage_amp', 'damage_phase', 'gain_error', 'damage_shape', 'E_0']
    identity = ['model', 'seed', 'snr_regime', 'snr_db', 'jsr_db']
    paired = supervision.query("reference in ['same', 'clean']").pivot(
        index=identity, columns='reference', values=columns
    )
    assert len(paired) == 3 * 3 * 145 and paired.notna().all().all()
    clean = paired.xs('clean', axis=1, level='reference')
    same = paired.xs('same', axis=1, level='reference')
    change = clean - same
    save('S5_clean_minus_same', change.reset_index())

    # Repeated conditions share physical scenes. These counts describe the grid.
    rows = []
    for regime, subset in [('all', change), *change.groupby(level='snr_regime')]:
        for model, delta in subset.groupby(level='model'):
            before = clean.loc[delta.index].mean()
            after = same.loc[delta.index].mean()
            reduction = delta.mean()
            rows.append({
                'model': model,
                'snr_regime': regime,
                'seed_condition_pairs': len(delta),
                'lower_damage_pairs': int((delta.D_S > 0).sum()),
                'damage_clean': before.D_S,
                'damage_same': after.D_S,
                'damage_reduction_fraction': reduction.D_S / before.D_S,
                'gain_share_of_damage_reduction': reduction.gain_error / reduction.D_S,
                'amplitude_clean_over_same': before.damage_amp / after.damage_amp,
                'E0_clean_over_same': before.E_0 / after.E_0,
            })
    save('S5_supervision_changes', pd.DataFrame(rows))


def derive(bundle):
    base = Path(bundle) / 'data'
    folder = base / 'derived'
    folder.mkdir(parents=True, exist_ok=True)
    def read(group, name):
        return pd.read_csv(base/'source'/group/(name+'.csv'))
    def save(name, frame):
        frame.to_csv(folder/(name+'.csv'),index=False,encoding='utf-8-sig')
    def summarize(frame, by, columns):
        result = frame.groupby(by,sort=False)[columns].agg(['mean','std'])
        result.columns = ['_'.join(pair) for pair in result.columns]
        result.insert(0,'seeds',frame.groupby(by,sort=False).size())
        return result.reset_index()

    metrics = ['E_U','D_S','sjrif_db','E_0','pd','frame_pfa_jammer']
    dev = read('archive','DEV_ENDPOINTS').query('epoch==512').rename(columns={
        'u_nmse':'E_U','damage':'D_S','no_jammer_pooled_nmse':'E_0'})
    grid = read('experiment12A','MAIN145_BY_SEED').query("mechanism=='equal_weight'")
    independent = read('experiment12A','INDEPENDENT_BY_SEED').query(
        "mechanism=='equal_weight' and snr_regime=='all' and target_fa.isna()").rename(
        columns={'u_nmse':'E_U','damage':'D_S','realized_fa':'frame_pfa_jammer'})
    assert len(grid)==8*145 and len(dev)==len(independent)==8
    seeds = pd.concat([dev.assign(sample='DEV256'),grid.groupby('seed')[metrics].mean().reset_index().assign(
        sample='GRID145'),independent.assign(sample='EVAL2048')],ignore_index=True)[['sample','seed']+metrics]
    save('S3_seeds',seeds)
    save('S3_dispersion',summarize(seeds,['sample'],metrics))
    save('S3_grid_by_seed_stratum',grid.groupby(['seed','snr_regime'])[metrics].mean().reset_index())
    by_snr = grid.groupby(['snr_db','seed'])[metrics].mean().reset_index()
    save('S3_seed_snr',by_snr)
    plot = {}
    for col in ('E_U','E_0'):
        wide=by_snr.pivot(index='snr_db',columns='seed',values=col)
        plot['S1_'+col]=wide.to_numpy()
    plot['snr']=wide.index.to_numpy(dtype=float)
    plot['seeds']=wide.columns.to_numpy(dtype=float)
    iou = read('experiment04','WINDOW_IOU_STATS').query("aggregation=='max' and metric=='iou'")
    delays = read('experiment04','DELAY_MATCH_STATS').query("active_subset=='top4' and stage=='refined'")
    windows = iou[['mechanism','jnr_group','n','mean','median']].merge(
        delays[['mechanism','jnr_group','median','p95']],on=['mechanism','jnr_group'],
        suffixes=('_iou','_delay'),validate='one_to_one')
    save('S3_window_delay',windows)
    for col in ['mean','median_delay']:
        plot['S2_'+col]=windows.pivot(index='jnr_group',columns='mechanism',values=col).loc[
            ['<0','0_to_20','>20'],['direct','repeat','cyclic']].to_numpy()
    primary = read('paper','main145_by_mechanism_seed').query("endpoint in ['97','fixed','sealed']")
    main = primary.query("mechanism=='equal_weight'").copy()
    assert len(main)==725 and len(primary)==2900
    measures=metrics[:-1]
    np.testing.assert_allclose(main.groupby('method')[measures].mean(),
        read('paper','main145_primary').set_index('method')[measures].sort_index(),rtol=1e-7)
    for suffix, group in [('by_snr',['snr_db']),('by_jsr',['jsr_db']),('strata',['snr_group'])]:
        save('S4_'+suffix,main.groupby(['method']+group)[measures].mean().reset_index())
    save('S4_grid',main)
    save('S4_mechanisms',primary.groupby(['method','mechanism'])[measures].mean().reset_index())
    save('S4_mechanisms_strata',primary.groupby(['method','mechanism','snr_group'])[measures].mean().reset_index())
    gaps=[]
    for metric in ('E_U','D_S','sjrif_db'):
        data=main.pivot(index=['snr_db','jsr_db'],columns='method',values=metric)
        ours=data.pop('ReCoVP-Hybrid')
        if metric=='sjrif_db':
            other=data.max(axis=1)
            winner=data.idxmax(axis=1)
            delta=ours-other
        else:
            other=data.min(axis=1)
            winner=data.idxmin(axis=1)
            delta=10*np.log10(other/ours)
        gaps.append(pd.DataFrame(dict(metric=metric,hybrid=ours,best_other=other,other_method=winner,
                                      gain_dB=delta,strict_win=delta>0)).reset_index())
        plot['S3_'+metric]=delta.unstack('snr_db').to_numpy()
    gain=pd.concat(gaps)
    save('S4_best_other',gain)
    wins=gain.groupby('metric').strict_win.sum()
    assert wins.to_dict() == {'E_U': 140, 'D_S': 132, 'sjrif_db': 106}

    grouped=[]
    points=[]
    identifiers=['model','reference','epoch','steps','loss_control','seed']
    parts=['damage_amp','damage_phase','gain_error','damage_shape']
    for k in ('10','12B','13','15'):
        src='controls'+k
        raw=read(src,'WAVE2A_MAIN145_BY_SEED').query("mechanism=='equal_weight'").copy()
        op=read(src,'WAVE2A_OPERATING_POINTS').query("mechanism=='equal_weight'").copy()
        for df in (raw,op):
            for c in ['epoch','steps']:
                df[c]=df[c].fillna(0).astype(int)
        raw['gain_error']=raw.damage_amp+raw.damage_phase
        assert (raw.groupby('job').size()==145).all()
        assert not raw.duplicated(['job', 'snr_db', 'jsr_db']).any()
        assert set(raw.job) == set(op.job)
        grouped.append(raw.assign(series=k))
        points.append(op.assign(series=k))
    controls=pd.concat(grouped,ignore_index=True)
    points=pd.concat(points,ignore_index=True)
    keys=['series']+identifiers
    result=controls.groupby(keys)[metrics+parts].mean().reset_index()
    assert len(result) == 90
    save('S5_all_control_seeds',result)
    save('S5_all_control_stats',summarize(result,keys[:-1],metrics+parts))
    save('S5_all_control_strata',controls.groupby(keys+['snr_regime'])[metrics+parts].mean().reset_index())
    save('S4_detector_by_seed',points[keys+['cfar','target_fa','threshold','pd','actual_fa']])
    condition="series=='10' or (series=='13' and model=='mred_receiver')"
    sup=controls.query(condition).query("loss_control=='standard'").copy()
    assert len(sup)==24*145
    np.testing.assert_allclose(sup.D_S,sup.gain_error+sup.damage_shape,atol=5e-6,rtol=2e-5)
    pooled=[]
    for name, subset in [('all',sup),*sup.groupby('snr_regime')]:
        pooled.append(subset.groupby(identifiers)[metrics+parts].mean().reset_index().assign(stratum=name))
    sup_seeds=pd.concat(pooled,ignore_index=True)
    save('S5_supervision_seeds',sup_seeds)
    sup_stats=summarize(sup_seeds,['stratum','model','reference'],metrics+parts)
    save('S5_supervision_stats',sup_stats)
    for col in ['D_S','gain_error','E_0']:
        for model in ['hybrid','plain_unet','mred_receiver']:
            line=sup[sup.model==model].groupby(['snr_db','reference'])[col].mean().unstack()
            plot['S5_'+model+'_'+col]=line.reindex(columns=['clean','indep','same']).to_numpy()
    compare_supervision(sup, save)
    # A single training run can occur in more than one published control series.
    # Keep its original context and explicitly select the reference series in each table.
    selected=points.query(condition).query("loss_control=='standard'")
    save('S5_supervision_detection',summarize(selected,['model','reference','cfar','target_fa'],['pd','actual_fa']))
    roc=read('extensions','figure9_roc_curve')
    for index,model in enumerate(['Hybrid','MREDNet','PlainUNet','CVED-Net','CV-FISTA-Net L=8']):
        curve=roc[roc.method==model][['fa_percent','pd_percent']].to_numpy()
        assert curve.shape[0]>0
        plot['S4_roc'+str(index+1)]=curve
    local=read('diagnostics','C_preserve_means')
    for index,model in enumerate(['ReCoVP-Hybrid','MREDNet','PlainUNet','CVED-Net','CV-Attn-UNet']):
        plot['S4_local'+str(index+1)]=local[local.method==model].sort_values('snr_db')[['snr_db','Ec_mean']].to_numpy()
    width=read('extensions','width_energy_165')
    for jsr in [10,20,30]:
        for col in ['EU','pd']:
            frame=width[width.jsr_db==jsr].pivot(index='snr_db',columns='width_samples',values=col)
            plot[f'S6_{col}{jsr}']=frame.to_numpy()
    plot['S6_snr']=frame.index.to_numpy(dtype=float)
    plot['S6_width']=frame.columns.to_numpy(dtype=float)/60
    latency=read('diagnostics','C_latency_5060Ti')
    latency['milliseconds_per_pulse']=latency.median_ms/latency.pulses
    latency['pulses_per_second']=1000/latency.milliseconds_per_pulse
    save('S6_timing',latency)
    stages=read('experiment23C','CUDA_MODULE_LATENCY')
    save('S6_module_timing',stages.groupby(['solver','pulses','stage']).median_cuda_event_ms.median().reset_index())
    savemat(folder/'supplement.mat',plot,do_compression=True)
    print('Coverage:',wins.to_dict(),' / 145. Verified control runs:',len(result))

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('bundle',nargs='?',type=Path,default=Path(__file__).resolve().parents[1])
    derive(parser.parse_args().bundle)
