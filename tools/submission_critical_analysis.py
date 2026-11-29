"""Parent-paired ablation effects and empirical background diagnostics."""
from pathlib import Path
import json
import numpy as np
from tools.durable_io import atomic_json
from tools.submission_critical_eval import cells

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/submission_critical_20261128/sparse_v2'


def values(cell,names):
    chunks=[]
    for path in sorted(cell.glob('parents_*.npz')):
        with np.load(path,allow_pickle=False) as z:
            chunks.append({key:z[key].copy() for key in ('parent_id',*names)})
    return {key:np.concatenate([part[key] for part in chunks]) for key in chunks[0]}


def paired_ablation_effects():
    full=BASE/'ablation_reference/Hybrid17'
    expected=len(cells('main'))
    if len(list(full.glob('*/DONE.json')))!=expected:return
    for folder in (BASE/'ablations').glob('*'):
        result=folder/'PAIRED_EFFECTS.json'
        if result.exists() or not (folder/'DONE.json').exists():continue
        calibration=json.loads((folder/'CALIBRATION.json').read_text(encoding='utf-8-sig'))
        threshold=calibration['paired_full_Hybrid17_thresholds']['0.05']
        groups={'extreme':[],'ordinary':[],'positive':[]};reference_ids=None
        keys=('pd','frame_pfa_jammer','D_S','E_U','E_0','sjrif_db')
        for done in sorted(folder.glob('*/DONE.json')):
            cell=done.parent
            variant=values(cell,(*keys,'pd_eq_0.05','fa_eq_0.05'))
            baseline=values(full/cell.name,(*keys,'frame_target','frame_h0'))
            if not np.array_equal(variant['parent_id'],baseline['parent_id']):raise RuntimeError('ablation baseline parent pairing differs')
            if reference_ids is not None and not np.array_equal(reference_ids,variant['parent_id']):raise RuntimeError('ablation cross-condition parents differ')
            reference_ids=variant['parent_id']
            differences={key:variant[key]-baseline[key] for key in keys}
            differences['pd_eq_0.05']=variant['pd_eq_0.05']-(baseline['frame_target']>threshold)
            differences['fa_eq_0.05']=variant['fa_eq_0.05']-(baseline['frame_h0']>threshold)
            snr=int(cell.name.split('_')[1])
            group='extreme' if snr<-20 else ('ordinary' if snr<=0 else 'positive')
            groups[group].append(differences)
        output={}
        rng=np.random.default_rng(2026112817)
        draws=rng.integers(len(reference_ids),size=(2000,len(reference_ids)))
        for group,parts in groups.items():
            output[group]={}
            for key in parts[0]:
                # Conditions are repeated observations of shared physical parents.
                per_parent=np.mean([part[key] for part in parts],axis=0)
                output[group][key]={'difference_by_mechanism':per_parent.mean(axis=0).tolist(),
                                   'parent_joint_bootstrap_ci95_by_mechanism':np.quantile(per_parent[draws].mean(axis=1),(.025,.975),axis=0).tolist(),
                                   'physical_parents':len(reference_ids),'conditions_per_parent':len(parts)}
            atomic_json(result,{'variant':folder.name,'baseline':'ablation_reference/Hybrid17, full Hybrid seed17 epoch256',
                            'training_seeds_per_variant':1,'mechanisms':['ISDRJ','ISRRJ','ISCRJ'],
                            'paired_calibration_threshold_policy':'same two seen mechanisms for leave-one comparisons',
                            'groups':output})


def background_diagnostics():
    for folder in (BASE/'topics').glob('*'):
        for done in folder.glob('*/DONE.json'):
            result=done.parent/'BACKGROUND_DIAGNOSTICS.json'
            if result.exists():continue
            path=next(done.parent.glob('parents_*.npz'))
            with np.load(path,allow_pickle=False) as z:
                output=z['restored'];observed=z['observed'];parents=z['parent_id']
            records={}
            for mechanism in range(3):
                records[str(mechanism)]={}
                for state in (0,2):
                    for label,waves in (('input',observed[:,state,mechanism]),('output',output[:,state,mechanism])):
                        power=np.abs(waves.astype(np.complex128))**2
                        centered=waves-waves.mean(axis=-1,keepdims=True)
                        variance=np.mean(np.abs(centered)**2)
                        acf=[float(np.abs(np.mean(centered[...,lag:]*centered[...,:-lag].conj()))/max(variance,1e-24)) for lag in (1,2,4,8,16)]
                        records[str(mechanism)][f'state_{state}_{label}']={
                            'real_mean':float(waves.real.mean()),'imag_mean':float(waves.imag.mean()),
                            'mean_power':float(power.mean()),'power_variance':float(power.var()),
                            'power_quantiles':np.quantile(power,(.5,.9,.99,.999,.9999)).tolist(),
                            'abs_autocorrelation_lags_1_2_4_8_16':acf}
            atomic_json(result,{'physical_parents':len(parents),'mechanism_order':['ISDRJ','ISRRJ','ISCRJ'],
                                'state_order':{'0':'thermal-noise-only','2':'jammer plus noise'},
                                'records':records,'scope':'pre-fixed 16-parent descriptive background sample; full metric tables provide condition-specific FA'})


def analyze():
    paired_ablation_effects();background_diagnostics()


if __name__=='__main__':analyze()
