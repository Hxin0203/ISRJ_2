from __future__ import annotations

import numpy as np

from common import MASTER, ROOT, csv_rows, read, sha, write
from paper2.evaluation_1103_v4 import states_from_components
from receiver import frozen_data, load_data, load_model, restore, variant
from tools.submission_critical_eval import cells, metric_values

MASTER_PATH = MASTER / 'components/test_0_0.npz'
HISTORICAL_RUNNER = ROOT / 'tools/submission_critical_eval.py'
FIELDS = ('pd','frame_pfa_jammer','sjrif_db','E_U','D_S','E_0','pd_eq_0.01','fa_eq_0.01','pd_eq_0.02',
          'fa_eq_0.02','pd_eq_0.05','fa_eq_0.05','pd_eq_0.1','fa_eq_0.1','false_peak_suppression_db')


def reevaluate(folder, seeds, backend, pulse_batch):
    inputs = frozen_data(MASTER_PATH)
    master = load_data(MASTER_PATH)
    parent_count = 256
    primary = slice(0,parent_count)
    cell_specs = cells('main')
    if len(cell_specs) != 145 or len(master['parent_id']) < parent_count:
        raise ValueError('Historical sparse grid geometry changed')
    results = []
    for seed in seeds:
        directory = folder / 'main145' / f'seed_{seed}'
        cal_file = folder / 'scores' / f'Hybrid-{seed}' / 'CAL_SCORES.npz'
        cal_digest = sha(cal_file)
        with np.load(cal_file, allow_pickle=False) as archive:
            distribution = archive['main.h0']
        if read(cal_file.with_suffix('.json'))['file_sha256'] != cal_digest or len(distribution) != 1024:
            raise ValueError(f'Independent calibration receipt invalid for seed {seed}')
        model,path,digest=load_model('hybrid',seed,512)
        inputs[path.relative_to(ROOT).as_posix()]=digest
        variant(model,backend)
        thresholds = {str(p):float(np.quantile(distribution,1-p,method='higher')) for p in (.01,.02,.05,.1)}
        for i, cell in enumerate(cell_specs,1):
            output = directory / (cell['name'] + '.json')
            binding = dict(checkpoint_sha256=digest, components_sha256=inputs[MASTER_PATH.relative_to(ROOT).as_posix()],
                           solver=backend, calibration_scores_sha256=cal_digest, runner_sha256=sha(HISTORICAL_RUNNER),
                           implementation_sha256=sha(ROOT/'tools/rev_supp_20261207/registered_main_grid.py'),
                           parent_selection=[0,parent_count], cell=cell)
            if output.is_file() and read(output)['binding']==binding:
                rows=read(output)['mean_rows']
            else:
                s=master['s'][primary]
                # Only the pre-registered scalar amplitude conditions of the existing receiver benchmark.
                j=master['j'][primary]*np.float32(10**(cell['jsr']/20))
                e=master['epsilon'][primary]*np.float32(10**(-cell['snr']/20))
                by_metric={k:[] for k in FIELDS}
                for lo in range(0,parent_count,8):
                    cut=slice(lo,lo+8)
                    obs=states_from_components(s[cut],j[cut],e[cut])
                    wave=restore(model,'hybrid',obs,pulse_batch)['main']
                    m=metric_values(s[cut],j[cut],e[cut],wave,master['doppler_hz'][cut],thresholds)
                    for key in FIELDS:
                        by_metric[key].append(m[key])
                regime='extreme' if cell['snr'] < -20 else 'ordinary' if cell['snr'] <= 0 else 'positive'
                rows=[]
                for mode,col in [('equal_weight',slice(None)),*[(str(m),k) for k,m in enumerate(master['jam_types'])]]:
                    rows.append(dict(seed=seed,epoch=512,snr_db=cell['snr'],jsr_db=cell['jsr'],snr_regime=regime,
                                    mechanism=mode,physical_parents=parent_count,
                                    **{key:float(np.concatenate(arrays)[:,col].mean()) for key,arrays in by_metric.items()}))
                write(output,dict(binding=binding,mean_rows=rows))
            results.extend(rows)
            if i % 10 == 0 or i == len(cell_specs):
                print(f'WP-12A seed {seed}, main-grid cells {i}/{len(cell_specs)}',flush=True)
        csv_rows(folder/'MAIN145_BY_SEED.csv',results)
    aggregate=[]
    for group in sorted({(r['snr_db'],r['jsr_db'],r['mechanism'],r['snr_regime']) for r in results}):
        snr,jsr,mechanism,regime=group
        rows=[r for r in results if (r['snr_db'],r['jsr_db'],r['mechanism'],r['snr_regime']) == group]
        entry=dict(snr_db=snr,jsr_db=jsr,mechanism=mechanism,snr_regime=regime,seed_count=len(rows),physical_parents=parent_count)
        for key in FIELDS:
            values=np.array([r[key] for r in rows])
            entry[key+'_mean']=float(values.mean())
            entry[key+'_sd']=float(values.std(ddof=1)) if len(values)>1 else None
        aggregate.append(entry)
    csv_rows(folder/'MAIN145_SEED_AGGREGATES.csv',aggregate)
    return inputs,len(cell_specs),parent_count
