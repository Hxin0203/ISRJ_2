from __future__ import annotations

import csv
import statistics

from common import CODE, OUT, ROOT, SERVER_MODE, csv_rows, read, replace, write
from wave2a_plan import FOLDER, PACKAGES
from wave2a_probe import PROBE


def package_results(wp, folder, jobs, all_jobs, journal):
    keys={'WP-10':'Supervision','WP-12B':'Receiver controls','WP-15':'Stage ablations','WP-13':'Receiver baselines'}
    rows=[]
    citations=[]
    selection=None
    main_rows=[]
    roc_rows=[]
    latency_rows=[]
    if wp=='WP-15':
        jobs=[*jobs,*[j for j in all_jobs.values() if j.get('model')=='tc_eqcunet' and j['kind']=='eval']]
    for job in jobs:
        entry=journal[job['id']]
        if entry['status']!='COMPLETED_VERIFIED' or job['kind']=='train':
            continue
        receipt=read(ROOT/entry['receipt'])
        if job['kind']=='select':
            selection=receipt['selected']
            continue
        training_job=all_jobs.get(job.get('train_job'),{})
        loss_control='wav_only' if training_job.get('recipe')=='wav_only' else 'standard'
        identity=dict(job=job['id'],model=job['model'],seed=job['seed'],epoch=job.get('epoch'),
                      reference=job.get('reference'),loss_control=loss_control,steps=job.get('steps'))
        independent=dict(calibration_physical_parents=receipt['calibration_physical_parents'],
                         evaluation_physical_parents=receipt['evaluation_physical_parents'])
        rows.extend(dict(**identity,**independent,origin=receipt['checkpoint_origin'],
                         checkpoint_sha256=receipt.get('checkpoint_sha256'),
                         median_latency_ms=receipt['median_ms_for_8_pulses'],timing_device=receipt['timing_device'],**point)
                    for point in receipt['operating_points'])
        pointer=ROOT/entry['receipt']
        for name,columns,target in (('MAIN145.csv',identity,main_rows),
                                    ('INDEPENDENT_ROC.csv',dict(**identity,**independent),roc_rows),
                                    ('LATENCY.csv',identity,latency_rows)):
            with pointer.with_name(name).open(encoding='utf-8',newline='') as file:
                target.extend(dict(**columns,**point) for point in csv.DictReader(file))
        citations.append(entry['receipt'])
    table=folder/'WAVE2A_OPERATING_POINTS.csv'
    csv_rows(table,rows)
    grouped={}
    group_fields=('model','epoch','reference','loss_control','steps','cfar','mechanism','target_fa')
    for row in rows:
        group=tuple(row[k] for k in group_fields)
        grouped.setdefault(group,[]).append(row)
    aggregate=[]
    for group,values in grouped.items():
        row=dict(zip(group_fields,group,strict=True))
        if len({v['seed'] for v in values})!=len(values):
            raise ValueError(f'Duplicate seed in Wave 2A aggregate: {group}')
        row['evaluated_seeds']=len(values)
        for key in ('pd','actual_fa'):
            sample=[float(v[key]) for v in values]
            row[key+'_mean']=statistics.mean(sample)
            row[key+'_sample_sd']=statistics.stdev(sample) if len(sample)>=2 else None
        aggregate.append(row)
    agg=folder/'WAVE2A_SEED_AGGREGATES.csv'
    csv_rows(agg,aggregate)
    main=folder/'WAVE2A_MAIN145_BY_SEED.csv'
    csv_rows(main,main_rows)
    roc=folder/'WAVE2A_INDEPENDENT_ROC.csv'
    csv_rows(roc,roc_rows)
    latency=folder/'WAVE2A_LATENCY.csv'
    csv_rows(latency,latency_rows)
    artifacts=[table,agg,main,roc,latency]
    if wp=='WP-15':
        table5=folder/'TABLE5_STAGE_RECEIVER_OPERATING_POINTS.csv'
        csv_rows(table5,[r for r in rows if r['mechanism']=='equal_weight'])
        groups={}
        for row in main_rows:
            if row['mechanism']!='equal_weight':
                continue
            key=tuple(row[k] for k in ('model','seed','epoch','snr_regime'))
            groups.setdefault(key,[]).append(row)
        table6=folder/'TABLE6_STAGE_RECEIVER_SNR_REGIMES.csv'
        csv_rows(table6,[dict(zip(('model','seed','epoch','snr_regime'),key,strict=True),
                             cells=len(subset),physical_parents_per_cell=256,
                             **{k:statistics.mean(float(r[k]) for r in subset) for k in
                                 ('pd','frame_pfa_jammer','sjrif_db','E_U','D_S','E_0')})
                         for key,subset in groups.items()])
        artifacts.extend([table5,table6])
    if wp=='WP-13':
        audit=folder/'SOURCE_AND_FORMULA_AUDIT.md'
        contents=(CODE/'SOURCE_AND_FORMULA_AUDIT.md').read_text(encoding='utf-8')
        replace(audit,lambda file:file.write(contents))
        artifacts.append(audit)
    summary=folder/'WAVE2A_SUMMARY.json'
    write(summary,dict(wp=wp,scope=keys[wp],eval_receipts=citations,eval_complete=len(citations),
          eval_expected=sum(j['kind']=='eval' for j in jobs),classical_dev_selection=selection,
          evaluation_units='1,024 independent calibration parents, 2,048 independent evaluation parents, and a separate 145-cell grid with 256 parents per cell.',
          solver='B0 training. B1 only for validated inference paths.'))
    return [*artifacts,summary]


def gate_report(tasks):
    report=OUT/'GATE_2A_REPORT.md'
    probe=read(PROBE)
    execution_host='服务器 B' if SERVER_MODE else '本机'
    lines=[f'# Gate 2A | {execution_host}核心训练','',
           '本次训练采用原版 B0，保留八个冻结的 512 轮主模型端点。','',
           f'探测选择每微批 {probe["microbatch_records"]} 条记录，每次更新 32 条记录。','',
           '| 工作包 | 状态 | 评测完成 | 核验回执 |','|---|---|---|---|']
    incomplete=[]
    for wp in PACKAGES:
        task=next(t for t in tasks['tasks'] if t['id']==wp)
        result=read((ROOT/task['output_dir'])/'WAVE2A_SUMMARY.json')
        receipt=ROOT/task['result_receipt']
        link=receipt.relative_to(OUT).as_posix()
        lines.append(f'| {wp} | {task["status"]} | {result["eval_complete"]}/{result["eval_expected"]} | [{receipt.name}]({link}) |')
        if task['status']!='COMPLETED_VERIFIED':
            incomplete.append((wp,read(receipt)['failed']))
    timing_device='服务器 B 的 RTX 5060 Ti' if SERVER_MODE else '本机的 RTX 4060'
    lines.extend(['','独立 ROC 使用 1,024 个校准父场景和 2,048 个评价父场景，报告四种 CFAR 的实际帧虚警。'
                  '145 格主表使用每格 256 个父场景，跨种子统计按干扰类别分别汇总。',
                  f'学习模型耗时来自{timing_device}，并记录具体设备及测量时的 GPU 利用率。传统接收器耗时来自运行主机的 CPU。',''])
    if incomplete:
        lines.extend(f'- {wp} 待核验作业 {", ".join(f"`{job}`" for job in failed)}。' for wp,failed in incomplete)
    lines.extend(['','WP-14、WP-22、WP-24 以及 Wave 2B 继续等待各自授权。',''])
    replace(report,lambda file:file.write('\n'.join(lines)))
    return report
