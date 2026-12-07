from __future__ import annotations

import time

import numpy as np
import torch

from common import DEV, GPU_LABEL, ROOT, csv_rows, write
from receiver import (configure, evaluate_dev, evaluation_backend, frozen_data, load_data, load_model,
                      source_paths, variant)


def run(folder, pulse_batch):
    configure()
    inputs = frozen_data(DEV)
    model, path, digest = load_model()
    inputs[path.relative_to(ROOT).as_posix()] = digest
    data = load_data(DEV)
    backend = evaluation_backend()
    rows = []
    for count in (16, 4, 8, 12, 20, 24, 32, 48, 64):
        variant(model, backend, count)
        observation = data['s'][0, 0, :1] + data['j'][0, 0, :1] + data['epsilon'][0, 0, :1]
        x = torch.from_numpy(observation).cuda()
        with torch.inference_mode():
            for _ in range(5):
                model.factor(x)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(40):
                model.factor(x)
                torch.cuda.synchronize()
            timing = (time.perf_counter() - start) * 25
        scores = evaluate_dev(model, min(pulse_batch, max(4, pulse_batch * 16 // count)), data)
        for mechanism, index in [('equal_weight', slice(None)), *[(str(name), i) for i, name in enumerate(data['jam_types'])]]:
            rows.append(dict(dataset='frozen_DEV256', device=GPU_LABEL, solver=backend, anchors=count,
                             physical_parents=len(data['parent_id']), mechanism=mechanism,
                             ms_per_pulse=timing, **{key.split('.', 1)[1]: float(value[:, index].mean())
                             for key, value in scores.items() if key.startswith('main.')}))
        print(f'WP-08 K={count} finished', flush=True)
    csv_rows(folder / 'DEV256_K_SWEEP.csv', rows)
    means = {str(row['anchors']): row['frame_pfa_jammer'] for row in rows if row['mechanism'] == 'equal_weight'}
    summary = dict(dev256_frame_fa_by_K=means, gate_summary_zh=[
        f'冻结 DEV256 的 K=16 帧虚警率为 {means["16"]:.2%}，K=64 时为 {means["64"]:.2%}。',
        '本机缺少已冻结的切片宽度组件。DEV256 使用原始混合工况，因此这两项读数不能回答 0.10 μs 专题。',
    ])
    write(folder / 'K_SUMMARY.json', summary)
    return dict(files=[folder / 'DEV256_K_SWEEP.csv', folder / 'K_SUMMARY.json'], inputs=inputs,
                sources=source_paths(), metrics=summary, checks={'all_nine_anchor_counts': len(means) == 9},
                skipped={'registered_width_grid': 'No local frozen width-specific component archives; cache-miss regeneration excluded'})
