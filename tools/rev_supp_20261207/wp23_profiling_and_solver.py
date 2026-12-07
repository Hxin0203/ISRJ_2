from __future__ import annotations

import copy
import time

import numpy as np
import torch

from common import CODE, DEV, GPU_LABEL, OUT, ROOT, TRAIN, csv_rows, read, sha, write
from paper2.train_1103 import make_batch
from receiver import BACKENDS, configure, evaluate_dev, load_data, load_model, variant
from tools.vp_1103_recovp_hybrid_objective import hybrid_objective
from wp00_protocol_audit import DEV_METRICS


def relative(measurement, reference):
    denominator = torch.linalg.vector_norm(reference).clamp_min(1e-30)
    return float(torch.linalg.vector_norm(measurement - reference) / denominator)


def compare_backends(model, data):
    y = (data['s'][:16] + data['j'][:16] + data['epsilon'][:16]).reshape(-1, 1800)
    rng = np.random.default_rng(20261207)
    probe = torch.from_numpy(y[rng.choice(len(y), 64, replace=False)]).cuda()
    results = {name: dict(forward_fp64=0.0, output_fp32=0.0, gradient_max_tensor=0.0,
                          solve_gradient_max_tensor=0.0) for name in BACKENDS}
    for x in probe.split(8):
        candidates = {}
        for name in BACKENDS:
            variant(model, name, capture=True)
            factor = model.factor(x)
            expected = (x * (.41 + .19j)).resolve_conj()
            loss = (factor['restored'] - expected).abs().square().mean()
            grads = torch.autograd.grad(loss, tuple(model.parameters()), retain_graph=True)
            solve_grads = torch.autograd.grad(factor['correction_norm64'].abs().square().mean(),
                                             (factor['normal'], factor['dictionary']))
            candidates[name] = (factor['correction_norm64'].detach(), factor['restored'].detach(), grads, solve_grads)
        b0 = candidates['B0']
        for name, (internal, output, grads, solve_grads) in candidates.items():
            current = dict(forward_fp64=relative(internal, b0[0]), output_fp32=relative(output, b0[1]),
                           gradient_max_tensor=max(relative(g, ref) for g, ref in zip(grads, b0[2], strict=True)),
                           solve_gradient_max_tensor=max(relative(g, ref) for g, ref in zip(solve_grads, b0[3], strict=True)))
            for key, value in current.items():
                results[name][key] = max(value, results[name][key])
    return results, probe


def cuda_latency(model, probe):
    rng = np.random.default_rng(20261207)
    table = []
    samples = [(name, count) for name in BACKENDS for count in (1, 8, 64)]
    with torch.inference_mode():
        for round_index in range(5):
            for index in rng.permutation(len(samples)):
                name, count = samples[index]
                variant(model, name)
                x = probe[:count]
                for _ in range(5):
                    model.factor(x)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base_bytes = torch.cuda.memory_allocated()
                durations = []
                for _ in range(40):
                    begin = time.perf_counter()
                    model.factor(x)
                    torch.cuda.synchronize()
                    durations.append(1000 * (time.perf_counter() - begin))
                table.append(dict(device=GPU_LABEL, backend=name, pulses=count, round=round_index + 1,
                                  median_ms=float(np.median(durations)), p95_ms=float(np.quantile(durations, .95)),
                                  peak_extra_bytes=torch.cuda.max_memory_allocated() - base_bytes))
    return table


def throughput(model, pulse_batch):
    from paper2.train_1103 import load_arrays

    data = load_arrays(TRAIN)
    ids = np.random.default_rng(20261207).permutation(len(data['s']) * 3)[:256]
    micro = min(8, max(1, pulse_batch // 32))
    rows = []
    for backend in ('B0', 'B1'):
        scratch = copy.deepcopy(model)
        variant(scratch, backend)
        scratch.train()
        optimizer = torch.optim.Adam(scratch.parameters(), lr=2e-6)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for offset in range(0, len(ids), 32):
            optimizer.zero_grad(set_to_none=True)
            for split in range(offset, offset + 32, micro):
                selected = ids[split:min(offset + 32, split + micro)]
                loss = hybrid_objective(scratch, make_batch(data, selected, torch.device('cuda')))['total']
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Nonfinite scratch benchmark loss for {backend}')
                (loss * (len(selected) / 32)).backward()
            torch.nn.utils.clip_grad_norm_(scratch.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        rows.append(dict(device=GPU_LABEL, backend=backend, measured_seconds_256_records=seconds,
                         extrapolated_seconds_1536_records=6 * seconds, effective_record_batch=32,
                         microbatch_records=micro, optimizer_updates=8))
        print(f'{backend} scratch benchmark: {seconds:.2f}s for 256 records', flush=True)
    return rows


def run(folder, pulse_batch):
    configure()
    model, checkpoint_path, checkpoint_sha = load_model()
    data = load_data(DEV)
    comparisons, probe = compare_backends(model, data)
    csv_rows(folder / 'SOLVER_ERRORS.csv', [dict(backend=name, **row) for name, row in comparisons.items()])
    # Keep the algebra check and the accuracy of mixed-precision parameter gradients separate.
    b1 = comparisons['B1']
    variant(model, 'B1')
    measurements = evaluate_dev(model, pulse_batch, data)
    baseline = read(OUT / 'WP00_protocol/DEV256_SMOKE.json')['metrics']
    deltas = {key: abs(float(measurements['main.' + key].mean()) - baseline[key]['local']) for key in DEV_METRICS}
    checks = dict(fp64_forward_limit=b1['forward_fp64'] < 1e-11,
                  end_to_end_gradient_limit=b1['gradient_max_tensor'] < 1e-10,
                  dev_detection_exact=all(deltas[key] == 0 for key in DEV_METRICS[:2]),
                  dev_continuous_within_fp32_roundoff=all(deltas[key] <= 1e-7 for key in DEV_METRICS[2:]))
    write(folder / 'SOLVER_VALIDATION.json', dict(max_relative_error=b1, dev_mean_absolute_delta=deltas,
          checks=checks, probe_pulses=len(probe), gradient_method='Maximum over relative L2 of each parameter tensor'))
    print(f'B1 DEV and numerical checks {checks}', flush=True)
    timing = cuda_latency(model, probe)
    csv_rows(folder / 'RTX4060_LATENCY.csv', timing)
    training = throughput(model, pulse_batch)
    csv_rows(folder / 'RTX4060_TRAINING_THROUGHPUT.csv', training)
    speedup = training[0]['measured_seconds_256_records'] / training[1]['measured_seconds_256_records']
    summary = dict(b1=b1, b1_speedup_256_records=speedup, b1_training_approved=all(checks.values()),
                   training=training, parameter_report=model.parameter_report(), gate_summary_zh=[
                       f'B1 的 FP64 前向相对误差为 {b1["forward_fp64"]:.3g}，端到端最大参数梯度相对误差为 {b1["gradient_max_tensor"]:.3g}。',
                       f'本机 256 条记录的实测加速比为 {speedup:.3f}×。完整 1,536 条记录的轮次耗时按测量值外推。',
                       'Wave 2–4 含多种网络和不同预算，Hybrid 的单次基准无法给出各训练组合的精确总时长。',
                   ])
    write(folder / 'SOLVER_SUMMARY.json', summary)
    return dict(files=[folder / name for name in ('SOLVER_ERRORS.csv', 'SOLVER_VALIDATION.json', 'RTX4060_LATENCY.csv',
                                                   'RTX4060_TRAINING_THROUGHPUT.csv', 'SOLVER_SUMMARY.json')],
                inputs={checkpoint_path.relative_to(ROOT).as_posix(): checkpoint_sha,
                        DEV.relative_to(ROOT).as_posix(): sha(DEV), TRAIN.relative_to(ROOT).as_posix(): sha(TRAIN)},
                sources=[CODE / 'receiver.py', ROOT / 'tools/vp_1103_recovp_hybrid.py',
                         ROOT / 'tools/vp_1103_recovp_hybrid_objective.py'],
                metrics=summary, checks=checks,
                skipped={'profiling_breakdown': 'Module-level CUDA timings, CPU timings and full MAC/FLOP accounting pending',
                         'gradient_coverage': '64 sampled pulses for gradient comparison; full DEV metrics for B1',
                         'runtime_reestimate': 'A Hybrid-only benchmark cannot certify training runtime for other architectures'})
