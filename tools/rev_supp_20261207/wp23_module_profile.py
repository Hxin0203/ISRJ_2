from __future__ import annotations

import inspect
import platform
import textwrap
import time
import types
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from common import DEV, GPU_LABEL, ROOT, csv_rows, resources, write
from receiver import SOLVE, configure, frozen, frozen_data, load_data, load_model, source_paths, variant

PULSES = (1,8,64)
BACKENDS = ('B0','B1')


class EventRecorder:
    def __init__(self):
        self.events = {}

    @contextmanager
    def measure(self, name):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.events[name]=(start,end)


def instrument(model,backend,recorder):
    src=textwrap.dedent(inspect.getsource(frozen.ReCoVPStage1.forward))
    solve_start='right = torch.linalg.solve(normal, basis.mH)'
    if backend=='B1':
        solve_start='rhs = basis.mH @ yd[..., None]'
        b0='\n    '.join(SOLVE.splitlines())
        if src.count(b0)!=1:
            raise ValueError('Audited solve source drifted')
        src=src.replace(b0,'\n    '.join((solve_start,'right = None',
                      'coeff = torch.linalg.solve(normal, rhs)','correction_norm = (basis @ coeff)[..., 0]')))
    boundaries=[('feature_encoder','f2, features, matched ='),('anchor_selection','anchors = _rect_k16_anchors('),
                ('delay_refinement','local = self._sample(features, anchors)'),('fft_templates','phase = -2j'),
                ('dechirp_and_windows','z = x[:, None]'),('precision','center = x.mean('),('gram','gram = basis.mH'),
                ('solve_and_projection',solve_start),('correction_rescale','correction = correction_norm.')]
    lines=src.splitlines(keepends=True)
    indices=[next(i for i,line in enumerate(lines) if line.lstrip().startswith(marker)) for _,marker in boundaries]
    indices.append(next(i for i,line in enumerate(lines) if line.startswith('    return {')))
    if sorted(set(indices))!=indices:
        raise ValueError('Module instrumentation boundaries are invalid')
    instrumented=lines[:indices[0]]
    for i,(name,_) in enumerate(boundaries):
        instrumented.append(f'    with measure({name!r}):\n')
        instrumented.extend('    '+line if line.strip() else line for line in lines[indices[i]:indices[i+1]])
    instrumented.extend(lines[indices[-1]:])
    sandbox={**vars(frozen),'measure':recorder.measure}
    exec(compile(''.join(instrumented),'WP23 audited runtime instrumentation','exec'),sandbox)
    model.stage1.forward=types.MethodType(sandbox['forward'],model.stage1)
    original=type(model.stage2).forward

    def stage2(self,*args,**kwargs):
        with recorder.measure('stage2_refiner'):
            return original(self,*args,**kwargs)

    model.stage2.forward=types.MethodType(stage2,model.stage2)


def network_macs(model,x):
    by_stage={name:0 for name in ('stage1','stage2')}
    hooks=[]

    def counter(stage):
        def count(layer,inputs,out):
            if isinstance(layer,nn.Conv1d):
                by_stage[stage]+=out.numel()*(layer.in_channels//layer.groups)*layer.kernel_size[0]
            else:
                by_stage[stage]+=out.numel()*layer.in_features
        return count

    for stage in by_stage:
        hooks.extend(layer.register_forward_hook(counter(stage)) for layer in getattr(model,stage).modules()
                     if isinstance(layer,(nn.Conv1d,nn.Linear)))
    try:
        model.factor(x)
    finally:
        for hook in hooks:
            hook.remove()
    return by_stage


def gpu_profiles(model,probe):
    rows=[]
    rng=np.random.default_rng(20261207)
    cases=[(backend,n) for backend in BACKENDS for n in PULSES]
    for iteration in range(1,6):
        for k in rng.permutation(len(cases)):
            backend,n=cases[k]
            inp=probe[:n]
            variant(model,backend)
            model.stage2.forward=types.MethodType(type(model.stage2).forward,model.stage2)
            reference=model.factor(inp)['restored']
            recorder=EventRecorder()
            instrument(model,backend,recorder)
            trial=model.factor(inp)['restored']
            if not torch.equal(trial,reference):
                raise ValueError(f'Instrumented {backend} output does not match the uninstrumented path')
            for _ in range(5):
                model.factor(inp)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start_resources=resources()
            measurements={}
            for _ in range(40):
                model.factor(inp)
                torch.cuda.synchronize()
                for label,(start,end) in recorder.events.items():
                    measurements.setdefault(label,[]).append(float(start.elapsed_time(end)))
            peak=int(torch.cuda.max_memory_allocated())
            for stage,data in measurements.items():
                rows.append(dict(device=GPU_LABEL, sharing='normal workload sharing',solver=backend,
                                 pulses=n, round=iteration,stage=stage, measurements=len(data),
                                 median_cuda_event_ms=float(np.median(data)),p95_cuda_event_ms=float(np.quantile(data,.95)),
                                 peak_process_cuda_bytes=peak,starting_gpu_utilization=start_resources['gpu_percent']))
        print(f'WP-23C module profiling round {iteration}/5',flush=True)
    return rows


def cpu_profiles(model,probe):
    rows=[]
    cpu=probe.cpu()
    model=model.cpu()
    model.stage2.forward=types.MethodType(type(model.stage2).forward,model.stage2)
    for threads in (1,8):
        torch.set_num_threads(threads)
        for backend in BACKENDS:
            variant(model,backend)
            for count in PULSES:
                inp=cpu[:count]
                for _ in range(2):
                    model.factor(inp)
                elapsed=[]
                for _ in range(12):
                    tick=time.perf_counter()
                    model.factor(inp)
                    elapsed.append((time.perf_counter()-tick)*1000)
                rows.append(dict(device=platform.processor(),threads=threads,solver=backend,pulses=count,
                                 median_ms=float(np.median(elapsed)),p95_ms=float(np.quantile(elapsed,.95)),
                                 warmups=2,repeats=len(elapsed)))
    return rows


def run(folder,pulse_batch):
    configure()
    inputs=frozen_data(DEV)
    model,checkpoint,sha=load_model()
    inputs[checkpoint.relative_to(ROOT).as_posix()]=sha
    data=load_data(DEV,('s','epsilon'))
    source=(data['s'][:4]+data['epsilon'][:4]).reshape(-1,1800)[:max(PULSES)].copy()
    probe=torch.as_tensor(source,device='cuda')
    with torch.inference_mode():
        conv=network_macs(model,probe[:1])
        gpu=gpu_profiles(model,probe)
        csv_rows(folder/'CUDA_MODULE_LATENCY.csv',gpu)
        cpu=cpu_profiles(model,probe)
    csv_rows(folder/'CPU_LATENCY.csv',cpu)
    csv_rows(folder/'NETWORK_MACS.csv',[dict(module=stage,calls=1,conv_linear_macs_per_pulse=macs,
             conv_linear_flops_per_pulse=2*macs) for stage,macs in conv.items()])
    summary=dict(device=GPU_LABEL,gpu_rows=len(gpu),cpu_rows=len(cpu),solvers=BACKENDS,cpu_threads=[1,8],
                 fixture='Frozen DEV target-plus-noise input. No benchmark based on a new received condition.',
                 module_timing='CUDA events under the current shared local workload, including queue gaps within each range.',
                 network_macs=conv)
    write(folder/'MODULE_PROFILE_SUMMARY.json',summary)
    return dict(files=[folder/name for name in ('CUDA_MODULE_LATENCY.csv','CPU_LATENCY.csv','NETWORK_MACS.csv','MODULE_PROFILE_SUMMARY.json')],
                inputs=inputs,sources=source_paths(),metrics=summary,
                checks={'instrumented_inputs_match_exactly':True,'five_gpu_rounds':len(gpu)==5*len(BACKENDS)*len(PULSES)*10},
                skipped={'non_network_flops':'Convolution and linear FLOPs are measured by executed operator shape. No aggregate FFT/solver FLOP claim.'})
