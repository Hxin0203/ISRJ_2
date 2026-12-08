from __future__ import annotations

import gc
import time

import numpy as np
import torch

from common import OUT, ROOT, TRAIN, guard, now, resources, sha, write
from paper2.train_1103 import batches, load_arrays, make_batch
from receiver import configure, frozen_data
from tools.vp_1103_recovp_hybrid import ReCoVPHybrid
from tools.vp_1103_recovp_hybrid_objective import hybrid_objective

FOLDER = OUT / 'wave2a'
PROBE = FOLDER / 'MICROBATCH_PROBE.json'
RECORD_BATCH = 32
CANDIDATES = (2, 4, 8)


def trial(arrays, ids, size, deadline):
    torch.manual_seed(17)
    model = ReCoVPHybrid().cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        for lo in range(0, len(ids), size):
            subset = ids[lo:lo+size]
            batch = make_batch(arrays, subset, torch.device('cuda'))
            loss = hybrid_objective(model, batch)['total']
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite probe loss')
            (loss * len(subset) / RECORD_BATCH).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
        if len(durations) >= 2 and time.perf_counter() >= deadline:
            break
    return dict(microbatch_records=size, feasible=True, seconds_per_update=float(np.median(durations[1:])),
                estimated_seconds_per_epoch=float(48*np.median(durations[1:])), warmups=1,
                timed_updates=len(durations)-1, peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                peak_reserved_bytes=int(torch.cuda.max_memory_reserved()))


def run():
    guard()
    if PROBE.is_file():
        raise FileExistsError(PROBE)
    admission = resources()
    if admission['ram_percent'] >= 85 or admission['gpu_percent'] >= 90:
        return False
    train_sha = frozen_data(TRAIN)
    configure()
    arrays = load_arrays(TRAIN)
    if arrays['s'].shape[:2] != (512,3):
        raise ValueError('The frozen TRAIN set must contain 512 physical parents and three mechanisms')
    ids = next(batches(len(arrays['s']), 1, 17))
    start = time.perf_counter()
    results = []
    for index,size in enumerate(CANDIDATES):
        try:
            results.append(trial(arrays,ids,size,start+60*(index+1)/len(CANDIDATES)))
        except torch.OutOfMemoryError:
            results.append(dict(microbatch_records=size,feasible=False,outcome='CUDA OOM'))
        gc.collect()
        torch.cuda.empty_cache()
        write(FOLDER/'MICROBATCH_PROBE_PROGRESS.json',dict(solver='B0',candidates=results))
    feasible=[result for result in results if result['feasible']]
    if not feasible:
        raise RuntimeError('Every requested microbatch ran out of memory')
    choice=min(feasible,key=lambda row:row['seconds_per_update'])
    write(PROBE,dict(state='COMPLETED_VERIFIED',benchmarked_utc=now(),solver='B0',effective_record_batch=RECORD_BATCH,
                    requested_probe_budget_seconds=60,elapsed_seconds=time.perf_counter()-start,
                    microbatch_records=choice['microbatch_records'],candidates=results,admission=admission,
                    inputs=train_sha,source_sha256=sha(ROOT/'tools/rev_supp_20261207/wave2a_probe.py')))
    print(f'B0 microbatch {choice["microbatch_records"]} selected',flush=True)
    return True


if __name__=='__main__':
    raise SystemExit(0 if run() else 75)
