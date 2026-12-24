"""Measure explicitly counted pulse batches on one device using frozen receivers."""
from pathlib import Path
import gc
import os
import platform
import sys
import time

import numpy as np
import torch

from common import DEV, OUT, PRIMARY_SHA, SERVER_MODE, now, read, sha, write
from receiver import configure, frozen_data, load_data, load_model
from review_diagnostics import complete, network_response, save_chunk, verified_job
from wave2a_models import build


JOBS = {'ReCoVP-Hybrid': 'primary', 'CVED-Net': 'external',
        'PlainUNet': '12B_plain_unet_eval_e512_97', 'U-Net-Tail': '12B_plain_unet_tail_eval_e512_97',
        'PlainUNet-Template': '12B_plain_unet_template_eval_e512_97', 'TC-EqCUNet': '12B_tc_eqcunet_eval_e512_97',
        'MREDNet-1D': '13_mred_same_eval_e256_97', 'CV-Attn-UNet': '13_cv_attn_unet_eval_e256_97',
        'CV-FISTA (8)': '13_cv_fista_L8_eval_e256_97',
        'Max-TF': 'max_tf', 'GMM-OMP': 'gmm_omp', 'Oracle BCS': 'bcs_oracle'}
CPU = ('max_tf', 'gmm_omp', 'bcs_oracle')


def receiver(name):
    if name == 'primary':
        model, _, digest = load_model()
        assert digest == PRIMARY_SHA
        return lambda x, j: model.factor(torch.from_numpy(x).cuda())['restored'].cpu().numpy(), digest
    if name == 'external':
        from tools.paper2_baseline_suite import external_suite
        model, adapter, meta = external_suite.load_model()
        return lambda x, j: adapter.infer_numpy(model, x, device='cuda', batch=64), meta['checkpoint_sha256']
    if name in CPU:
        from wave2a_classical import restorer
        predict, _, digest = restorer(name)
        receipt = read(OUT/f'wave2a/jobs/13_{name}_0/EVAL_DONE.json')
        assert receipt['state'] == 'COMPLETED_VERIFIED' and digest == receipt['checkpoint_sha256']
        if name == 'bcs_oracle':
            from paper2.baselines_1103 import run_bcs_oracle
            return lambda x, j: run_bcs_oracle(x, j)[0], digest
        return predict, digest
    job, path, digest, _ = verified_job(name)
    model = build(job['model'], job.get('steps'))
    payload = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(payload.get('model', payload.get('state')), strict=True)
    model.eval().cuda()
    return lambda x, j: network_response(model, x, job['model']), digest


def measure(predict, x, jammer, cpu):
    rounds, warmups, repeats = (1, 2, 5) if cpu else (3, 5, 20)
    rows = []
    for count in (1, 8, 64):
        pulse, j = x[:count], jammer[:count]
        assert pulse.shape == j.shape == (count, 1800)
        for cycle in range(rounds):
            for _ in range(warmups):
                test = predict(pulse, j)
                assert test.shape == pulse.shape and np.isfinite(test).all()
            if not cpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            elapsed = []
            for _ in range(repeats):
                tick = time.perf_counter()
                predict(pulse, j)
                if not cpu:
                    torch.cuda.synchronize()
                elapsed.append((time.perf_counter()-tick)*1000)
            peak = 0 if cpu else torch.cuda.max_memory_allocated()
            rows.append([count, cycle+1, np.median(elapsed), np.quantile(elapsed, .95), peak])
    return np.asarray(rows)


@torch.inference_mode()
def main(folder):
    assert SERVER_MODE
    configure()
    data_sha = frozen_data(DEV)
    data = load_data(DEV)
    def first_pulses(field):
        return data[field][:8, 0].reshape(64, 1800).astype(np.complex64)
    jammer = first_pulses('j')
    x = first_pulses('s')+jammer+first_pulses('epsilon')
    plan = dict(code=sha(Path(__file__)), data=data_sha, jobs=JOBS, names=list(JOBS),
                cpu=platform.processor(), cuda_name=torch.cuda.get_device_name(0),
                device=os.environ['CUDA_VISIBLE_DEVICES'], parent_ids=data['parent_id'][:8].tolist(),
                mechanism=str(data['jam_types'][0]), solver='B0', sizes=[1, 8, 64],
                columns=['pulses', 'round', 'median_ms', 'p95_ms', 'bytes_allocated'])
    registration = folder/'plan.json'
    if registration.exists():
        assert read(registration) == plan
    else:
        write(registration, plan)
    binding = sha(registration)
    series, identities = {}, {}
    for idx, (label, job) in enumerate(JOBS.items()):
        part = folder/f'part_{idx:02d}.npz'
        if not complete(part, binding):
            print(label, flush=True)
            predict, digest = receiver(job)
            measurements = measure(predict, x, jammer, job in CPU)
            save_chunk(part, binding, dict(values=measurements, digest=np.frombuffer(bytes.fromhex(digest), dtype='u1')))
            del predict
            gc.collect()
            torch.cuda.empty_cache()
        with np.load(part, allow_pickle=False) as chunk:
            series[label] = chunk['values']
            identities[label] = chunk['digest'].tobytes().hex()
        write(folder/'progress.json', dict(done=idx+1, total=len(JOBS), utc=now()))
    save_chunk(folder/'result.npz', binding, series)
    write(folder/'DONE.json', dict(utc=now(), binding=binding, sha256=sha(folder/'result.npz'), weights=identities))


if __name__ == '__main__':
    main(Path(sys.argv[-1]))
