"""Per-scene pulse-compression contrast for the fixed MREDNet-1D comparator."""
import os
from pathlib import Path
import sys

import numpy as np
import torch

from common import SERVER_MODE, now, read, sha, write
from paper2.radar_eval import mainlobe_guard, pulse_compress, sjrif, target_peak_range
from receiver import configure, frozen_data, load_data
from registered_main_grid import MASTER_PATH
from review_diagnostics import MASTER_SHA, complete, network_response, save_chunk, verified_job
from tools.submission_critical_eval import cells
from wave2a_models import build


@torch.inference_mode()
def run(folder):
    assert SERVER_MODE and sha(MASTER_PATH) == MASTER_SHA
    configure()
    job, path, digest, sources = verified_job('13_mred_same_eval_e256_97')
    model = build(job['model'])
    state = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'], strict=True)
    model.cuda().eval()
    data_sha = frozen_data(MASTER_PATH)
    data = load_data(MASTER_PATH)
    ids = data['parent_id'][:256]
    grid = [(c['snr'], c['jsr']) for c in cells('main')]
    plan = dict(sources=sources, data=data_sha, code=sha(Path(__file__)), weights=digest,
                settings=[list(x) for x in grid], parent_ids=ids.tolist(),
                device=os.environ['CUDA_VISIBLE_DEVICES'])
    registration = folder/'plan.json'
    if registration.exists():
        assert read(registration) == plan
    else:
        write(registration, plan)
    binding = sha(registration)
    guard = mainlobe_guard()
    values = []
    for index, (snr, jsr) in enumerate(grid):
        part = folder/f'part_{index:03}.npz'
        if not complete(part, binding):
            rows = []
            for offset in range(0, 256, 16):
                s, j, e = (data[k][offset:offset+16] for k in ('s', 'j', 'epsilon'))
                j = j*np.float32(10**(jsr/20))
                e = e*np.float32(10**(-snr/20))
                x = s+j+e
                out = network_response(model, x, job['model'])
                raw = s.astype(np.complex128)+j+e
                before = pulse_compress(raw.reshape(-1, 8, 1800))[0]
                after = pulse_compress(out.reshape(-1, 8, 1800))[0]
                target = target_peak_range(s.reshape(-1, 8, 1800))
                rows.extend(sjrif(a, b, int(t), mainlobe_guard=guard)['sjrif_db']
                            for a, b, t in zip(before, after, target, strict=True))
            save_chunk(part, binding, dict(sjrif=np.asarray(rows).reshape(256, 3)))
        with np.load(part, allow_pickle=False) as part_data:
            values.append(part_data['sjrif'])
        write(folder/'progress.json', dict(done=index+1, total=len(grid), utc=now()))
    save_chunk(folder/'result.npz', binding, dict(parent_id=ids, grid=np.asarray(grid),
                                                SJRIF=np.stack(values)))
    write(folder/'DONE.json', dict(utc=now(), binding=binding, sha256=sha(folder/'result.npz')))


if __name__ == '__main__':
    run(Path(sys.argv[-1]))
