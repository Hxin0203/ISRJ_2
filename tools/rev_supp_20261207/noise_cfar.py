from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import gammainc, gammaincc, gammaln
from torch.nn.functional import unfold

from paper2.evaluation_1103_v4 import nearest_doppler_bin
from paper2.radar_eval import doppler_process, pulse_compress, target_peak_range

DETECTORS = ('CA', 'GO', 'SO', 'OS')


@lru_cache
def nominal_thresholds(pfa=1e-6):
    half = 218
    order = 327
    log_pdf = lambda x: (half-1)*np.log(x)-x-gammaln(half)
    out = {'CA': 436*(pfa**(-1/436)-1)}
    for label, gamma in [('GO', gammainc), ('SO', gammaincc)]:
        def loss(x):
            tail = quad(lambda t: 2*np.exp(log_pdf(t)-x*t/half)*gamma(half,t),
                        .05*half, 4*half, epsabs=1e-12)[0]
            return tail-pfa

        out[label] = brentq(loss, 1, 100)
    remaining = np.arange(436-order+1, 437, dtype=float)
    out['OS'] = brentq(lambda alpha: np.log(remaining/(remaining+alpha)).sum()-np.log(pfa), 1, 100)
    return out


def rd_power(wave):
    return np.abs(doppler_process(pulse_compress(wave)[0])[0])**2


@lru_cache
def geometry():
    dy, dx = np.meshgrid(np.arange(-3, 4), np.arange(-36, 37), indexing='ij')
    keep = (np.abs(dy)>1) | (np.abs(dx)>12)
    left = (dx < 0) | ((dx == 0) & (dy < 0))
    groups = [np.flatnonzero(x.ravel()) for x in (keep, keep&left, keep&~left)]
    assert [len(x) for x in groups] == [436, 218, 218]
    return tuple(torch.from_numpy(x).cuda() for x in groups)


def scores(waves, clean, doppler, batch, methods=DETECTORS):
    n, _, mechanisms = waves.shape[:3]
    targets = target_peak_range(clean.reshape(-1, 8, 1800))
    fd_bins = np.fft.fftshift(np.fft.fftfreq(8, d=3e-5))
    bins = np.repeat([nearest_doppler_bin(float(f), fd_bins) for f in doppler], mechanisms)
    active = {}
    for group, label in [(2, 'h0'), (3, 'target')]:
        power = rd_power(waves[:, group]).reshape(-1, 8, 1201)
        for lo in range(0, len(power), batch):
            hi = min(len(power), lo+batch)
            u = torch.from_numpy(power[lo:hi].astype(np.float32)).cuda()
            window = unfold(torch.cat((u[:, -3:], u, u[:, :3]), dim=1)[:, None], (7, 73))
            all_cells, left_cells, right_cells = geometry()
            observed = u[:, :,36:1165]
            if any(k in methods for k in ('GO', 'SO')):
                left = window.index_select(1,left_cells).mean(1)
                right = window.index_select(1,right_cells).mean(1)
            for method in methods:
                if method == 'CA':
                    background = window.index_select(1, all_cells).mean(1)
                elif method == 'GO':
                    background = torch.maximum(left, right)
                elif method == 'SO':
                    background = torch.minimum(left, right)
                else:
                    background = window.index_select(1,all_cells).kthvalue(327, dim=1).values
                ratio = (observed / background.reshape(-1,8,1129).clamp_min(1e-30)).cpu().numpy()
                if label == 'h0':
                    values = ratio.max(axis=(-2,-1))
                else:
                    values = np.array([r[d,max(t-1-36,0):min(t+2-36,1129)].max() for r,d,t in
                                       zip(ratio, bins[lo:hi], targets[lo:hi], strict=True)])
                active.setdefault((method,label),[]).append(values)
    return {key: np.concatenate(values).reshape(n,mechanisms) for key, values in active.items()}
