from __future__ import annotations

import numpy as np

from common import ROOT, csv_rows, read
from receiver import configure, evaluation_backend, frozen_data, load_data, load_model, restore, source_paths, variant

TWO = ROOT / 'data/dev_confirmation_two_target.npz'


def run(folder, pulse_batch):
    configure()
    inputs = frozen_data(TWO, read(TWO.with_suffix('.receipt.json'))['sha256'])
    data = load_data(TWO, ('s', 'epsilon', 'j', 'y', 'scene_id', 'jam_type'))
    s, j, e, y = (data[k] for k in ('s', 'j', 'epsilon', 'y'))
    if not np.allclose(y, s+j+e, rtol=1e-5, atol=2e-6):
        raise ValueError('Archived multi-target observations do not match their components')
    energy = np.sum(np.abs(s.astype(np.complex128))**2, axis=-1).clip(1e-24)
    overlap = np.sum((s != 0) & (j != 0), axis=-1) / np.count_nonzero(s, axis=-1).clip(1)
    categories = np.searchsorted([0., .25, .50, .75, 1.], overlap)
    rows, skipped = [], {'controlled_target_spacings': 'Frozen dual-target archive only; no new multi-target mixtures',
                         'cross_scene_overlap': 'Cross-scene deception variants excluded'}
    for family, seed, epoch in (('hybrid', 97, 512), ('unet', 17, 256), ('tail', 17, 256), ('cvednet', None, 320)):
        try:
            model, path, digest = load_model(family, seed, epoch)
        except (FileNotFoundError, ValueError, ImportError) as error:
            skipped[family] = str(error)
            continue
        inputs[path.relative_to(ROOT).as_posix()] = digest
        if family == 'hybrid':
            variant(model, evaluation_backend())
        f = restore(model, family, np.stack((y, j+e)), pulse_batch)['main']
        response = (f[0] - f[1]).astype(np.complex128)
        gain = np.sum(s.conj()*response, axis=-1) / energy
        fields = dict(amplitude=(abs(gain)-1)**2,
                      phase=2*abs(gain)*(1-np.cos(np.angle(gain))),
                      shape=np.sum(abs(response-gain[:, None]*s)**2, axis=-1)/energy,
                      damage=np.sum(abs(response-s)**2, axis=-1)/energy)
        for name in ('all', *np.unique(data['jam_type']).tolist()):
            keep = (data['jam_type'] == name) if name != 'all' else np.ones(len(s), dtype=bool)
            for group in (-1, *range(5)):
                selected = keep if group == -1 else keep & (categories == group)
                if selected.any():
                    rows.append(dict(method=family, mechanism=name, overlap_class=group,
                                     physical_parents=len(np.unique(data['scene_id'][selected])), variants=int(selected.sum()),
                                     **{f'{k}_mean': float(v[selected].mean()) for k,v in fields.items()},
                                     **{f'{k}_median': float(np.median(v[selected])) for k,v in fields.items()}))
    csv_rows(folder / 'FROZEN_DUAL_TARGET_FIDELITY.csv', rows)
    n = len(np.unique(data['scene_id']))
    return dict(files=[folder / 'FROZEN_DUAL_TARGET_FIDELITY.csv'] if rows else [], inputs=inputs, sources=source_paths(),
                metrics={'physical_parents': n, 'pulses_per_variant': 1}, checks={'frozen_96_physical_parents': n == 96},
                skipped=skipped)
