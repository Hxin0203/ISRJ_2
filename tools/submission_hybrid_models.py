"""Registered single-seed Hybrid interventions for the submission-critical study."""
from __future__ import annotations

import torch

from paper2.network import training_loss
from tools.unet_tail_loss.objective import matched_filter_tail_loss
from tools.vp_1103_recovp_hybrid import ReCoVPHybrid, _complex_input, _rms_scale

VARIANTS = ('stage1_only', 'refiner_only', 'alpha_one', 'no_damage', 'no_pc', 'no_tail', 'no_aux',
            'leave_ISDRJ', 'leave_ISRRJ', 'leave_ISCRJ')
MECHANISMS = ('ISDRJ', 'ISRRJ', 'ISCRJ')


class StudyHybrid(ReCoVPHybrid):
    def __init__(self, variant):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        if variant == 'stage1_only':
            self.stage2.requires_grad_(False)
        if variant == 'refiner_only':
            self.stage1.requires_grad_(False)
        if variant == 'alpha_one':
            self.stage2.alpha.requires_grad_(False)
            self.stage2.alpha.register_forward_hook(
                lambda module, inputs, output: torch.full_like(output, 100.0))

    def factor(self, iq, anchors_override=None):
        if self.variant == 'refiner_only':
            observed = _complex_input(iq)
            scale, _ = _rms_scale(observed)
            zero = torch.zeros_like(observed)
            refined = self.stage2(observed, zero, observed, scale, self.stage1.matched_spectrum)
            return {**refined, 'restored': observed - refined['delta'],
                    'stage1_restored': observed, 'stage2_delta': refined['delta'],
                    'correction': zero, 'scale': scale}
        if self.variant == 'stage1_only':
            one = self.stage1(iq, anchors_override=anchors_override)
            return {**one, 'restored': one['restored'], 'stage1_restored': one['restored'],
                    'stage2_delta': torch.zeros_like(one['restored'])}
        result = super().factor(iq, anchors_override)
        return result


def objective(model, batch):
    observed = torch.complex(batch['y'][:, 0], batch['y'][:, 1])
    factor = model.factor(batch['y'])
    records = len(batch['s']) // 8
    variant = model.variant
    pc_weight = 0.0 if variant == 'no_pc' else .1
    damage_weight = 0.0 if variant == 'no_damage' else 1.0
    tail_weight = 0.0 if variant == 'no_tail' else .05
    aux_weight = 0.0 if variant in ('no_aux', 'stage1_only', 'refiner_only') else .25

    def stage(restored):
        correction = observed - restored
        iq = torch.stack((correction.real, correction.imag), 1).reshape(records * 8, 4, 2, 1800)
        terms = training_loss(iq, batch['s'], batch['j'], batch['e'], 'B4')
        tail = terms['endpoint'] * 0
        if tail_weight:
            tail, _ = matched_filter_tail_loss(iq.reshape(records, 8, 4, 2, 1800), batch['j'], batch['e'])
        total = terms['endpoint'] + pc_weight * terms['pc'] + damage_weight * terms['damage'] + tail_weight * tail
        return {**terms, 'tail': tail, 'total': total}

    final = stage(factor['restored'])
    total = final['total']
    if aux_weight:
        total = total + aux_weight * stage(factor['stage1_restored'])['total']
    return {**final, 'total': total}


def allowed_mechanisms(variant):
    held_out = variant.removeprefix('leave_') if variant.startswith('leave_') else None
    return tuple(index for index, name in enumerate(MECHANISMS) if name != held_out)


def epoch_records(parent_count, epoch, seed, variant):
    """Keep 1536 records and 48 updates while excluding a held-out mechanism."""
    import numpy as np
    from paper2.train_1103 import batches
    allowed = allowed_mechanisms(variant)
    if len(allowed) == 3:
        return list(batches(parent_count, epoch, seed))
    rng = np.random.default_rng(seed + 100_000 + epoch)
    per_mechanism = parent_count * 3 // len(allowed)
    parts = []
    for mechanism in allowed:
        parents = np.concatenate((np.arange(parent_count), rng.permutation(parent_count)[:per_mechanism-parent_count]))
        parts.append(parents * 3 + mechanism)
    records = np.concatenate(parts)
    records = records[rng.permutation(len(records))]
    if len(records) != parent_count * 3 or not set(records % 3).issubset(allowed):
        raise RuntimeError('leave-one-mechanism training selection failed')
    return [records[lo:lo+32] for lo in range(0, len(records), 32)]
