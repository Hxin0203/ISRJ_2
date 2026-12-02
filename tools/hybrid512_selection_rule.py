"""Predeclared DEV-only balanced performance and robustness selection."""
import numpy as np

METRICS = ('pd', 'frame_pfa_jammer', 'damage', 'no_jammer_pooled_nmse', 'u_nmse', 'sjrif_db')
DIRECTIONS = np.array((-1, 1, 1, 1, 1, -1))  # orient every metric as a cost
BOOTSTRAP_SEED = 20261201


def ranks(cost):
    """Average ranks for ties, normalized to [0,1], along seed axis."""
    n = len(cost)
    return ((cost[:, None] > cost[None, :]).sum(axis=1)
            + .5 * ((cost[:, None] == cost[None, :]).sum(axis=1) - 1)) / (n - 1)


def select(values, snr, seeds, reps=1000):
    """values[seed,parent,mechanism,metric]; all seeds share physical parents."""
    values = np.asarray(values, dtype=float)
    snr = np.asarray(snr, dtype=float)
    if values.shape != (len(seeds), len(snr), 3, len(METRICS)) or len(seeds) != 8:
        raise ValueError('Selection requires all eight seeds on matched DEV parents')
    if not np.isfinite(values).all() or not np.isfinite(snr).all():
        raise ValueError('Nonfinite DEV inputs')
    boundary = float(np.median(snr))
    strata = [np.flatnonzero(snr < boundary), np.flatnonzero(snr >= boundary)]
    if any(len(ids) == 0 for ids in strata) or sum(map(len, strata)) != len(snr):
        raise ValueError('Native DEV median-SNR strata must be nonempty and cover all parents')

    def scores(ids):
        means = np.concatenate([values[:, index].mean(axis=1) for index in ids], axis=1)
        return ranks(means * DIRECTIONS).mean(axis=2), means

    group_scores, means = scores(strata)
    average = group_scores.mean(axis=1)
    # Keep the best half by balanced performance, including exact cutoff ties.
    eligible = average <= np.sort(average)[3]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    worst = np.empty((reps, len(seeds)))
    for b in range(reps):
        # Same draw for every seed and every mechanism within each physical stratum.
        draw = [rng.choice(ids, size=len(ids), replace=True) for ids in strata]
        worst[b] = scores(draw)[0].max(axis=1)
    upper = np.quantile(worst, .95, axis=0)
    order = sorted(np.flatnonzero(eligible), key=lambda i: (upper[i], average[i], seeds[i]))
    chosen = int(order[0])
    rows = [{'seed':int(seed), 'eligible':bool(eligible[i]),
             'mean_normalized_rank':float(average[i]),
             'worst_group_rank':float(group_scores[i].max()),
             'bootstrap_q95_worst_group_rank':float(upper[i]),
             'group_rank_scores':group_scores[i].tolist(),
             'group_metric_means':means[i].tolist()} for i, seed in enumerate(seeds)]
    return {'selected_seed':int(seeds[chosen]), 'rows':rows,
            'metrics':list(METRICS), 'group_order':['native_low_ISDRJ','native_low_ISRRJ','native_low_ISCRJ',
                'native_high_ISDRJ','native_high_ISRRJ','native_high_ISCRJ'],
            'native_dev_median_snr_boundary':boundary,
            'physical_parents_per_stratum':list(map(len, strata)),
            'bootstrap_replicates':reps, 'bootstrap_seed':BOOTSTRAP_SEED,
            'interpretation':'Relative DEV robustness selection, not a significance test or independent confirmation.'}
