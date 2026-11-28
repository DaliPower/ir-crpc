"""Seed-level summaries and predeclared independent-sample comparisons.

Dates and bus snapshots are aggregated within each training seed, never counted
as independent training replicates. Negative differences favour the first arm.
"""
from __future__ import annotations
import itertools
import math
import numpy as np


def finite_values(values):
    result=np.asarray(values,dtype=float)
    if result.ndim!=1 or len(result)<2 or not np.all(np.isfinite(result)):
        raise ValueError('at least two finite seed-level values are required')
    return result


def seed_summary(values, *, bootstrap_seed=41572, resamples=20000):
    values=finite_values(values)
    rng=np.random.default_rng(bootstrap_seed)
    means=rng.choice(values,size=(resamples,len(values)),replace=True).mean(axis=1)
    return {'n_training_seeds':len(values),'raw_seed_values':values.tolist(),
            'mean':float(values.mean()),'sample_std':float(values.std(ddof=1)),
            'median':float(np.median(values)),
            'mean_percentile_bootstrap_95ci':np.quantile(means,[.025,.975]).tolist(),
            'bootstrap_resamples':resamples,'bootstrap_seed':bootstrap_seed,
            'degenerate_interval_does_not_establish_zero_risk':bool(np.ptp(values)==0)}


def independent_comparison(first,second, *, seed=41572,resamples=99999):
    first,second=finite_values(first),finite_values(second)
    joined=np.concatenate([first,second])
    n,m=len(first),len(second)
    observed=float(first.mean()-second.mean())
    combinations=math.comb(n+m,n)
    tolerance=1e-12*max(1.,abs(observed))
    if combinations<=200000:
        exceed=0
        for indices in itertools.combinations(range(n+m),n):
            total=joined[list(indices)].sum()
            delta=total/n-(joined.sum()-total)/m
            exceed+=abs(delta)>=abs(observed)-tolerance
        p=float(exceed/combinations)
        method='exact independent label permutation'
        draws=combinations
    else:
        rng=np.random.default_rng(seed)
        exceed=0
        for _ in range(resamples):
            order=rng.permutation(n+m)
            delta=joined[order[:n]].mean()-joined[order[n:]].mean()
            exceed+=abs(delta)>=abs(observed)-tolerance
        p=float((exceed+1)/(resamples+1))
        method='Monte Carlo independent label permutation, plus-one correction'
        draws=resamples
    rng=np.random.default_rng(seed+1)
    differences=(rng.choice(first,size=(20000,n),replace=True).mean(axis=1)-
                 rng.choice(second,size=(20000,m),replace=True).mean(axis=1))
    return {'difference_first_minus_second':observed,'p_two_sided':p,
            'difference_bootstrap_95ci':np.quantile(differences,[.025,.975]).tolist(),
            'method':method,'permutations':draws,'seed':seed,
            'independence_unit':'training seed; dates/snapshots are not replicates'}


def holm_adjust(p_values):
    values=np.asarray(p_values,dtype=float)
    if values.ndim!=1 or not len(values) or not np.all(np.isfinite(values)) or np.any((values<0)|(values>1)):
        raise ValueError('valid nonempty p-value vector required')
    order=np.argsort(values)
    adjusted=np.empty_like(values)
    maximum=0.
    for i,index in enumerate(order):
        maximum=max(maximum,float(values[index])*(len(values)-i))
        adjusted[index]=min(1.,maximum)
    return adjusted.tolist()


def validate_seed_records(records, *, required_seeds=tuple(range(10))):
    seeds=[r['seed'] for r in records]
    if len(set(seeds))!=len(seeds) or set(seeds)!=set(required_seeds):
        raise ValueError('all predeclared independent seeds must appear exactly once')
    for row in records:
        if row.get('planned_days')!=30 or row.get('planned_steps')!=14400:
            raise ValueError('each seed must retain all 30 full-day planned denominators')
        if not np.isfinite(row['vrate']) or not 0<=row['vrate']<=1:
            raise ValueError('VRate must be a finite fraction')
    return sorted(records,key=lambda r:r['seed'])
