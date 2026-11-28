"""Validation ordering with an explicit unobserved-physics outcome.

No missing voltage/Q value is imputed as a physical observation. An all-failed
validation has the existing conservative safety score, an explicit missingness
flag, and no physical tiebreaker. Finite candidates keep their old ordering.
"""
from __future__ import annotations

import copy
import math
from numbers import Integral, Real

METRICS = ('percentage_of_v_out_of_control', 'average_voltage_deviation', 'q_loss')
OUTCOME = 'all_planned_transitions_failed_no_physical_observations'
VALIDATION_SELECTION_POLICY = {
    'schema': 1,
    'order': ['VRate', 'physical_missingness', 'observed_voltage_deviation', 'observed_Q', 'earliest_episode'],
    'all_failed': 'VRate=1, CR=0; physical voltage/Q remain null; missing physical tie ranks after finite physics',
    'eligibility': 'finite learner; zero executed and all planned failed; zero physical and full safety denominators',
    'unexpected_nonfinite': 'reject; never relabel as missing physical observations',
    'internal_rank_placeholders_are_not_observations': True,
}


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def _missing(value):
    return value is None or (isinstance(value, Real) and not isinstance(value, bool) and math.isnan(float(value)))


def _count(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < (1 if positive else 0):
        raise ValueError(name+' must be an exact nonnegative count')
    return int(value)


def _validate_support(support):
    required = {'outcome', 'learner_finite_checked', 'planned_steps', 'executed_steps', 'failed_steps',
                'planned_days', 'points_per_day', 'cr', 'destroy', 'metric_denominators'}
    if not isinstance(support, dict) or set(support) != required:
        raise ValueError('unobserved physical metrics require complete validation support')
    planned = _count(support['planned_steps'], 'planned_steps', positive=True)
    days = _count(support['planned_days'], 'planned_days', positive=True)
    points = _count(support['points_per_day'], 'points_per_day', positive=True)
    if (support['outcome'] != OUTCOME or support['learner_finite_checked'] is not True or
        _count(support['executed_steps'], 'executed_steps') != 0 or
        _count(support['failed_steps'], 'failed_steps') != planned or planned != days*points or
        not _finite(support['cr']) or support['cr'] != 0 or
        not _finite(support['destroy']) or support['destroy'] != 1):
        raise ValueError('missing physical metrics are allowed only for explicitly all-failed finite learners')
    denominators = support['metric_denominators']
    if not isinstance(denominators, dict) or set(denominators) != {*METRICS, 'cr', 'destroy'}:
        raise ValueError('validation support denominator fields differ')
    expected = {METRICS[0]: planned, METRICS[1]: 0, METRICS[2]: 0, 'cr': planned, 'destroy': planned}
    if any(_count(denominators[key], key+'_denominator') != value for key, value in expected.items()):
        raise ValueError('unobserved physical metrics require zero physical and full safety denominators')


def normalize_validation_metrics(metrics):
    """Persist finite numbers or explicit nulls; never JSON NaN/Infinity."""
    if set(metrics) - {*METRICS, 'validation_support'}:
        raise ValueError('unexpected validation selection field')
    values = [metrics[key] for key in METRICS]
    support = metrics.get('validation_support')
    if all(_finite(value) for value in values):
        if support is not None:
            raise ValueError('finite metrics cannot be labelled unobserved')
        return {key: float(metrics[key]) for key in METRICS}
    if (not _finite(values[0]) or values[0] != 1 or
        not all(_missing(value) for value in values[1:])):
        raise ValueError('unexpected nonfinite validation metric; not an all-failed outcome')
    _validate_support(support)
    normalized_support = dict(support)
    for key in ('planned_steps', 'executed_steps', 'failed_steps', 'planned_days', 'points_per_day'):
        normalized_support[key] = int(support[key])
    normalized_support['cr'], normalized_support['destroy'] = float(support['cr']), float(support['destroy'])
    normalized_support['metric_denominators'] = {key: int(value) for key, value in support['metric_denominators'].items()}
    return {METRICS[0]: 1., METRICS[1]: None, METRICS[2]: None,
            'validation_support': copy.deepcopy(normalized_support)}


def validation_metrics_from_summary(summary, *, learner_finite=False):
    """Extract rankable metrics without altering the evaluation summary itself."""
    metrics = {key: summary[key] for key in METRICS}
    if all(_finite(value) for value in metrics.values()):
        if not 0 <= float(metrics[METRICS[0]]) <= 1 or any(float(metrics[key]) < 0 for key in METRICS[1:]):
            raise ValueError('invalid finite validation metrics')
        return normalize_validation_metrics(metrics)
    denominators = summary.get('metric_denominators', {})
    metrics['validation_support'] = {
        'outcome': OUTCOME, 'learner_finite_checked': learner_finite,
        **{key: summary.get(key) for key in ('planned_steps', 'executed_steps', 'failed_steps',
                                            'planned_days', 'points_per_day', 'cr', 'destroy')},
        'metric_denominators': {key: denominators.get(key) for key in (*METRICS, 'cr', 'destroy')},
    }
    return normalize_validation_metrics(metrics)


def validation_rank(metrics, episode):
    values = normalize_validation_metrics(metrics)
    episode = _count(episode, 'episode')
    unobserved = 'validation_support' in values
    # Masked zeros are internal tuple placeholders, never recorded observations.
    # The flag is compared first, so placeholders cannot beat finite physics.
    return (values[METRICS[0]], float(unobserved),
            0. if unobserved else values[METRICS[1]],
            0. if unobserved else values[METRICS[2]], float(episode))


def ensure_finite_learning_state(trainer):
    """Read-only guard; no randomness, optimizer step or state mutation."""
    import torch

    def check(value, path):
        if torch.is_tensor(value):
            if (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
                raise FloatingPointError('nonfinite learning state: '+path)
        elif isinstance(value, dict):
            for name, item in value.items(): check(item, path+'.'+str(name))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value): check(item, path+'.'+str(index))
        elif isinstance(value, Real) and not isinstance(value, Integral) and not math.isfinite(float(value)):
            raise FloatingPointError('nonfinite learning state: '+path)

    model = trainer.behaviour_net
    check(model.state_dict(), 'model')
    for name, parameter in model.named_parameters():
        if parameter.grad is not None: check(parameter.grad, 'gradient.'+name)
    auxiliary = getattr(model, 'rl', None)
    if auxiliary is not None:
        for name, item in vars(auxiliary).items():
            if isinstance(item, torch.nn.Module): check(item.state_dict(), 'auxiliary.'+name)
    for name, item in vars(trainer).items():
        if isinstance(item, torch.optim.Optimizer): check(item.state_dict(), 'optimizer.'+name)
    return True
