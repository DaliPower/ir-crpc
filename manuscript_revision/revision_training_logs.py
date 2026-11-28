"""Audited presentation-only reward reconstruction; raw records stay unchanged."""
from __future__ import annotations
import math


def canonical_reward(record, *, source_confirmed=False, failure_penalty=200.0):
    """For this revision's reward_components + destroy penalty environment only.

    The environment returns -total_loss and subtracts 200 on a controlled PF
    failure. Its info['reward'] is the pre-penalty component. Historical logging
    adds info reward AND returned reward, so dividing the raw value by 2 would
    incorrectly halve the failure penalty. Pre-control continuation failure has
    no extra penalty in that source and must not be silently assigned one here.
    """
    if not source_confirmed:
        raise ValueError('reward reconstruction requires the audited source profile')
    required = ('mean_train_total_loss', 'mean_train_destroy', 'mean_train_reward')
    if any(key not in record for key in required):
        raise ValueError('reward reconstruction requires loss, destroy and raw reward')
    loss, destroy, raw = (float(record[key]) for key in required)
    if not all(math.isfinite(value) for value in (loss, destroy, raw, failure_penalty)):
        raise ValueError('reward reconstruction requires finite inputs')
    if not 0 <= destroy <= 1 or failure_penalty < 0:
        raise ValueError('invalid failure frequency or penalty')
    base = -loss
    penalty = failure_penalty * destroy
    canonical = base - penalty
    duplicated = 2 * base - penalty
    raw_residual = raw - duplicated
    tolerance = 1e-9 * max(1., abs(raw), abs(canonical))
    if abs(raw - canonical) <= tolerance:
        status = 'already_single_counted'
    elif abs(raw_residual) <= tolerance:
        status = 'duplicated_info_reward_confirmed'
    else:
        status = 'source_or_record_mismatch_requires_review'
    return {'raw_mean_train_reward': raw, 'base_reward_from_total_loss': base,
            'mean_controlled_failure_penalty': penalty,
            'canonical_mean_train_reward': canonical, 'logging_status': status,
            'raw_minus_expected_duplicated_reward': raw_residual,
            'raw_minus_expected_single_reward': raw - canonical,
            'source_profile': f'revision reward_components; controlled destroy penalty {failure_penalty:g}',
            'reconstruction_rule': f'-mean_train_total_loss - {failure_penalty:g} * mean_train_destroy'}
