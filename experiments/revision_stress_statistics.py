"""Average exogenous realizations within training seed before stress inference.

The executable CLI accepts a complete hash-verified queue. Physical metrics are
conditional on observed transitions, retain coverage and null values, and are
never substituted with zero when an algorithm or power flow fails.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.revision_evaluation_queue import (
    FAILED_TRAINING, STRESS_VARIANTS, collect_verified_results, read_json,
    validate_registry, validate_result_metadata, write_new_json,
)
from experiments.revision_statistics import seed_summary

PHYSICAL_METRICS = ('average_voltage_deviation', 'q_loss', 'total_line_loss')


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def aggregate_stress_records(plan, rows, *, bootstrap_resamples=20000):
    """Consume verified job records, including reviewed terminal-failure markers.

This in-memory function validates complete registered groups. The CLI additionally
revalidates all files, completed-run receipts and reviewed failure evidence.
"""
    registry = validate_registry(plan)
    relevant = {key: job for key, job in registry.items()
                if job['kind'] == 'policy' and job['variant'] in STRESS_VARIANTS
                and job['role'] in ('primary_best_clean', 'stress')}
    actual = {}
    for row in rows:
        job = row['job']
        if registry.get(job['job_id']) != job:
            raise ValueError('unregistered stress record')
        if job['job_id'] not in relevant:
            continue
        if job['job_id'] in actual:
            raise ValueError('duplicate realization/job must not inflate N')
        actual[job['job_id']] = row
    if set(actual) != set(relevant):
        raise ValueError('all preregistered stress jobs and training seeds must be accounted for')
    grouped = defaultdict(lambda: defaultdict(list))
    for key, job in relevant.items():
        grouped[(job['variant'], job['scenario'], job['condition'])][job['seed']].append(actual[key])
    results = []
    for (variant, scenario, condition), seeds in sorted(grouped.items()):
        if set(seeds) != set(range(10)):
            raise ValueError('stress inference requires all 10 independent training seeds')
        seed_rows = []
        for seed, records in sorted(seeds.items()):
            expected = records[0]['job']['realizations']
            records.sort(key=lambda r: r['job']['realization'])
            if (len(records) != expected or
                [r['job']['realization'] for r in records] != list(range(expected)) or
                any(r['job']['realizations'] != expected for r in records)):
                raise ValueError('incorrect exogenous realization count')
            failed = [r for r in records if r['status'] == FAILED_TRAINING]
            if failed:
                if len(failed) != expected or len({r['failure_record_sha256'] for r in failed}) != 1:
                    raise ValueError('a training seed cannot be both evaluated and a terminal failure')
                failure = failed[0]['failure']
                if (failure.get('seed') != seed or failure.get('variant') != variant or
                    failure.get('scenario') != scenario or failure.get('training_failure') is not True or
                    failure.get('planned_steps') != 14400 or failure.get('vrate') != 1. or failure.get('cr') != 0.):
                    raise ValueError('incorrect reviewed training-failure penalty')
                seed_rows.append({'seed': seed, 'training_failure': True,
                    'safety_values_are_conservative_penalties': True, 'vrate': 1., 'cr': 0.,
                    'planned_days_per_realization': 30, 'planned_steps_per_realization': 14400,
                    'planned_realizations': expected, 'executed_realizations': 0,
                    'planned_condition_steps': expected*14400, 'executed_condition_steps': 0,
                    'powerflow_failed_steps': None, 'unobserved_training_failure_steps': expected*14400,
                    'failure_record': failed[0]['failure_record'],
                    'physical': {name: {'mean_of_realization_means': None, 'finite_steps': 0,
                                       'planned_steps': expected*14400, 'finite_realization_means': 0,
                                       'complete_observation': False} for name in PHYSICAL_METRICS}})
                continue
            if any(r['status'] != 'completed' for r in records):
                raise ValueError('unresolved execution is not an algorithm failure or a missing realization to drop')
            summaries = []
            for row in records:
                validate_result_metadata(row['metadata'], row['job'], plan)
                summaries.append(row['metadata']['summary'])
            physical = {}
            for name in PHYSICAL_METRICS:
                values = [summary.get(name) for summary in summaries]
                counts = [summary.get('metric_denominators', {}).get(name, 0) for summary in summaries]
                if any(not isinstance(count, int) or not 0 <= count <= 14400 for count in counts):
                    raise ValueError('invalid physical-metric coverage')
                valid = [_finite(value) and count > 0 for value, count in zip(values, counts)]
                physical[name] = {
                    'mean_of_realization_means': sum(values)/expected if all(valid) else None,
                    'finite_steps': sum(counts), 'planned_steps': expected*14400,
                    'finite_realization_means': sum(valid),
                    'complete_observation': all(valid) and all(count == 14400 for count in counts),
                    'realization_values': values, 'realization_finite_steps': counts,
                    'interpretation': 'equal-realization mean of finite executed-transition means; null if any realization has no observations'}
            seed_rows.append({'seed': seed, 'training_failure': False,
                'safety_values_are_conservative_penalties': False,
                'vrate': sum(s['vrate'] for s in summaries)/expected,
                'cr': sum(s['cr'] for s in summaries)/expected,
                'planned_days_per_realization': 30, 'planned_steps_per_realization': 14400,
                'planned_realizations': expected, 'executed_realizations': expected,
                'planned_condition_steps': expected*14400,
                'executed_condition_steps': sum(s['executed_steps'] for s in summaries),
                'powerflow_failed_steps': sum(s['failed_steps'] for s in summaries),
                'unobserved_training_failure_steps': 0, 'physical': physical,
                'realization_vrate': [s['vrate'] for s in summaries],
                'realization_cr': [s['cr'] for s in summaries],
                'job_ids': [r['job']['job_id'] for r in records]})
        physical_summaries = {}
        for name in PHYSICAL_METRICS:
            values = [row['physical'][name]['mean_of_realization_means'] for row in seed_rows]
            complete = all(row['physical'][name]['complete_observation'] for row in seed_rows)
            physical_summaries[name] = {
                'seed_values': values, 'finite_training_seeds': sum(_finite(value) for value in values),
                'n_planned_training_seeds': 10,
                'summary': seed_summary(values, resamples=bootstrap_resamples) if all(_finite(v) for v in values) else None,
                'all_planned_transitions_observed': complete,
                'interpretation': 'executed finite transitions only; report coverage; no inference after deleting nonfinite seeds'}
        results.append({'variant': variant, 'scenario': scenario, 'condition': condition,
            'n_training_seeds': 10, 'n_planned_external_realizations_per_seed': seed_rows[0]['planned_realizations'],
            'n_reviewed_training_failures': sum(row['training_failure'] for row in seed_rows),
            'n_executed_realizations': sum(row['executed_realizations'] for row in seed_rows),
            'vrate_fraction': seed_summary([row['vrate'] for row in seed_rows], resamples=bootstrap_resamples),
            'cr_fraction': seed_summary([row['cr'] for row in seed_rows], resamples=bootstrap_resamples),
            'physical': physical_summaries, 'seeds': seed_rows})
    return {'schema': 1, 'plan_sha256': plan['plan_sha256'],
        'evaluation_registry_sha256': plan['evaluation_registry_sha256'],
        'aggregation_order': '14400 planned transitions per realization -> equal mean of realizations within seed -> N=10 independent training seeds',
        'training_failure_handling': 'one conservative safety penalty per seed; zero executed external realizations, no invented trajectories',
        'inferential_scope': 'descriptive seed-level intervals; no unregistered stress-condition hypothesis tests',
        'groups': results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    plan = read_json(args.plan)
    rows = collect_verified_results(plan, args.queue)
    result = aggregate_stress_records(plan, rows)
    result['verified_job_evidence'] = [{'job_id': row['job']['job_id'],
        'status': row['status'], 'evaluation_sha256': row.get('evaluation_sha256'),
        'failure_record_sha256': row.get('failure_record_sha256')} for row in rows]
    write_new_json(args.output, result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
