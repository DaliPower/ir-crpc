"""Candidate/frozen revision experiment matrix; no silent budget reduction."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import math

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.run_revision_pilot import json_write, file_hash
from experiments.revision_provenance import training_source_manifest, validate_pool_binding
from experiments.revision_scenario_pool import validate_pool
from experiments.revision_validation_selection import VALIDATION_SELECTION_POLICY

VARIANTS = (
    ('reference_B2', 'matd3_reference', 'B2', 'capacity_adaptive'),
    ('derived_B2', 'matd3', 'B2', 'capacity_adaptive'),
    ('maddpg_B2', 'maddpg', 'B2', 'capacity_adaptive'),
    ('mappo_B2', 'mappo', 'B2', 'capacity_adaptive'),
    ('facmaddpg_B2', 'facmaddpg', 'B2', 'capacity_adaptive'),
    ('reference_B0', 'matd3_reference', 'B0', 'capacity_adaptive'),
    ('reference_B1', 'matd3_reference', 'B1', 'capacity_adaptive'),
    ('reference_B2_static', 'matd3_reference', 'B2', 'static_projected'),
)
SCENARIOS = ('case33_3min_final', 'case141_3min_final')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def build_plan(pool_dir: Path, *, phase='formal', steps=240000, seeds=None,
               validation_days=None, validation_every=48000):
    if phase not in ('formal', 'development'):
        raise ValueError('unknown experiment phase')
    seeds = list(range(10)) if seeds is None else list(seeds)
    validation_days = list(range(1000, 1030)) if validation_days is None else list(validation_days)
    if (isinstance(steps, bool) or int(steps) != steps or steps < 1
            or isinstance(validation_every, bool) or int(validation_every) != validation_every
            or validation_every < 1):
        raise ValueError('budgets must be positive')
    if not validation_days or not all(1000 <= d < 1030 for d in validation_days):
        raise ValueError('model selection must use validation dates only')
    if not seeds or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError('training seeds must be nonnegative integers')
    if len(set(seeds)) != len(seeds):
        raise ValueError('duplicate training seeds')
    if phase == 'formal' and (steps != 240000 or seeds != list(range(10))
                              or validation_days != list(range(1000, 1030))):
        raise ValueError('formal protocol requires 240000 steps, seeds 0..9, and all 30 validation days')
    if phase == 'development' and any(s < 100 for s in seeds):
        raise ValueError('development seeds must be disjoint from formal seeds')
    protocol = {
        'phase': phase, 'training_steps': steps, 'episode_points': 480,
        'training_days': [1, 998], 'statistics_end_day_exclusive': 999,
        'guard_day': 999, 'validation_days': validation_days,
        'formal_test_days': list(range(1030, 1060)),
        'validation_every_steps': validation_every,
        'evaluation_pv_scale': 1.5, 'capacity_reference_pv_scale': 1.5,
        'risk_mixture': .5, 'nighttime_reactive_power': 'enabled',
        'reward': {'voltage_weight': 1., 'violation_weight': 0., 'q_weight': .1},
        'action_scales': {'case33_3min_final': .8, 'case141_3min_final': .6},
        'independent_training_seed_unit': True,
        'primary_endpoint': '30-day all-planned-snapshot VRate in percentage points',
        'inference_design': 'independent_training_repeats',
        'training_rng_design': 'stable independent variant/scenario/replicate domains',
        'planned_comparisons_per_network': [
            ['reference_B2', 'reference_B1'], ['reference_B1', 'reference_B0'],
            ['reference_B2', 'derived_B2'], ['reference_B2', 'reference_B2_static']],
        'multiple_testing': 'Holm across the eight planned network-specific comparisons',
        'validation_selection_policy': deepcopy(VALIDATION_SELECTION_POLICY),
        'historical_test_exposure_disclosed': True,
        'ratings_source': 'synthetic 1.2 times training-only PV peak at reference kappa 1.5',
        'algorithm_failure_policy': 'retain partial/failed runs and complete planned evaluation denominator',
        'system_interruption_policy': 'resume same run from episode-boundary checkpoint; retain interruption log',
    }
    pools = {s: {'path': str((pool_dir / (s + '_pool.json')).resolve()),
                 'sha256': file_hash(pool_dir / (s + '_pool.json'))} for s in SCENARIOS}
    runs = [{'run_id': f'{v}__{s}__seed{seed}', 'variant': v, 'solver': solver,
             'sampling': sampling, 'mapping': mapping, 'scenario': s, 'seed': seed}
            for v, solver, sampling, mapping in VARIANTS for s in SCENARIOS for seed in seeds]
    return {'schema': 1, 'status': 'candidate_requires_development_gate',
            'protocol': protocol, 'pools': pools, 'runs': runs}


def validate_frozen_plan(plan, *, verify_source=True):
    if plan.get('status') != 'frozen':
        raise ValueError('candidate protocol cannot start formal training')
    digest = plan.get('plan_sha256')
    body = {k: v for k, v in plan.items() if k != 'plan_sha256'}
    if digest != canonical_hash(body):
        raise ValueError('frozen plan was changed')
    validate_protocol_structure(plan)
    for pool in plan['pools'].values():
        if file_hash(Path(pool['path'])) != pool['sha256']:
            raise ValueError('scenario pool changed after freezing')
        bound = validate_pool_binding(pool['path'])
        validate_pool(bound['rows'])
        if {row['day'] for row in bound['rows']} != set(range(1, 999)):
            raise ValueError('formal pool must retain all training days 1..998')
    validate_development_evidence(plan['development_gate'])
    if verify_source and training_source_manifest()['source_sha256'] != plan['source']['source_sha256']:
        raise ValueError('production source changed after protocol freeze')


def validate_protocol_structure(plan):
    protocol = plan['protocol']
    if protocol.get('validation_selection_policy') != VALIDATION_SELECTION_POLICY:
        raise ValueError('formal validation selection policy must be explicitly declared and unchanged')
    if (protocol['phase'] != 'formal' or protocol['training_steps'] != 240000
            or protocol['episode_points'] != 480 or protocol['training_days'] != [1, 998]
            or protocol['statistics_end_day_exclusive'] != 999 or protocol['guard_day'] != 999
            or protocol['validation_days'] != list(range(1000, 1030))
            or protocol['formal_test_days'] != list(range(1030, 1060))
            or protocol['evaluation_pv_scale'] != 1.5
            or protocol['capacity_reference_pv_scale'] != 1.5):
        raise ValueError('formal protocol physical/date/budget structure differs')
    expected = [{'run_id': f'{v}__{s}__seed{seed}', 'variant': v, 'solver': solver,
                 'sampling': sampling, 'mapping': mapping, 'scenario': s, 'seed': seed}
                for v, solver, sampling, mapping in VARIANTS for s in SCENARIOS for seed in range(10)]
    if (len(plan['runs']) != 160 or
            {canonical_hash(row) for row in plan['runs']} != {canonical_hash(row) for row in expected}):
        raise ValueError('formal run matrix must contain the declared 160 unique runs')
    if set(plan['pools']) != set(SCENARIOS):
        raise ValueError('formal plan must bind both network pools')
    if (not math.isfinite(protocol['risk_mixture']) or not 0 <= protocol['risk_mixture'] <= 1
            or protocol['nighttime_reactive_power'] not in ('enabled', 'disabled')
            or any(not math.isfinite(value) or value < 0 for value in protocol['reward'].values())
            or set(protocol['reward']) != {'voltage_weight', 'violation_weight', 'q_weight'}
            or set(protocol['action_scales']) != set(SCENARIOS)
            or any(not math.isfinite(value) or not 0 < value <= 1
                   for value in protocol['action_scales'].values())):
        raise ValueError('invalid selected physical/reward/sampling parameters')
    overrides = protocol.get('reward_by_scenario', {})
    if (not set(overrides) <= set(SCENARIOS) or any(
            set(reward) != {'voltage_weight', 'violation_weight', 'q_weight'}
            or any(not math.isfinite(value) or value < 0 for value in reward.values())
            for reward in overrides.values())):
        raise ValueError('invalid per-network reward selection')


def validate_development_evidence(evidence):
    """Reject unchecked booleans backed only by an unrelated arbitrary file."""
    required = ('implementation_tests_passed', 'all_five_solvers_exercised',
                'resume_verified', 'traditional_protocol_aligned',
                'validation_diagnosis_completed', 'configuration_selected_on_validation',
                'runtime_budget_measured')
    if any(evidence.get(k) is not True for k in required):
        raise ValueError('development gate incomplete: ' + ', '.join(
            k for k in required if evidence.get(k) is not True))
    entries = evidence.get('evidence_files', [])
    if not entries:
        raise ValueError('gate requires actual evidence artifacts')
    for entry in entries:
        if file_hash(Path(entry['path'])) != entry['sha256']:
            raise ValueError('gate evidence file hash mismatch')
    # Every assertion must cite one or more of the hashed evidence entries.
    paths = {str(Path(entry['path']).resolve()) for entry in entries}
    mapping = evidence.get('assertion_evidence', {})
    for assertion in required:
        cited = mapping.get(assertion, [])
        if not cited or any(str(Path(path).resolve()) not in paths for path in cited):
            raise ValueError('gate assertion requires specific evidence: ' + assertion)
    exercised = set()
    for entry in evidence.get('development_runs', []):
        path = Path(entry['path'])
        if str(path.resolve()) not in paths:
            raise ValueError('development run is not a hashed gate evidence file')
        report = json.loads(path.read_text(encoding='utf-8'))
        run = report.get('run', {})
        if (report.get('status') != 'completed' or report.get('phase') != 'development'
                or report.get('environment_steps', 0) < 1 or report.get('wall_seconds', 0) <= 0
                or run.get('seed', -1) < 100 or report.get('formal_test_evaluated') is not False):
            raise ValueError('development run lacks completed validation-only runtime evidence')
        exercised.add((run.get('solver'), run.get('scenario')))
    expected = {(solver, scenario) for solver in
                ('matd3_reference', 'matd3', 'maddpg', 'mappo', 'facmaddpg') for scenario in SCENARIOS}
    if not expected <= exercised:
        raise ValueError('development evidence must exercise all five solvers on both networks')


def freeze_plan(candidate, evidence, *, source=None):
    validate_development_evidence(evidence)
    validate_protocol_structure(candidate)
    result = dict(candidate, status='frozen', development_gate=evidence,
                  source=source or training_source_manifest())
    result['plan_sha256'] = canonical_hash(result)
    validate_frozen_plan(result, verify_source=source is None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--steps', type=int, default=240000)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('refusing to overwrite an experiment plan')
    plan = build_plan(args.pool_dir, phase='development' if args.development else 'formal',
                      steps=args.steps, seeds=[100, 101, 102] if args.development else None)
    json_write(args.output, plan)


if __name__ == '__main__':
    main()
