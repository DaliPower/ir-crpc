"""Separate 40-run co-located count protocol; never a substitute for core 160 runs."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_revision_pilot import environment_config, file_hash, json_write
from experiments.revision_provenance import training_source_manifest, validate_pool_binding
from experiments.revision_run_plan import canonical_hash, validate_frozen_plan, SCENARIOS
from experiments.revision_pv_count_export import validate_dataset_manifest
from experiments.revision_pv_count_environment import count_environment_config

COUNT_VARIANTS = (('count_reference_B2', 'matd3_reference'), ('count_maddpg_B2', 'maddpg'))
COUNT_DEPENDENCIES = ('revision_pv_count_export.py', 'revision_pv_count_environment.py',
                      'revision_pv_count_plan.py', 'run_revision_pv_count_training.py',
                      'revision_pv_layouts.py')
TARGETS = dict(zip(SCENARIOS, (9, 33)))


def count_source_manifest():
    result = training_source_manifest()
    for name in COUNT_DEPENDENCIES:
        path = ROOT / 'experiments' / name
        result['source_sha256'][path.relative_to(ROOT).as_posix()] = file_hash(path)
    result['scope'] = 'shared training/validation dependencies plus explicit co-located count entry points'
    return result


def registered_runs(seeds):
    return [{'run_id': f'{variant}__{scenario}__seed{seed}', 'variant': variant,
             'solver': solver, 'sampling': 'B2', 'mapping': 'capacity_adaptive',
             'scenario': scenario, 'seed': seed}
            for variant, solver in COUNT_VARIANTS for scenario in SCENARIOS for seed in seeds]


def build_count_plan(base_plan_path, export_index_path, *, phase='formal', steps=None):
    base_plan_path, export_index_path = Path(base_plan_path).resolve(), Path(export_index_path).resolve()
    base = json.loads(base_plan_path.read_text(encoding='utf-8'))
    datasets = json.loads(export_index_path.read_text(encoding='utf-8'))
    if phase not in ('formal', 'development'):
        raise ValueError('invalid count phase')
    if steps is None:
        steps = 240000 if phase == 'formal' else 480
    if phase == 'formal' and steps != 240000:
        raise ValueError('count formal training retains the 240000-step budget')
    if phase == 'development' and steps not in (480, 960):
        raise ValueError('count development smoke budgets are 480 or 960 interactions')
    protocol = copy.deepcopy(base['protocol'])
    protocol.update(phase=phase, training_steps=steps,
        episode_points=480, validation_days=list(range(1000, 1030)) if phase == 'formal' else [1000],
        validation_every_steps=48000 if phase == 'formal' else 480,
        formal_test_days=list(range(1030, 1060)),
        experiment_family='co_located_pv_count', spatial_distribution_changed=False,
        count_targets=TARGETS, planned_training_seeds=list(range(10)) if phase == 'formal' else [1901],
        planned_comparisons_per_network=[['count_reference_B2', 'count_maddpg_B2']],
        multiple_testing='Holm across the two predeclared count network comparisons',
        count_noise_rule='one shared original-device PV draw per sibling group; unchanged load noise')
    protocol['count_q_normalization'] = 'sum_abs_q_over_original_agent_count'
    pools, manifests = {}, {}
    for scenario in SCENARIOS:
        entry = datasets[scenario]
        manifests[scenario] = {'path': str(Path(entry['dataset_manifest']).resolve()),
                               'sha256': file_hash(Path(entry['dataset_manifest']))}
        pools[scenario] = {'path': str(Path(entry['pool']).resolve()),
                          'sha256': file_hash(Path(entry['pool']))}
    runs = registered_runs(protocol['planned_training_seeds'])
    # The requested smoke run exercises reference training on each network;
    # MADDPG construction/forward is separately checked before a formal freeze.
    if phase == 'development':
        runs = [run for run in runs if run['solver'] == 'matd3_reference']
    return {'schema': 1, 'family': 'co_located_pv_count',
            'status': 'candidate_requires_count_and_core_gates' if phase == 'formal' else 'development_only',
            'base_protocol': {'path': str(base_plan_path), 'sha256': file_hash(base_plan_path),
                              'selection_is_provisional': base.get('status') != 'frozen'},
            'protocol': protocol, 'datasets': manifests, 'pools': pools, 'runs': runs}


def _bound_json(entry):
    path = Path(entry['path'])
    if file_hash(path) != entry['sha256']:
        raise ValueError('count bound artifact changed: ' + str(path))
    return json.loads(path.read_text(encoding='utf-8'))


def validate_count_assets(plan):
    if set(plan['datasets']) != set(SCENARIOS) or set(plan['pools']) != set(SCENARIOS):
        raise ValueError('count protocol requires both networks')
    for scenario in SCENARIOS:
        _bound_json(plan['datasets'][scenario])
        dataset = validate_dataset_manifest(plan['datasets'][scenario]['path'])
        if dataset['scenario'] != scenario or dataset['agent_count'] != TARGETS[scenario]:
            raise ValueError('count dataset scenario/target differs')
        pool = _bound_json(plan['pools'][scenario])
        validate_pool_binding(plan['pools'][scenario]['path'])
        if pool['count_dataset_manifest'] != plan['datasets'][scenario]:
            raise ValueError('count pool is bound to another dataset manifest')
        parent = _bound_json(pool['parent_bound_pool'])
        if (parent['rows'] != pool['rows'] or parent['data_sha256'] != dataset['source_data_sha256']
                or pool['data_sha256'] != dataset['data_sha256'] or pool['s_max_mva'] != dataset['s_max_mva']):
            raise ValueError('count screening inheritance differs from electrical equivalence')
        if {row['day'] for row in pool['rows']} != set(range(1, 999)):
            raise ValueError('count pool must retain every full training day 1..998')


def validate_count_structure(plan):
    p = plan['protocol']
    if plan.get('family') != 'co_located_pv_count':
        raise ValueError('not a count plan')
    if (p['episode_points'] != 480 or p['training_days'] != [1, 998]
            or p['statistics_end_day_exclusive'] != 999 or p['guard_day'] != 999
            or p['formal_test_days'] != list(range(1030, 1060))
            or p['evaluation_pv_scale'] != 1.5 or p['capacity_reference_pv_scale'] != 1.5
            or p['count_targets'] != TARGETS or p['spatial_distribution_changed'] is not False):
        raise ValueError('count physical/date structure differs')
    if p.get('count_q_normalization') != 'sum_abs_q_over_original_agent_count':
        raise ValueError('count reward must preserve original-device Q normalization')
    if p['phase'] == 'formal':
        if (p['training_steps'] != 240000 or p['planned_training_seeds'] != list(range(10))
                or p['validation_days'] != list(range(1000, 1030)) or p['validation_every_steps'] != 48000):
            raise ValueError('count formal budget/seeds/selection dates differ')
        expected = registered_runs(range(10))
    elif p['phase'] == 'development':
        if (p['training_steps'] not in (480, 960) or p['planned_training_seeds'] != [1901]
                or p['validation_days'] != [1000] or p['validation_every_steps'] != 480):
            raise ValueError('count development smoke protocol differs')
        expected = [r for r in registered_runs([1901]) if r['solver'] == 'matd3_reference']
    else:
        raise ValueError('invalid count phase')
    if len(plan['runs']) != len(expected) or {canonical_hash(r) for r in plan['runs']} != {canonical_hash(r) for r in expected}:
        raise ValueError('count run matrix differs from registered methods/networks/seeds')
    base = _bound_json(plan['base_protocol'])
    for key in ('risk_mixture', 'nighttime_reactive_power', 'reward', 'action_scales'):
        if p[key] != base['protocol'][key]:
            raise ValueError('count protocol differs from selected base parameter: ' + key)
    if p.get('reward_by_scenario', {}) != base['protocol'].get('reward_by_scenario', {}):
        raise ValueError('count per-network reward differs from selected base protocol')
    return base


def validate_count_gate(gate, plan):
    physical = _bound_json(gate['physical_model_check'])
    expected = {(s, solver) for s in SCENARIOS for _, solver in COUNT_VARIANTS}
    exercised = {(r['scenario'], r['solver']) for r in physical['model_checks'] if r['finite'] is True}
    if (physical.get('status') != 'passed' or not expected <= exercised
            or physical['datasets'] != plan['datasets']
            or physical.get('count_q_normalization') != plan['protocol']['count_q_normalization']
            or physical.get('source',{}).get('source_sha256') != count_source_manifest()['source_sha256']):
        raise ValueError('count gate lacks matched two-network/two-solver physical and model checks')
    completed = set()
    for entry in gate['development_runs']:
        result = _bound_json(entry)
        if (result['status'] != 'completed' or result['phase'] != 'development'
                or result['environment_steps'] < 480 or result['run']['seed'] < 100
                or result['formal_test_evaluated'] is not False):
            raise ValueError('count gate requires completed validation-only smoke training')
        manifest = json.loads((Path(entry['path']).parent / 'manifest.json').read_text(encoding='utf-8'))
        scenario = result['run']['scenario']
        dataset = _bound_json(plan['datasets'][scenario])
        if manifest['data_sha256'] != dataset['data_sha256']:
            raise ValueError('count smoke training used different data')
        if manifest['source_sha256'] != count_source_manifest()['source_sha256']:
            raise ValueError('count smoke training used different implementation')
        completed.add((scenario, result['run']['solver']))
    if not {(s, 'matd3_reference') for s in SCENARIOS} <= completed:
        raise ValueError('count gate requires one reference smoke run on each network')


def validate_count_plan(plan, *, verify_source=True):
    base = validate_count_structure(plan)
    validate_count_assets(plan)
    if plan['protocol']['phase'] == 'development':
        if plan['status'] != 'development_only':
            raise ValueError('development plan status differs')
        return
    if plan['status'] != 'frozen':
        raise ValueError('count candidate cannot start formal training')
    if plan.get('plan_sha256') != canonical_hash({k: v for k, v in plan.items() if k != 'plan_sha256'}):
        raise ValueError('frozen count plan was changed')
    validate_frozen_plan(base, verify_source=verify_source)
    validate_count_gate(plan['count_development_gate'], plan)
    if verify_source and count_source_manifest()['source_sha256'] != plan['source']['source_sha256']:
        raise ValueError('count source changed after freeze')


def freeze_count_plan(candidate, gate):
    plan = copy.deepcopy(candidate)
    if plan['protocol']['phase'] != 'formal':
        raise ValueError('development count plan cannot become formal')
    validate_frozen_plan(validate_count_structure(plan))
    validate_count_assets(plan)
    validate_count_gate(gate, plan)
    plan.update(status='frozen', count_development_gate=gate, source=count_source_manifest())
    plan['base_protocol']['selection_is_provisional'] = False
    plan['plan_sha256'] = canonical_hash(plan)
    validate_count_plan(plan)
    return plan


def count_configuration(plan, scenario, seed, *, phase, points, start_hour):
    config = environment_config(scenario, seed, phase=phase, points=points, start_hour=start_hour)
    return count_environment_config(config, plan['datasets'][scenario]['path'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-plan', type=Path, required=True)
    parser.add_argument('--export-index', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('development', 'formal'), default='formal')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--freeze-gate', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('refusing to replace count plan')
    plan = build_count_plan(args.base_plan, args.export_index, phase=args.phase, steps=args.steps)
    validate_count_structure(plan)
    validate_count_assets(plan)
    if args.freeze_gate:
        plan = freeze_count_plan(plan, json.loads(args.freeze_gate.read_text(encoding='utf-8')))
    json_write(args.output, plan)
    print(json.dumps({'status': plan['status'], 'runs': len(plan['runs']), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
