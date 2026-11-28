"""Plan an equal development q grid and select one shared q per network.

Standalone, read-only with respect to training sources/results. This tool never
launches training, reads formal evaluation metrics, or overwrites an output.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

QS = (0.0, 0.03, 0.1, 0.3)
SEEDS = (100, 101, 102)
SCENARIOS = ('case33_3min_final', 'case141_3min_final')
BASE_SOLVERS = {
    'reference_B2': 'matd3_reference', 'derived_B2': 'matd3',
    'maddpg_B2': 'maddpg', 'mappo_B2': 'mappo', 'facmaddpg_B2': 'facmaddpg',
}
METRICS = ('percentage_of_v_out_of_control', 'average_voltage_deviation', 'q_loss')
DAYS = [1000, 1014, 1029]
STEPS = 4800
SELECTION_RULE = ('lexicographic equal-weight mean across all 15 runs: VRate, then '
                  'voltage deviation and Q only when all 15 physical results are available; '
                  'unavailable secondary values rank as infinity internally and remain null in JSON; '
                  'exact tie: smaller q; missing-run count is descriptive only')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                   allow_nan=False) + '\n', encoding='utf-8')


def make_run(base, scenario, seed, q=None):
    variant = base if q is None else f'{base}_q{q:g}'
    return {'run_id': f'{variant}__{scenario}__seed{seed}', 'variant': variant,
            'solver': BASE_SOLVERS[base], 'sampling': 'B2',
            'mapping': 'capacity_adaptive', 'scenario': scenario, 'seed': seed}


def check_plan(plan, bases, q, *, suffixed=True):
    protocol = plan['protocol']
    if (protocol['phase'] != 'development' or protocol['training_steps'] != STEPS
            or protocol['episode_points'] != 480 or protocol['validation_days'] != DAYS
            or protocol['validation_every_steps'] != 2400
            or protocol['reward'] != {'voltage_weight': 1.0, 'violation_weight': 0.0,
                                      'q_weight': q}):
        raise ValueError('plan does not match the declared development budget, dates, or reward')
    expected = [make_run(base, scenario, seed, q if suffixed else None)
                for base in bases for scenario in SCENARIOS for seed in SEEDS]
    if sorted(plan['runs'], key=lambda r: r['run_id']) != sorted(expected, key=lambda r: r['run_id']):
        raise ValueError('plan has missing, duplicate, or unexpected development identities')


def generate(original_dir: Path, output: Path):
    """Add 96 runs; reference the 24 original q runs without editing/copying them."""
    original_dir, output = original_dir.resolve(), output.resolve()
    main_path = original_dir / 'all_solvers.json'
    main = read_json(main_path)
    check_plan(main, tuple(BASE_SOLVERS), .1, suffixed=False)
    original_bytes = {p: file_hash(p) for p in [main_path] +
                      [original_dir / f'q{q:g}.json' for q in QS]}
    originals = {}
    for q in QS:
        plan = read_json(original_dir / f'q{q:g}.json')
        check_plan(plan, ('reference_B2',), q)
        comparison = copy.deepcopy(plan['protocol'])
        comparison['reward']['q_weight'] = .1
        if comparison != main['protocol'] or plan['pools'] != main['pools']:
            raise ValueError('existing development arms have unequal protocols or pools')
        originals[q] = plan
    output.mkdir(parents=True, exist_ok=False)
    declarations, expected = [], []
    for q in QS:
        reference_path = original_dir / f'q{q:g}.json'
        supplement = copy.deepcopy(originals[q])
        supplement['runs'] = [make_run(base, scenario, seed, q)
                              for base in BASE_SOLVERS if base != 'reference_B2'
                              for scenario in SCENARIOS for seed in SEEDS]
        supplement['development_purpose'] = (
            'equal-resource q grid: four additional solvers; shared q selected per network '
            'from all five solvers and three independent development seeds; no formal test')
        supplement['fair_q_grid'] = {'registry': 'fair_q_registry.json',
                                     'selection_population': 'all 5 solvers x 3 seeds per network/q',
                                     'workflow_runs_excluded': True}
        supplement_path = output / f'q{q:g}.json'
        write_json(supplement_path, supplement)
        for path, plan, kind in ((reference_path, originals[q], 'existing_reference'),
                                 (supplement_path, supplement, 'new_supplement')):
            declarations.append({'path': str(path), 'file_sha256': file_hash(path),
                                 'plan_sha256': canonical_hash(plan), 'q_weight': q,
                                 'kind': kind, 'run_count': len(plan['runs'])})
            for run in plan['runs']:
                expected.append({'run': run, 'q_weight': q, 'plan_path': str(path),
                                 'plan_sha256': canonical_hash(plan), 'kind': kind})
    ids = [e['run']['run_id'] for e in expected]
    if len(ids) != 120 or len(set(ids)) != 120 or set(ids) & {r['run_id'] for r in main['runs']}:
        raise ValueError('development identities collide')
    registry = {
        'schema': 1, 'status': 'candidate_grid_results_pending', 'phase': 'development',
        'q_grid': list(QS), 'seed_values': list(SEEDS), 'validation_days': DAYS,
        'training_steps_per_run': STEPS, 'selection_metrics_in_order': list(METRICS),
        'selection_rule': 'per-network lexicographic equal-weight mean of 15 runs per q; exact tie: smaller q',
        'selection_scope': 'one common q per network, not solver-specific optima',
        'formal_test_used': False, 'plans': declarations, 'expected_runs': expected,
        'excluded_workflow_plan': {'path': str(main_path), 'file_sha256': original_bytes[main_path],
                                   'plan_sha256': canonical_hash(main), 'run_count': 30,
                                   'purpose': 'execution/throughput only, excluded from q selection'},
        'budget': {'existing_reference_grid_runs': 24, 'new_supplement_runs': 96,
                   'fair_grid_runs': 120, 'fair_grid_steps': 576000,
                   'runs_per_solver': 24, 'steps_per_solver': 115200,
                   'runs_per_network_q': 15, 'new_supplement_steps': 460800,
                   'separate_workflow_runs': 30, 'separate_workflow_steps': 144000,
                   'total_planned_runs_including_workflow': 150,
                   'total_planned_steps_including_workflow': 720000},
        'generator_sha256': file_hash(__file__),
    }
    write_json(output / 'fair_q_registry.json', registry)
    if any(file_hash(p) != before for p, before in original_bytes.items()):
        raise ValueError('an existing executed plan changed during generation')
    return registry


def load_registry(path):
    registry = read_json(path)
    if registry.get('schema') not in (1, 2):
        raise ValueError('unsupported development registry schema')
    if registry.get('schema') == 2:
        validate_results_binding(registry)
    elif registry.get('results_binding') is not None:
        raise ValueError('result binding requires versioned registry schema 2')
    if (registry['q_grid'] != list(QS) or registry['seed_values'] != list(SEEDS)
            or registry['validation_days'] != DAYS or registry['phase'] != 'development'
            or registry['training_steps_per_run'] != STEPS
            or registry['selection_metrics_in_order'] != list(METRICS)):
        raise ValueError('registry is not the declared validation-only fair grid')
    declared = {}
    for entry in registry['plans']:
        plan_path = Path(entry['path'])
        plan = read_json(plan_path)
        if file_hash(plan_path) != entry['file_sha256'] or canonical_hash(plan) != entry['plan_sha256']:
            raise ValueError(f'declared plan changed: {plan_path}')
        bases = ('reference_B2',) if entry['kind'] == 'existing_reference' else tuple(BASE_SOLVERS)[1:]
        check_plan(plan, bases, entry['q_weight'])
        for run in plan['runs']:
            if run['run_id'] in declared:
                raise ValueError('duplicate declared run')
            declared[run['run_id']] = {'run': run, 'q_weight': entry['q_weight'],
                                     'plan_path': str(plan_path), 'plan_sha256': entry['plan_sha256'],
                                     'kind': entry['kind']}
    if sorted(declared.values(), key=lambda r: r['run']['run_id']) != sorted(
            registry['expected_runs'], key=lambda r: r['run']['run_id']):
        raise ValueError('registry and plans disagree')
    expected_ids = {make_run(base, scenario, seed, q)['run_id']
                    for base in BASE_SOLVERS for scenario in SCENARIOS for seed in SEEDS for q in QS}
    if set(declared) != expected_ids:
        raise ValueError('complete grid of 120 identities required')
    return registry


def inspect_source_archive(path):
    """Read and verify the archived source bytes, without importing training code."""
    path = Path(path).resolve()
    record = read_json(path)
    archive_path = Path(record['archive']).resolve()
    source = record['source']['source_sha256']
    if (not isinstance(source, dict) or not source or
            any(not isinstance(name, str) or not isinstance(sha, str) or len(sha) != 64
                or any(c not in '0123456789abcdef' for c in sha) for name, sha in source.items()) or
            file_hash(archive_path) != record['sha256']):
        raise ValueError('development source archive hash/manifest is invalid')
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError('development source archive CRC failed')
        archived_manifest = json.loads(archive.read('training_source_manifest.json'))
        if archived_manifest.get('source_sha256') != source:
            raise ValueError('archived source manifest differs from its sidecar')
        for name, sha in source.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                raise ValueError('development source archive bytes differ: ' + name)
    return {'source_archive': str(path), 'source_archive_sha256': file_hash(path),
            'source_zip': str(archive_path), 'source_zip_sha256': record['sha256'],
            'source_sha256': source}


def validate_results_binding(registry, results_root=None):
    binding = registry.get('results_binding')
    if registry.get('schema') != 2 or not isinstance(binding, dict) or binding.get('schema') != 1:
        raise ValueError('bind-results is required before collecting a development cohort')
    bound_root = Path(binding['results_root']).resolve()
    if str(bound_root) != binding['results_root']:
        raise ValueError('bound results root must be a canonical absolute path')
    if results_root is not None and Path(results_root).resolve() != bound_root:
        raise ValueError('results root differs from the versioned development cohort')
    if file_hash(binding['parent_registry']) != binding['parent_registry_sha256']:
        raise ValueError('parent development registry changed')
    verified = inspect_source_archive(binding['source_archive'])
    if any(binding.get(key) != value for key, value in verified.items()):
        raise ValueError('bound development source archive changed')
    if registry.get('selection_rule') != SELECTION_RULE:
        raise ValueError('bound registry does not declare the current missing-physical selection rule')
    return binding


def bind_results(registry_path, results_root, source_archive, output):
    """Publish a new cohort binding; original plans/registry/results stay untouched."""
    registry_path, output = Path(registry_path).resolve(), Path(output).resolve()
    registry = load_registry(registry_path)
    if registry.get('results_binding') is not None:
        raise ValueError('bind the original unbound registry; never silently rebind a cohort')
    if output.exists():
        raise FileExistsError('refusing to overwrite a versioned registry')
    source = inspect_source_archive(source_archive)
    bound = copy.deepcopy(registry)
    bound.update(schema=2, status='corrected_development_cohort_results_pending',
                 selection_rule=SELECTION_RULE)
    bound['results_binding'] = {
        'schema': 1, 'results_root': str(Path(results_root).resolve()),
        'parent_registry': str(registry_path), 'parent_registry_sha256': file_hash(registry_path),
        **source,
        'reason': ('development implementation correction before formal evaluation; '
                   'rerun the same declared identities and budgets from the start; '
                   'do not mix earlier-cohort outcomes'),
    }
    validate_results_binding(bound, results_root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(bound, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    return bound


def finite_nonnegative(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def validate_result(expected, result, manifest, *, expected_source=None):
    run = expected['run']
    if result.get('run') != run or manifest.get('run') != run:
        raise ValueError('run identity does not match declared candidate')
    if (result.get('status') != 'completed' or result.get('phase') != 'development'
            or result.get('environment_steps') != STEPS
            or result.get('formal_test_evaluated') is not False
            or result.get('performance_claims_allowed') is not False):
        raise ValueError('incomplete budget, wrong phase, or formal-test exposure in candidate')
    if manifest.get('plan_sha256') != expected['plan_sha256']:
        raise ValueError('manifest plan hash differs from declared arm')
    if expected_source is not None and manifest.get('source_sha256') != expected_source:
        raise ValueError('candidate training source differs from the bound development cohort')
    protocol = manifest['protocol']
    source_plan = read_json(expected['plan_path'])
    if protocol != source_plan['protocol']:
        raise ValueError('manifest protocol differs from declared arm')
    identity = {'domain': 'revision-access-41572-independent-training-v1',
                'variant': run['variant'], 'scenario': run['scenario'], 'replicate_seed': run['seed']}
    domain = manifest['independent_training_rng_domain']
    if domain.get('identity') != identity or domain.get('domain_sha256') != canonical_hash(identity):
        raise ValueError('independent training domain not established')
    validation = result['validation']
    if (validation.get('planned_days') != 3 or validation.get('planned_steps') != 1440
            or validation.get('points_per_day') != 480
            or validation.get('start_day') != 1000 or validation.get('end_day') != 1029
            or validation.get('safety_metrics_denominator') != 'all planned transitions'):
        raise ValueError('validation must retain all three declared full-day denominators')
    executed, failed = validation.get('executed_steps'), validation.get('failed_steps')
    if (type(executed) is not int or type(failed) is not int
            or executed < 0 or failed < 0 or executed + failed != 1440
            or validation.get('metric_denominators', {}).get(METRICS[0]) != 1440):
        raise ValueError('invalid validation failure accounting')
    values = {key: validation.get(key) for key in METRICS}
    denominators = validation.get('metric_denominators', {})
    vrate, cr = values[METRICS[0]], validation.get('totally_controllable_ratio')
    if (not finite_nonnegative(vrate) or not finite_nonnegative(cr) or not 0 <= cr <= 1
            or denominators.get('totally_controllable_ratio') != 1440
            or not finite_nonnegative(validation.get('vrate')) or not finite_nonnegative(validation.get('cr'))
            or validation.get('vrate') != vrate or validation.get('cr') != cr
            or denominators.get('vrate') != 1440 or denominators.get('cr') != 1440):
        raise ValueError('nonfinite/invalid safety metrics or incomplete 1440-point denominator')
    if not failed / 1440 - 1e-12 <= values[METRICS[0]] <= 1:
        raise ValueError('VRate must be a fraction including all failed transitions')
    if cr > executed / 1440 + 1e-12:
        raise ValueError('CR must retain failed transitions as uncontrollable')
    missing_physical = executed == 0
    if missing_physical:
        if (failed != 1440 or vrate != 1 or cr != 0 or
                any(key not in validation or values[key] is not None or type(denominators.get(key)) is not int
                    or denominators[key] != 0 for key in METRICS[1:])):
            raise ValueError('all-failed physical values must be null with zero denominators and VRate=1/CR=0')
    elif any(not finite_nonnegative(values[key]) or type(denominators.get(key)) is not int
             or not 0 < denominators[key] <= executed for key in METRICS[1:]):
        raise ValueError('nonfinite/invalid candidate requires diagnosis, never seed removal or zero filling')
    row = {'run_id': run['run_id'], 'base_variant': run['variant'].rsplit('_q', 1)[0],
           'solver': run['solver'], 'scenario': run['scenario'], 'seed': run['seed'],
           'q_weight': expected['q_weight'], **values,
           'vrate_percentage_points': 100 * values[METRICS[0]],
           'failed_steps': failed, 'executed_steps': executed,
           'cr': cr, 'physical_metrics_missing': missing_physical,
           'all_validation_transitions_failed': missing_physical,
           'physical_metric_denominators': {key: denominators[key] for key in METRICS[1:]},
           'environment_steps': result['environment_steps'],
           'best_episode': result.get('best_episode'), 'wall_seconds': result.get('wall_seconds'),
           'domain_sha256': domain['domain_sha256'], 'plan_sha256': expected['plan_sha256']}
    # Diagnostic loss is not an optimized term or a hidden selection criterion.
    loss = validation.get('total_line_loss')
    row['total_line_loss_mw'] = loss if isinstance(loss, (int, float)) and math.isfinite(loss) else None
    return row


def collect(registry, results_root):
    binding = validate_results_binding(registry, results_root)
    results_root = Path(results_root).resolve()
    expected = {r['run']['run_id']: r for r in registry['expected_runs']}
    located, ignored, errors = {}, [], []
    # Only training-result files are considered. Formal evaluation files are never read.
    for path in sorted(Path(results_root).rglob('training_result.json')):
        try:
            result = read_json(path)
            run_id = result.get('run', {}).get('run_id')
            if run_id not in expected:
                ignored.append({'path': str(path), 'run_id': run_id})
                continue
            located.setdefault(run_id, []).append((path, result))
        except (OSError, ValueError, TypeError) as error:
            errors.append({'path': str(path), 'reason': str(error)})
    rows = []
    missing = sorted(set(expected) - set(located))
    for run_id, entries in located.items():
        if len(entries) != 1:
            errors.append({'run_id': run_id, 'reason': 'duplicate result; refusing to choose best/latest'})
            continue
        path, result = entries[0]
        try:
            if not path.resolve().is_relative_to(results_root):
                raise ValueError('candidate file resolves outside the bound development root')
            manifest_path = path.parent / 'manifest.json'
            manifest = read_json(manifest_path)
            row = validate_result(expected[run_id], result, manifest, expected_source=binding['source_sha256'])
            artifacts = Path(result['validation_artifacts']).resolve()
            if not artifacts.is_relative_to(path.parent.resolve()):
                raise ValueError('validation artifacts must belong to this run')
            summary_path = artifacts / 'fixed_test_summary.json'
            if read_json(summary_path) != result['validation']:
                raise ValueError('validation result and saved summary disagree')
            daily_path = artifacts / 'fixed_test_daily_metrics.csv'
            with daily_path.open(encoding='utf-8-sig', newline='') as handle:
                daily = list(csv.DictReader(handle))
            if (sorted(int(d['day_index']) for d in daily) != DAYS
                    or any(int(d['planned_steps']) != 480 for d in daily)):
                raise ValueError('validation artifact dates differ from declared days')
            if file_hash(path.parent / 'best_model.pt') != result['weight_sha256']['best']:
                raise ValueError('best checkpoint hash mismatch')
            row.update({'result_path': str(path.resolve()), 'result_sha256': file_hash(path),
                        'manifest_sha256': file_hash(manifest_path),
                        'validation_summary_sha256': file_hash(summary_path),
                        'validation_daily_sha256': file_hash(daily_path),
                        'best_weight_sha256': result['weight_sha256']['best']})
            rows.append(row)
        except (KeyError, OSError, ValueError, TypeError) as error:
            errors.append({'run_id': run_id, 'path': str(path), 'reason': str(error)})
    return rows, missing, errors, ignored


def aggregate_candidate_metrics(group):
    """No partial-seed physical mean: any missing run nulls both secondaries."""
    missing = sum(row['physical_metrics_missing'] for row in group)
    means = {METRICS[0]: statistics.mean(row[METRICS[0]] for row in group)}
    means.update({key: None if missing else statistics.mean(row[key] for row in group)
                  for key in METRICS[1:]})
    return means, missing


def candidate_rank(summary):
    # Infinity is a ranking sentinel, never a physical measurement or JSON value.
    primary, deviation, reactive = summary['rank']
    return (primary, math.inf if deviation is None else deviation,
            math.inf if reactive is None else reactive, summary['q_weight'])


def summarize_and_select(rows):
    expected = {make_run(base, scenario, seed, q)['run_id']
                for base in BASE_SOLVERS for scenario in SCENARIOS for seed in SEEDS for q in QS}
    ids = [r['run_id'] for r in rows]
    if set(ids) != expected or len(ids) != 120:
        raise ValueError('selection requires all 120 declared runs exactly once')
    summaries, solver_summaries = [], []
    for scenario in SCENARIOS:
        for q in QS:
            group = [r for r in rows if r['scenario'] == scenario and r['q_weight'] == q]
            if len(group) != 15 or {(r['solver'], r['seed']) for r in group} != {
                    (solver, seed) for solver in BASE_SOLVERS.values() for seed in SEEDS}:
                raise ValueError('each network/q requires five solvers times three independent seeds')
            means, missing = aggregate_candidate_metrics(group)
            summaries.append({'scenario': scenario, 'q_weight': q, 'run_count': 15,
                              'mean_metrics': means, 'rank': [means[key] for key in METRICS],
                              'missing_physical_run_count': missing,
                              'secondary_physical_metrics_available': missing == 0,
                              'failed_steps_total': sum(r['failed_steps'] for r in group)})
            for solver in BASE_SOLVERS.values():
                subgroup = [r for r in group if r['solver'] == solver]
                solver_means, solver_missing = aggregate_candidate_metrics(subgroup)
                solver_summaries.append({'scenario': scenario, 'q_weight': q, 'solver': solver,
                                         'run_count': 3,
                                         'mean_metrics': solver_means,
                                         'missing_physical_run_count': solver_missing,
                                         'secondary_physical_metrics_available': solver_missing == 0,
                                         'failed_steps_total': sum(r['failed_steps'] for r in subgroup),
                                         'raw_seed_results': subgroup})
    selected = {scenario: min((r for r in summaries if r['scenario'] == scenario),
                               key=candidate_rank) for scenario in SCENARIOS}
    return {'status': 'development_common_q_selected', 'formal_performance_evidence': False,
            'formal_test_used': False, 'selected_common_q_by_network': selected,
            'selection_rule': SELECTION_RULE,
            'selection_scope': 'shared reward within each network; not independent per-solver optima',
            'candidate_summaries': summaries, 'solver_summaries': solver_summaries,
            'all_raw_seed_results': rows}


def select(registry_path, results_root, output):
    registry = load_registry(registry_path)
    rows, missing, errors, ignored = collect(registry, results_root)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    audit = {'registry_path': str(Path(registry_path).resolve()),
             'registry_sha256': file_hash(registry_path), 'selector_sha256': file_hash(__file__),
             'valid_result_count': len(rows), 'required_result_count': 120,
             'missing_run_ids': missing, 'errors': errors, 'ignored_non_grid_results': ignored,
             'selection_scope': registry['selection_scope'], 'formal_test_used': False,
             'results_binding': registry['results_binding']}
    write_json(output / 'available_validated_seed_results.json', rows)
    if missing or errors or len(rows) != 120:
        audit['status'] = 'selection_refused_incomplete_or_invalid_grid'
        write_json(output / 'gap_report.json', audit)
        (output / 'gap_report.md').write_text(
            f'# Development selection pending\n\nValidated {len(rows)}/120 runs. '
            f'Missing {len(missing)}; invalid/duplicate errors {len(errors)}. '
            'No common q selected. Do not substitute workflow runs or formal-test results.\n', encoding='utf-8')
        return 2
    report = summarize_and_select(rows)
    report['audit'] = audit
    write_json(output / 'development_common_q_selection.json', report)
    with (output / 'raw_seed_results.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='command', required=True)
    plan = subparsers.add_parser('plan')
    plan.add_argument('--original-plans', type=Path, required=True)
    plan.add_argument('--output', type=Path, required=True)
    selection = subparsers.add_parser('select')
    selection.add_argument('--registry', type=Path, required=True)
    selection.add_argument('--results-root', type=Path, required=True)
    selection.add_argument('--output', type=Path, required=True)
    binding = subparsers.add_parser('bind-results')
    binding.add_argument('--registry', type=Path, required=True)
    binding.add_argument('--results-root', type=Path, required=True)
    binding.add_argument('--source-archive', type=Path, required=True)
    binding.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'plan':
        registry = generate(args.original_plans, args.output)
        print(json.dumps(registry['budget'], indent=2))
        return 0
    if args.command == 'bind-results':
        registry = bind_results(args.registry, args.results_root, args.source_archive, args.output)
        print(json.dumps({'registry': str(args.output.resolve()),
                          'results_root': registry['results_binding']['results_root'],
                          'source_archive_sha256': registry['results_binding']['source_archive_sha256']}, indent=2))
        return 0
    return select(args.registry, args.results_root, args.output)


if __name__ == '__main__':
    raise SystemExit(main())
