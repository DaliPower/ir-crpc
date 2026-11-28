"""Explicit, reviewed terminal-training failures; never infer failure from absence.

No model is evaluated by this module. A scored failure is an operational penalty,
not a measured voltage trajectory. Interrupted or buggy runs remain unresolved.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path


FAILURE_POLICY = {
    'schema': 1,
    'eligible_status': 'reviewed_terminal_algorithm_failure',
    'safety_score': 'all 14400 planned snapshots receive VRate=1 and CR=0',
    'physical_values': 'unobserved; null, never zero',
    'missing_or_interrupted_runs': 'unresolved; never automatically scored',
    'implementation_errors': 'repair and document; never relabel as algorithm failure',
    'primary_interpretation': 'failure-penalized deployment endpoint, alongside training failure count',
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def evidence(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': digest(path)}


def _verify_file(entry):
    path = Path(entry['path'])
    if digest(path) != entry['sha256']:
        raise ValueError('failure evidence hash mismatch: ' + str(path))
    return path


def validate_failure_record(path, plan):
    """Accept only terminal decisions with traceable evidence and prior policy.

    Decisions must be authored after diagnosis: the queue's exit code is not
    enough to distinguish a failed algorithm from a power outage or code defect.
    """
    path = Path(path).resolve()
    meta = read_json(path)
    if (plan.get('status') != 'frozen' or plan.get('plan_sha256') !=
            canonical({k: v for k, v in plan.items() if k != 'plan_sha256'})):
        raise ValueError('failure scoring requires an unchanged frozen plan')
    if plan.get('protocol', {}).get('training_failure_scoring') != FAILURE_POLICY:
        raise ValueError('training-failure scoring was not predeclared before freeze')
    if (plan['protocol'].get('phase') != 'formal' or
            plan['protocol'].get('training_steps') != 240000 or
            plan['protocol'].get('formal_test_days') != list(range(1030,1060))):
        raise ValueError('failure scoring requires the full formal budget and test domain')
    if (meta.get('phase') != 'formal' or meta.get('status') !=
            'reviewed_terminal_algorithm_failure' or meta.get('plan_sha256') != plan['plan_sha256']):
        raise ValueError('missing/interrupted/development runs are not formal algorithm failures')
    run = meta['run']
    if run not in plan['runs']:
        raise ValueError('failure run is not a registered seed')
    run_dir = Path(meta['run_directory']).resolve()
    if (run_dir / 'training_result.json').exists():
        raise ValueError('completed training cannot simultaneously count as terminal failure')
    manifest_path = _verify_file(meta['training_manifest'])
    if manifest_path.resolve() != run_dir / 'manifest.json':
        raise ValueError('failure manifest belongs to a different run directory')
    manifest = read_json(manifest_path)
    if (manifest.get('run') != run or manifest.get('plan_sha256') != plan['plan_sha256'] or
            manifest.get('protocol') != plan['protocol'] or
            manifest.get('source_sha256') != plan.get('source', {}).get('source_sha256')):
        raise ValueError('failed run manifest differs from the frozen training protocol')
    review = meta.get('diagnosis', {})
    if (review.get('classification') != 'algorithm_numerical_failure' or
            review.get('system_interruption_excluded') is not True or
            review.get('implementation_error_excluded') is not True or
            not isinstance(review.get('rationale'), str) or len(review['rationale'].strip()) < 40):
        raise ValueError('terminal scoring needs an explicit diagnosis, not an exit-code guess')
    failure_path = _verify_file(meta['failure_history'])
    if failure_path.resolve() != run_dir / 'failure_history.jsonl':
        raise ValueError('failure history belongs to a different run directory')
    failures = [json.loads(line) for line in failure_path.read_text(encoding='utf-8').splitlines()
                if line.strip()]
    if not failures:
        raise ValueError('no recorded training exception')
    selected = int(review.get('failure_record_index', -1))
    if not 0 <= selected < len(failures):
        raise ValueError('diagnosis must identify a specific recorded exception')
    failure = failures[selected]
    # Infrastructure/configuration failures are deliberately not scoreable.
    if failure.get('error_type') in ('OSError', 'MemoryError', 'FileNotFoundError',
                                      'PermissionError', 'KeyError', 'KeyboardInterrupt'):
        raise ValueError('infrastructure/configuration failure must remain unresolved')
    if not failure.get('traceback'):
        raise ValueError('exception traceback is required for failure adjudication')
    diagnostics = review.get('evidence', [])
    if not diagnostics:
        raise ValueError('diagnosis requires a separate numerical-state audit artifact')
    for entry in diagnostics:
        _verify_file(entry)
    # This is an explicit reviewed audit, not a loose regex over an error string.
    audit_path = _verify_file(review['numerical_state_audit'])
    if audit_path.resolve() not in {Path(e['path']).resolve() for e in diagnostics}:
        raise ValueError('numerical-state audit must be included in diagnosis evidence')
    audit = read_json(audit_path)
    if (audit.get('run_id') != run['run_id'] or
            audit.get('failure_history_sha256') != digest(failure_path) or
            audit.get('nonfinite_learning_state_confirmed') is not True or
            audit.get('finite_input_and_valid_configuration_confirmed') is not True):
        raise ValueError('audit does not establish numerical learner failure on valid inputs')
    rng = manifest['independent_training_rng_domain']
    identity = {'domain': 'revision-access-41572-independent-training-v1',
                'variant': run['variant'], 'scenario': run['scenario'],
                'replicate_seed': int(run['seed'])}
    if rng.get('identity') != identity or rng.get('domain_sha256') != canonical(identity):
        raise ValueError('failure run lacks its independent training RNG identity')
    if not manifest.get('data_sha256'):
        raise ValueError('failed run lacks source-data hashes')
    return {
        'run_id': run['run_id'], 'scenario': run['scenario'], 'variant': run['variant'],
        'seed': int(run['seed']), 'planned_days': 30, 'planned_steps': 14400,
        'executed_steps': 0, 'failed_steps': 14400, 'vrate': 1., 'cr': 0.,
        'training_completed': False, 'training_failure': True,
        'safety_values_are_conservative_penalties': True,
        'mean_voltage_deviation_pu': None, 'mean_q_mvar_executed_only': None,
        'mean_loss_mw_executed_only': None, 'full_30day_energy_mwh': None,
        'observed_energy_mwh': None, 'trajectory_directory': None,
        'rng_domain_sha256': canonical(identity), 'evaluation_json': str(path),
        'evaluation_sha256': digest(path), 'data_sha256': manifest['data_sha256'],
        'wall_training_seconds': None, 'update_counts': None,
        'failure_diagnosis': review['rationale'],
    }
