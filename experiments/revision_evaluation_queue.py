"""Preregistered, immutable formal evaluation jobs and a bounded process queue.

Register on a candidate plan BEFORE freeze. Evaluation outputs reference the
final plan hash; the registry itself deliberately does not, avoiding a hash cycle.
No worker, incomplete model, or unreviewed exception can silently remove a seed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.revision_run_plan import canonical_hash, validate_frozen_plan, validate_protocol_structure
from experiments.revision_provenance import data_hashes
from experiments.run_revision_pilot import file_hash

RANDOM_CASES = ('voltage_noise_0.001', 'voltage_noise_0.005',
                'power_noise_0.01', 'power_noise_0.05',
                'remote_missing_0.05', 'remote_missing_0.10')
DETERMINISTIC_CASES = ('remote_stale_0', 'remote_stale_1', 'remote_stale_2',
                       'remote_missing_burst5', 'controller_0_exit')
STRESS_VARIANTS = ('reference_B2', 'maddpg_B2')
DAYS = list(range(1030, 1060))
REQUEST_KEYS = ('kind', 'run_id', 'scenario', 'method', 'checkpoint', 'days',
                'points_per_day', 'stress_case', 'stress_seed',
                'nighttime_reactive_power', 'relocation_offset', 'physical_exit_controller')
FAILED_TRAINING = 'not_executable_reviewed_training_failure'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new_json(path, value):
    """Publish a complete JSON once, preserving any existing evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    # Hard linking publishes without replacing an existing file, on Windows too.
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def exogenous_seed(scenario, condition, realization):
    domain = {'domain': 'revision-access-41572-exogenous-evaluation-v1',
              'scenario': scenario, 'condition': condition, 'realization': realization}
    return int.from_bytes(hashlib.sha256(json.dumps(domain, sort_keys=True,
                          separators=(',', ':')).encode()).digest()[:4], 'little')


def build_registry(plan):
    """Exactly 3132 jobs, with one factor changed from each trained baseline."""
    validate_protocol_structure(plan)
    night = plan['protocol']['nighttime_reactive_power']
    if night not in ('enabled', 'disabled'):
        raise ValueError('invalid trained nighttime mode')
    jobs = []

    def append(*, run=None, scenario=None, method=None, checkpoint='best',
               role='stress', condition='clean', stress_case='clean', realization=0,
               realizations=1, night_mode=night, offset=0, physical_exit=None):
        scenario = run['scenario'] if run else scenario
        jobs.append({'job_id': f'ej{len(jobs)+1:05d}',
            'kind': 'policy' if run else 'traditional', 'run_id': run['run_id'] if run else None,
            'variant': run['variant'] if run else None, 'seed': run['seed'] if run else None,
            'scenario': scenario, 'method': method, 'checkpoint': checkpoint if run else None,
            'role': role, 'condition': condition, 'realization': realization,
            'realizations': realizations, 'days': DAYS.copy(), 'points_per_day': 480,
            'stress_case': stress_case,
            'stress_seed': exogenous_seed(scenario, condition, realization) if realizations > 1 else 41572,
            'nighttime_reactive_power': night_mode, 'relocation_offset': offset,
            'physical_exit_controller': physical_exit})

    for run in plan['runs']:
        append(run=run, role='primary_best_clean')
        append(run=run, role='final_clean', checkpoint='final')
        if run['variant'] not in STRESS_VARIANTS:
            continue
        for condition in RANDOM_CASES:
            for realization in range(10):
                append(run=run, condition=condition, stress_case=condition,
                       realization=realization, realizations=10)
        for condition in DETERMINISTIC_CASES:
            append(run=run, condition=condition, stress_case=condition)
        other = 'disabled' if night == 'enabled' else 'enabled'
        append(run=run, condition='night_' + other, night_mode=other)
        for offset in (1, 2, 3):
            append(run=run, condition=f'zone_offset_{offset}', offset=offset)
        append(run=run, condition='physical_exit_0', physical_exit=0)
    for scenario in sorted({r['scenario'] for r in plan['runs']}):
        for method in ('zero', 'droop', 'opf'):
            for mode in ('enabled', 'disabled'):
                append(scenario=scenario, method=method, role='traditional_clean',
                       condition='night_' + mode, night_mode=mode)
    if len(jobs) != 3132:
        raise AssertionError('core registry must contain exactly 3132 jobs')
    return {'schema': 1, 'jobs': jobs, 'planned_jobs': len(jobs),
        'stress_variants_fixed_before_test': list(STRESS_VARIANTS),
        'design': 'separate one-factor conditions; no factorial combinations',
        'baseline_reuse': 'primary_best_clean is the clean/trained-night baseline for every stress comparison',
        'independence_unit': '10 independently trained seeds; average 10 external realizations within each seed first',
        'exogenous_seed_design': 'SHA256 of scenario/condition/realization, shared across trained policies; independent of training streams',
        'training_failure_policy': 'reviewed terminal failures retain the seed once as a safety penalty; no simulated trajectories',
        'test_domain': {'days': DAYS, 'points_per_day': 480, 'start_hour': 0,
                        'pv_scale': 1.5, 'capacity_reference_pv_scale': 1.5}}


def register_evaluation_jobs(candidate):
    if candidate.get('status') == 'frozen' or 'plan_sha256' in candidate:
        raise ValueError('register evaluation jobs before freezing; never rewrite a frozen plan')
    from experiments.revision_evaluation import evaluation_source_manifest
    from experiments.revision_failure_accounting import FAILURE_POLICY
    result = copy.deepcopy(candidate)
    result['protocol'].update(evaluation_stress_cases=['clean', *RANDOM_CASES, *DETERMINISTIC_CASES],
        evaluation_night_modes=['enabled', 'disabled'], evaluation_relocation_offsets=[0, 1, 2, 3],
        evaluation_physical_exit_controllers=[None, 0], training_failure_scoring=copy.deepcopy(FAILURE_POLICY))
    result['evaluation_registry'] = build_registry(result)
    result['evaluation_registry_sha256'] = canonical_hash(result['evaluation_registry'])
    result['evaluation_source_sha256'] = evaluation_source_manifest()['source_sha256']
    return result


def validate_registry(plan, *, verify_plan=True):
    if verify_plan:
        validate_frozen_plan(plan)
    registry = plan.get('evaluation_registry')
    if registry is None or canonical_hash(registry) != plan.get('evaluation_registry_sha256'):
        raise ValueError('missing or changed preregistered evaluation registry')
    # A rehashed, shortened registry must not bypass the predeclared core design.
    if registry != build_registry(plan):
        raise ValueError('evaluation registry differs from the complete preregistered design')
    if 'evaluation_registry_file' in plan:
        entry = plan['evaluation_registry_file']
        if file_hash(Path(entry['path'])) != entry['sha256'] or read_json(entry['path']) != registry:
            raise ValueError('external preregistered registry file changed')
    return {job['job_id']: job for job in registry['jobs']}


def require_registered_request(plan, job_id, **request):
    job = validate_registry(plan).get(job_id)
    if job is None:
        raise ValueError('formal evaluation requires a registered job_id')
    expected = {key: job[key] for key in REQUEST_KEYS}
    if request != expected:
        raise ValueError('evaluation invocation differs from its registered condition')
    return job


def verify_training_artifacts(run_dir, run, plan, *, current_data=None):
    run_dir = Path(run_dir)
    manifest = read_json(run_dir/'manifest.json')
    report = read_json(run_dir/'training_result.json')
    if (manifest.get('run') != run or report.get('run') != run or
        manifest.get('protocol') != plan['protocol'] or manifest.get('plan_sha256') != plan['plan_sha256'] or
        manifest.get('source_sha256') != plan['source']['source_sha256'] or
        report.get('status') != 'completed' or report.get('phase') != 'formal' or
        report.get('environment_steps') != 240000):
        raise ValueError('completed training does not match frozen identity, source or budget')
    config = manifest['validation_environment']
    actual_data = data_hashes(config['data_path']) if current_data is None else current_data
    pool = read_json(plan['pools'][run['scenario']]['path'])
    if (manifest.get('data_sha256') != actual_data or actual_data != pool['data_sha256'] or
        Path(config['data_path']).resolve() != Path(pool['data_directory']).resolve()):
        raise ValueError('training/raw/pool data differ')
    for checkpoint in ('best', 'final'):
        if file_hash(run_dir/(checkpoint + '_model.pt')) != report.get('weight_sha256', {}).get(checkpoint):
            raise ValueError('completed checkpoint hash mismatch')
    return {name: file_hash(run_dir/name) for name in
            ('manifest.json', 'effective_configuration.json', 'training_result.json', 'best_model.pt', 'final_model.pt')}


def preflight_training(plan, training_root, failure_records=()):
    """Every run must be completed or explicitly adjudicated; missing blocks all."""
    from experiments.revision_failure_accounting import validate_failure_record
    validate_registry(plan)
    completed, failures, cached_data = {}, {}, {}
    training_root = Path(training_root).resolve()
    for path in failure_records:
        row = validate_failure_record(path, plan)
        if row['run_id'] in failures:
            raise ValueError('duplicate reviewed failure run')
        record = read_json(path)
        if Path(record['run_directory']).resolve() != training_root/row['run_id']:
            raise ValueError('reviewed failure belongs to another training root')
        failures[row['run_id']] = {'path': str(Path(path).resolve()), 'sha256': file_hash(Path(path)), 'row': row}
    for scenario, entry in plan['pools'].items():
        pool = read_json(entry['path'])
        cached_data[scenario] = data_hashes(pool['data_directory'])
        if cached_data[scenario] != pool['data_sha256']:
            raise ValueError('raw data changed after pool registration')
    for run in plan['runs']:
        if run['run_id'] in failures:
            if failures[run['run_id']]['row']['data_sha256'] != cached_data[run['scenario']]:
                raise ValueError('reviewed failure raw data differ')
            continue
        completed[run['run_id']] = verify_training_artifacts(training_root/run['run_id'], run, plan,
                                                            current_data=cached_data[run['scenario']])
    return {'completed': completed, 'reviewed_failures': failures}


def result_inventory(output):
    output = Path(output)
    return {p.relative_to(output).as_posix(): file_hash(p)
            for p in sorted(output.rglob('*')) if p.is_file()}


def validate_result_metadata(meta, job, plan):
    if (meta.get('evaluation_job') != job or meta.get('evaluation_registry_sha256') != plan['evaluation_registry_sha256'] or
        meta.get('phase') != 'formal' or meta.get('days') != DAYS or meta.get('points_per_day') != 480 or
        meta.get('source', {}).get('source_sha256') != plan['evaluation_source_sha256']):
        raise ValueError('evaluation metadata differs from registered source/job/test domain')
    summary = meta['summary']
    if (summary.get('planned_days') != 30 or summary.get('planned_steps') != 14400 or
        summary.get('metric_denominators', {}).get('vrate') != 14400 or
        summary.get('metric_denominators', {}).get('cr') != 14400 or
        not isinstance(summary.get('vrate'), (int, float)) or not 0 <= summary['vrate'] <= 1 or
        not isinstance(summary.get('cr'), (int, float)) or not 0 <= summary['cr'] <= 1 or
        summary.get('executed_steps', -1) + summary.get('failed_steps', -1) != 14400):
        raise ValueError('evaluation safety denominators are incomplete')
    if job['kind'] == 'policy':
        provenance = meta['provenance']
        if (provenance.get('plan_sha256') != plan['plan_sha256'] or
            provenance.get('run', {}).get('run_id') != job['run_id'] or
            provenance.get('checkpoint') != job['checkpoint']):
            raise ValueError('evaluation used another training run/checkpoint/plan')
        checks = {'stress_case': 'stress_case', 'stress_seed': 'stress_seed',
                  'evaluation_night_mode': 'nighttime_reactive_power',
                  'relocation_offset': 'relocation_offset', 'physical_exit_controller': 'physical_exit_controller'}
        if any(meta.get(key) != job[value] for key, value in checks.items()):
            raise ValueError('executed condition differs from registry')
    elif (meta.get('plan_sha256') != plan['plan_sha256'] or meta.get('method') != job['method'] or
          meta.get('scenario') != job['scenario']):
        raise ValueError('traditional evaluation identity differs')
    if meta['environment_configuration'].get('nighttime_reactive_power') != job['nighttime_reactive_power']:
        raise ValueError('physical nighttime mode differs')
    expected_data = read_json(plan['pools'][job['scenario']]['path'])['data_sha256']
    recorded_data = meta['provenance'].get('data_sha256') if job['kind'] == 'policy' else meta.get('data_sha256')
    if recorded_data != expected_data:
        raise ValueError('evaluation raw-data provenance differs from frozen pool')


def verify_completed_attempt(attempt, job, plan, input_hashes=None):
    attempt = checked_queue_path(attempt)
    receipt = read_json(attempt/'completed.json')
    if (receipt.get('status') != 'completed' or receipt.get('job') != job or
        receipt.get('plan_sha256') != plan['plan_sha256'] or
        receipt.get('evaluation_registry_sha256') != plan['evaluation_registry_sha256'] or
        receipt.get('evaluation_source_sha256') != plan['evaluation_source_sha256'] or
        receipt.get('artifacts') != result_inventory(attempt/'result') or
        (input_hashes is not None and receipt.get('training_input_sha256') != input_hashes)):
        raise ValueError('completed evaluation receipt/artifact/input hash mismatch')
    meta = read_json(attempt/'result/evaluation.json')
    validate_result_metadata(meta, job, plan)
    if job['kind'] == 'policy' and input_hashes is not None:
        provenance = meta['provenance']
        if (provenance['checkpoint_sha256'] != input_hashes[job['checkpoint'] + '_model.pt'] or
            provenance['training_manifest_sha256'] != input_hashes['manifest.json']):
            raise ValueError('evaluation checkpoint/manifest provenance differs')
    return {'job_id': job['job_id'], 'status': 'completed', 'attempt': str(attempt.resolve()),
            'receipt_sha256': file_hash(attempt/'completed.json'),
            'evaluation_json': str((attempt/'result/evaluation.json').resolve()),
            'evaluation_sha256': file_hash(attempt/'result/evaluation.json')}


def execute_job(plan_path, training_root, job_id, attempt, *, cpu=True):
    """Worker entry point: one fresh process and one immutable output directory."""
    from experiments.revision_evaluation import evaluate_run, evaluate_traditional, evaluation_source_manifest
    plan = read_json(plan_path)
    job = validate_registry(plan)[job_id]
    attempt = checked_queue_path(attempt)
    if (attempt/'completed.json').exists() or (attempt/'failed.json').exists() or (attempt/'result').exists():
        raise FileExistsError('worker attempt already contains results; create a fresh attempt')
    attempt.mkdir(parents=True, exist_ok=True)
    input_hashes = None
    try:
        if evaluation_source_manifest()['source_sha256'] != plan['evaluation_source_sha256']:
            raise ValueError('evaluation source changed after protocol freeze')
        if job['kind'] == 'policy':
            run = next(run for run in plan['runs'] if run['run_id'] == job['run_id'])
            run_dir = Path(training_root)/job['run_id']
            input_hashes = verify_training_artifacts(run_dir, run, plan)
            evaluate_run(run_dir=run_dir, output=attempt/'result', phase='formal', days=job['days'],
                checkpoint=job['checkpoint'], stress_case=job['stress_case'], stress_seed=job['stress_seed'],
                nighttime_reactive_power=job['nighttime_reactive_power'], relocation_offset=job['relocation_offset'],
                physical_exit_controller=job['physical_exit_controller'], plan=plan, cpu=cpu, job_id=job_id)
            if verify_training_artifacts(run_dir, run, plan) != input_hashes:
                raise RuntimeError('training inputs changed during evaluation')
        else:
            evaluate_traditional(scenario=job['scenario'], output=attempt/'result', days=job['days'],
                phase='formal', method=job['method'], nighttime_reactive_power=job['nighttime_reactive_power'],
                plan=plan, job_id=job_id)
        validate_result_metadata(read_json(attempt/'result/evaluation.json'), job, plan)
        write_new_json(attempt/'completed.json', {'status': 'completed', 'job': job,
            'plan_sha256': plan['plan_sha256'], 'evaluation_registry_sha256': plan['evaluation_registry_sha256'],
            'evaluation_source_sha256': plan['evaluation_source_sha256'],
            'training_input_sha256': input_hashes, 'artifacts': result_inventory(attempt/'result')})
        return verify_completed_attempt(attempt, job, plan, input_hashes)
    except Exception as exc:
        write_new_json(attempt/'failed.json', {'status': 'failed', 'job_id': job_id,
            'plan_sha256': plan['plan_sha256'], 'error_type': type(exc).__name__,
            'message': str(exc), 'traceback': traceback.format_exc(), 'partial_artifacts': result_inventory(attempt/'result')})
        raise


def checked_queue_path(output):
    output = Path(output).resolve()
    evidence = (ROOT/'exp/revision_access_41572').resolve()
    if evidence not in output.parents:
        raise ValueError('queue output must be a child of the revision evidence tree')
    return output


@contextlib.contextmanager
def exclusive_queue_lock(output):
    """OS lock is released on crash; the persistent lock file is not evidence."""
    with (Path(output)/'.queue.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def dispatch_one(plan_path, training_root, output, job, plan, input_hashes, *, resume, retry_failed, cpu):
    directory = Path(output)/'jobs'/job['job_id']
    attempts = sorted(directory.glob('attempt*'))
    completed = [p for p in attempts if (p/'completed.json').exists()]
    if len(completed) > 1:
        raise ValueError('multiple completed attempts require audit; cannot choose a favourable result')
    if completed:
        if not resume:
            raise FileExistsError('completed job exists')
        return verify_completed_attempt(completed[0], job, plan, input_hashes)
    if attempts and not retry_failed:
        return {'job_id': job['job_id'], 'status': 'unresolved_attempt',
                'attempts': [str(p.resolve()) for p in attempts],
                'reason': 'explicit --retry-failed is required; old evidence is retained'}
    number = max([int(p.name.removeprefix('attempt')) for p in attempts], default=0) + 1
    attempt = directory/f'attempt{number:04d}'
    attempt.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--plan', str(plan_path),
               '--training-root', str(training_root), '--job-id', job['job_id'], '--attempt', str(attempt)]
    if not cpu:
        command.append('--cuda')
    write_new_json(attempt/'launch.json', {'command': command, 'job': job, 'plan_sha256': plan['plan_sha256']})
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    started = time.perf_counter()
    with (attempt/'worker.log').open('x', encoding='utf-8') as log:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    write_new_json(attempt/'exit.json', {'exit_code': process.returncode, 'wall_seconds': time.perf_counter()-started})
    if process.returncode == 0:
        return verify_completed_attempt(attempt, job, plan, input_hashes)
    return {'job_id': job['job_id'], 'status': 'failed', 'attempt': str(attempt.resolve()), 'exit_code': process.returncode}


def dispatch(plan_path, training_root, output, *, workers=2, resume=False, retry_failed=False,
             cpu=True, failure_records=(), job_ids=None):
    from experiments.revision_evaluation import evaluation_source_manifest
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 12:
        raise ValueError('workers must be an integer in 1..12')
    if retry_failed and not resume:
        raise ValueError('retry-failed requires resume')
    plan_path, training_root = Path(plan_path).resolve(), Path(training_root).resolve()
    plan = read_json(plan_path)
    jobs = validate_registry(plan)
    if evaluation_source_manifest()['source_sha256'] != plan['evaluation_source_sha256']:
        raise ValueError('evaluation source changed after freeze')
    preflight = preflight_training(plan, training_root, failure_records)
    selected = list(jobs) if job_ids is None else list(job_ids)
    if not selected or len(set(selected)) != len(selected) or any(key not in jobs for key in selected):
        raise ValueError('job subset must contain unique registered IDs')
    output = checked_queue_path(output)
    if output.exists() and not resume:
        raise FileExistsError('queue output exists; use resume to validate it')
    output.mkdir(parents=True, exist_ok=resume)
    with exclusive_queue_lock(output):
        identity = {'plan_sha256': plan['plan_sha256'], 'evaluation_registry_sha256': plan['evaluation_registry_sha256'],
            'evaluation_source_sha256': plan['evaluation_source_sha256'], 'training_root': str(training_root),
            'training_inputs': preflight, 'planned_jobs': len(jobs)}
        identity_path = output/'queue_identity.json'
        if identity_path.exists():
            if read_json(identity_path) != identity:
                raise ValueError('queue inputs changed; cannot attach a different experiment to existing evidence')
        else:
            write_new_json(identity_path, identity)
        invocation = output/'invocations'/uuid.uuid4().hex
        write_new_json(invocation/'request.json', {'selected_jobs': selected, 'workers': workers,
            'resume': resume, 'retry_failed': retry_failed, 'cpu': cpu, 'plan': str(plan_path)})
        records = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            for key in selected:
                job = jobs[key]
                failure = preflight['reviewed_failures'].get(job['run_id'])
                if failure:
                    records.append({'job_id': key, 'status': FAILED_TRAINING, 'failure_record': failure['path'],
                                    'failure_record_sha256': failure['sha256'], 'no_trajectory_executed': True})
                else:
                    future = pool.submit(dispatch_one, plan_path, training_root, output, job, plan,
                        preflight['completed'].get(job['run_id']), resume=resume, retry_failed=retry_failed, cpu=cpu)
                    pending[future] = key
            for future in as_completed(pending):
                try:
                    record = future.result()
                except Exception as exc:
                    record = {'job_id': pending[future], 'status': 'failed', 'error_type': type(exc).__name__,
                              'message': str(exc), 'traceback': traceback.format_exc()}
                records.append(record)
                write_new_json(invocation/(record['job_id']+'.json'), record)
                print(json.dumps(record), flush=True)
        result = {'planned_registry_jobs': len(jobs), 'selected_jobs': len(selected),
                  'status': 'completed' if all(r['status'] in ('completed', FAILED_TRAINING) for r in records) else 'unresolved',
                  'full_registry_requested': len(selected) == len(jobs),
                  'records': sorted(records, key=lambda r: r['job_id'])}
        write_new_json(invocation/'result.json', result)
        return result


def collect_verified_results(plan, output):
    """Collect the entire registry, never glob only successful evaluations."""
    from experiments.revision_failure_accounting import validate_failure_record
    from experiments.revision_evaluation import evaluation_source_manifest
    jobs = validate_registry(plan)
    if evaluation_source_manifest()['source_sha256'] != plan['evaluation_source_sha256']:
        raise ValueError('evaluation/aggregation source changed after freeze')
    output = Path(output)
    identity = read_json(output/'queue_identity.json')
    if (identity['plan_sha256'] != plan['plan_sha256'] or
        identity['evaluation_registry_sha256'] != plan['evaluation_registry_sha256'] or
        identity['evaluation_source_sha256'] != plan['evaluation_source_sha256']):
        raise ValueError('queue identity differs from frozen plan')
    current = preflight_training(plan, identity['training_root'],
                                [f['path'] for f in identity['training_inputs']['reviewed_failures'].values()])
    if current != identity['training_inputs']:
        raise ValueError('training inputs changed after queue execution')
    rows = []
    for key, job in jobs.items():
        failure = current['reviewed_failures'].get(job['run_id'])
        if failure:
            row = validate_failure_record(failure['path'], plan)
            rows.append({'job': job, 'status': FAILED_TRAINING, 'failure': row,
                         'failure_record': failure['path'], 'failure_record_sha256': failure['sha256']})
            continue
        attempts = [p for p in (output/'jobs'/key).glob('attempt*') if (p/'completed.json').exists()]
        if len(attempts) != 1:
            raise ValueError('each executable registered job must complete exactly once: '+key)
        record = verify_completed_attempt(attempts[0], job, plan, current['completed'].get(job['run_id']))
        rows.append({'job': job, 'status': 'completed', 'metadata': read_json(record['evaluation_json']), **record})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    register = commands.add_parser('register', help='write a new candidate plan; never starts evaluation')
    register.add_argument('--plan', type=Path, required=True)
    register.add_argument('--output', type=Path, required=True)
    register.add_argument('--registry-output', type=Path)
    for name in ('dispatch', 'worker'):
        sub = commands.add_parser(name)
        sub.add_argument('--plan', type=Path, required=True)
        sub.add_argument('--training-root', type=Path, required=True)
        sub.add_argument('--cuda', action='store_true')
        if name == 'worker':
            sub.add_argument('--job-id', required=True)
            sub.add_argument('--attempt', type=Path, required=True)
        else:
            sub.add_argument('--output', type=Path, required=True)
            sub.add_argument('--workers', type=int, default=2)
            sub.add_argument('--resume', action='store_true')
            sub.add_argument('--retry-failed', action='store_true')
            sub.add_argument('--failure-record', type=Path, action='append', default=[])
            sub.add_argument('--job-id', action='append')
    args = parser.parse_args(argv)
    if args.command == 'register':
        result = register_evaluation_jobs(read_json(args.plan))
        if args.registry_output:
            write_new_json(args.registry_output, result['evaluation_registry'])
            result['evaluation_registry_file'] = {'path': str(args.registry_output.resolve()), 'sha256': file_hash(args.registry_output)}
        write_new_json(args.output, result)
    elif args.command == 'worker':
        execute_job(args.plan, args.training_root, args.job_id, args.attempt, cpu=not args.cuda)
    else:
        result = dispatch(args.plan, args.training_root, args.output, workers=args.workers,
            resume=args.resume, retry_failed=args.retry_failed, cpu=not args.cuda,
            failure_records=args.failure_record, job_ids=args.job_id)
        return 0 if result['status'] == 'completed' else 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
