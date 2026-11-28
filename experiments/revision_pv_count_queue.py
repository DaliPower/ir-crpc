"""Independent count registry: 80 learned best/final jobs plus six conventional jobs."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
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
    sys.path.insert(0,str(ROOT))

from experiments.revision_pv_count_plan import (validate_count_plan, validate_count_structure,
    count_source_manifest)
from experiments.revision_provenance import data_hashes
from experiments.revision_run_plan import canonical_hash
from experiments.run_revision_pilot import file_hash
from experiments.revision_failure_accounting import FAILURE_POLICY, validate_failure_record
# These helpers validate receipts/metadata/files without assuming a 160-run matrix.
# We deliberately do not call the core registry, dispatcher, or plan validator.
from experiments.revision_evaluation_queue import (read_json, write_new_json, result_inventory,
    checked_queue_path, exclusive_queue_lock, validate_result_metadata, verify_completed_attempt,
    FAILED_TRAINING)

DAYS = list(range(1030,1060))


def build_registry(plan):
    validate_count_structure(plan)
    if plan['protocol']['phase'] != 'formal':
        raise ValueError('count final-test registry is formal only')
    jobs = []
    def append(run=None, scenario=None, method=None, checkpoint=None):
        jobs.append({'job_id':f'cj{len(jobs)+1:04d}', 'kind':'policy' if run else 'traditional',
            'run_id':run['run_id'] if run else None,'variant':run['variant'] if run else None,
            'seed':run['seed'] if run else None,'scenario':run['scenario'] if run else scenario,
            'method':method,'checkpoint':checkpoint,'role':('primary_best_clean' if checkpoint=='best' else 'final_clean') if run else 'traditional_clean',
            'condition':'clean','days':DAYS.copy(),'points_per_day':480,
            'stress_case':'clean','stress_seed':41572,
            'nighttime_reactive_power':plan['protocol']['nighttime_reactive_power'],
            'relocation_offset':0,'physical_exit_controller':None})
    for run in plan['runs']:
        for checkpoint in ('best','final'):
            append(run=run,checkpoint=checkpoint)
    for scenario in sorted(plan['datasets']):
        for method in ('zero','droop','opf'):
            append(scenario=scenario,method=method)
    if len(jobs) != 86:
        raise AssertionError('count matrix must retain 80 learned and six conventional jobs')
    return {'schema':1,'family':'co_located_pv_count','planned_jobs':86,'jobs':jobs,
        'spatial_distribution_changed':False,'zero_shot_transfer_claimed':False,
        'traditional_repeats':1,'traditional_inference':'deterministic reference values; no invented training seeds',
        'test_domain':{'days':DAYS,'points_per_day':480,'start_hour':0,'pv_scale':1.5},
        'primary_comparison':'reference versus predeclared MADDPG, best checkpoints, Holm across two networks',
        'final_checkpoint_role':'separate descriptive stability endpoint; never choose between best/final on test results'}


def register_evaluation_jobs(candidate):
    from experiments.revision_pv_count_evaluation import evaluation_source_manifest
    if candidate.get('status') == 'frozen' or 'plan_sha256' in candidate:
        raise ValueError('register count jobs before freeze')
    result = copy.deepcopy(candidate)
    result['protocol']['training_failure_scoring'] = copy.deepcopy(FAILURE_POLICY)
    result['evaluation_registry'] = build_registry(result)
    result['evaluation_registry_sha256'] = canonical_hash(result['evaluation_registry'])
    result['evaluation_source_sha256'] = evaluation_source_manifest()['source_sha256']
    return result


def validate_registry(plan, *, verify_plan=True):
    if verify_plan:
        validate_count_plan(plan)
        validate_resume_gate(plan['count_development_gate']['checkpoint_check'])
    registry = plan.get('evaluation_registry')
    if (registry is None or canonical_hash(registry) != plan.get('evaluation_registry_sha256')
            or registry != build_registry(plan)
            or plan['protocol'].get('training_failure_scoring') != FAILURE_POLICY):
        raise ValueError('count registry or predeclared failure policy differs')
    return {job['job_id']:job for job in registry['jobs']}


def validate_resume_gate(entry):
    if file_hash(Path(entry['path'])) != entry['sha256']:
        raise ValueError('count checkpoint audit file changed')
    report=read_json(entry['path'])
    expected={f'count_reference_B2__{scenario}__seed1901' for scenario in ('case33_3min_final','case141_3min_final')}
    if (report.get('status')!='passed' or report.get('phase')!='development'
            or report.get('source',{}).get('source_sha256')!=count_source_manifest()['source_sha256']
            or {r['run_id'] for r in report['records']}!=expected):
        raise ValueError('count checkpoint audit does not match current implementation')
    for row in report['records']:
        if (row.get('all_checkpoint_fields_semantically_identical') is not True
                or row.get('next_scenario_identical') is not True
                or file_hash(Path(row['checkpoint_path']))!=row['checkpoint_sha256']
                or file_hash(Path(row['roundtrip_path']))!=row['roundtrip_sha256']):
            raise ValueError('count checkpoint restore evidence changed or failed')


def require_registered_request(plan, job_id, **request):
    job = validate_registry(plan).get(job_id)
    if job is None or {k:job[k] for k in ('run_id','scenario','checkpoint','method','days')} != request:
        raise ValueError('count evaluation must match a registered job')
    return job


def verify_training_artifacts(run_dir, run, plan, *, current_data=None):
    run_dir = Path(run_dir)
    manifest,report,effective = [read_json(run_dir/name) for name in
        ('manifest.json','training_result.json','effective_configuration.json')]
    expected_source = plan['source']['source_sha256'] if plan['protocol']['phase']=='formal' else count_source_manifest()['source_sha256']
    if (run not in plan['runs'] or manifest.get('run') != run or report.get('run') != run
            or manifest.get('protocol') != plan['protocol']
            or manifest.get('plan_sha256') != plan.get('plan_sha256',canonical_hash(plan))
            or manifest.get('source_sha256') != expected_source
            or report.get('status') != 'completed' or report.get('phase') != plan['protocol']['phase']
            or report.get('environment_steps') != plan['protocol']['training_steps']):
        raise ValueError('count training identity/source/phase/budget differs')
    config = manifest['validation_environment']
    dataset = read_json(plan['datasets'][run['scenario']]['path'])
    actual_data = data_hashes(config['data_path']) if current_data is None else current_data
    if (manifest.get('count_dataset_sha256') != plan['datasets'][run['scenario']]['sha256']
            or manifest.get('data_sha256') != actual_data or actual_data != dataset['data_sha256']
            or Path(config['data_path']).resolve() != Path(dataset['data_directory']).resolve()
            or config.get('inverter_s_max_mva') != dataset['s_max_mva']
            or config.get('pv_count_parent_ids') != [m['original_agent_id'] for m in dataset['mapping']]
            or config.get('pv_count_original_agent_count') != dataset['original_agent_count']
            or effective['args']['agent_num'] != dataset['agent_count']):
        raise ValueError('count training data/rating/mapping/shape differs')
    p = plan['protocol']
    expected = dict(p.get('reward_by_scenario',{}).get(run['scenario'],p['reward']),
        action_scale=p['action_scales'][run['scenario']],action_mapping=run['mapping'],
        nighttime_reactive_power=p['nighttime_reactive_power'],pv_scale=1.5,
        statistics_end_day_exclusive=999,observation_timing='current_pre_control',
        episode_limit=480,start_hour=0,reset_action=False,add_noise=False)
    expected.update(count_q_normalization=p['count_q_normalization'],reference_agent_count=dataset['original_agent_count'])
    if any(config.get(k) != v for k,v in expected.items()):
        raise ValueError('recorded count evaluation settings differ from protocol')
    for checkpoint in ('best','final'):
        if file_hash(run_dir/(checkpoint+'_model.pt')) != report.get('weight_sha256',{}).get(checkpoint):
            raise ValueError('count trained checkpoint hash differs')
    return {name:file_hash(run_dir/name) for name in ('manifest.json','effective_configuration.json',
        'training_result.json','best_model.pt','final_model.pt')}


def preflight_training(plan, training_root, failure_records=()):
    validate_registry(plan)
    training_root = Path(training_root).resolve()
    failures,completed = {},{}
    for path in failure_records:
        row = validate_failure_record(path,plan)
        raw = read_json(path)
        if row['run_id'] in failures or Path(raw['run_directory']).resolve() != training_root/row['run_id']:
            raise ValueError('duplicate or foreign count failure record')
        failures[row['run_id']] = {'path':str(Path(path).resolve()),'sha256':file_hash(Path(path)),'row':row}
    cached = {s:data_hashes(read_json(e['path'])['data_directory']) for s,e in plan['pools'].items()}
    for run in plan['runs']:
        scenario = run['scenario']
        dataset = read_json(plan['datasets'][scenario]['path'])
        if cached[scenario] != dataset['data_sha256']:
            raise ValueError('current count data differ from frozen inputs')
        if run['run_id'] in failures:
            failure = failures[run['run_id']]
            manifest = read_json(training_root/run['run_id']/'manifest.json')
            if failure['row']['data_sha256'] != cached[scenario] or manifest.get('count_dataset_sha256') != plan['datasets'][scenario]['sha256']:
                raise ValueError('failed count run used different dataset')
        else:
            completed[run['run_id']] = verify_training_artifacts(training_root/run['run_id'],run,plan,current_data=cached[scenario])
    return {'completed':completed,'reviewed_failures':failures}


def execute_job(plan_path,training_root,job_id,attempt,*,cpu=True):
    from experiments.revision_pv_count_evaluation import evaluate,evaluation_source_manifest
    plan = read_json(plan_path)
    job = validate_registry(plan)[job_id]
    attempt = checked_queue_path(attempt)
    if any((attempt/name).exists() for name in ('completed.json','failed.json','result')):
        raise FileExistsError('count attempt contains previous results')
    attempt.mkdir(parents=True,exist_ok=True)
    hashes = None
    try:
        if evaluation_source_manifest()['source_sha256'] != plan['evaluation_source_sha256']:
            raise ValueError('count evaluation source changed after freeze')
        run_dir = Path(training_root)/job['run_id'] if job['run_id'] else None
        if run_dir:
            run = next(r for r in plan['runs'] if r['run_id']==job['run_id'])
            hashes = verify_training_artifacts(run_dir,run,plan)
        evaluate(plan=plan,output=attempt/'result',days=job['days'],run_dir=run_dir,
            checkpoint=job['checkpoint'],scenario=job['scenario'],method=job['method'],cpu=cpu,job_id=job_id)
        validate_result_metadata(read_json(attempt/'result/evaluation.json'),job,plan)
        if run_dir and verify_training_artifacts(run_dir,run,plan) != hashes:
            raise RuntimeError('count checkpoint artifacts changed during job')
        write_new_json(attempt/'completed.json',{'status':'completed','job':job,
            'plan_sha256':plan['plan_sha256'],'evaluation_registry_sha256':plan['evaluation_registry_sha256'],
            'evaluation_source_sha256':plan['evaluation_source_sha256'],'training_input_sha256':hashes,
            'artifacts':result_inventory(attempt/'result')})
        return verify_completed_attempt(attempt,job,plan,hashes)
    except Exception as exc:
        write_new_json(attempt/'failed.json',{'status':'failed','job_id':job_id,'plan_sha256':plan['plan_sha256'],
            'error_type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),
            'partial_artifacts':result_inventory(attempt/'result')})
        raise


def dispatch_one(plan_path,training_root,output,job,plan,hashes,*,resume,retry_failed,cpu):
    directory = Path(output)/'jobs'/job['job_id']
    attempts = sorted(directory.glob('attempt*'))
    completed = [p for p in attempts if (p/'completed.json').exists()]
    if len(completed)>1:
        raise ValueError('multiple successful count attempts require audit')
    if completed:
        if not resume:
            raise FileExistsError('count job already completed')
        return verify_completed_attempt(completed[0],job,plan,hashes)
    if attempts and not retry_failed:
        return {'job_id':job['job_id'],'status':'unresolved_attempt','attempts':[str(p) for p in attempts]}
    number = max([int(p.name.removeprefix('attempt')) for p in attempts],default=0)+1
    attempt = directory/f'attempt{number:04d}'
    attempt.mkdir(parents=True,exist_ok=False)
    command = [sys.executable,'-u',str(Path(__file__).resolve()),'worker','--plan',str(plan_path),
        '--training-root',str(training_root),'--job-id',job['job_id'],'--attempt',str(attempt)]
    if not cpu:
        command.append('--cuda')
    write_new_json(attempt/'launch.json',{'command':command,'job':job,'plan_sha256':plan['plan_sha256']})
    started = time.perf_counter()
    with (attempt/'worker.log').open('x',encoding='utf-8') as log:
        process = subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    write_new_json(attempt/'exit.json',{'exit_code':process.returncode,'wall_seconds':time.perf_counter()-started})
    if process.returncode==0:
        return verify_completed_attempt(attempt,job,plan,hashes)
    return {'job_id':job['job_id'],'status':'failed','attempt':str(attempt),'exit_code':process.returncode}


def dispatch(plan_path,training_root,output,*,workers=1,resume=False,retry_failed=False,cpu=True,failure_records=(),job_ids=None):
    from experiments.revision_pv_count_evaluation import evaluation_source_manifest
    if isinstance(workers,bool) or not isinstance(workers,int) or not 1<=workers<=4:
        raise ValueError('count workers must be in 1..4')
    if retry_failed and not resume:
        raise ValueError('retry failed requires resume')
    plan_path,training_root = Path(plan_path).resolve(),Path(training_root).resolve()
    plan = read_json(plan_path)
    jobs = validate_registry(plan)
    if evaluation_source_manifest()['source_sha256'] != plan['evaluation_source_sha256']:
        raise ValueError('count evaluation source differs from freeze')
    inputs = preflight_training(plan,training_root,failure_records)
    selected = list(jobs) if job_ids is None else list(job_ids)
    if not selected or len(set(selected))!=len(selected) or any(k not in jobs for k in selected):
        raise ValueError('count job subset is invalid')
    output = checked_queue_path(output)
    if output.exists() and not resume:
        raise FileExistsError('count queue exists; explicit resume required')
    output.mkdir(parents=True,exist_ok=resume)
    with exclusive_queue_lock(output):
        identity = {'plan_sha256':plan['plan_sha256'],'evaluation_registry_sha256':plan['evaluation_registry_sha256'],
            'evaluation_source_sha256':plan['evaluation_source_sha256'],'training_root':str(training_root),
            'training_inputs':inputs,'planned_jobs':len(jobs)}
        if (output/'queue_identity.json').exists():
            if read_json(output/'queue_identity.json') != identity:
                raise ValueError('count queue identity/inputs changed')
        else:
            write_new_json(output/'queue_identity.json',identity)
        invocation = output/'invocations'/uuid.uuid4().hex
        write_new_json(invocation/'request.json',{'selected_jobs':selected,'workers':workers,'resume':resume,'retry_failed':retry_failed})
        rows = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {}
            for key in selected:
                job = jobs[key]
                failure = inputs['reviewed_failures'].get(job['run_id'])
                if failure:
                    row = {'job_id':key,'status':FAILED_TRAINING,'failure_record':failure['path'],
                        'failure_record_sha256':failure['sha256'],'no_trajectory_executed':True}
                    rows.append(row)
                    write_new_json(invocation/(key+'.json'),row)
                else:
                    pending[pool.submit(dispatch_one,plan_path,training_root,output,job,plan,
                        inputs['completed'].get(job['run_id']),resume=resume,retry_failed=retry_failed,cpu=cpu)] = key
            for future in as_completed(pending):
                try:
                    row = future.result()
                except Exception as exc:
                    row = {'job_id':pending[future],'status':'failed','message':str(exc),'traceback':traceback.format_exc()}
                rows.append(row)
                write_new_json(invocation/(row['job_id']+'.json'),row)
                print(json.dumps(row),flush=True)
        result = {'status':'completed' if all(r['status'] in ('completed',FAILED_TRAINING) for r in rows) else 'unresolved',
            'planned_registry_jobs':86,'selected_jobs':len(selected),'full_registry_requested':len(selected)==86,'records':rows}
        write_new_json(invocation/'result.json',result)
        return result


def collect_verified_results(plan,output):
    from experiments.revision_pv_count_evaluation import evaluation_source_manifest
    jobs = validate_registry(plan)
    if evaluation_source_manifest()['source_sha256'] != plan['evaluation_source_sha256']:
        raise ValueError('count report implementation differs from frozen evaluation scope')
    output = Path(output)
    identity = read_json(output/'queue_identity.json')
    for key in ('plan_sha256','evaluation_registry_sha256','evaluation_source_sha256'):
        if identity[key] != plan[key]:
            raise ValueError('count queue identity differs from plan')
    current = preflight_training(plan,identity['training_root'],[f['path'] for f in identity['training_inputs']['reviewed_failures'].values()])
    if current != identity['training_inputs']:
        raise ValueError('count training evidence changed after evaluation')
    rows = []
    for key,job in jobs.items():
        failure = current['reviewed_failures'].get(job['run_id'])
        if failure:
            rows.append({'job':job,'status':FAILED_TRAINING,'failure':validate_failure_record(failure['path'],plan),
                'failure_record':failure['path'],'failure_record_sha256':failure['sha256']})
            continue
        attempts = [p for p in (output/'jobs'/key).glob('attempt*') if (p/'completed.json').exists()]
        if len(attempts)!=1:
            raise ValueError('every executable count job must have exactly one completion: '+key)
        record = verify_completed_attempt(attempts[0],job,plan,current['completed'].get(job['run_id']))
        rows.append({'job':job,'status':'completed','metadata':read_json(record['evaluation_json']),**record})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    for name in ('dispatch','worker'):
        sub = commands.add_parser(name)
        sub.add_argument('--plan',type=Path,required=True)
        sub.add_argument('--training-root',type=Path,required=True)
        sub.add_argument('--cuda',action='store_true')
        if name=='worker':
            sub.add_argument('--job-id',required=True)
            sub.add_argument('--attempt',type=Path,required=True)
        else:
            sub.add_argument('--output',type=Path,required=True)
            sub.add_argument('--workers',type=int,default=1)
            sub.add_argument('--resume',action='store_true')
            sub.add_argument('--retry-failed',action='store_true')
            sub.add_argument('--failure-record',type=Path,action='append',default=[])
            sub.add_argument('--job-id',action='append')
    args = parser.parse_args()
    if args.command=='worker':
        execute_job(args.plan,args.training_root,args.job_id,args.attempt,cpu=not args.cuda)
        return 0
    result = dispatch(args.plan,args.training_root,args.output,workers=args.workers,resume=args.resume,
        retry_failed=args.retry_failed,cpu=not args.cuda,failure_records=args.failure_record,job_ids=args.job_id)
    return 0 if result['status']=='completed' else 1


if __name__=='__main__':
    raise SystemExit(main())
