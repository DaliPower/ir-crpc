"""Strict clean best/final and conventional evaluation for the separate count plan."""
from __future__ import annotations
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from experiments.run_revision_pilot import file_hash, finite_json, json_write
from experiments.revision_provenance import data_hashes
from experiments.revision_run_plan import canonical_hash
from experiments.revision_pv_count_plan import count_source_manifest, validate_count_plan, count_configuration
from experiments.revision_pv_count_environment import CountVoltageControl
from experiments.fixed_test_protocol import (evaluate_policy_fixed_days,
    evaluate_controller_fixed_days, write_fixed_test_artifacts)


def evaluation_source_manifest():
    result = count_source_manifest()
    for name in ('revision_pv_count_evaluation.py', 'revision_pv_count_queue.py',
                 'revision_pv_count_reporting.py', 'revision_pv_count_pipeline.py',
                 'revision_evaluation_queue.py', 'revision_failure_accounting.py',
                 'revision_statistics.py', 'run_q1_fixed_test_traditional_baselines.py',
                 'traditional_action_limits.py'):
        path = ROOT/'experiments'/name
        result['source_sha256'][path.relative_to(ROOT).as_posix()] = file_hash(path)
    result['scope'] = 'count training plus independent count evaluation/queue/report and reused fixed-trajectory helpers'
    return result


def validate_dates(phase, days):
    if phase == 'formal' and days == list(range(1030,1060)):
        return
    if phase == 'development' and days and len(set(days)) == len(days) and all(isinstance(d,int) and 1000 <= d < 1030 for d in days):
        return
    raise ValueError('count formal requires all test days; development uses validation only')


def checked_output(path):
    path = Path(path).resolve()
    if (ROOT/'exp/revision_access_41572').resolve() not in path.parents:
        raise ValueError('count evaluation output outside evidence tree')
    if path.exists():
        raise FileExistsError('count evaluation output already exists')
    return path


def load_count_policy(run_dir, plan, *, checkpoint='best', cpu=True):
    import torch
    from utilities.util import convert
    from models.model_registry import Model
    from experiments.revision_pv_count_queue import verify_training_artifacts
    run_dir = Path(run_dir).resolve()
    manifest = json.loads((run_dir/'manifest.json').read_text(encoding='utf-8'))
    run = manifest['run']
    if checkpoint not in ('best','final'):
        raise ValueError('unknown checkpoint')
    hashes = verify_training_artifacts(run_dir, run, plan)
    effective = json.loads((run_dir/'effective_configuration.json').read_text(encoding='utf-8'))
    arguments = dict(effective['args'])
    arguments['cuda'] = not cpu and torch.cuda.is_available()
    args = convert(arguments)
    torch.set_num_threads(1)
    target = Model[run['solver']](args) if args.target else None
    model = Model[run['solver']](args,target) if args.target else Model[run['solver']](args)
    payload = torch.load(run_dir/(checkpoint+'_model.pt'),map_location='cpu',weights_only=False)
    model.load_state_dict(payload['model_state_dict'],strict=True)
    model.to(torch.device('cuda' if args.cuda else 'cpu')).eval()
    report = json.loads((run_dir/'training_result.json').read_text(encoding='utf-8'))
    return model,args,dict(manifest['validation_environment']),{
        'run':run,'checkpoint':checkpoint,'checkpoint_sha256':hashes[checkpoint+'_model.pt'],
        'training_manifest_sha256':hashes['manifest.json'],'plan_sha256':manifest['plan_sha256'],
        'data_sha256':manifest['data_sha256'],'count_dataset_sha256':manifest['count_dataset_sha256'],
        'training_input_sha256':hashes,
        'training_resources':{'wall_seconds':report['wall_seconds'],'environment_steps':report['environment_steps'],
            'update_counts':report['update_counts'],'runtime':manifest['runtime'],
            'model_parameters_including_targets':sum(p.numel() for p in model.parameters()),
            'checkpoint_bytes':(run_dir/(checkpoint+'_model.pt')).stat().st_size,
            'agent_count':args.agent_num,'observation_size':args.obs_size,
            'interpretation':'end-to-end training includes validation and environment work; compare matched hardware/protocol'}}


def evaluate(*, plan, output, days, run_dir=None, checkpoint='best', scenario=None,
             method=None, cpu=True, job_id=None):
    from experiments.revision_pv_count_queue import require_registered_request, verify_training_artifacts
    validate_count_plan(plan)
    phase = plan['protocol']['phase']
    days = list(days)
    validate_dates(phase,days)
    if (run_dir is None) == (method is None):
        raise ValueError('choose exactly one learned run or conventional controller')
    output = checked_output(output)
    source = evaluation_source_manifest()
    provenance = None
    if run_dir is not None:
        model,args,config,provenance = load_count_policy(run_dir,plan,checkpoint=checkpoint,cpu=cpu)
        scenario = provenance['run']['scenario']
    else:
        if method not in ('zero','droop','opf') or scenario not in plan['datasets']:
            raise ValueError('unknown traditional method/scenario')
        config = count_configuration(plan,scenario,0,phase='validation',points=480,start_hour=0)
        p = plan['protocol']
        config.update(p.get('reward_by_scenario',{}).get(scenario,p['reward']))
        config.update(action_scale=p['action_scales'][scenario], action_mapping='capacity_adaptive',
                      nighttime_reactive_power=p['nighttime_reactive_power'])
    job = None
    if phase == 'formal':
        if source['source_sha256'] != plan.get('evaluation_source_sha256'):
            raise ValueError('count evaluation source differs from preregistered version')
        job = require_registered_request(plan,job_id,run_id=provenance['run']['run_id'] if provenance else None,
            scenario=scenario,checkpoint=checkpoint if provenance else None,method=method,days=days)
    config.update(episode_limit=480,start_hour=0,start_minute=0,start_day_candidates=days,
                  reset_action=False,add_noise=False)
    before = data_hashes(config['data_path'])
    pool = json.loads(Path(plan['pools'][scenario]['path']).read_text(encoding='utf-8'))
    if before != pool['data_sha256']:
        raise ValueError('count evaluation data differs from registered pool')
    with contextlib.redirect_stdout(io.StringIO()):
        env = CountVoltageControl(config)
    try:
        if len(env.s_max) != plan['protocol']['count_targets'][scenario] or not np.array_equal(env.s_max,np.asarray(pool['s_max_mva'])):
            raise ValueError('count physical ratings differ from dataset')
        started = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            if provenance:
                if env.n_agents != args.agent_num or env.obs_size != args.obs_size:
                    raise ValueError('count policy dimensions differ from reconstructed environment')
                result = evaluate_policy_fixed_days(env=env,behaviour_net=model,args=args,days=days,
                    max_steps=480,start_hour=0,_strict_shape=False)
            else:
                from experiments.run_q1_fixed_test_traditional_baselines import CONTROLLERS
                controller = (lambda current: current._take_action(np.zeros(current.n_agents))) if method == 'zero' else CONTROLLERS[method]
                result = evaluate_controller_fixed_days(env=env,controller=controller,days=days,
                    max_steps=480,start_hour=0,_strict_shape=False)
        if evaluation_source_manifest()['source_sha256'] != source['source_sha256']:
            raise RuntimeError('count evaluation source changed during execution')
        if data_hashes(config['data_path']) != before:
            raise RuntimeError('count evaluation data changed during execution')
        if provenance and verify_training_artifacts(run_dir,provenance['run'],plan) != provenance['training_input_sha256']:
            raise RuntimeError('count policy artifacts changed during evaluation')
        output.mkdir(parents=True)
        artifacts = write_fixed_test_artifacts(result,output/'trajectory','fixed_test')
        metadata = {'phase':phase,'family':'co_located_pv_count','spatial_distribution_changed':False,
            'zero_shot_transfer_claimed':False,'days':days,'points_per_day':480,'start_hour':0,
            'plan_sha256':plan.get('plan_sha256',canonical_hash(plan)),
            'evaluation_registry_sha256':plan.get('evaluation_registry_sha256'),'evaluation_job':job,
            'source':source,'scenario':scenario,'method':method,'checkpoint':checkpoint if provenance else None,
            'provenance':provenance,'data_sha256':before,'count_dataset':plan['datasets'][scenario],
            'environment_configuration':config,'environment_metadata':env.environment_metadata(),
            'stress_case':'clean','stress_seed':41572,'evaluation_night_mode':config['nighttime_reactive_power'],
            'relocation_offset':0,'physical_exit_controller':None,
            'powerflow_failures':getattr(env,'powerflow_failures',[]),'wall_seconds':time.perf_counter()-started,
            'summary':result.summary,'performance_claims_allowed':phase=='formal',
            'artifact_sha256':{k:file_hash(Path(v)) for k,v in artifacts.items()}}
        json_write(output/'evaluation.json',finite_json(metadata))
        return metadata
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--checkpoint',choices=('best','final'),default='best')
    parser.add_argument('--scenario')
    parser.add_argument('--method',choices=('zero','droop','opf'))
    parser.add_argument('--days',type=int,nargs='+')
    parser.add_argument('--job-id')
    parser.add_argument('--cuda',action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    days = args.days or (list(range(1030,1060)) if plan['protocol']['phase']=='formal' else [1000])
    evaluate(plan=plan,output=args.output,days=days,run_dir=args.run_dir,checkpoint=args.checkpoint,
             scenario=args.scenario,method=args.method,cpu=not args.cuda,job_id=args.job_id)


if __name__ == '__main__':
    main()
