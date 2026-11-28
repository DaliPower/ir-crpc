"""Prepare/freeze the separate count protocol and dispatch bounded sequential training."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import math
import json
import traceback
from pathlib import Path
import os
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from experiments.run_revision_pilot import file_hash
from experiments.revision_pv_count_plan import (build_count_plan,freeze_count_plan,
    validate_count_assets,validate_count_plan,validate_count_gate)
from experiments.revision_pv_count_queue import (register_evaluation_jobs,validate_registry,
    read_json,write_new_json,verify_training_artifacts,checked_queue_path,exclusive_queue_lock)
from experiments.revision_pv_count_queue import validate_resume_gate
from experiments.revision_failure_accounting import validate_failure_record


def entry(path):
    path = Path(path).resolve()
    return {'path':str(path),'sha256':file_hash(path)}


def prepare(base_plan,export_index,output):
    candidate = build_count_plan(base_plan,export_index,phase='formal')
    validate_count_assets(candidate)
    candidate = register_evaluation_jobs(candidate)
    write_new_json(output,candidate)
    return candidate


def freeze(candidate_path,physical_check,development_root,checkpoint_check,output):
    from experiments.revision_pv_count_evaluation import evaluation_source_manifest
    candidate = read_json(candidate_path)
    validate_registry(candidate,verify_plan=False)
    if candidate['evaluation_source_sha256'] != evaluation_source_manifest()['source_sha256']:
        raise ValueError('count evaluation code changed; prepare a fresh candidate before freeze')
    gate = {'physical_model_check':entry(physical_check),'checkpoint_check':entry(checkpoint_check),'development_runs':[
        entry(Path(development_root)/f'count_reference_B2__{scenario}__seed1901'/'training_result.json')
        for scenario in candidate['datasets']]}
    validate_count_gate(gate,candidate)
    validate_resume_gate(gate['checkpoint_check'])
    plan = freeze_count_plan(candidate,gate)
    validate_registry(plan)
    write_new_json(output,plan)
    return plan


def _train_one(run,plan_path,training_root,plan,invocation,*,resume,cpu,available):
    directory=training_root/run['run_id']
    if directory.exists() and not resume:
        raise FileExistsError('partial count run requires explicit resume: '+run['run_id'])
    command=[sys.executable,'-u',str(ROOT/'experiments/run_revision_pv_count_training.py'),
        '--plan',str(plan_path),'--run-id',run['run_id'],'--output',str(directory)]
    if directory.exists():
        command.append('--resume')
    if not cpu:
        command.append('--cuda')
    write_new_json(invocation/(run['run_id']+'_launch.json'),{'command':command,'available_gib':available})
    with (invocation/(run['run_id']+'.log')).open('x',encoding='utf-8') as log:
        process=subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
            env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    row={'run_id':run['run_id'],'exit_code':process.returncode,
        'status':'completed' if process.returncode==0 else 'unresolved_training_exception'}
    if process.returncode==0:
        verify_training_artifacts(directory,run,plan)
    return row


def train(plan_path,training_root,*,max_runs=1,workers=1,resume=False,cpu=True,
          min_free_gib=10.,memory_reserve_gib=8.,failure_records=()):
    import psutil
    from experiments.revision_pv_count_evaluation import evaluation_source_manifest
    plan_path=Path(plan_path).resolve()
    plan=read_json(plan_path)
    validate_count_plan(plan)
    validate_registry(plan)
    if plan['protocol']['phase']!='formal':
        raise ValueError('bounded count training queue is formal only; use the runner for development')
    if plan['evaluation_source_sha256']!=evaluation_source_manifest()['source_sha256']:
        raise ValueError('count evaluation registration changed before training')
    if (isinstance(max_runs,bool) or not isinstance(max_runs,int) or not 1<=max_runs<=40
            or isinstance(workers,bool) or not isinstance(workers,int) or not 1<=workers<=4
            or any(not math.isfinite(v) or v<0 for v in (min_free_gib,memory_reserve_gib))):
        raise ValueError('invalid bounded training resource limit')
    ids=[r['run_id'] for r in plan['runs']]
    if len(ids)!=40 or len(set(ids))!=40:
        raise ValueError('count training requires exactly 40 unique run IDs')
    training_root=checked_queue_path(training_root)
    training_root.mkdir(parents=True,exist_ok=True)
    controls=training_root/'count_dispatch'
    controls.mkdir(exist_ok=True)
    failures={}
    for path in failure_records:
        row=validate_failure_record(path,plan)
        if row['run_id'] in failures or Path(read_json(path)['run_directory']).resolve()!=training_root/row['run_id']:
            raise ValueError('duplicate/foreign reviewed count training failure')
        failures[row['run_id']]=entry(path)
    with exclusive_queue_lock(controls):
        identity={'plan_sha256':plan['plan_sha256'],'source_sha256':plan['source']['source_sha256'],
            'evaluation_registry_sha256':plan['evaluation_registry_sha256'],'training_root':str(training_root)}
        if (controls/'identity.json').exists():
            if read_json(controls/'identity.json')!=identity:
                raise ValueError('count training queue identity changed')
        else:
            write_new_json(controls/'identity.json',identity)
        invocation=controls/'invocations'/uuid.uuid4().hex
        write_new_json(invocation/'request.json',{'max_runs':max_runs,'workers':workers,'resume':resume,'cpu':cpu,
            'min_free_gib':min_free_gib,'memory_reserve_gib':memory_reserve_gib,'reviewed_failures':failures,
            'memory_rule':'require minimum free plus reservation for every pending process and the new process; conservative double counting after allocation'})
        records={key:{'run_id':key,'status':'planned_not_dispatched'} for key in ids}
        remaining=[]
        for run in plan['runs']:
            directory=training_root/run['run_id']
            if run['run_id'] in failures:
                records[run['run_id']]={'run_id':run['run_id'],'status':'reviewed_terminal_algorithm_failure'}
            elif (directory/'training_result.json').exists():
                verify_training_artifacts(directory,run,plan)
                records[run['run_id']]={'run_id':run['run_id'],'status':'verified_completed'}
            else:
                if directory.exists() and not resume:
                    raise FileExistsError('partial count run requires explicit resume: '+run['run_id'])
                remaining.append(run)
        launched=0
        stopped_on_error=False
        position=0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending={}
            while pending or (position<len(remaining) and launched<max_runs and not stopped_on_error):
                while (not stopped_on_error and len(pending)<workers and position<len(remaining)
                       and launched<max_runs):
                    available=psutil.virtual_memory().available/1024**3
                    required=min_free_gib+memory_reserve_gib*(len(pending)+1)
                    if available<required:
                        run=remaining[position]
                        records[run['run_id']]={'run_id':run['run_id'],'status':'waiting_for_memory',
                            'available_gib':available,'required_free_gib':required}
                        break
                    run=remaining[position]
                    future=pool.submit(_train_one,run,plan_path,training_root,plan,invocation,
                        resume=resume,cpu=cpu,available=available)
                    pending[future]=run['run_id']
                    records[run['run_id']]={'run_id':run['run_id'],'status':'running'}
                    position+=1
                    launched+=1
                if not pending:
                    break
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                # Inspect every completion before dispatching another seed.
                for future in done:
                    key=pending.pop(future)
                    try:
                        row=future.result()
                    except Exception as exc:
                        row={'run_id':key,'status':'unresolved_training_exception',
                            'error_type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
                    records[key]=row
                    write_new_json(invocation/(key+'_exit.json'),row)
                    if row['status']!='completed':
                        stopped_on_error=True
        source_unchanged=plan['evaluation_source_sha256']==evaluation_source_manifest()['source_sha256']
        rows=[records[key] for key in ids]
        result={'planned_runs':40,'workers':workers,'launched_this_invocation':launched,'records':rows,
            'status':'unresolved' if stopped_on_error or not source_unchanged else 'bounded_dispatch_finished',
            'source_unchanged':source_unchanged,'all_training_complete':source_unchanged and
                all(r['status'] in ('verified_completed','completed','reviewed_terminal_algorithm_failure') for r in rows)}
        write_new_json(invocation/'result.json',result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    prepare_parser = commands.add_parser('prepare')
    prepare_parser.add_argument('--base-plan',type=Path,required=True)
    prepare_parser.add_argument('--export-index',type=Path,required=True)
    prepare_parser.add_argument('--output',type=Path,required=True)
    freeze_parser = commands.add_parser('freeze')
    freeze_parser.add_argument('--candidate',type=Path,required=True)
    freeze_parser.add_argument('--physical-check',type=Path,required=True)
    freeze_parser.add_argument('--development-root',type=Path,required=True)
    freeze_parser.add_argument('--checkpoint-check',type=Path,required=True)
    freeze_parser.add_argument('--output',type=Path,required=True)
    train_parser = commands.add_parser('train')
    train_parser.add_argument('--plan',type=Path,required=True)
    train_parser.add_argument('--training-root',type=Path,required=True)
    train_parser.add_argument('--max-runs',type=int,default=1)
    train_parser.add_argument('--workers',type=int,default=1)
    train_parser.add_argument('--memory-reserve-gib',type=float,default=8.)
    train_parser.add_argument('--resume',action='store_true')
    train_parser.add_argument('--cuda',action='store_true')
    train_parser.add_argument('--min-free-gib',type=float,default=10.)
    train_parser.add_argument('--failure-record',type=Path,action='append',default=[])
    args = parser.parse_args()
    if args.command=='prepare':
        prepare(args.base_plan,args.export_index,args.output)
    elif args.command=='freeze':
        freeze(args.candidate,args.physical_check,args.development_root,args.checkpoint_check,args.output)
    else:
        result=train(args.plan,args.training_root,max_runs=args.max_runs,workers=args.workers,resume=args.resume,cpu=not args.cuda,
            min_free_gib=args.min_free_gib,memory_reserve_gib=args.memory_reserve_gib,failure_records=args.failure_record)
        print(json.dumps({'status':result['status'],'launched_this_invocation':result['launched_this_invocation'],
            'all_training_complete':result['all_training_complete']}),flush=True)
        return 1 if result['status']=='unresolved' else 0
    return 0


if __name__=='__main__':
    raise SystemExit(main())
