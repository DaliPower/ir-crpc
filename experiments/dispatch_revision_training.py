"""Bounded local training queue. A completed queue is not a completed paper."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.run_revision_pilot import json_write
from experiments.run_revision_training import checked_output
from experiments.revision_run_plan import validate_frozen_plan, canonical_hash
from experiments.revision_provenance import training_source_manifest


def verify_completed_run(output, run, plan):
    report = json.loads((output / 'training_result.json').read_text(encoding='utf-8'))
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    expected_plan = plan.get('plan_sha256', canonical_hash(plan))
    if (report.get('status') != 'completed' or report.get('run') != run
            or report.get('environment_steps') != plan['protocol']['training_steps']
            or manifest.get('plan_sha256') != expected_plan or manifest.get('run') != run
            or manifest.get('source_sha256') != training_source_manifest()['source_sha256']):
        raise ValueError('completed run does not match current plan/source/budget')
    return report


def worker(plan_path, run, output_root, resume, cuda):
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    output = output_root / run['run_id']
    if (output/'training_result.json').exists():
        if resume:
            verify_completed_run(output, run, plan)
            return {'run_id':run['run_id'],'status':'already_completed','output':str(output)}
        raise FileExistsError('refusing to overwrite completed run')
    command = [sys.executable,'-u',str(ROOT/'experiments/run_revision_training.py'),
               '--plan',str(plan_path),'--run-id',run['run_id'],'--output',str(output)]
    if output.exists():
        if not resume:
            raise FileExistsError('existing output requires resume')
        command.append('--resume')
    if cuda:
        command.append('--cuda')
    log_dir = output_root/'logs'
    log_dir.mkdir(exist_ok=True)
    number = len(list(log_dir.glob(run['run_id']+'_attempt*.log'))) + 1
    log_path = log_dir/f"{run['run_id']}_attempt{number}.log"
    env = dict(os.environ, OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    started = time.perf_counter()
    with log_path.open('x',encoding='utf-8') as handle:
        result = subprocess.run(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    if result.returncode == 0:
        verify_completed_run(output, run, plan)
    return {'run_id':run['run_id'],'status':'completed' if result.returncode == 0 else 'failed',
            'exit_code':result.returncode,'wall_seconds':time.perf_counter()-started,
            'output':str(output),'log':str(log_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--cuda',action='store_true')
    args=parser.parse_args()
    if not 1 <= args.workers <= 12:
        raise ValueError('worker count must be between 1 and 12')
    plan=json.loads(args.plan.read_text(encoding='utf-8'))
    run_ids = [run['run_id'] for run in plan['runs']]
    if len(set(run_ids)) != len(run_ids):
        raise ValueError('duplicate run IDs cannot be dispatched concurrently')
    if plan['protocol']['phase']=='formal':
        validate_frozen_plan(plan)
    output=checked_output(args.output)
    if output.exists() and not args.resume:
        raise FileExistsError('queue output exists')
    output.mkdir(parents=True,exist_ok=args.resume)
    records=[]
    json_write(output/'queue_status.json',{'status':'running','planned_runs':len(plan['runs']),
        'workers':args.workers,'cpu_threads_per_run':1,'plan':str(args.plan.resolve())})
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(worker,args.plan.resolve(),r,output,args.resume,args.cuda):r
                 for r in plan['runs']}
        for job in as_completed(pending):
            try:
                result=job.result()
            except Exception as exc:
                result={'run_id':pending[job]['run_id'],'status':'failed',
                        'error_type':type(exc).__name__,'message':str(exc)}
            records.append(result)
            json_write(output/'queue_results.json',records)
            print(json.dumps(result),flush=True)
    failed=sum(r['status']=='failed' for r in records)
    json_write(output/'queue_status.json',{'status':'completed_with_failures' if failed else 'completed',
        'planned_runs':len(plan['runs']),'completed_runs':len(records)-failed,'failed_runs':failed,
        'training_queue_only':True,'formal_evaluation_and_paper_pending':True})
    if failed:
        sys.exit(1)


if __name__=='__main__':
    main()
