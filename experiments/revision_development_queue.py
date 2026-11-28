"""Run the unchanged 150 development identities under one bound source version."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import json
from pathlib import Path
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.dispatch_revision_training import worker
from experiments.revision_run_plan import canonical_hash
from experiments.run_revision_pilot import file_hash
from experiments.revision_provenance import training_source_manifest
from experiments.revision_evaluation_queue import exclusive_queue_lock
from experiments.revision_logging_migration import _publish_json
from manuscript_revision.revision_fair_q_selection import load_registry


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def jobs_for(registry):
    main=registry['excluded_workflow_plan']
    path=Path(main['path']);plan=read(path)
    if file_hash(path)!=main['file_sha256'] or canonical_hash(plan)!=main['plan_sha256']:
        raise ValueError('workflow development plan changed')
    jobs=[{'plan':str(path),'run':run,'group':'d01'} for run in plan['runs']]
    for item in registry['plans']:
        plan=read(item['path'])
        prefix='tune_q' if item['kind']=='existing_reference' else 'fair_q'
        jobs += [{'plan':item['path'],'run':run,'group':prefix+format(item['q_weight'],'g')} for run in plan['runs']]
    if len(jobs)!=150 or len({j['run']['run_id'] for j in jobs})!=150:
        raise ValueError('exactly 150 distinct predeclared development runs are required')
    return jobs


def dispatch(registry_path,output,*,workers=8,resume=False):
    registry_path=Path(registry_path).resolve();output=Path(output).resolve()
    registry=load_registry(registry_path)
    # Binding validation is also repeated by the selector before using results.
    binding=registry['results_binding']
    if output!=Path(binding['results_root']).resolve():
        raise ValueError('output differs from source-bound result root')
    source=training_source_manifest()['source_sha256']
    if source!=binding['source_sha256']:
        raise ValueError('live training source differs from registered restart')
    if isinstance(workers,bool) or not isinstance(workers,int) or not 1<=workers<=12:
        raise ValueError('workers must be an integer in 1..12')
    if output.exists() and not resume: raise FileExistsError('development output requires explicit resume')
    output.mkdir(parents=True,exist_ok=resume)
    control=output/'queue';control.mkdir(exist_ok=True)
    with exclusive_queue_lock(control):
        identity={'registry':str(registry_path),'registry_sha256':file_hash(registry_path),
                  'source_sha256':source,'output':str(output),'workers':workers,
                  'dispatcher_sha256':file_hash(Path(__file__)),'worker_sha256':file_hash(ROOT/'experiments/dispatch_revision_training.py')}
        identity_path=control/'identity.json'
        if identity_path.exists():
            if read(identity_path)!=identity: raise ValueError('development queue identity changed')
        else: _publish_json(identity_path,identity)
        invocation=control/'invocations'/uuid.uuid4().hex
        _publish_json(invocation/'request.json',{'resume':resume,**identity})
        jobs=iter(jobs_for(registry));records=[];failed=False;pending={}
        def assert_current():
            if (training_source_manifest()['source_sha256']!=source or
                    file_hash(registry_path)!=identity['registry_sha256'] or
                    file_hash(Path(__file__))!=identity['dispatcher_sha256'] or
                    file_hash(ROOT/'experiments/dispatch_revision_training.py')!=identity['worker_sha256']):
                raise ValueError('bound development source/registry/dispatcher changed during execution')
        def submit(pool):
            assert_current()
            item=next(jobs,None)
            if item is None: return False
            folder=output/item['group'];folder.mkdir(exist_ok=True)
            future=pool.submit(worker,Path(item['plan']),item['run'],folder,resume,False)
            pending[future]=item
            return True
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in range(workers): submit(pool)
            while pending:
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    item=pending.pop(future)
                    try: result=future.result()
                    except Exception as exc:
                        result={'run_id':item['run']['run_id'],'status':'failed',
                                'error_type':type(exc).__name__,'message':str(exc)}
                    if result['status']=='failed': failed=True
                    records.append(result)
                    _publish_json(invocation/(item['run']['run_id']+'.json'),result)
                    print(json.dumps(result,ensure_ascii=False),flush=True)
                assert_current()
                if not failed:
                    while len(pending)<workers and submit(pool): pass
        assert_current()
        _publish_json(invocation/'result.json',{'completed_or_verified':sum(r['status']!='failed' for r in records),
            'failed':sum(r['status']=='failed' for r in records),'planned':150,
            'status':'stopped_for_diagnosis' if failed else 'all_development_complete',
            'formal_test_used':False,'records':records})
        return 1 if failed else 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    return dispatch(args.registry,args.output,workers=args.workers,resume=args.resume)


if __name__=='__main__': raise SystemExit(main())
