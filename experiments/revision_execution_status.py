"""Read-only state and measured throughput for the registered development work."""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.revision_provenance import training_source_manifest
from experiments.revision_run_plan import canonical_hash
from experiments.revision_live_file_reader import read_shared_text,read_shared_bytes


def read(path):
    # Only immutable, once-published JSON belongs here. A Windows reader must
    # never open a live os.replace destination, even with FILE_SHARE_DELETE.
    for attempt in range(6):
        try: return json.loads(read_shared_text(path))
        except (json.JSONDecodeError,UnicodeDecodeError,FileNotFoundError,PermissionError):
            if attempt==5: raise
            time.sleep(.1)


def read_history(path):
    """Snapshot an append-only log; disclose incomplete lines without deleting them."""
    try:
        text=read_shared_bytes(path)
    except FileNotFoundError:
        return [],[]
    rows=[]; fragments=[]
    for number,line in enumerate(text.splitlines(),1):
        if not line.strip(): continue
        try:
            row=json.loads(line.decode('utf-8'))
            if not isinstance(row,dict): raise ValueError('expected JSON object')
            rows.append(row)
        except (json.JSONDecodeError,UnicodeDecodeError,ValueError):
            fragments.append(number)
    return rows,fragments


def _argument(command,name):
    found=[]
    for index,part in enumerate(command):
        if part==name and index+1<len(command): found.append(command[index+1])
        elif part.startswith(name+'='): found.append(part[len(name)+1:])
    return found[0] if len(found)==1 else None


def _absolute_argument(value,cwd):
    if not value: return None
    path=Path(value)
    if not path.is_absolute():
        if not cwd: return None
        path=Path(cwd)/path
    return path.resolve()


def active_training_processes():
    """Identify actual Python script invocations, never a substring in another command."""
    import psutil
    active=[]
    script=(ROOT/'experiments/run_revision_training.py').resolve()
    for process in psutil.process_iter(['pid','cmdline','cwd','create_time','status']):
        try:
            info=process.info
            if info['status'] in (psutil.STATUS_ZOMBIE,psutil.STATUS_DEAD): continue
            command=info['cmdline'] or []; cwd=info['cwd']
            # The dispatcher invokes python [-u] <exact script>. Do not accept
            # python -c strings, another worktree or coincidental run-id text.
            index=1
            while index<len(command) and command[index] in ('-u','-B'): index+=1
            if index>=len(command) or _absolute_argument(command[index],cwd)!=script: continue
            run_id=_argument(command,'--run-id')
            plan=_absolute_argument(_argument(command,'--plan'),cwd)
            output=_absolute_argument(_argument(command,'--output'),cwd)
            if not run_id or plan is None or output is None: continue
            active.append({'pid':info['pid'],'create_time':info['create_time'],'run_id':run_id,
                           'plan':plan,'output':output,'resume':'--resume' in command})
        except (psutil.AccessDenied,psutil.NoSuchProcess,OSError):
            continue
    return active


def history_progress(directory):
    """Observe append-only records; never open progress.json or its .tmp target."""
    rows,fragments=read_history(directory/'training_history.jsonl')
    resumes,resume_fragments=read_history(directory/'resume_history.jsonl')
    valid=[row for row in rows if all(key in row for key in ('attempt','episode','environment_steps'))]
    # Each later resume cuts off uncommitted tails from earlier attempts. An
    # active resume with no new episode yet is reported at its checkpoint.
    for resume in resumes:
        if not all(key in resume for key in ('attempt','episode','steps')): continue
        valid=[row for row in valid if row['attempt']>=resume['attempt'] or
               (row['episode']<=resume['episode'] and row['environment_steps']<=resume['steps'])]
    latest=max(valid,key=lambda row:(row['attempt'],row['episode']),default={})
    last_resume=resumes[-1] if resumes else {}
    if last_resume.get('attempt',0)>latest.get('attempt',0):
        steps=last_resume.get('steps',0); episodes=last_resume.get('episode',0)
    else:
        steps=latest.get('environment_steps',0); episodes=latest.get('episode',0)
    return {'actual_steps':steps,'episodes':episodes,
            'failed_episodes':sum('failure' in str(row.get('reason','')) or
                                  float(row.get('mean_train_destroy',0))>0 for row in valid),
            'progress_observation':'append_only_history_not_checkpoint_or_progress_json',
            'uncommitted_or_superseded_records':len(rows)-len(valid),
            'history_fragments':fragments,'resume_history_fragments':resume_fragments}


def execution_status(protocol_root=None,results_root=None,source_archive=None):
    protocol_root=Path(protocol_root or ROOT/'exp/revision_access_41572/protocol')
    results_root=Path(results_root or ROOT/'exp/revision_access_41572/development')
    plans=[protocol_root/'development_plans_01/all_solvers.json']
    plans += [protocol_root/'development_plans_01'/f'q{q}.json' for q in ('0','0.03','0.1','0.3')]
    plans += [protocol_root/'dev_fair_q_01'/f'q{q}.json' for q in ('0','0.03','0.1','0.3')]
    expected={}
    for path in plans:
        plan=read(path)
        for run in plan['runs']:
            if run['run_id'] in expected: raise ValueError('duplicate planned run')
            expected[run['run_id']]=(run,plan,path.resolve())
    active=active_training_processes()
    directories=defaultdict(list)
    if results_root.exists():
        for manifest in results_root.rglob('manifest.json'):
            data=read(manifest)
            run_id=data.get('run',{}).get('run_id')
            if run_id in expected: directories[run_id].append(manifest.parent)
    current_source=training_source_manifest()['source_sha256']
    archive_path=Path(source_archive or protocol_root/'source_snapshots/development_01.json')
    source=read(archive_path)['source']['source_sha256'] if archive_path.exists() else current_source
    records=[]; timing=defaultdict(list)
    for run_id,(run,plan,plan_path) in expected.items():
        row={'run_id':run_id,'status':'not_started','actual_steps':0,'budget_steps':plan['protocol']['training_steps']}
        located=directories[run_id]
        if len(located)>1:
            row.update(status='duplicate_artifacts',directories=[str(p) for p in located])
        elif located:
            directory=located[0]; manifest=read(directory/'manifest.json')
            row['directory']=str(directory)
            if (manifest.get('run')!=run or manifest.get('plan_sha256')!=canonical_hash(plan)
                    or manifest.get('source_sha256')!=source):
                row['status']='invalid_source_or_plan'
            else:
                row['status']='in_progress'
                live=[p for p in active if p['run_id']==run_id and p['output']==directory.resolve()
                      and p['plan']==plan_path and current_source==source]
                row['active_training_processes']=[{'pid':p['pid'],'create_time':p['create_time'],
                                                   'resume':p['resume']} for p in live]
                failures,failure_fragments=read_history(directory/'failure_history.jsonl')
                row['prior_exception_count']=len(failures)
                row['failure_history_fragments']=failure_fragments
                if failures:
                    row['last_error']={k:failures[-1].get(k) for k in ('error_type','message','wall_seconds')}
                if (directory/'training_result.json').exists():
                    result=read(directory/'training_result.json')
                    if (result['status']=='completed' and result['environment_steps']==row['budget_steps']
                            and result.get('formal_test_evaluated') is False):
                        row.update(status='completed',actual_steps=result['environment_steps'],
                                   wall_seconds=result['wall_seconds'],
                                   progress_observation='immutable_training_result')
                        for field in ('episodes','failed_episodes'):
                            if field in result: row[field]=result[field]
                        timing[(run['solver'],run['scenario'])].append(result['wall_seconds']/result['environment_steps'])
                    else: row['status']='invalid_completion'
                else:
                    row.update(history_progress(directory))
                    if (directory/'failure_history.jsonl').exists():
                        # Retained errors do not invalidate a verified live resume.
                        # A stopped/unknown process never makes old errors disappear.
                        row['status']=('in_progress' if live and all(p['resume'] for p in live)
                                       else 'exception_requires_diagnosis_or_resume')
        records.append(row)
    counts=dict(Counter(r['status'] for r in records))
    throughput=[]
    for (solver,scenario),values in sorted(timing.items()):
        throughput.append({'solver':solver,'scenario':scenario,'completed_development_runs':len(values),
                           'end_to_end_seconds_per_training_step_median':statistics.median(values),
                           'scope':'includes short-run validation, IO and concurrent contention; not pure training or inference latency'})
    formal_root=ROOT/'exp/revision_access_41572/formal'
    formal_started=formal_root.exists() and any(formal_root.rglob('manifest.json'))
    return {'scope':'registered development audit','formal_started':formal_started,
            'current_training_source_matches_development':current_source==source,'counts':counts,'registered_runs':len(records),
            'actual_recorded_training_steps':sum(r['actual_steps'] for r in records),
            'planned_training_steps':sum(r['budget_steps'] for r in records),
            'performance_claims_allowed':False,'throughput':throughput,'runs':records}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--results-root',type=Path)
    parser.add_argument('--source-archive',type=Path)
    args=parser.parse_args(); result=execution_status(results_root=args.results_root,source_archive=args.source_archive)
    if args.output:
        if args.output.exists(): raise FileExistsError('status snapshots are not overwritten')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},ensure_ascii=False,indent=2))


if __name__=='__main__': main()
