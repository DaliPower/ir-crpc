"""Separated policy timing on >=1000 actual validation observations, batch=1."""
from __future__ import annotations
import argparse
import contextlib
import io
import json
from pathlib import Path
import platform
import sys
import time
import os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from experiments.run_revision_pilot import json_write,file_hash
BENCHMARK_DAYS=(1000,1014,1029)
WARMUP_INPUTS=50


def planned_timing_inputs(samples=1000):
    return [(day,step) for day in BENCHMARK_DAYS for step in range(480)][WARMUP_INPUTS:WARMUP_INPUTS+samples]


def distribution_ms(values):
    array=np.asarray(values,dtype=float)*1000
    return {'n':len(array),'median_ms':float(np.median(array)),
            'p95_ms':float(np.quantile(array,.95)),'mean_ms':float(array.mean()),
            'min_ms':float(array.min()),'max_ms':float(array.max())}


def measurement_context(isolated=False):
    import psutil
    related=[]
    launcher_ancestors={p.pid for p in psutil.Process().parents()}
    markers=('run_revision_training.py','dispatch_revision_training.py','revision_development_queue.py','run_revision_pv_count_training.py',
             'revision_evaluation_queue.py','revision_pv_count_queue.py','revision_pv_count_evaluation.py',
             'revision_evaluation.py','revision_pv_count_pipeline.py','revision_benchmark.py','revision_traditional_benchmark.py')
    root=str(ROOT).replace('\\','/').lower()
    for process in psutil.process_iter(['pid','cmdline','cwd']):
        if process.pid==os.getpid() or process.pid in launcher_ancestors: continue
        try:
            command=' '.join(process.info['cmdline'] or []).replace('\\','/').lower()
            cwd=(process.info['cwd'] or '').replace('\\','/').lower()
            if any(marker in command for marker in markers) and (root in command or root==cwd):
                related.append(process.pid)
        except (psutil.AccessDenied,psutil.NoSuchProcess): continue
    if isolated and related:
        raise ValueError('other worktree experiment processes are active: '+str(related))
    return {'isolated_from_other_worktree_experiment_workers':not related,
            'isolation_requested':isolated,'other_experiment_process_ids':related,
            'ignored_launcher_ancestor_ids':sorted(launcher_ancestors),
            'system_cpu_utilization_percent_one_second':psutil.cpu_percent(interval=1),
            'available_memory_gb':psutil.virtual_memory().available/1024**3,
            'logical_cpu_count':psutil.cpu_count(),'physical_cpu_count':psutil.cpu_count(logical=False),
            'scope':'checks experiment workers; operating-system/background load is measured, not eliminated'}


def benchmark(run_dir,output,*,cpu=True,samples=1000,isolated=False):
    executed_script_hash=file_hash(Path(__file__))
    import torch
    from experiments.revision_evaluation import load_policy_artifacts,evaluation_source_manifest
    from experiments.run_q1_ml_compare import make_env
    from utilities.util import prep_obs,translate_action
    if samples<1000:
        raise ValueError('timing requires at least 1000 actual inputs')
    if samples+WARMUP_INPUTS>480*len(BENCHMARK_DAYS):
        raise ValueError('sample count exceeds the common validation schedule')
    output=Path(output).resolve()
    if (ROOT/'exp/revision_access_41572').resolve() not in output.parents or output.exists():
        raise ValueError('timing needs a fresh revision evidence directory')
    load_context=measurement_context(isolated)
    source=evaluation_source_manifest()
    model,args,config,provenance=load_policy_artifacts(run_dir,phase='development',cpu=cpu)
    device=torch.device('cuda' if args.cuda else 'cpu')
    model=model.to(device).eval()
    if not args.shared_params or config['mode']!='distributed' or args.agent_type!='rnn':
        raise ValueError('benchmark contract is shared local RNN with distributed agents')
    config.update(episode_limit=480,start_hour=0,add_noise=False,reset_action=False)
    env=make_env(config)
    inputs,preprocessing,powerflow=[],[],[]
    input_ids=[]
    simulation_status=[]
    interrupted_days=[]
    available=torch.as_tensor(env.get_avail_actions())
    def synchronize():
        if args.cuda:
            torch.cuda.synchronize(device)
    try:
        required=samples+WARMUP_INPUTS
        for day in BENCHMARK_DAYS:
            with contextlib.redirect_stdout(io.StringIO()):
                state,_=env.manual_reset(day,0,0)
            hidden=model.policy_dicts[0].init_hidden()
            for step in range(480):
                synchronize()
                tick=time.perf_counter()
                tensor=prep_obs(state).reshape(1,args.agent_num,args.obs_size).to(device)
                synchronize()
                preprocessing.append(time.perf_counter()-tick)
                inputs.append((tensor.detach().clone(),hidden.detach().clone()))
                input_ids.append((day,step))
                with torch.no_grad():
                    action,_,_,_,next_hidden=model.get_actions(tensor,status='test',exploration=False,
                        actions_avail=available,last_hid=hidden)
                _,actual=translate_action(args,action,env)
                tick=time.perf_counter()
                _,done,info=env.step(actual,add_noise=False)
                if done:
                    powerflow.append(time.perf_counter()-tick)
                    simulation_status.append('controlled_failure' if info.get('destroy',0) else 'episode_end')
                    if info.get('destroy',0):
                        interrupted_days.append({'day':day,'step':step,'phase':'controlled_step'})
                    break
                try:
                    state=env.get_obs()
                except Exception as exc:
                    from pandapower.powerflow import LoadflowNotConverged
                    if not isinstance(exc,LoadflowNotConverged):
                        raise
                    powerflow.append(time.perf_counter()-tick)
                    simulation_status.append('next_precontrol_failure')
                    interrupted_days.append({'day':day,'step':step,'phase':'precontrol_measurement'})
                    break
                powerflow.append(time.perf_counter()-tick)
                simulation_status.append('solved_with_next_measurement')
                hidden=next_hidden
                if len(inputs)>=required:
                    break
            if len(inputs)>=required:
                break
        if len(inputs)<required:
            raise RuntimeError('insufficient solved validation observations for timing')
        for tensor,hidden in inputs[:WARMUP_INPUTS]:
            with torch.no_grad():
                model.get_actions(tensor,status='test',exploration=False,
                                  actions_avail=available,last_hid=hidden)
        synchronize()
        inputs=inputs[WARMUP_INPUTS:required]
        input_ids=input_ids[WARMUP_INPUTS:required]
        preprocessing=preprocessing[WARMUP_INPUTS:required]
        powerflow=powerflow[WARMUP_INPUTS:required]
        simulation_status=simulation_status[WARMUP_INPUTS:required]
        full_times,single_times=[],[]
        with torch.no_grad():
            for tensor,hidden in inputs:
                synchronize()
                tick=time.perf_counter()
                model.get_actions(tensor,status='test',exploration=False,
                                  actions_avail=available,last_hid=hidden)
                synchronize()
                full_times.append(time.perf_counter()-tick)
                local=tensor[:,0,:]
                if args.agent_id:
                    identity=torch.zeros((1,args.agent_num),device=device)
                    identity[0,0]=1
                    local=torch.cat((local,identity),dim=-1)
                local_hidden=hidden[:,0,:]
                synchronize()
                tick=time.perf_counter()
                model.policy_dicts[0](local,local_hidden)
                synchronize()
                single_times.append(time.perf_counter()-tick)
        if (evaluation_source_manifest()['source_sha256']!=source['source_sha256'] or
                file_hash(Path(__file__))!=executed_script_hash):
            raise RuntimeError('policy timing dependencies changed during measurement')
        end_context=measurement_context(isolated)
        output.mkdir(parents=True)
        np.savez_compressed(output/'raw_timings.npz',full_policy_s=full_times,
                            agent_zero_forward_s=single_times,preparation_s=preprocessing[:samples],
                            simulation_s=powerflow,simulation_status=np.asarray(simulation_status),
                            input_day_step=np.asarray(input_ids,dtype=int))
        report={'scope':'development-input timing, not complete deployed closed-loop latency',
            'device':str(device),'cpu_threads':torch.get_num_threads(), 'batch_size':1,
            'warmup_inputs':WARMUP_INPUTS,'actual_input_count':len(inputs),'input_dates':list(BENCHMARK_DAYS),
            'matches_common_planned_day_step_schedule':input_ids==planned_timing_inputs(samples),
            'comparison_scope':'same planned exogenous day/step schedule; voltage/RNN states remain policy-dependent; missing inputs are disclosed',
            'hardware':platform.platform(),'processor':platform.processor(),
            'gpu':torch.cuda.get_device_name(0) if args.cuda else None,
            'provenance':provenance,'source':source,'full_policy':distribution_ms(full_times),
            'agent_zero_actor_forward_only':distribution_ms(single_times),
            'input_preparation':distribution_ms(preprocessing[:samples]),
            'simulation_step_and_next_measurement':distribution_ms(powerflow),
            'policy_parameters':sum(p.numel() for p in model.policy_dicts.parameters()),
            'controlled_agents':args.agent_num,'communication_and_estimation_not_measured':True,
            'simulation_includes_controlled_and_precontrol_powerflow':True,
            'simulation_timing_retains_failed_attempts':True,
            'simulation_status_counts':{state:simulation_status.count(state) for state in sorted(set(simulation_status))},
            'raw_timings_sha256':file_hash(output/'raw_timings.npz'),
            'interrupted_input_days':interrupted_days,'benchmark_source_sha256':executed_script_hash}
        report.update(load_context_before=load_context,load_context_after=end_context,
                      publication_timing_candidate=bool(isolated and not provenance['legacy_pilot']))
        json_write(output/'benchmark.json',report)
        return report
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cuda',action='store_true')
    parser.add_argument('--isolated',action='store_true')
    args=parser.parse_args()
    report=benchmark(args.run_dir,args.output,cpu=not args.cuda,isolated=args.isolated)
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
