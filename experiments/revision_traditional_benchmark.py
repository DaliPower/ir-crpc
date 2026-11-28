"""Conventional controller timing on 1440 actual validation snapshots.

Report the iterative controller including its simulated feedback solves. The
residual after subtracting measured solver calls is bookkeeping/control CPU
time, NOT deployed latency or independent local-control response time.
"""
from __future__ import annotations
import argparse
import contextlib
import io
from pathlib import Path
import sys
import time
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.run_revision_pilot import file_hash,json_write
from experiments.revision_benchmark import distribution_ms,measurement_context,BENCHMARK_DAYS,planned_timing_inputs


def benchmark(scenario,method,output,isolated=False):
    executed_script_hash=file_hash(Path(__file__))
    timing_helper_hash=file_hash(ROOT/'experiments/revision_benchmark.py')
    import pandapower as pp
    from experiments.revision_evaluation import evaluation_source_manifest
    from experiments.run_q1_fixed_test_traditional_baselines import load_env_config,make_env,CONTROLLERS
    from experiments.fixed_test_protocol import evaluate_controller_fixed_days
    if method not in ('droop','opf'): raise ValueError('timing method is droop or opf')
    output=Path(output).resolve()
    if (ROOT/'exp/revision_access_41572').resolve() not in output.parents or output.exists():
        raise ValueError('timing needs a fresh revision directory')
    load_context=measurement_context(isolated)
    source=evaluation_source_manifest()
    config=load_env_config(scenario,1.5,strict_revision=True,max_steps=480,start_hour=0,
                           days=list(BENCHMARK_DAYS),nighttime_reactive_power='enabled')
    with contextlib.redirect_stdout(io.StringIO()): env=make_env(config)
    raw=[];active=None
    original_pf,original_opf=pp.runpp,pp.runopp
    def timed(function,key):
        def wrapped(*args,**kwargs):
            start=time.perf_counter()
            try: return function(*args,**kwargs)
            finally:
                if active is not None:
                    active[key+'_seconds']+=time.perf_counter()-start
                    active[key+'_calls']+=1
        return wrapped
    def controller(current):
        nonlocal active
        active={'powerflow_seconds':0.,'powerflow_calls':0,'opf_seconds':0.,'opf_calls':0,
                'day':int(current._episode_start_day),'step':int(current._loaded_step),
                'timestamp':str(current.current_timestamp())}
        start=time.perf_counter()
        try: return CONTROLLERS[method](current)
        finally:
            active['whole_controller_seconds']=time.perf_counter()-start
            active['residual_control_and_bookkeeping_seconds']=max(0.,active['whole_controller_seconds']-
                                                         active['powerflow_seconds']-active['opf_seconds'])
            raw.append(active);active=None
    try:
        # Wrappers preserve arguments and return values. They run in this process
        # only; power-flow calls outside the controller are not charged to it.
        with patch.object(pp,'runpp',timed(original_pf,'powerflow')),patch.object(pp,'runopp',timed(original_opf,'opf')):
            with contextlib.redirect_stdout(io.StringIO()):
                result=evaluate_controller_fixed_days(env=env,controller=controller,days=list(BENCHMARK_DAYS),
                    max_steps=480,start_hour=0,_strict_shape=False)
        if (evaluation_source_manifest()['source_sha256']!=source['source_sha256'] or
                file_hash(Path(__file__))!=executed_script_hash or
                file_hash(ROOT/'experiments/revision_benchmark.py')!=timing_helper_hash):
            raise RuntimeError('conventional timing source changed during measurement')
        if len(raw)<1050: raise RuntimeError('fewer than 1000 actual controller inputs after 50 warm-up calls')
        end_context=measurement_context(isolated)
        samples=raw[50:1050]
        report={'scope':'validation-input conventional timing; no communication or measurement wait',
            'method':method,'scenario':scenario,'warmup_calls':50,'measured_calls':1000,
            'input_days':[1000,1014,1029],'points_per_day':480,
            'matches_common_planned_day_step_schedule':[(r['day'],r['step']) for r in samples]==planned_timing_inputs(),
            'comparison_scope':'common planned exogenous day/step schedule; physical trajectories depend on each controller',
            'all_executed_controller_calls':len(raw),'trajectory_summary':result.summary,
            'whole_controller':distribution_ms([r['whole_controller_seconds'] for r in samples]),
            'powerflow_in_controller':distribution_ms([r['powerflow_seconds'] for r in samples]),
            'opf_in_controller':distribution_ms([r['opf_seconds'] for r in samples]),
            'residual_control_and_bookkeeping':distribution_ms([r['residual_control_and_bookkeeping_seconds'] for r in samples]),
            'powerflow_calls_per_input':{'median':float(np.median([r['powerflow_calls'] for r in samples])),
                'maximum':max(r['powerflow_calls'] for r in samples)},
            'opf_calls_per_input':{'median':float(np.median([r['opf_calls'] for r in samples])),
                'maximum':max(r['opf_calls'] for r in samples)},
            'iterative_droop_includes_simulated_voltage_feedback':method=='droop',
            'timing_wrapper_overhead_not_subtracted':True,
            'source':source,'benchmark_source_sha256':executed_script_hash,
            'timing_helper_sha256':timing_helper_hash,
            'load_context_before':load_context,'load_context_after':end_context,
            'publication_timing_candidate':isolated,
            'communication_and_state_estimation_not_measured':True}
        output.mkdir(parents=True)
        json_write(output/'raw_calls.json',raw)
        report['raw_calls_sha256']=file_hash(output/'raw_calls.json')
        json_write(output/'benchmark.json',report)
        return report
    finally: env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',required=True,choices=['case33_3min_final','case141_3min_final'])
    parser.add_argument('--method',required=True,choices=['droop','opf'])
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--isolated',action='store_true')
    args=parser.parse_args();report=benchmark(args.scenario,args.method,args.output,args.isolated)
    print({key:report[key] for key in ('scenario','method','measured_calls','whole_controller')})


if __name__=='__main__': main()
