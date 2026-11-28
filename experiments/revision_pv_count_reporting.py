"""All-seed count reporting; best/final separate, no invented physical observations."""
from __future__ import annotations
import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from experiments.revision_pv_count_queue import (validate_registry,collect_verified_results,
    read_json,write_new_json,validate_result_metadata,FAILED_TRAINING)
from experiments.revision_statistics import seed_summary,independent_comparison,holm_adjust,validate_seed_records

PHYSICAL = ('average_voltage_deviation','q_loss','total_line_loss')


def physical_values(summary, agents):
    result = {}
    for name in PHYSICAL:
        count = summary.get('metric_denominators',{}).get(name,0)
        value = summary.get(name)
        if (not isinstance(count,int) or isinstance(count,bool) or not 0<=count<=14400
                or (count>0 and (not isinstance(value,(int,float)) or not math.isfinite(value)))
                or (count==0 and value is not None)):
            raise ValueError('invalid physical value/coverage; no zero filling')
        result[name] = {'mean_executed_only':value,'finite_steps':count,'planned_steps':14400}
    q = result['q_loss']
    result['total_abs_q_mvar'] = {'mean_executed_only':None if q['mean_executed_only'] is None else agents*q['mean_executed_only'],
        'finite_steps':q['finite_steps'],'planned_steps':14400,
        'definition':'sum over all derived inverter absolute Q; q_loss alone is the new-device mean'}
    loss = result['total_line_loss']
    result['loss_energy_mwh'] = {
        'observed_partial_energy':None if loss['mean_executed_only'] is None else loss['mean_executed_only']*loss['finite_steps']*.05,
        'full_30day_energy':loss['mean_executed_only']*14400*.05 if loss['finite_steps']==14400 else None,
        'finite_steps':loss['finite_steps'],'planned_steps':14400}
    return result


def aggregate_count_records(plan,rows,*,bootstrap_resamples=20000):
    # The CLI first validates all source files, receipts and full frozen plan.
    # This pure aggregation additionally requires the entire exact registry.
    jobs = validate_registry(plan,verify_plan=False)
    actual = {}
    for row in rows:
        job = row['job']
        if jobs.get(job['job_id'])!=job or job['job_id'] in actual:
            raise ValueError('duplicate or unregistered count result')
        actual[job['job_id']] = row
    if set(actual)!=set(jobs):
        raise ValueError('all 86 registered count jobs must remain in the report')
    grouped,traditional = defaultdict(list),[]
    for key,job in jobs.items():
        row = actual[key]
        if row['status']==FAILED_TRAINING:
            failure = row['failure']
            if (job['kind']!='policy' or failure.get('run_id')!=job['run_id']
                    or failure.get('training_failure') is not True or failure.get('vrate')!=1.
                    or failure.get('cr')!=0. or failure.get('planned_steps')!=14400):
                raise ValueError('count training-failure penalty is inconsistent')
            values = {name:None for name in PHYSICAL}
            summary = dict(values,metric_denominators={name:0 for name in PHYSICAL})
            record = {'seed':job['seed'],'run_id':job['run_id'],'training_failure':True,
                'safety_values_are_conservative_penalties':True,'planned_days':30,'planned_steps':14400,
                'executed_steps':0,'failed_steps':14400,'vrate':1.,'cr':0.,
                'failure_record':row['failure_record'],'physical':physical_values(summary,plan['protocol']['count_targets'][job['scenario']])}
            record['training_resources']=None
        elif row['status']=='completed':
            meta = row['metadata']
            validate_result_metadata(meta,job,plan)
            summary = meta['summary']
            record = {'seed':job['seed'],'run_id':job['run_id'],'training_failure':False,
                'safety_values_are_conservative_penalties':False,'planned_days':30,'planned_steps':14400,
                'executed_steps':summary['executed_steps'],'failed_steps':summary['failed_steps'],
                'vrate':summary['vrate'],'cr':summary['cr'],
                'physical':physical_values(summary,plan['protocol']['count_targets'][job['scenario']]),
                'evaluation_wall_seconds':meta.get('wall_seconds'),
                'evaluation_json':row.get('evaluation_json')}
            record['training_resources']=(meta.get('provenance') or {}).get('training_resources')
        else:
            raise ValueError('unresolved count jobs cannot be dropped or scored as algorithm failures')
        if job['kind']=='traditional':
            traditional.append(dict(record,scenario=job['scenario'],method=job['method'],
                training_seed_inference=False,deterministic_reference_repeats=1))
        else:
            grouped[(job['scenario'],job['variant'],job['checkpoint'])].append(record)
    results = []
    for (scenario,variant,checkpoint),records in sorted(grouped.items()):
        records = validate_seed_records(records)
        physical = {}
        for name in (*PHYSICAL,'total_abs_q_mvar'):
            values = [r['physical'][name]['mean_executed_only'] for r in records]
            physical[name] = {'n_planned_training_seeds':10,'seed_values':values,
                'finite_training_seeds':sum(v is not None for v in values),
                'finite_steps_by_seed':[r['physical'][name]['finite_steps'] for r in records],
                'summary':seed_summary(values,resamples=bootstrap_resamples) if all(v is not None for v in values) else None,
                'interpretation':'conditional physical means with coverage; no inference after deleting missing seeds'}
        results.append({'scenario':scenario,'variant':variant,'checkpoint':checkpoint,
            'n_planned_training_seeds':10,'n_training_failures':sum(r['training_failure'] for r in records),
            'vrate_fraction':seed_summary([r['vrate'] for r in records],resamples=bootstrap_resamples),
            'cr_fraction':seed_summary([r['cr'] for r in records],resamples=bootstrap_resamples),
            'physical':physical,'seeds':records,
            'training_costs_by_seed':[r['training_resources'] for r in records],
            'compute_comparison_rule':'match runtime/hardware; full training wall includes fixed validation, report failures and update counts'})
    comparisons = []
    for scenario in sorted(plan['datasets']):
        a = grouped[(scenario,'count_reference_B2','best')]
        b = grouped[(scenario,'count_maddpg_B2','best')]
        comparison = independent_comparison([100*r['vrate'] for r in a],[100*r['vrate'] for r in b])
        comparisons.append(dict(comparison,scenario=scenario,checkpoint='best',
            endpoint='failure-penalized all-planned-snapshot VRate, percentage points',
            first='count_reference_B2',second='count_maddpg_B2'))
    for row,adjusted in zip(comparisons,holm_adjust([r['p_two_sided'] for r in comparisons])):
        row['p_holm_two_networks'] = adjusted
    return {'schema':1,'family':'co_located_pv_count','plan_sha256':plan['plan_sha256'],
        'evaluation_registry_sha256':plan['evaluation_registry_sha256'],'planned_training_runs':40,
        'planned_evaluation_jobs':86,'spatial_distribution_changed':False,'zero_shot_transfer_claimed':False,
        'reward_rule':plan['protocol']['count_q_normalization'],
        'groups':results,'traditional':traditional,'predeclared_best_comparisons':comparisons,
        'final_checkpoint_inference':'separate descriptive summaries; no selecting checkpoints on test results',
        'traditional_inference':'one deterministic trajectory per controller/network, never replicated as N=10',
        'physical_missingness':'null values and observed coverage retained; no invented trajectories'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--queue',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    plan = read_json(args.plan)
    rows = collect_verified_results(plan,args.queue)
    report = aggregate_count_records(plan,rows)
    report['verified_job_evidence'] = [{'job_id':r['job']['job_id'],'status':r['status'],
        'evaluation_sha256':r.get('evaluation_sha256'),'failure_record_sha256':r.get('failure_record_sha256')} for r in rows]
    write_new_json(args.output,report)


if __name__=='__main__':
    main()
