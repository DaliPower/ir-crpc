"""Read-only formal-result reporting, with an explicit development-figure mode.

Missing/invalid formal evidence produces gap_report only (exit 2), never a
partially populated performance table. This standalone reporter is outside the
training dependency manifest and records its own hash in every report.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.revision_statistics import seed_summary, independent_comparison, holm_adjust, validate_seed_records
from experiments.revision_failure_accounting import validate_failure_record
from experiments.revision_run_plan import validate_frozen_plan,validate_protocol_structure

FILES={'step_metrics':'fixed_test_step_metrics.csv','daily_metrics':'fixed_test_daily_metrics.csv',
       'node_voltages':'fixed_test_node_voltages.npz','trajectory_schema':'fixed_test_trajectory_schema.json',
       'summary':'fixed_test_summary.json'}
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00','#56B4E9','#332288','#666666']
MARKERS=['o','s','^','D','v','P','X','h']

def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def write_json(path,value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def tex(value):
    return str(value).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')


def scenario_label(value):
    return {'case33_3min_final':'33 bus','case141_3min_final':'141 bus'}.get(value,value)


def variant_label(value):
    return {'reference_B2':'MATD3 ref., B2','derived_B2':'MATD3 deriv., B2',
        'maddpg_B2':'MADDPG, B2','mappo_B2':'MAPPO, B2','facmaddpg_B2':'FAC-MADDPG, B2',
        'reference_B0':'MATD3 ref., B0','reference_B1':'MATD3 ref., B1',
        'reference_B2_static':'MATD3 ref., static'}.get(value,value)

def fresh_output(path):
    path=Path(path).resolve()
    if ROOT not in path.parents: raise ValueError('report output must remain inside the isolated revision worktree')
    if path.exists(): raise FileExistsError('refusing to overwrite a report')
    path.mkdir(parents=True)
    return path

def load_trajectory(directory, *, required_days=None):
    directory=Path(directory)
    summary=read_json(directory/FILES['summary'])
    steps=pd.read_csv(directory/FILES['step_metrics'])
    arrays=np.load(directory/FILES['node_voltages'],allow_pickle=False)
    v=arrays['node_voltages']; time=arrays['timestamps']; executed=arrays['executed_mask']
    if len(steps)!=len(v) or v.ndim!=2 or len(time)!=len(v) or len(executed)!=len(v):
        raise ValueError('trajectory shape mismatch')
    if len(steps)!=summary['planned_steps'] or int(executed.sum())!=summary['executed_steps']:
        raise ValueError('planned/executed denominators differ from trajectories')
    csv_executed=steps['executed'].astype(str).str.lower().eq('true').to_numpy()
    if not np.array_equal(csv_executed,executed): raise ValueError('execution mask mismatch')
    if not np.array_equal(pd.to_datetime(steps.timestamp).to_numpy(dtype='datetime64[ns]'),time.astype('datetime64[ns]')):
        raise ValueError('CSV and NPZ timestamps differ')
    days=sorted(steps.day_index.unique().tolist())
    if required_days is not None and days!=required_days: raise ValueError('wrong evaluation dates')
    for day in days:
        idx=np.flatnonzero(steps.day_index.to_numpy()==day); ts=time[idx].astype('datetime64[m]')
        if len(idx)!=480 or not np.all(np.diff(ts)==np.timedelta64(3,'m')):
            raise ValueError('each day must retain all 480 contiguous three-minute points')
        if ts[0]!=ts[0].astype('datetime64[D]'): raise ValueError('day does not start at midnight')
    if not np.all(np.isfinite(v[executed])) or not np.all(np.isnan(v[~executed])):
        raise ValueError('failed/successful voltage values violate the NaN convention')
    vrate=np.ones(len(v)); vrate[executed]=np.mean((v[executed]<.95)|(v[executed]>1.05),axis=1)
    if not np.allclose(vrate,steps.vrate.to_numpy(),atol=1e-12,rtol=0):
        raise ValueError('recorded VRate differs from physical voltages/failure convention')
    if not np.isclose(vrate.mean(),summary['vrate'],atol=1e-12,rtol=0):
        raise ValueError('summary VRate differs from all-planned-point mean')
    if 'cr' in steps and 'cr' in summary:
        cr=((vrate==0)&executed).astype(float)
        if (not np.allclose(cr,steps.cr.to_numpy(),atol=1e-12,rtol=0) or
            not np.isclose(cr.mean(),summary['cr'],atol=1e-12,rtol=0)):
            raise ValueError('CR differs from all-bus physical voltage compliance')
    loss=pd.to_numeric(steps.total_line_loss,errors='coerce').to_numpy()
    if not np.all(np.isnan(loss[~executed])): raise ValueError('failed points must not have invented loss power')
    if np.any(loss[np.isfinite(loss)] < -1e-8): raise ValueError('negative passive network loss')
    return dict(summary=summary,steps=steps,voltages=v,timestamps=time,executed=executed,
                bus_order=arrays['bus_order'],loss=loss,days=days,directory=str(directory.resolve()))

def validate_formal_record(evaluation_path,plan):
    path=Path(evaluation_path); meta=read_json(path)
    if meta.get('phase')!='formal': raise ValueError('development/pilot evaluation cannot fill formal evidence')
    validate_protocol_structure(plan)
    if meta.get('method'): raise ValueError('traditional references are not independent training replicates')
    if (meta.get('stress_case')!='clean' or meta.get('nighttime_counterfactual') or
        meta.get('relocation_offset',0)!=0 or meta.get('physical_exit_controller') is not None):
        raise ValueError('non-nominal evaluation does not belong in the primary table')
    prov=meta['provenance']; run=prov['run']
    if run not in plan['runs'] or prov.get('plan_sha256')!=plan['plan_sha256']:
        raise ValueError('evaluation run does not match frozen plan')
    if prov.get('legacy_pilot') or prov.get('checkpoint')!='best':
        raise ValueError('primary reporting requires the validation-selected formal checkpoint')
    report_path=Path(prov['training_report']); report=read_json(report_path)
    manifest_path=report_path.parent/'manifest.json'; manifest=read_json(manifest_path)
    if (report.get('phase')!='formal' or report.get('status')!='completed' or
        report.get('environment_steps')!=plan['protocol']['training_steps']):
        raise ValueError('training is not a completed formal budget')
    if digest(manifest_path)!=prov['training_manifest_sha256'] or manifest.get('plan_sha256')!=plan['plan_sha256']:
        raise ValueError('training manifest hash/plan mismatch')
    if manifest.get('source_sha256')!=plan['source']['source_sha256'] or manifest.get('protocol')!=plan['protocol']:
        raise ValueError('training source/protocol differs from the frozen plan')
    checkpoint_path=report_path.parent/'best_model.pt'
    if digest(checkpoint_path)!=prov['checkpoint_sha256'] or report['weight_sha256']['best']!=prov['checkpoint_sha256']:
        raise ValueError('selected checkpoint hash mismatch')
    rng=manifest['independent_training_rng_domain']
    identity={'domain':'revision-access-41572-independent-training-v1','variant':run['variant'],
              'scenario':run['scenario'],'replicate_seed':int(run['seed'])}
    expected_domain=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if rng.get('identity')!=identity or rng.get('domain_sha256')!=expected_domain:
        raise ValueError('independent training RNG domain is missing or mismatched')
    trajectory=path.parent/'trajectory'
    for key,name in FILES.items():
        if meta.get('artifact_sha256',{}).get(key)!=digest(trajectory/name):
            raise ValueError('trajectory hash mismatch: '+key)
    data=load_trajectory(trajectory,required_days=list(range(1030,1060)))
    s=data['summary']
    if s.get('phase')!='formal' or s.get('performance_claims_allowed') is not True:
        raise ValueError('trajectory is not marked formal')
    if meta['summary']!=s: raise ValueError('evaluation and trajectory summaries differ')
    loss=data['loss']; valid=np.isfinite(loss)&data['executed']
    full_energy=float(loss.sum()*.05) if valid.all() else None
    row={'run_id':run['run_id'],'scenario':run['scenario'],'variant':run['variant'],'seed':int(run['seed']),
         'planned_days':s['planned_days'],'planned_steps':s['planned_steps'],'executed_steps':s['executed_steps'],
         'failed_steps':s['failed_steps'],'vrate':float(s['vrate']),'cr':float(s['cr']),
         'mean_voltage_deviation_pu':s.get('average_voltage_deviation'),
         'mean_q_mvar_executed_only':s.get('q_loss'),'mean_loss_mw_executed_only':s.get('total_line_loss'),
         'full_30day_energy_mwh':full_energy,
         'observed_energy_mwh':float(loss[valid].sum()*.05) if valid.any() else None,
         'rng_domain_sha256':expected_domain,'evaluation_json':str(path.resolve()),
         'evaluation_sha256':digest(path),'trajectory_directory':str(trajectory.resolve()),
         'data_sha256':prov['data_sha256'],'wall_training_seconds':report.get('wall_seconds'),
         'update_counts':report.get('update_counts'), 'training_completed':True,
         'training_failure':False, 'safety_values_are_conservative_penalties':False}
    return row

def collect_formal(plan,root):
    gaps=[]; valid={}; skipped=[]
    if plan.get('status')!='frozen': gaps.append('protocol is not frozen')
    if plan.get('protocol',{}).get('phase')!='formal': gaps.append('protocol phase is not formal')
    if plan.get('plan_sha256')!=canonical({k:v for k,v in plan.items() if k!='plan_sha256'}):
        gaps.append('frozen protocol hash is absent or invalid')
    try:
        # Reporting can inspect archived results after code changes, but it may
        # not accept a self-signed shortened or unchecked "formal" experiment.
        validate_frozen_plan(plan,verify_source=False)
    except (KeyError,TypeError,ValueError,FileNotFoundError) as exc:
        gaps.append('formal structure/evidence validation failed: '+str(exc))
    expected={r['run_id']:r for r in plan.get('runs',[])}
    if len(expected)!=len(plan.get('runs',[])): gaps.append('duplicate planned run IDs')
    queue_failures=[]
    if (Path(root)/'queue_identity.json').exists():
        # Only the immutable queue ledger can identify a completed attempt.
        # Failed/retried attempts remain on disk but cannot be cherry-picked.
        try:
            from experiments.revision_evaluation_queue import collect_verified_results
            queue_rows=collect_verified_results(plan,root)
            primary=[r for r in queue_rows if r['job']['role']=='primary_best_clean']
            evaluation_paths=[Path(r['evaluation_json']) for r in primary if r['status']=='completed']
            queue_failures=[r['failure'] for r in primary if r['status']!='completed']
        except (KeyError,TypeError,ValueError,FileNotFoundError) as exc:
            gaps.append(f'formal evaluation queue is incomplete or invalid: {exc}')
            evaluation_paths=[]
        failure_paths=[]
    else:
        evaluation_paths=sorted(Path(root).rglob('evaluation.json'))
        failure_paths=sorted(Path(root).rglob('training_failure.json'))
    for path in evaluation_paths:
        try:
            meta=read_json(path)
            if (meta.get('phase')!='formal' or meta.get('method') or meta.get('stress_case')!='clean' or
                meta.get('nighttime_counterfactual') or meta.get('relocation_offset',0)!=0 or
                meta.get('physical_exit_controller') is not None or
                meta.get('provenance',{}).get('checkpoint')!='best'):
                skipped.append({'file':str(path),'reason':'not a nominal formal learned-policy evaluation'})
                continue
            row=validate_formal_record(path,plan)
            if row['run_id'] in valid: raise ValueError('duplicate nominal formal evaluation; no latest-result selection is allowed')
            valid[row['run_id']]=row
        except (KeyError,TypeError,ValueError,FileNotFoundError) as exc:
            gaps.append(f'{path}: {exc}')
    for path in failure_paths:
        try:
            row=validate_failure_record(path,plan)
            if row['run_id'] in valid:
                raise ValueError('duplicate completed/failed seed record; no outcome selection is allowed')
            valid[row['run_id']]=row
        except (KeyError,TypeError,ValueError,FileNotFoundError) as exc:
            gaps.append(f'{path}: {exc}')
    for row in queue_failures:
        if row['run_id'] in valid:
            gaps.append('duplicate completed/failed queue seed: '+row['run_id'])
        else:
            valid[row['run_id']]=row
    missing=sorted(set(expected)-set(valid))
    groups=defaultdict(list)
    for run in expected.values(): groups[(run['scenario'],run['variant'])].append(run['seed'])
    for group,seeds in groups.items():
        if len(seeds)<10 or len(set(seeds))!=len(seeds) or any(s>=100 for s in seeds):
            gaps.append(f'{group}: needs at least 10 unique formal seed identities, disjoint from development')
        rows=[r for r in valid.values() if (r['scenario'],r['variant'])==group]
        if len(rows)==len(seeds):
            try: validate_seed_records(rows,required_seeds=tuple(seeds))
            except ValueError as exc: gaps.append(f'{group}: {exc}')
    scenarios={key[0] for key in groups}
    comparisons=plan.get('protocol',{}).get('planned_comparisons_per_network',[])
    if len(comparisons)*len(scenarios)!=8:
        gaps.append('the full eight-contrast Holm family is not registered')
    for scenario in scenarios:
        for pair in comparisons:
            if len(pair)!=2 or any((scenario,variant) not in groups for variant in pair):
                gaps.append(f'{scenario}: a primary contrast arm is missing from the registered runs')
    domains=[r['rng_domain_sha256'] for r in valid.values()]
    if len(domains)!=len(set(domains)): gaps.append('independent training RNG domains reused')
    for scenario in {r['scenario'] for r in valid.values()}:
        hashes=[r['data_sha256'] for r in valid.values() if r['scenario']==scenario]
        if any(h!=hashes[0] for h in hashes): gaps.append(f'{scenario}: different raw data across compared seeds')
    if not expected: gaps.append('protocol contains no registered training runs')
    return list(valid.values()),dict(status='incomplete' if gaps or missing else 'complete',
        expected_training_runs=len(expected),verified_formal_runs=sum(not r['training_failure'] for r in valid.values()),
        accounted_training_seed_count=len(valid),reviewed_training_failures=sum(r['training_failure'] for r in valid.values()),missing_run_ids=missing,
        invalid_or_unfrozen_reasons=gaps,excluded_evaluations=skipped)

def plotting():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_path=font_manager.findfont('Times New Roman',fallback_to_default=False)
    matplotlib.rcParams.update({'font.family':'Times New Roman','font.size':10,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,
        'axes.spines.right':False,'mathtext.fontset':'stix'})
    return plt,font_path

def save_figure(fig,output,name):
    fig.savefig(output/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(output/(name+'.png'),bbox_inches='tight',dpi=180)

def plot_trajectory(data,day,output,name,label):
    plt,_=plotting()
    from matplotlib.colors import TwoSlopeNorm
    idx=np.flatnonzero(data['steps'].day_index.to_numpy()==day)
    if len(idx)!=480: raise ValueError('selected trajectory day is not complete')
    v=data['voltages'][idx]; loss=data['loss'][idx]; executed=data['executed'][idx]
    # A common fixed voltage color scale supports cross-case visual comparisons.
    cmap=plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#999999')
    fig,(ax,loss_ax)=plt.subplots(2,1,figsize=(8.0,5.5),gridspec_kw={'height_ratios':[3,1]},sharex=True,layout='constrained')
    im=ax.imshow(v.T,origin='lower',aspect='auto',extent=[0,24,-.5,v.shape[1]-.5],
                 cmap=cmap,norm=TwoSlopeNorm(vmin=.85,vcenter=1.,vmax=1.15),interpolation='nearest')
    # Threshold contours remain informative in monochrome reproductions.
    finite=v[np.isfinite(v)]
    if len(finite):
        for limit,style in ((.95,'--'),(1.05,'-')):
            if finite.min()<limit<finite.max():
                ax.contour((np.arange(480)+.5)*.05,np.arange(v.shape[1]),np.ma.masked_invalid(v.T),
                           levels=[limit],colors='black',linewidths=.45,linestyles=style)
    ticks=np.unique(np.linspace(0,v.shape[1]-1,min(8,v.shape[1])).astype(int))
    ax.set_yticks(ticks,[str(data['bus_order'][i]) for i in ticks]); ax.set_ylabel('Bus index')
    fig.colorbar(im,ax=ax,label='Voltage [p.u.]',extend='both')
    hours=np.arange(480)*.05
    loss_ax.plot(hours,loss,color=COLORS[0],linestyle='-',marker='o',markevery=40,markersize=2.5,linewidth=1)
    for t in hours[~executed]: loss_ax.axvspan(t,t+.05,color='#999999',alpha=.7,linewidth=0)
    loss_ax.set(xlabel='Hour of day',ylabel='Line loss [MW]',xlim=(0,24),xticks=np.arange(0,25,3))
    complete=executed.all() and np.isfinite(loss).all()
    valid=executed&np.isfinite(loss)
    observed=float(loss[valid].sum()*.05) if valid.any() else None
    energy=('No solved points; loss energy unavailable' if observed is None else
            f'24-hour energy: {observed:.3f} MWh' if complete else
            f'Observed subtotal: {observed:.3f} MWh; full-day energy unavailable')
    if observed is None: loss_ax.set_ylim(0,1)
    loss_ax.text(.99,.94,energy,transform=loss_ax.transAxes,ha='right',va='top',fontsize=8)
    ax.set_title(label+f' | day {day}\nDashed/solid contours: 0.95/1.05 p.u.; grey: non-convergent/missing',fontsize=10)
    save_figure(fig,output,name); plt.close(fig)
    return dict(day=int(day),executed_points=int(executed.sum()),planned_points=480,
                full_day_energy_mwh=observed if complete else None,
                observed_subtotal_mwh=observed,voltage_color_limits=[.85,1.,1.15],
                values_outside_color_limits_are_not_clipped_in_source=True)

def aggregate_and_plot(rows,plan,output):
    plt,font_path=plotting()
    groups=defaultdict(list)
    for r in rows: groups[(r['scenario'],r['variant'])].append(r)
    summaries={}; raw=[]
    for (scenario,variant),records in sorted(groups.items()):
        records.sort(key=lambda r:r['seed']); raw.extend(records)
        metrics={}
        for key in ('vrate','cr','mean_voltage_deviation_pu','mean_q_mvar_executed_only',
                    'mean_loss_mw_executed_only','full_30day_energy_mwh'):
            values=[r.get(key) for r in records]
            if all(v is not None and np.isfinite(v) for v in values): metrics[key]=seed_summary(values)
            else: metrics[key]={'available_seed_count':sum(v is not None and np.isfinite(v) for v in values),
                                'mean':None,'reason':'missing physical values; no complete-seed aggregate is imputed'}
        metrics['training_outcomes']={'planned_seeds':len(records),
            'completed_training_seeds':sum(not r.get('training_failure',False) for r in records),
            'reviewed_numerical_failures':sum(r.get('training_failure',False) for r in records),
            'failure_scoring_is_operational_penalty_not_voltage_measurement':True}
        summaries[scenario+'|'+variant]=metrics
    comparisons=[]
    declared=plan['protocol'].get('planned_comparisons_per_network',[])
    scenarios=sorted({r['scenario'] for r in rows})
    if len(declared)*len(scenarios)!=8: raise ValueError('primary Holm family must contain the eight declared contrasts')
    for scenario in scenarios:
        for first,second in declared:
            a=[r['vrate']*100 for r in groups[(scenario,first)]]
            b=[r['vrate']*100 for r in groups[(scenario,second)]]
            result=independent_comparison(a,b)
            comparisons.append(dict(scenario=scenario,first=first,second=second,unit='percentage points',**result))
    for c,adjusted in zip(comparisons,holm_adjust([c['p_two_sided'] for c in comparisons])):
        c['p_holm_eight_contrasts']=adjusted
    write_json(output/'seed_summaries.json',summaries); write_json(output/'independent_comparisons.json',comparisons)
    flat=[{k:v for k,v in r.items() if k not in ('data_sha256','update_counts')} for r in raw]
    pd.DataFrame(flat).to_csv(output/'raw_seed_results.csv',index=False,encoding='utf-8-sig')
    table=[r'\begin{table*}[t]',r'\centering\small',
        r'\caption{Formal repeated-run results. VRate/CR retain every planned snapshot; reviewed numerical training failures receive predeclared conservative safety penalties (VRate=100\%, CR=0\%), not imputed voltage measurements. Training-failure counts are reported separately. Loss/Q means use executed snapshots within each seed; full energy is unavailable if any snapshot or training run failed. Intervals are 95\% seed-bootstrap intervals for the mean.}',
        r'\begin{tabular}{llrrrrr}',r'\hline',
        r'Network & Variant & Planned $n$ & Training failures & VRate [\%], 95\% CI & CR [\%] & Loss [MWh] \\',r'\hline']
    for key,m in summaries.items():
        scenario,variant=key.split('|'); v=m['vrate']; lo,hi=v['mean_percentile_bootstrap_95ci']; energy=m['full_30day_energy_mwh']['mean']
        energy_text='unavailable' if energy is None else f'{energy:.3f}'
        failed=m['training_outcomes']['reviewed_numerical_failures']
        table.append(f"{tex(scenario_label(scenario))} & {tex(variant_label(variant))} & {v['n_training_seeds']} & {failed} & {v['mean']*100:.3f} [{lo*100:.3f}, {hi*100:.3f}] & {m['cr']['mean']*100:.2f} & {energy_text}"+r' \\')
    table += [r'\hline',r'\end{tabular}',r'\end{table*}']
    (output/'main_results_table.tex').write_text('\n'.join(table),encoding='utf-8')
    for scenario in scenarios:
        variants=sorted(v for s,v in groups if s==scenario)
        fig,ax=plt.subplots(figsize=(9,4),layout='constrained')
        for i,variant in enumerate(variants):
            vals=np.array([r['vrate']*100 for r in groups[(scenario,variant)]])
            stats=summaries[scenario+'|'+variant]['vrate']; ci=np.array(stats['mean_percentile_bootstrap_95ci'])*100; mean=stats['mean']*100
            offsets=np.linspace(-.18,.18,len(vals))
            ax.scatter(i+offsets,vals,color=COLORS[i%8],marker=MARKERS[i%8],s=24,alpha=.85)
            ax.errorbar(i,mean,yerr=[[mean-ci[0]],[ci[1]-mean]],fmt='D',color='black',capsize=4,markersize=4)
        ax.set(xticks=np.arange(len(variants)),xticklabels=variants,ylabel='All-planned-snapshot VRate [%]',
               title=scenario+' | independent training seeds; black diamond = mean with 95% CI')
        ax.tick_params(axis='x',rotation=25); ax.grid(axis='y',alpha=.25)
        save_figure(fig,output,scenario+'_seed_vrate'); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    bound=max(abs(x) for c in comparisons for x in c['difference_bootstrap_95ci'])
    bound=max(bound,.01)*1.1
    for i,c in enumerate(comparisons):
        mid=c['difference_first_minus_second']; lo,hi=c['difference_bootstrap_95ci']
        ax.errorbar(mid,i,xerr=[[mid-lo],[hi-mid]],fmt=MARKERS[i%8],color=COLORS[i%8],capsize=3)
    ax.axvline(0,color='black',linestyle='--',linewidth=.8)
    ax.set(yticks=np.arange(len(comparisons)),yticklabels=[c['scenario']+' '+c['first']+' - '+c['second'] for c in comparisons],
           xlabel='Mean VRate difference [percentage points]; negative favours first arm',xlim=(-bound,bound),
           title='Independent-group contrasts, seed-bootstrap 95% CI; no negative-value clipping')
    save_figure(fig,output,'independent_contrasts'); plt.close(fig)
    trajectories=[]
    for (scenario,variant),records in sorted(groups.items()):
        chosen=min(records,key=lambda r:r['seed'])
        if chosen.get('training_failure',False):
            trajectories.append(dict(scenario=scenario,variant=variant,seed=chosen['seed'],
                status='unavailable_training_failure',representative_seed_not_replaced=True))
            continue
        data=load_trajectory(chosen['trajectory_directory'],required_days=list(range(1030,1060)))
        info=plot_trajectory(data,1030,output,scenario+'_'+variant+'_24h',
            'FORMAL DRAFT | '+scenario+' | '+variant+f" | seed {chosen['seed']}")
        trajectories.append(dict(scenario=scenario,variant=variant,seed=chosen['seed'],**info))
    write_json(output/'trajectory_figure_manifest.json',dict(selection_rule='first predeclared test day (1030), smallest declared seed, every variant; no best-case selection',figures=trajectories))
    write_json(output/'report_manifest.json',dict(status='formal_draft_generated',reporter_sha256=digest(__file__),
        statistics_sha256=digest(ROOT/'experiments/revision_statistics.py'),plan_sha256=plan['plan_sha256'],
        font='Times New Roman',font_file=font_path,evaluation_files={r['evaluation_json']:r['evaluation_sha256'] for r in rows},
        independent_training_seed_unit=True,holm_family_size=8,
        reviewed_training_failures=sum(r.get('training_failure',False) for r in rows),
        failure_accounting_sha256=digest(ROOT/'experiments/revision_failure_accounting.py'),
        final_submission_ready=False))

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',choices=['formal','pilot'],default='formal')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--evaluations-root',type=Path,default=ROOT/'exp/revision_access_41572')
    parser.add_argument('--trajectory',type=Path)
    parser.add_argument('--day',type=int,default=1000)
    parser.add_argument('--label',default='implementation pilot')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv); output=fresh_output(args.output)
    if args.mode=='pilot':
        if args.trajectory is None: parser.error('--trajectory is required in pilot mode')
        data=load_trajectory(args.trajectory)
        if data['summary'].get('phase')=='formal': raise ValueError('pilot mode cannot relabel formal results')
        if not all(1000<=d<1030 for d in data['days']): raise ValueError('pilot preview accepts validation days only')
        info=plot_trajectory(data,args.day,output,'PILOT_ONLY_24h','DEVELOPMENT / PILOT ONLY | '+args.label)
        write_json(output/'pilot_figure_manifest.json',dict(phase='development_visualization_only',
            reporter_sha256=digest(__file__),source=str(args.trajectory.resolve()),
            source_sha256={k:digest(args.trajectory/v) for k,v in FILES.items()},
            formal_performance_claims_allowed=False,**info))
        return 0
    if args.plan is None or not args.plan.exists():
        report=dict(status='incomplete',missing_run_ids=[],invalid_or_unfrozen_reasons=['no readable formal plan supplied'],verified_formal_runs=0)
        rows=[]
    else:
        plan=read_json(args.plan); rows,report=collect_formal(plan,args.evaluations_root)
    report['reporter_sha256']=digest(__file__)
    if report['status']!='complete':
        write_json(output/'gap_report.json',report)
        lines=['# Formal evidence incomplete','',f"Verified complete formal runs: {report['verified_formal_runs']}",
               '', 'No numerical results table or formal figure was generated.', '', '## Invalid/unfrozen evidence']
        lines += ['- '+x for x in report.get('invalid_or_unfrozen_reasons',[])]
        lines += ['', '## Missing registered runs']+['- '+x for x in report.get('missing_run_ids',[])]
        (output/'gap_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print(json.dumps({k:v for k,v in report.items() if k not in ('missing_run_ids','excluded_evaluations')},indent=2))
        return 2
    aggregate_and_plot(rows,plan,output)
    print('Formal draft report generated from all registered independent training seeds.')
    return 0

if __name__=='__main__': raise SystemExit(main())
