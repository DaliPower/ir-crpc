"""Export co-located inverter-count variants without moving any electrical bus.

Full input timelines are transformed by a fixed, training-independent split map.
Only days 0..998 determine ratings; the chronological split is not resampled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pandapower as pp

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from experiments.run_revision_pilot import file_hash,json_write
from experiments.revision_pv_layouts import split_inverters
from experiments.revision_provenance import data_hashes,validate_pool_binding

FILES=('model.p','pv_active.csv','load_active.csv','load_reactive.csv')
TARGETS={'case33_3min_final':9,'case141_3min_final':33}


def read_profile(path):
    frame=pd.read_csv(path,index_col=0,parse_dates=True,float_precision='round_trip')
    if not isinstance(frame.index,pd.DatetimeIndex) or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError('profile timestamps must be unique and increasing')
    return frame


def timeline_record(index):
    first=index[0].normalize()
    day=((index-first)/pd.Timedelta(days=1)).to_numpy().astype(int)
    ranges={'statistics_training_prefix':(0,999),'full_day_training':(1,999),
            'guard':(999,1000),'validation':(1000,1030),'formal_test':(1030,1060)}
    segments={}
    for name,(start,end) in ranges.items():
        selected=index[(day>=start)&(day<end)]
        segments[name]={'start_day':start,'end_day_exclusive':end,'samples':len(selected),
            'first_timestamp':None if not len(selected) else selected[0].isoformat(),
            'last_timestamp':None if not len(selected) else selected[-1].isoformat()}
    return {'samples':len(index),'first_timestamp':index[0].isoformat(),'last_timestamp':index[-1].isoformat(),
            'timestamps_sha256':hashlib.sha256(index.asi8.tobytes()).hexdigest(),
            'three_minute_contiguous':bool(np.all(np.diff(index.asi8)==pd.Timedelta(minutes=3).value)),
            'day_zero_complete':bool(first in index),'segments':segments}


def equivalence_residuals(original_net,derived_net,original_pv,derived_pv,original_s,derived_s):
    if not original_pv.index.equals(derived_pv.index):
        raise ValueError('derived timestamps differ from the original')
    buses=sorted(set(original_net.sgen.bus.astype(int))|set(derived_net.sgen.bus.astype(int)))
    rows=[]
    for bus in buses:
        old=np.flatnonzero(original_net.sgen.bus.to_numpy()==bus)
        new=np.flatnonzero(derived_net.sgen.bus.to_numpy()==bus)
        rows.append({'bus_id':int(bus),
            'profile_P_max_abs_residual_at_raw_scale_mw':float(np.max(np.abs(original_pv.iloc[:,old].sum(axis=1).to_numpy()-derived_pv.iloc[:,new].sum(axis=1).to_numpy()))),
            'model_P_abs_residual_mw':float(abs(original_net.sgen.iloc[old].p_mw.sum()-derived_net.sgen.iloc[new].p_mw.sum())),
            'model_Q_abs_residual_mvar':float(abs(original_net.sgen.iloc[old].q_mvar.sum()-derived_net.sgen.iloc[new].q_mvar.sum())),
            'rating_S_abs_residual_mva':float(abs(np.asarray(original_s)[old].sum()-np.asarray(derived_s)[new].sum()))})
    largest=max((v for row in rows for k,v in row.items() if k!='bus_id'),default=0.)
    if largest>1e-10:
        raise ValueError('co-located electrical equivalence residual exceeds tolerance')
    return {'per_bus':rows,'maximum_residual':largest,'tolerance':1e-10,
            'ratings_total_before_mva':float(np.sum(original_s)),'ratings_total_after_mva':float(np.sum(derived_s)),
            'timestamps_identical':True}


def export_dataset(source,output,target_count,*,scenario=None):
    source,output=Path(source).resolve(),Path(output).resolve()
    if output.exists():
        raise FileExistsError('refusing to overwrite a PV-count dataset')
    if source==output or source in output.parents:
        raise ValueError('derived dataset must not be placed inside original data')
    missing=[name for name in FILES if not (source/name).is_file()]
    if missing:
        raise FileNotFoundError('missing source inputs: '+','.join(missing))
    original_hashes={name:file_hash(source/name) for name in FILES}
    net=pp.from_pickle(source/'model.p')
    pv=read_profile(source/'pv_active.csv')
    day_zero=pv.index[0].normalize()
    fitting=pv.index<day_zero+pd.Timedelta(days=999)
    ratings=pv.loc[fitting].max().to_numpy()*1.5*1.2
    if pv.shape[1]!=len(net.sgen):
        raise ValueError('PV columns do not match original generator order')
    for name in ('load_active.csv','load_reactive.csv'):
        times=pd.DatetimeIndex(pd.to_datetime(pd.read_csv(source/name,usecols=[0]).iloc[:,0]))
        if not pv.index.equals(times):
            raise ValueError('source load/PV timelines do not match')
    derived_net,derived_pv,derived_s,mapping=split_inverters(net,pv,ratings,target_count)
    output.mkdir(parents=True)
    data=output/'data'
    data.mkdir()
    pp.to_pickle(derived_net,str(data/'model.p'))
    derived_pv.to_csv(data/'pv_active.csv',index_label=pv.index.name or 'time',float_format='%.17g')
    for name in ('load_active.csv','load_reactive.csv'):
        shutil.copyfile(source/name,data/name)
    # Verify the actual serialized inputs, not merely in-memory construction.
    written_pv=read_profile(data/'pv_active.csv')
    written_net=pp.from_pickle(data/'model.p')
    equivalence=equivalence_residuals(net,written_net,pv,written_pv,ratings,derived_s)
    actual_hashes=data_hashes(data)
    for name in ('load_active.csv','load_reactive.csv'):
        if actual_hashes[name]!=original_hashes[name]:
            raise AssertionError('a copied load profile changed')
    if {name:file_hash(source/name) for name in FILES}!=original_hashes:
        raise RuntimeError('source inputs changed during export')
    manifest={'schema':1,'status':'exported_and_serialization_verified',
        'scenario':scenario or source.name,'variant_kind':'co_located_controller_count_only',
        'spatial_distribution_changed':False,'topology_changed':False,
        'original_agent_count':len(net.sgen),'agent_count':int(target_count),
        'source_directory':str(source),'data_directory':str(data),
        'source_data_sha256':original_hashes,'data_sha256':actual_hashes,
        'source_sgen_index':net.sgen.index.tolist(),'source_pv_columns':pv.columns.tolist(),
        'mapping':mapping,'original_s_max_mva':ratings.tolist(),'s_max_mva':derived_s.tolist(),
        'ratings_rule':'1.2 * max(raw PV over day<999) * reference kappa 1.5, then split by constant shares',
        'source_timeline':timeline_record(pv.index),'derived_timeline':timeline_record(written_pv.index),
        'equivalence':equivalence,
        'uncertainty_rule_required':'One PV source-noise draw per original device, shared by its split children; each child retains its share-scaled standard deviation. Load noise remains unchanged.',
        'original_Q_mapping_rule':'q_child=share*q_parent preserves per-bus Q; independent child actions have the same aggregate feasible Q interval at fixed proportional P/S.',
        'exporter_sha256':file_hash(Path(__file__)),
        'layout_source_sha256':file_hash(ROOT/'experiments/revision_pv_layouts.py')}
    json_write(output/'dataset_manifest.json',manifest)
    json_write(output/'bus_equivalence.json',equivalence)
    return manifest


def validate_dataset_manifest(path,*,verify_source=True):
    path=Path(path).resolve()
    manifest=json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('status')!='exported_and_serialization_verified' or manifest.get('variant_kind')!='co_located_controller_count_only':
        raise ValueError('unsupported or incomplete derived dataset')
    if data_hashes(manifest['data_directory'])!=manifest['data_sha256']:
        raise ValueError('derived data changed after export')
    if verify_source and {name:file_hash(Path(manifest['source_directory'])/name) for name in FILES}!=manifest['source_data_sha256']:
        raise ValueError('original data changed after export')
    if manifest['source_timeline']!=manifest['derived_timeline']:
        raise ValueError('derived chronological split changed')
    if manifest['equivalence']['maximum_residual']>manifest['equivalence']['tolerance']:
        raise ValueError('dataset equivalence certificate failed')
    mapping=manifest['mapping']
    if [m['new_agent_id'] for m in mapping]!=list(range(manifest['agent_count'])):
        raise ValueError('derived agent ordering is invalid')
    totals=np.zeros(manifest['original_agent_count'])
    for child in mapping:
        parent=child['original_agent_id']
        if not 0<=parent<len(totals) or child['share'] not in (.5,1.):
            raise ValueError('invalid parent/share mapping')
        totals[parent]+=child['share']
    if not np.array_equal(totals,np.ones_like(totals)):
        raise ValueError('child shares do not sum to one for every parent')
    expected=[manifest['original_s_max_mva'][m['original_agent_id']]*m['share'] for m in mapping]
    if not np.allclose(expected,manifest['s_max_mva'],atol=1e-12,rtol=0):
        raise ValueError('derived ratings differ from original shares')
    return manifest


def derive_equivalent_pool(original_pool,dataset_manifest,output):
    output=Path(output).resolve()
    if output.exists():
        raise FileExistsError('refusing to overwrite a derived screening pool')
    source=validate_pool_binding(original_pool)
    dataset=validate_dataset_manifest(dataset_manifest)
    if source['data_sha256']!=dataset['source_data_sha256']:
        raise ValueError('screening pool and exported dataset have different original inputs')
    if not np.allclose(source['s_max_mva'],dataset['original_s_max_mva'],atol=1e-12,rtol=0):
        raise ValueError('screened and exported original ratings differ')
    result=dict(source,schema=3,phase='training_only_screening_inherited_by_colocated_equivalence',
        data_directory=dataset['data_directory'],data_sha256=dataset['data_sha256'],s_max_mva=dataset['s_max_mva'],
        parent_bound_pool={'path':str(Path(original_pool).resolve()),'sha256':file_hash(Path(original_pool))},
        count_dataset_manifest={'path':str(Path(dataset_manifest).resolve()),'sha256':file_hash(Path(dataset_manifest))},
        screening_reused_not_rerun=True,inheritance_basis='All serialized PV samples preserve each bus P, load files are byte-identical, zero Q and fixed network retain the same screened electrical state.',
        donor_selection_independent_of_outcomes=True)
    json_write(output,result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,required=True)
    parser.add_argument('--pool-root',type=Path,required=True)
    args=parser.parse_args(argv)
    root=args.output_root.resolve()
    if (ROOT/'exp/revision_access_41572').resolve() not in root.parents or root.exists():
        raise ValueError('output-root must be a fresh child of the revision evidence tree')
    root.mkdir(parents=True)
    outputs={}
    for scenario,count in TARGETS.items():
        destination=root/(scenario+'_pv'+str(count))
        manifest=export_dataset(ROOT/'environments/var_voltage_control/data'/scenario,destination,count,scenario=scenario)
        derive_equivalent_pool(args.pool_root/(scenario+'_pool.json'),destination/'dataset_manifest.json',destination/'derived_pool.json')
        outputs[scenario]={'dataset_manifest':str(destination/'dataset_manifest.json'),'pool':str(destination/'derived_pool.json')}
        print(json.dumps({'scenario':scenario,'agents':count,'max_residual':manifest['equivalence']['maximum_residual']}),flush=True)
    json_write(root/'export_index.json',outputs)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
