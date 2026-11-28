"""Auditable synthetic PV layout variants, preserving total P/S by construction.

Co-located splitting isolates controller count; within-zone relocation changes
location while preserving each controller's observation dimension. Neither is
a measured physical installation or an unobserved topology transfer.
"""
from __future__ import annotations
import copy
import numpy as np


def split_inverters(net, pv, ratings, target_count):
    """Return a new network/profile/rating mapping, without altering the inputs."""
    import pandas as pd
    count=len(net.sgen)
    if pv.shape[1]!=count or len(ratings)!=count or not count < target_count <= 2*count:
        raise ValueError('one-to-two splitting requires consistent dimensions and N < target <= 2N')
    ratings=np.asarray(ratings,dtype=float)
    if not np.all(np.isfinite(ratings)) or np.any(ratings<0):
        raise ValueError('ratings must be finite and nonnegative')
    # Deterministic bus/index order, independent of performance or test data.
    donors=set(sorted(range(count),key=lambda i:(int(net.sgen.iloc[i].bus),i))[:target_count-count])
    rows,columns,new_ratings,mapping=[],[],[],[]
    for original in range(count):
        pieces=2 if original in donors else 1
        for piece in range(pieces):
            row=net.sgen.iloc[original].copy()
            for name in ('p_mw','q_mvar','sn_mva','min_p_mw','max_p_mw','min_q_mvar','max_q_mvar'):
                if name in row and np.isfinite(row[name]):
                    row[name]/=pieces
            rows.append(row)
            columns.append(pv.iloc[:,original]/pieces)
            new_ratings.append(ratings[original]/pieces)
            mapping.append({'new_agent_id':len(rows)-1,'original_agent_id':original,
                            'share':1/pieces,'bus_id':int(row.bus),'zone':str(row.get('name',''))})
    result=copy.deepcopy(net)
    result.sgen=pd.DataFrame(rows).reset_index(drop=True)
    profile=pd.concat(columns,axis=1)
    profile.columns=[f'pv_{i}' for i in range(target_count)]
    if not np.allclose(profile.sum(axis=1),pv.sum(axis=1),rtol=1e-12,atol=1e-12):
        raise AssertionError('PV total changed during splitting')
    if not np.isclose(sum(new_ratings),sum(ratings),rtol=1e-12,atol=1e-12):
        raise AssertionError('rating total changed during splitting')
    return result,profile,np.asarray(new_ratings),mapping


def relocate_within_zones(net, offset):
    """Predeclared cyclic eligible-bus shifts; zero-shot interface stays fixed."""
    if not isinstance(offset,int) or offset < 1:
        raise ValueError('relocation offset must be a positive integer')
    result=copy.deepcopy(net)
    excluded=set(net.ext_grid.bus.astype(int))
    mapping=[]
    for label,row in result.sgen.iterrows():
        zone=row['name']
        eligible=sorted(int(b) for b in net.bus.index[(net.bus.zone==zone)] if int(b) not in excluded)
        original=int(row.bus)
        if len(eligible)<2 or original not in eligible:
            raise ValueError('zone lacks at least two eligible buses for relocation')
        selected=eligible[(eligible.index(original)+offset)%len(eligible)]
        result.sgen.loc[label,'bus']=selected
        mapping.append({'agent_id':int(label),'zone':str(zone),'original_bus':original,'new_bus':selected})
    if all(m['original_bus']==m['new_bus'] for m in mapping):
        raise ValueError('offset did not change any PV location')
    return result,mapping
