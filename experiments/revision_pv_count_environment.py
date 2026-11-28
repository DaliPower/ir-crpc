"""Co-located count environment with original-device-correlated PV noise.

This is an additive module. Existing running training environments are unchanged.
"""
from __future__ import annotations

import numpy as np
from experiments.revision_training_environment import ScenarioTrainingEnv
from experiments.revision_pv_count_export import validate_dataset_manifest
from environments.var_voltage_control.voltage_control_env import VoltageControl


class ParentPVNoiseStream:
    """Expand only the first (PV) draw; subsequent load draws retain their shape."""
    def __init__(self,source,parent_ids,original_count):
        self.source=source
        self.parent_ids=np.asarray(parent_ids,dtype=int)
        self.original_count=int(original_count)
        if self.parent_ids.ndim!=1 or np.any(self.parent_ids<0) or np.any(self.parent_ids>=self.original_count):
            raise ValueError('invalid PV parent mapping')
        self.calls=0

    def standard_normal(self,size=None,**kwargs):
        self.calls+=1
        if self.calls==1:
            shape=(size,) if isinstance(size,int) else tuple(size)
            if shape!=(len(self.parent_ids),):
                raise ValueError('first source-noise draw no longer matches PV layout')
            parent=self.source.standard_normal(self.original_count,**kwargs)
            return parent[self.parent_ids]
        return self.source.standard_normal(size,**kwargs)

    def __getattr__(self,name):
        return getattr(self.source,name)


def count_environment_config(base_config,manifest_path):
    dataset=validate_dataset_manifest(manifest_path)
    config=dict(base_config)
    config.update(data_path=dataset['data_directory'],inverter_s_max_mva=dataset['s_max_mva'],
        capacity_source='co_located_shares_of_training_only_original_ratings',
        pv_count_manifest=str(manifest_path),
        count_q_normalization='sum_abs_q_over_original_agent_count',
        reference_agent_count=dataset['original_agent_count'],
        pv_count_parent_ids=[m['original_agent_id'] for m in dataset['mapping']],
        pv_count_original_agent_count=dataset['original_agent_count'])
    return config


class CountNoiseMixin:
    def __init__(self,config,*args,**kwargs):
        self.pv_count_parent_ids=np.asarray(config['pv_count_parent_ids'],dtype=int)
        self.pv_count_original_agent_count=int(config['pv_count_original_agent_count'])
        if (config.get('count_q_normalization') != 'sum_abs_q_over_original_agent_count'
                or config.get('reference_agent_count') != self.pv_count_original_agent_count):
            raise ValueError('count Q penalty must retain the original-device normalization')
        super().__init__(config,*args,**kwargs)
        if len(self.pv_count_parent_ids)!=self.n_agents:
            raise ValueError('count metadata and loaded generator number differ')

    def _set_reactive_power_boundary(self):
        super()._set_reactive_power_boundary()
        # Explicit ratings were obtained by splitting synthetic training peaks;
        # preserve the common trainer's equipment-table reference-peak field.
        if self.p_max is None:
            self.p_max=self.s_max/self.factor

    def _set_demand_and_pv(self,add_noise=True):
        if not add_noise:
            return super()._set_demand_and_pv(add_noise=False)
        source=self.rng
        self.rng=ParentPVNoiseStream(source,self.pv_count_parent_ids,self.pv_count_original_agent_count)
        try:
            return super()._set_demand_and_pv(add_noise=True)
        finally:
            self.rng=source

    def environment_metadata(self):
        metadata=super().environment_metadata()
        metadata['co_located_count']={
            'original_agents':self.pv_count_original_agent_count,'agents':self.n_agents,
            'parent_ids':self.pv_count_parent_ids.tolist(),
            'noise_domain':'PV siblings share one original-device half-normal draw; load noise unchanged',
            'q_penalty_normalization':'sum_abs_q_over_original_agent_count',
            'base_q_weight':self.q_weight,
            'effective_q_weight_on_new_device_mean':None if self.q_weight is None else self.q_weight*self.n_agents/self.pv_count_original_agent_count,
            'reference_agent_count':self.pv_count_original_agent_count,
            'spatial_distribution_changed':False}
        return metadata

    def _calc_reward(self,info=None):
        reward,info=super()._calc_reward(info)
        total_abs_q=info['q_loss']*self.n_agents
        info['total_abs_q_mvar']=total_abs_q
        info['q_loss_original_count_normalized']=total_abs_q/self.pv_count_original_agent_count
        if self.q_weight is not None:
            replacement=self.q_weight*info['q_loss_original_count_normalized']
            delta=replacement-info['q_loss_weighted']
            info['q_loss_weighted']=replacement
            info['total_loss']+=delta
            reward-=delta
            info['reward']=reward
        return reward,info


class CountScenarioTrainingEnv(CountNoiseMixin,ScenarioTrainingEnv):
    pass


class CountVoltageControl(CountNoiseMixin,VoltageControl):
    pass
