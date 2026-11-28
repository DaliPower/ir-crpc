"""Full-day training environment driven by a training-only scenario pool."""
from __future__ import annotations

import copy
import numpy as np

from environments.var_voltage_control.voltage_control_env import VoltageControl


class ScenarioTrainingEnv(VoltageControl):
    def __init__(self, config, sampler):
        if config['pv_scale'] != 1.5 or config['capacity_reference_pv_scale'] != 1.5:
            raise ValueError('scenario environment requires the frozen 1.5 reference scale')
        if config['episode_limit'] != 480 or config['start_hour'] != 0:
            raise ValueError('scenario training requires complete midnight-to-midnight days')
        self.scenario_sampler = sampler
        self.current_scenario = None
        initial_sampler_state = sampler.state_dict()
        super().__init__(config)
        # Construction determines dimensions, but is not a training exposure.
        sampler.load_state_dict(initial_sampler_state)

    def _fit_input_statistics(self):
        super()._fit_input_statistics()
        self.reference_pv_std = self.pv_std.copy()

    def reset(self, reset_time=True):
        self.current_scenario = self.scenario_sampler.sample()
        self._episode_start_day = self.current_scenario['day']
        self._episode_start_hour, self._episode_start_interval = 0, 0
        self.pv_std = self.reference_pv_std * (self.current_scenario['pv_scale'] / 1.5)
        return super().reset(reset_time=False)

    def _get_episode_pv_history(self):
        source = super()._get_episode_pv_history()
        return source * (self.current_scenario['pv_scale'] / 1.5)

    def environment_metadata(self):
        result = super().environment_metadata()
        result['scenario_sampling'] = {
            'mode': self.scenario_sampler.mode,
            'risk_mixture': self.scenario_sampler.mixture,
            'pool_sha256': self.scenario_sampler.pool_sha256,
            'current_scenario': copy.deepcopy(self.current_scenario),
            'base_data_pv_scale': 1.5,
            'operating_pv_scale': self.current_scenario['pv_scale'],
            'noise_pv_std_scaled_with_operating_kappa': True,
            'capacity_independent_of_operating_kappa': True,
        }
        return result

    def checkpoint_state_dict(self):
        return {'sampler': self.scenario_sampler.state_dict(),
                'current_scenario': copy.deepcopy(self.current_scenario)}

    def load_checkpoint_state_dict(self, state):
        self.scenario_sampler.load_state_dict(state['sampler'])
        self.current_scenario = copy.deepcopy(state['current_scenario'])
        self.pv_std = self.reference_pv_std * (self.current_scenario['pv_scale'] / 1.5)
