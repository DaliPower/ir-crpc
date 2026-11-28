"""Reconstructable revision evaluation and observation-only stress conditions.

Formal evaluation requires a frozen plan, completed formal training, matching
data/checkpoint hashes and all 30 final-test days. Development is validation-only.
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_revision_pilot import file_hash, finite_json, json_write
from experiments.revision_provenance import training_source_manifest
from experiments.revision_run_plan import canonical_hash, validate_frozen_plan
from experiments.fixed_test_protocol import evaluate_policy_fixed_days, evaluate_controller_fixed_days, write_fixed_test_artifacts
from environments.var_voltage_control.voltage_control_env import VoltageControl


STRESS_CASES = {
    'clean': {},
    'voltage_noise_0.001': {'voltage_std': .001},
    'voltage_noise_0.005': {'voltage_std': .005},
    'power_noise_0.01': {'power_rating_fraction': .01},
    'power_noise_0.05': {'power_rating_fraction': .05},
    'remote_stale_0': {'remote_delay_steps': 0},
    'remote_stale_1': {'remote_delay_steps': 1},
    'remote_stale_2': {'remote_delay_steps': 2},
    'remote_missing_0.05': {'remote_packet_loss': .05},
    'remote_missing_0.10': {'remote_packet_loss': .10},
    'remote_missing_burst5': {'burst_start_step': 120, 'burst_length': 5},
    'controller_0_exit': {'disabled_controller': 0},
}


def evaluation_source_manifest():
    source = training_source_manifest()
    for relative in ('experiments/revision_evaluation.py', 'experiments/revision_pv_layouts.py',
                     'experiments/run_q1_fixed_test_traditional_baselines.py',
                     'experiments/traditional_action_limits.py', 'experiments/fixed_test_protocol.py',
                     'experiments/revision_provenance.py', 'experiments/revision_evaluation_queue.py',
                     'experiments/revision_failure_accounting.py', 'experiments/revision_stress_statistics.py',
                     'experiments/revision_statistics.py'):
        source['source_sha256'][relative] = file_hash(ROOT/relative)
    source['scope'] = 'training dependencies plus explicit revision evaluation, conventional controls and PV-layout implementations'
    return source


class RevisionEvaluationEnv(VoltageControl):
    """Evaluation-only physical variants; original network/profile files stay intact."""
    def __init__(self, config, *, relocation_offset=0, physical_exit_controller=None):
        self.relocation_offset = relocation_offset
        self.relocation_mapping = []
        self.physical_exit_controller = physical_exit_controller
        super().__init__(config)

    def _load_network(self):
        net = super()._load_network()
        disabled = self.physical_exit_controller
        if disabled is not None and (not isinstance(disabled,int) or not 0 <= disabled < len(net.sgen)):
            raise ValueError('physical inverter outage index does not exist')
        if self.relocation_offset:
            from experiments.revision_pv_layouts import relocate_within_zones
            net, self.relocation_mapping = relocate_within_zones(net,self.relocation_offset)
        return net

    def _fit_input_statistics(self):
        super()._fit_input_statistics()
        if self.physical_exit_controller is not None:
            self.pv_std[self.physical_exit_controller] = 0.

    def _set_reactive_power_boundary(self):
        super()._set_reactive_power_boundary()
        self.installed_ratings_before_outage = self.s_max.copy()
        if self.physical_exit_controller is not None:
            self.s_max[self.physical_exit_controller] = 0.

    def _get_pv_history(self):
        history = super()._get_pv_history()
        if self.physical_exit_controller is not None:
            history = history.copy()
            history[:, self.physical_exit_controller] = 0.
        return history

    def _set_demand_and_pv(self, add_noise=True):
        super()._set_demand_and_pv(add_noise=add_noise)
        if self.physical_exit_controller is not None:
            self.powergrid.sgen.iloc[self.physical_exit_controller,self.powergrid.sgen.columns.get_loc('q_mvar')] = 0.


def validate_evaluation_request(phase, days, points=480):
    if points != 480:
        raise ValueError('revision evaluation requires 480 full-day points')
    if not days or days != sorted(set(days)):
        raise ValueError('evaluation days must be unique and sorted')
    if phase == 'formal':
        if days != list(range(1030, 1060)):
            raise ValueError('formal evaluation requires every day 1030..1059')
    elif phase == 'development':
        if not all(1000 <= day < 1030 for day in days):
            raise ValueError('development evaluation accepts validation days 1000..1029 only')
    else:
        raise ValueError('unknown evaluation phase')


def observation_layout(env):
    """Masks follow the actual distributed get_obs append order, not YAML order.

    The local meter consists of own PV/Q and own-bus demand/V/angle. Other
    bus measurements within the same zone are received remotely. Zero padding
    is neither measured nor communicated. History other than one is rejected.
    """
    if env.args.mode != 'distributed' or int(env.history) != 1:
        raise ValueError('stress masks currently require distributed mode and history=1')
    count, width = int(env.n_agents), int(env.obs_size)
    valid = np.zeros((count, width), bool)
    remote = np.zeros_like(valid)
    voltage = np.zeros_like(valid)
    power_scale = np.zeros((count, width), float)
    descriptions = []
    for agent, (_, inverter) in enumerate(env.powergrid.sgen.iterrows()):
        buses = env.powergrid.bus.sort_index().loc[lambda b: b.zone == inverter['name']].index.to_numpy()
        own = buses == inverter['bus']
        offset, channels = 0, []
        def append(kind, number, remote_flags, *, is_voltage=False, is_power=False):
            nonlocal offset
            end = offset + number
            if end > width:
                raise ValueError('observation layout exceeds recorded policy width')
            valid[agent, offset:end] = True
            remote[agent, offset:end] = remote_flags
            voltage[agent, offset:end] = is_voltage
            if is_power:
                power_scale[agent, offset:end] = env.s_max[agent]
            channels.append(dict(kind=kind, start=offset, end_exclusive=end))
            offset = end
        if 'demand' in env.state_space:
            append('load_p_mw', len(buses), ~own, is_power=True)
            append('load_q_mvar', len(buses), ~own, is_power=True)
        if 'pv' in env.state_space:
            append('own_pv_mw', 1, False, is_power=True)
        if 'reactive' in env.state_space:
            append('own_q_mvar', 1, False, is_power=True)
        if 'vm_pu' in env.state_space:
            append('bus_vm_pu', len(buses), ~own, is_voltage=True)
        if 'va_degree' in env.state_space:
            append('bus_angle_radian', len(buses), ~own)
        descriptions.append(dict(agent=agent, bus=int(inverter['bus']), zone=str(inverter['name']),
                                 observed_buses=buses.tolist(), unpadded_length=offset, channels=channels))
    return dict(valid=valid, remote=remote, voltage=voltage, power_scale=power_scale,
                schema=descriptions,
                power_noise_reference='Each agent uses its own fixed synthetic inverter S rating as the MW/Mvar sensor-error reference for all its power channels.',
                remote_definition='Same-zone bus measurements except the inverter own bus; own PV/Q are local; padding excluded.')


class ObservationStress:
    """Sensor/communication transform that never mutates physical grid inputs."""
    def __init__(self, layout, specification=None, seed=0):
        self.layout = layout
        self.spec = dict(specification or {})
        allowed = {'voltage_std','power_rating_fraction','remote_delay_steps','remote_packet_loss',
                   'burst_start_step','burst_length','disabled_controller'}
        if set(self.spec) - allowed:
            raise ValueError('unknown stress field')
        for key in ('voltage_std','power_rating_fraction'):
            if not np.isfinite(self.spec.get(key,0)) or self.spec.get(key,0) < 0:
                raise ValueError('noise scales must be finite and nonnegative')
        if self.spec.get('remote_delay_steps',0) not in (0,1,2):
            raise ValueError('remote delay must be 0, 1 or 2 three-minute steps')
        if not 0 <= self.spec.get('remote_packet_loss',0) <= 1:
            raise ValueError('packet loss probability must lie in [0,1]')
        for key in ('burst_start_step', 'burst_length'):
            if self.spec.get(key,0) < 0 or int(self.spec.get(key,0)) != self.spec.get(key,0):
                raise ValueError('burst time and length must be nonnegative integers')
        disabled = self.spec.get('disabled_controller')
        if disabled is not None and (not isinstance(disabled,int) or not 0 <= disabled < len(layout['valid'])):
            raise ValueError('disabled controller does not exist')
        self.seed = int(seed)
        self.reset(0)

    def reset(self, day):
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(day)]))
        self.queue = deque(maxlen=self.spec.get('remote_delay_steps',0) + 1)
        self.previous_received = None
        self.cached_step, self.cached = None, None
        self.counts = dict(observation_steps=0, missing_agent_packets=0, delayed_steps=self.spec.get('remote_delay_steps',0))

    def apply(self, obs, step):
        original = np.asarray(obs, dtype=float)
        if original.shape != self.layout['valid'].shape:
            raise ValueError('observation shape changed; stress masks no longer match')
        if self.cached_step == int(step):
            return self.cached.copy().tolist()
        measured = original.copy()
        voltage = self.layout['voltage']
        measured[voltage] += self.rng.normal(0., self.spec.get('voltage_std',0), voltage.sum())
        power_scale = self.layout['power_scale']
        power = power_scale > 0
        measured[power] += self.rng.normal(0., self.spec.get('power_rating_fraction',0), power.sum()) * power_scale[power]
        self.queue.append(measured.copy())
        received = measured.copy()
        remote = self.layout['remote']
        received[remote] = self.queue[0][remote]
        missing = self.rng.random(len(received)) < self.spec.get('remote_packet_loss',0)
        start, duration = self.spec.get('burst_start_step',0), self.spec.get('burst_length',0)
        if start <= step < start + duration:
            missing[:] = True
        packet_mask = remote & missing[:, None]
        # The initial packet has no prior reading: explicitly initialize from
        # the first measurement, and start actual hold-last on later samples.
        if self.previous_received is not None:
            received[packet_mask] = self.previous_received[packet_mask]
            self.counts['missing_agent_packets'] += int(np.sum(missing & remote.any(axis=1)))
        self.previous_received = received.copy()
        self.counts['observation_steps'] += 1
        if not np.array_equal(received[~self.layout['valid']], original[~self.layout['valid']]):
            raise AssertionError('padding was modified by stress injection')
        self.cached_step, self.cached = int(step), received.copy()
        return received.tolist()


class PolicyObservationEnv:
    """Delegates scoring/physics; only policy observations and optional outage differ."""
    def __init__(self, env, stress):
        self.base = env
        self.stress = stress
        self.daily_stress_counts = []

    def __getattr__(self, name):
        return getattr(self.base, name)

    @property
    def args(self):
        return self.base.args

    @args.setter
    def args(self, value):
        self.base.args = value

    def manual_reset(self, day, hour, interval):
        if self.stress.counts['observation_steps']:
            self.daily_stress_counts.append(dict(self.stress.counts))
        observations, state = self.base.manual_reset(day, hour, interval)
        self.stress.reset(day)
        return self.stress.apply(observations, 0), state

    def get_obs(self):
        return self.stress.apply(self.base.get_obs(), self.base.steps)

    def step(self, actions, add_noise=False):
        actual = np.asarray(actions, dtype=float).copy()
        disabled = self.stress.spec.get('disabled_controller')
        if disabled is not None:
            if actual.shape != (self.base.n_agents,):
                raise ValueError('controller outage requires one physical action per inverter')
            actual[disabled] = 0.
        return self.base.step(actual, add_noise=add_noise)


def _checked_output(output):
    output = Path(output).resolve()
    if (ROOT/'exp/revision_access_41572').resolve() not in output.parents:
        raise ValueError('evaluation output must stay in the revision evidence tree')
    if output.exists():
        raise FileExistsError('evaluation output already exists')
    return output


def load_policy_artifacts(run_dir, *, phase, plan=None, checkpoint='best', cpu=True):
    import torch
    from utilities.util import convert
    from models.model_registry import Model
    torch.set_num_threads(1)
    run_dir = Path(run_dir).resolve()
    if checkpoint not in ('best','final'):
        raise ValueError('checkpoint must be best or final')
    manifest = json.loads((run_dir/'manifest.json').read_text(encoding='utf-8'))
    effective = json.loads((run_dir/'effective_configuration.json').read_text(encoding='utf-8'))
    report_path = run_dir/'training_result.json'
    legacy_pilot = not report_path.exists()
    if legacy_pilot:
        report_path = run_dir/'pilot_result.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if report.get('status') != 'completed':
        raise ValueError('only completed training/pilot artifacts can be evaluated')
    run = manifest.get('run', {k: manifest[k] for k in ('scenario','solver','seed') if k in manifest})
    if phase == 'formal':
        if legacy_pilot or plan is None:
            raise ValueError('formal evaluation requires completed formal training and frozen plan')
        validate_frozen_plan(plan)
        if plan['protocol']['phase'] != 'formal' or manifest['protocol']['phase'] != 'formal':
            raise ValueError('development weights cannot support formal results')
        if manifest['plan_sha256'] != plan['plan_sha256'] or run not in plan['runs']:
            raise ValueError('training run does not match frozen plan')
        if (manifest.get('source_sha256') != plan['source']['source_sha256'] or
                manifest.get('protocol') != plan['protocol']):
            raise ValueError('training source/protocol differs from frozen plan')
        if report['environment_steps'] != plan['protocol']['training_steps']:
            raise ValueError('formal training budget is incomplete')
        if not manifest.get('data_sha256'):
            raise ValueError('formal training manifest must include raw data hashes')
        if report.get('phase') != 'formal':
            raise ValueError('training report is not formal')
    elif phase != 'development':
        raise ValueError('unknown evaluation phase')
    checkpoint_path = run_dir/(checkpoint+'_model.pt')
    digest = file_hash(checkpoint_path)
    if report.get('weight_sha256',{}).get(checkpoint) != digest:
        raise ValueError('checkpoint hash differs from completed training report')
    config = dict(manifest['validation_environment'])
    if phase == 'formal':
        protocol = plan['protocol']
        expected_reward = protocol.get('reward_by_scenario',{}).get(run['scenario'],protocol['reward'])
        for name,value in expected_reward.items():
            if config.get(name) != value:
                raise ValueError('recorded evaluation reward differs from frozen protocol')
        if (config['action_scale'] != protocol['action_scales'][run['scenario']] or
            config['action_mapping'] != run['mapping'] or config['pv_scale'] != protocol['evaluation_pv_scale'] or
            config.get('nighttime_reactive_power') != protocol['nighttime_reactive_power']):
            raise ValueError('recorded physical control settings differ from frozen protocol')
    data_root = Path(config['data_path'])
    data_hashes = {p.name:file_hash(p) for p in sorted(data_root.iterdir()) if p.is_file()}
    if manifest.get('data_sha256') and manifest['data_sha256'] != data_hashes:
        raise ValueError('raw data changed since training')
    if phase == 'formal':
        pool = json.loads(Path(plan['pools'][run['scenario']]['path']).read_text(encoding='utf-8'))
        if data_hashes != pool['data_sha256'] or data_root.resolve() != Path(pool['data_directory']).resolve():
            raise ValueError('formal evaluation data differ from the frozen screening pool')
    args_dict = dict(effective.get('args', effective.get('train_args', {})))
    if not args_dict:
        raise ValueError('recorded model arguments missing')
    args_dict['cuda'] = not cpu and torch.cuda.is_available()
    args = convert(args_dict)
    target = Model[run['solver']](args) if args.target else None
    model = Model[run['solver']](args, target) if args.target else Model[run['solver']](args)
    payload = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(payload['model_state_dict'], strict=True)
    model.to(torch.device('cuda' if args.cuda else 'cpu')).eval()
    return model, args, config, dict(run=run, checkpoint=checkpoint, checkpoint_sha256=digest,
                                   checkpoint_episode=payload.get('episode'), training_manifest_sha256=file_hash(run_dir/'manifest.json'),
                                   data_sha256=data_hashes, legacy_pilot=legacy_pilot,
                                   plan_sha256=manifest.get('plan_sha256'), training_report=str(report_path))


def evaluate_run(*, run_dir, output, phase='development', days=None, checkpoint='best',
                 stress_case='clean', stress_seed=41572, nighttime_reactive_power=None,
                 relocation_offset=0, physical_exit_controller=None, plan=None, cpu=True, job_id=None):
    days = list(days if days is not None else (range(1030,1060) if phase == 'formal' else [1000]))
    validate_evaluation_request(phase, days)
    if stress_case not in STRESS_CASES:
        raise ValueError('unknown stress case')
    if phase == 'formal' and stress_case not in (plan or {}).get('protocol',{}).get('evaluation_stress_cases',['clean']):
        raise ValueError('stress case was not declared before protocol freeze')
    job = None
    if phase == 'formal':
        from experiments.revision_evaluation_queue import require_registered_request
        if plan is None:
            raise ValueError('formal evaluation requires a frozen plan')
        run = json.loads((Path(run_dir)/'manifest.json').read_text(encoding='utf-8'))['run']
        job = require_registered_request(plan, job_id, kind='policy', run_id=run['run_id'],
            scenario=run['scenario'], method=None, checkpoint=checkpoint, days=days, points_per_day=480,
            stress_case=stress_case, stress_seed=stress_seed,
            nighttime_reactive_power=nighttime_reactive_power or plan['protocol']['nighttime_reactive_power'],
            relocation_offset=relocation_offset, physical_exit_controller=physical_exit_controller)
    output = _checked_output(output)
    source = evaluation_source_manifest()
    if phase == 'formal' and (plan or {}).get('evaluation_source_sha256') != source['source_sha256']:
        raise ValueError('formal plan must freeze the matching evaluation_source_sha256 before final-test evaluation')
    model, args, config, provenance = load_policy_artifacts(run_dir, phase=phase, plan=plan,
                                                           checkpoint=checkpoint,cpu=cpu)
    trained_night_mode = config.get('nighttime_reactive_power', 'enabled')
    night = nighttime_reactive_power or trained_night_mode
    if night not in ('enabled','disabled'):
        raise ValueError('invalid nighttime reactive-power mode')
    if phase == 'formal' and night not in plan['protocol'].get('evaluation_night_modes',[trained_night_mode]):
        raise ValueError('nighttime counterfactual was not declared before protocol freeze')
    if phase == 'formal':
        if relocation_offset not in plan['protocol'].get('evaluation_relocation_offsets',[0]):
            raise ValueError('PV relocation was not declared before protocol freeze')
        if physical_exit_controller not in plan['protocol'].get('evaluation_physical_exit_controllers',[None]):
            raise ValueError('physical outage was not declared before protocol freeze')
    config.update(episode_limit=480, start_hour=0, start_minute=0, start_day_candidates=days,
                  reset_action=False, add_noise=False, nighttime_reactive_power=night)
    if config.get('statistics_end_day_exclusive') != 999 or config.get('observation_timing') != 'current_pre_control':
        raise ValueError('training artifact does not use the revision physical protocol')
    with contextlib.redirect_stdout(io.StringIO()):
        env = RevisionEvaluationEnv(config,relocation_offset=relocation_offset,
                                    physical_exit_controller=physical_exit_controller)
    try:
        layout = observation_layout(env)
        if env.obs_size != args.obs_size or env.n_agents != args.agent_num:
            raise ValueError('reconstructed observation/action dimensions changed')
        stress = ObservationStress(layout, STRESS_CASES[stress_case], stress_seed)
        wrapper = PolicyObservationEnv(env, stress)
        started = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_policy_fixed_days(env=wrapper, behaviour_net=model, args=args,
                days=days, max_steps=480, start_hour=0, _strict_shape=False)
        if evaluation_source_manifest()['source_sha256'] != source['source_sha256']:
            raise RuntimeError('source changed during evaluation; output is not frozen evidence')
        from experiments.revision_provenance import data_hashes
        if data_hashes(config['data_path']) != provenance['data_sha256']:
            raise RuntimeError('raw data changed during evaluation')
        output.mkdir(parents=True)
        result.summary.update(phase=phase, checkpoint=checkpoint, stress_case=stress_case,
                              nighttime_reactive_power=night, performance_claims_allowed=phase=='formal')
        artifacts = write_fixed_test_artifacts(result, output/'trajectory', 'fixed_test')
        metadata = dict(phase=phase, days=days, points_per_day=480, start_hour=0,
                        evaluation_job=job, evaluation_registry_sha256=(plan or {}).get('evaluation_registry_sha256'),
                        provenance=provenance, source=source, environment_configuration=config,
                        environment_metadata=env.environment_metadata(), stress_case=stress_case,
                        stress_specification=STRESS_CASES[stress_case], stress_seed=stress_seed,
                        stress_counts=wrapper.daily_stress_counts+[stress.counts],
                        observation_layout={k:v for k,v in layout.items() if k not in ('valid','remote','voltage','power_scale')},
                        trained_night_mode=trained_night_mode, evaluation_night_mode=night,
                        nighttime_counterfactual=night!=trained_night_mode,
                        relocation_offset=relocation_offset, relocation_mapping=env.relocation_mapping,
                        physical_exit_controller=physical_exit_controller,
                        physical_exit_rule='P=Q=available S=0, agent retained for fixed observation/action interface',
                        installed_ratings_before_outage=env.installed_ratings_before_outage,
                        sensor_pressure_applied_only_to_policy=True, scoring_uses_physical_measurements=True,
                        delay_step_minutes=3, initial_missing_packet_rule='initialize from first measurement; hold previous received values thereafter',
                        powerflow_failures=getattr(env,'powerflow_failures',[]),
                        wall_seconds=time.perf_counter()-started, summary=result.summary,
                        artifact_sha256={k:file_hash(Path(v)) for k,v in artifacts.items()})
        json_write(output/'evaluation.json', finite_json(metadata))
        np.savez_compressed(output/'observation_masks.npz', **{k:layout[k] for k in ('valid','remote','voltage','power_scale')})
        return metadata
    finally:
        env.close()


def evaluate_traditional(*, scenario, output, days, phase='development', method='droop',
                         nighttime_reactive_power='enabled', plan=None, job_id=None):
    from experiments.run_q1_fixed_test_traditional_baselines import load_env_config, make_env, CONTROLLERS
    validate_evaluation_request(phase, list(days))
    job = None
    if phase == 'formal':
        if plan is None:
            raise ValueError('formal conventional evaluation requires frozen plan')
        validate_frozen_plan(plan)
        if plan['protocol']['phase'] != 'formal':
            raise ValueError('formal conventional evaluation requires a formal protocol')
        if nighttime_reactive_power not in plan['protocol'].get('evaluation_night_modes',[plan['protocol']['nighttime_reactive_power']]):
            raise ValueError('nighttime mode was not declared before protocol freeze')
        from experiments.revision_evaluation_queue import require_registered_request
        job = require_registered_request(plan, job_id, kind='traditional', run_id=None,
            scenario=scenario, method=method, checkpoint=None, days=list(days), points_per_day=480,
            stress_case='clean', stress_seed=41572, nighttime_reactive_power=nighttime_reactive_power,
            relocation_offset=0, physical_exit_controller=None)
    if method not in {'zero','droop','opf'}:
        raise ValueError('unknown traditional controller')
    output = _checked_output(output)
    config = load_env_config(scenario, 1.5, strict_revision=True, max_steps=480,
                             start_hour=0, days=days, nighttime_reactive_power=nighttime_reactive_power)
    if plan:
        config.update(plan['protocol'].get('reward_by_scenario',{}).get(scenario,plan['protocol']['reward']))
        config['action_scale'] = plan['protocol']['action_scales'][scenario]
    source = evaluation_source_manifest()
    if phase == 'formal' and plan.get('evaluation_source_sha256') != source['source_sha256']:
        raise ValueError('formal plan must freeze the matching evaluation_source_sha256 before conventional final-test evaluation')
    from experiments.revision_provenance import data_hashes
    original_data = data_hashes(config['data_path'])
    if phase == 'formal':
        pool = json.loads(Path(plan['pools'][scenario]['path']).read_text(encoding='utf-8'))
        if original_data != pool['data_sha256'] or Path(config['data_path']).resolve() != Path(pool['data_directory']).resolve():
            raise ValueError('conventional evaluation raw data differ from frozen pool')
    env = make_env(config)
    try:
        controller = (lambda current: current._take_action(np.zeros(current.n_agents))) if method == 'zero' else CONTROLLERS[method]
        with contextlib.redirect_stdout(io.StringIO()):
            result = evaluate_controller_fixed_days(env=env, controller=controller,
                days=list(days), max_steps=480,start_hour=0,_strict_shape=False)
        if evaluation_source_manifest()['source_sha256'] != source['source_sha256']:
            raise RuntimeError('source changed during conventional evaluation')
        if data_hashes(config['data_path']) != original_data:
            raise RuntimeError('raw data changed during conventional evaluation')
        output.mkdir(parents=True)
        result.summary.update(phase=phase, method=method, performance_claims_allowed=phase=='formal')
        paths = write_fixed_test_artifacts(result, output/'trajectory', 'fixed_test')
        metadata = dict(phase=phase,method=method,scenario=scenario,days=list(days),points_per_day=480,
                        evaluation_job=job, evaluation_registry_sha256=(plan or {}).get('evaluation_registry_sha256'),
                        plan_sha256=(plan or {}).get('plan_sha256'), source=source, environment_configuration=config,
                        environment_metadata=env.environment_metadata(),summary=result.summary,
                        data_sha256=original_data,
                        artifact_sha256={k:file_hash(Path(v)) for k,v in paths.items()})
        json_write(output/'evaluation.json',finite_json(metadata))
        return metadata
    finally:
        env.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--phase',choices=['development','formal'],default='development')
    parser.add_argument('--days',nargs='+',type=int)
    parser.add_argument('--checkpoint',choices=['best','final'],default='best')
    parser.add_argument('--stress-case',choices=sorted(STRESS_CASES),default='clean')
    parser.add_argument('--stress-seed',type=int,default=41572)
    parser.add_argument('--nighttime-reactive-power',choices=['enabled','disabled'])
    parser.add_argument('--cuda',action='store_true')
    parser.add_argument('--relocation-offset',type=int,default=0)
    parser.add_argument('--physical-exit-controller',type=int)
    parser.add_argument('--job-id',help='required preregistered job ID for formal evaluation')
    args = parser.parse_args(argv)
    plan = json.loads(args.plan.read_text(encoding='utf-8')) if args.plan else None
    result = evaluate_run(run_dir=args.run_dir, output=args.output, phase=args.phase,days=args.days,
        checkpoint=args.checkpoint,stress_case=args.stress_case,stress_seed=args.stress_seed,
        nighttime_reactive_power=args.nighttime_reactive_power,relocation_offset=args.relocation_offset,
        physical_exit_controller=args.physical_exit_controller,plan=plan,cpu=not args.cuda,job_id=args.job_id)
    print(json.dumps(finite_json(result['summary']),ensure_ascii=False,indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
