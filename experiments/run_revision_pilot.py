"""Revision pilots: validation-only evidence, never a formal paper experiment.

Run from the selected worktree. Original checkpoints and final-test dates are
not read. All output directories are fresh and live below the revision pilot
root. A pilot can diagnose execution; it cannot establish method performance.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCENARIOS = ('case33_3min_final', 'case141_3min_final')
STREAM_NAMES = ('initialization', 'learning', 'training_environment',
                'validation_environment', 'replay', 'exploration', 'target_noise')


def derive_seed_streams(seed: int) -> dict[str, int]:
    children = np.random.SeedSequence(int(seed)).spawn(len(STREAM_NAMES))
    return {name: int(child.generate_state(1)[0])
            for name, child in zip(STREAM_NAMES, children)}


def validate_pilot_request(*, episodes: int, validation_days: list[int], steps: int):
    if episodes < 1:
        raise ValueError('episodes must be positive')
    if not validation_days or len(set(validation_days)) != len(validation_days):
        raise ValueError('validation days must be nonempty and unique')
    if not all(1000 <= day < 1030 for day in validation_days):
        raise ValueError('pilots may only evaluate validation days 1000..1029')
    if steps not in (240, 480):
        raise ValueError('pilots require 240 daylight or 480 full-day points')


def validate_output_root(output: Path, *, repository: Path = ROOT) -> Path:
    output = output.resolve()
    boundary = (repository / 'exp' / 'revision_access_41572' / 'pilot').resolve()
    if output == boundary or boundary not in output.parents:
        raise ValueError('output must be a new child of the revision pilot root')
    if output.exists():
        raise FileExistsError(f'refusing to overwrite pilot: {output}')
    return output


def environment_config(scenario: str, seed: int, *, phase: str,
                       points: int = 240, start_hour: int = 6) -> dict:
    if scenario not in SCENARIOS or phase not in ('training', 'validation'):
        raise ValueError('unsupported scenario or phase')
    with (ROOT / 'args/env_args/var_voltage_control.yaml').open(encoding='utf-8') as f:
        config = yaml.safe_load(f)['env_args']
    streams = derive_seed_streams(seed)
    config.update({
        'data_path': str(ROOT / 'environments/var_voltage_control/data' / scenario),
        'mode': 'distributed', 'pv_scale': 1.5, 'action_bias': 0.0,
        'action_scale': 0.8 if scenario.startswith('case33_') else 0.6,
        'voltage_barrier_type': 'l1', 'voltage_weight': 1.0,
        'violation_weight': 0.0, 'q_weight': 0.1,
        'action_mapping': 'capacity_adaptive', 'reset_action': False,
        'seed': streams[f'{phase}_environment'],
        # Day zero lacks 00:00; exclude it only for full-day training.
        'start_day_candidates': list(range(1 if points == 480 else 0, 999))
                                if phase == 'training' else list(range(1000, 1030)),
        'statistics_end_day_exclusive': 999,
        'capacity_reference_pv_scale': 1.5,
        'active_power_overflow': 'reject',
        'nighttime_reactive_power': 'enabled',
        'strict_episode_timestamps': True, 'observation_timing': 'current_pre_control',
        'start_hour': start_hour, 'start_minute': 0,
        'episode_limit': points, 'add_noise': phase == 'training',
    })
    return config


@contextlib.contextmanager
def isolated_validation_rng():
    """A validation call may not advance the training process's RNG streams."""
    import torch
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def json_write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False,
                      default=lambda x: x.item() if isinstance(x, np.generic) else str(x))
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text + '\n', encoding='utf-8')
    os.replace(temp, path)


def finite_json(value):
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def source_manifest() -> dict:
    files = {}
    for folder in ('agents', 'critics', 'learning_algorithms', 'models', 'utilities',
                   'experiments', 'environments', 'args'):
        for path in (ROOT / folder).rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.yaml', '.yml'):
                files[path.relative_to(ROOT).as_posix()] = file_hash(path)
    return {
        'git_revision': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_sha256': files,
    }


def run_pilot(*, scenario: str, solver: str, seed: int, episodes: int,
              validation_days: list[int], output: Path, train_points: int,
              evaluate_full_day: bool, use_cuda: bool):
    import torch
    from tensorboardX import SummaryWriter
    from experiments.run_q1_ml_compare import load_alg_config, make_args, make_env
    from experiments.fixed_test_protocol import evaluate_policy_fixed_days, write_fixed_test_artifacts
    from experiments.risk_aware_checkpointing import CheckpointManager
    from models.model_registry import Model
    from utilities.trainer import PGTrainer

    validate_pilot_request(episodes=episodes, validation_days=validation_days, steps=train_points)
    if solver not in Model:
        raise ValueError(f'solver is not registered: {solver}')
    streams = derive_seed_streams(seed)
    start_hour = 0 if train_points == 480 else 6
    train_config = environment_config(scenario, seed, phase='training',
                                      points=train_points, start_hour=start_hour)
    val_config = environment_config(scenario, seed, phase='validation',
                                    points=train_points, start_hour=start_hour)
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    before_source = source_manifest()
    data_root = Path(train_config['data_path'])
    data_hashes = {p.name: file_hash(p) for p in sorted(data_root.iterdir()) if p.is_file()}
    json_write(output / 'manifest.json', {
        'phase': 'pilot_validation_only', 'performance_claims_allowed': False,
        'scenario': scenario, 'solver': solver, 'seed': seed,
        'seed_streams': streams, 'train_episodes': episodes,
        'solver_noise_isolation': ('independent_exploration_and_td'
            if solver in ('matd3', 'matd3_reference') else 'shared_global_torch_learning_stream'),
        'train_environment': train_config, 'validation_environment': val_config,
        'validation_days': validation_days, 'test_days': [],
        'full_day_evaluation_is_ood': train_points != 480 and evaluate_full_day,
        'data_sha256': data_hashes, **before_source,
    })
    resources, train_rows, evaluations = [], [], []
    try:
        random.seed(streams['initialization'])
        np.random.seed(streams['initialization'])
        torch.manual_seed(streams['initialization'])
        torch.set_num_threads(1)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(streams['initialization'])
        train_env = make_env(train_config)
        resources.append(train_env)
        initial_environment_metadata = train_env.environment_metadata()
        with (output / 'inverter_parameters.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=(
                'agent_id', 'bus_id', 'zone', 's_max_mva', 'synthetic_reference_peak_mw',
                'action_scale', 'capacity_source', 'nighttime_reactive_power'))
            writer.writeheader()
            for agent_id, (_, row) in enumerate(train_env.base_powergrid.sgen.iterrows()):
                writer.writerow({
                    'agent_id': agent_id, 'bus_id': row['bus'], 'zone': row.get('name', ''),
                    's_max_mva': float(train_env.s_max[agent_id]),
                    'synthetic_reference_peak_mw': (float(train_env.p_max[agent_id])
                        if train_env.p_max is not None else ''),
                    'action_scale': train_config['action_scale'],
                    'capacity_source': initial_environment_metadata['capacity']['source'],
                    'nighttime_reactive_power': train_config['nighttime_reactive_power'],
                })
        val_env = make_env(val_config)
        resources.append(val_env)
        alg = load_alg_config(solver, train_config)
        args = make_args(train_config, alg, train_env, {
            'train_episodes_num': episodes, 'max_steps': train_points,
            'eval_freq': episodes + 1, 'cuda': bool(use_cuda and torch.cuda.is_available()),
            'seed': seed, 'replay_seed': streams['replay'],
            'exploration_seed': streams['exploration'], 'target_noise_seed': streams['target_noise'],
        })
        logger = SummaryWriter(str(output / 'tensorboard'))
        resources.append(logger)
        trainer = PGTrainer(args, Model[solver], train_env, logger)
        torch.manual_seed(streams['learning'])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(streams['learning'])
        manager = CheckpointManager(output)
        json_write(output / 'effective_configuration.json', {
            'train_args': vars(args) if hasattr(args, '__dict__') else args._asdict(),
            'train_environment': train_env.environment_metadata(),
            'validation_environment': val_env.environment_metadata(),
            'torch_version': torch.__version__, 'cuda': args.cuda,
        })
        for episode in range(1, episodes + 1):
            stat = {}
            tick = time.perf_counter()
            trainer.behaviour_net.train()
            with contextlib.redirect_stdout(io.StringIO()):
                trainer.behaviour_net.train_process(stat, trainer)
            trainer.logging(stat)
            train_rows.append({'episode': episode, 'wall_seconds': time.perf_counter() - tick,
                               'environment_steps': trainer.steps,
                               'environment': train_env.environment_metadata(), **stat})
            json_write(output / 'training_history.json', finite_json(train_rows))
            print(json.dumps({'scenario': scenario, 'solver': solver, 'seed': seed,
                              'episode': episode, 'steps': trainer.steps,
                              'seconds': round(time.perf_counter() - tick, 2)}), flush=True)
            if episode == episodes or episode % max(1, episodes // 2) == 0:
                with isolated_validation_rng():
                    result = evaluate_policy_fixed_days(
                        env=val_env, behaviour_net=trainer.behaviour_net, args=args,
                        days=validation_days, max_steps=train_points,
                        start_hour=start_hour, _strict_shape=False)
                metrics = {key: result.summary[key] for key in
                           ('percentage_of_v_out_of_control', 'average_voltage_deviation', 'q_loss')}
                manager.consider(trainer.behaviour_net.state_dict(), metrics, episode)
                evaluations.append({'episode': episode, **result.summary})
                json_write(output / 'validation_summaries.json', finite_json(evaluations))
        manager.save_final(trainer.behaviour_net.state_dict(), episodes)
        best_path = manager.finalize()
        payload = torch.load(best_path, map_location=trainer.device, weights_only=False)
        trainer.behaviour_net.load_state_dict(payload['model_state_dict'])
        with isolated_validation_rng():
            best = evaluate_policy_fixed_days(
                env=val_env, behaviour_net=trainer.behaviour_net, args=args,
                days=validation_days, max_steps=train_points,
                start_hour=start_hour, _strict_shape=False)
            repeated = evaluate_policy_fixed_days(
                env=val_env, behaviour_net=trainer.behaviour_net, args=args,
                days=validation_days, max_steps=train_points,
                start_hour=start_hour, _strict_shape=False)
        if not np.array_equal(best.node_voltages, repeated.node_voltages, equal_nan=True):
            raise AssertionError('repeated fixed validation is not deterministic')
        best.summary.update({'phase': 'pilot_validation_only', 'solver': solver, 'seed': seed})
        write_fixed_test_artifacts(best, output / 'validation_best', 'fixed_test')
        full_day = None
        if evaluate_full_day:
            full_config = environment_config(scenario, seed, phase='validation',
                                             points=480, start_hour=0)
            full_env = make_env(full_config)
            resources.append(full_env)
            with isolated_validation_rng():
                full_day = evaluate_policy_fixed_days(
                    env=full_env, behaviour_net=trainer.behaviour_net, args=args,
                    days=validation_days, max_steps=480, start_hour=0, _strict_shape=False)
            full_day.summary.update({'phase': 'pilot_validation_only',
                                     'out_of_training_time_domain': train_points != 480})
            write_fixed_test_artifacts(full_day, output / 'validation_24h', 'fixed_test')
        after_source = source_manifest()
        if before_source['source_sha256'] != after_source['source_sha256']:
            raise RuntimeError('source changed during pilot; retain output as invalidated development evidence')
        report = {
            'status': 'completed', 'phase': 'pilot_validation_only',
            'performance_claims_allowed': False, 'scenario': scenario, 'solver': solver,
            'seed': seed, 'episodes': episodes, 'environment_steps': trainer.steps,
            'best_episode': payload['episode'], 'repeat_validation_identical': True,
            'wall_seconds': time.perf_counter() - started,
            'validation': best.summary,
            'validation_24h': full_day.summary if full_day is not None else None,
            'update_counts': getattr(trainer, 'update_counts', None),
            'weight_sha256': {'best': file_hash(best_path), 'final': file_hash(output / 'final_model.pt')},
        }
        json_write(output / 'pilot_result.json', finite_json(report))
        return report
    except Exception as exc:
        json_write(output / 'failure.json', {
            'status': 'failed', 'phase': 'pilot_validation_only',
            'error_type': type(exc).__name__, 'message': str(exc),
            'traceback': traceback.format_exc(), 'wall_seconds': time.perf_counter() - started,
        })
        raise
    finally:
        for resource in reversed(resources):
            if hasattr(resource, 'close'):
                resource.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=list(SCENARIOS))
    parser.add_argument('--solvers', nargs='+', default=['matd3_reference', 'matd3'])
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--validation-days', nargs='+', type=int, default=[1000])
    parser.add_argument('--train-points', type=int, choices=(240, 480), default=240)
    parser.add_argument('--evaluate-24h', action='store_true')
    parser.add_argument('--cpu', action='store_true')
    cli = parser.parse_args()
    validate_pilot_request(episodes=cli.episodes, validation_days=cli.validation_days,
                           steps=cli.train_points)
    root = validate_output_root(cli.output)
    root.mkdir(parents=True, exist_ok=False)
    reports = []
    for scenario in cli.scenarios:
        for solver in cli.solvers:
            report = run_pilot(scenario=scenario, solver=solver, seed=cli.seed,
                               episodes=cli.episodes, validation_days=cli.validation_days,
                               output=root / scenario / solver, train_points=cli.train_points,
                               evaluate_full_day=cli.evaluate_24h, use_cuda=not cli.cpu)
            reports.append(report)
            json_write(root / 'pilot_summary.json', finite_json(reports))
    print(json.dumps({'status': 'completed', 'runs': len(reports), 'output': str(root)}), flush=True)


if __name__ == '__main__':
    main()
