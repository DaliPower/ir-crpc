"""Complete trusted-local training checkpoints at episode boundaries only.

No in-flight power-flow state is serialized: the next operation must be reset().
Metadata should contain source/config/data hashes; resume rejects a mismatch.
Loading uses pickle and therefore accepts trusted locally produced files only.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

SCHEMA = 1

CHECKPOINT_POLICY = {
    'schema': 1,
    'completed_step_interval': 480,
    'episode_boundary_only': True,
    'force_at': ['initial_state', 'validation', 'budget_end', 'development_pause'],
    'maximum_unsaved_completed_steps': 479,
    'maximum_episode_steps': 480,
    'maximum_crash_replay_steps': 959,
    'history_authority': 'checkpoint progress.history_segments; raw superseded records retained',
}


def record_history_boundary(progress, *, attempt, episode, steps):
    """Record the committed lineage; a resumed attempt starts at its saved boundary."""
    if any(type(value) is not int or value < 0 for value in (attempt, episode, steps)) or attempt < 1:
        raise ValueError('invalid history boundary')
    segments = progress.setdefault('history_segments', [])
    if not segments or segments[-1]['attempt'] != attempt:
        if segments and (attempt <= segments[-1]['attempt'] or
                         (episode, steps) != (segments[-1]['end_episode'], segments[-1]['end_steps'])):
            raise ValueError('resume history must begin at the checkpoint boundary')
        if not segments and (episode, steps) != (0, 0):
            raise ValueError('history must begin at the initial state')
        segments.append({'attempt': attempt, 'start_episode': episode, 'start_steps': steps,
                         'end_episode': episode, 'end_steps': steps})
    else:
        segment = segments[-1]
        if episode <= segment['end_episode'] or steps <= segment['end_steps']:
            raise ValueError('training history must advance at a completed episode')
        segment.update(end_episode=episode, end_steps=steps)


def filter_committed_history(rows, segments):
    """Select the authoritative episode lineage without deleting raw retry evidence.

    Records from work after a superseded checkpoint are excluded, even when
    several resumed attempts crashed without saving a new checkpoint.
    """
    by_attempt = {}
    previous_episode = previous_steps = previous_attempt = 0
    for segment in segments:
        if (any(type(value) is not int or value < 0 for value in segment.values()) or
                segment['attempt'] <= previous_attempt or
                (segment['start_episode'], segment['start_steps']) != (previous_episode, previous_steps) or
                segment['end_episode'] < previous_episode or segment['end_steps'] < previous_steps):
            raise ValueError('invalid committed history lineage')
        by_attempt[segment['attempt']] = segment
        previous_episode, previous_steps = segment['end_episode'], segment['end_steps']
        previous_attempt = segment['attempt']
    selected = []
    for row in rows:
        segment = by_attempt.get(row['attempt'])
        if segment and segment['start_episode'] < row['episode'] <= segment['end_episode']:
            if not segment['start_steps'] < row['environment_steps'] <= segment['end_steps']:
                raise ValueError('committed history steps disagree with checkpoint lineage')
            selected.append(row)
    selected.sort(key=lambda row: row['episode'])
    last_steps = 0
    if len(selected) != previous_episode:
        raise ValueError('committed history has missing or duplicate episodes')
    for episode, row in enumerate(selected, 1):
        if (row['episode'] != episode or row['episode_steps'] <= 0 or
                row['environment_steps'] != last_steps + row['episode_steps']):
            raise ValueError('committed history is not a contiguous episode sequence')
        last_steps = row['environment_steps']
    if last_steps != previous_steps:
        raise ValueError('committed history does not end at checkpoint')
    return selected


def save_training_checkpoint_if_due(path, trainer, *, progress, metadata=None, force=False,
                                    interval_steps=480, attempt=1):
    """Save at a completed episode boundary after the interval, or at a forced gate.

    This never truncates an episode. A crash can replay interval-1 completed
    steps plus the current episode. Progress fields change only after atomic save.
    """
    if type(interval_steps) is not int or interval_steps <= 0:
        raise ValueError('checkpoint interval must be a positive integer')
    last = progress.get('checkpoint_steps')
    if last is not None and (type(last) is not int or not 0 <= last <= trainer.steps):
        raise ValueError('invalid last checkpoint step')
    if last is not None and not force and trainer.steps - last < interval_steps:
        return False
    saved = dict(progress, checkpoint_steps=trainer.steps,
                 checkpoint_episode=progress['episode'], checkpoint_attempt=attempt)
    save_training_checkpoint(path, trainer, progress=saved, metadata=metadata)
    progress.update(checkpoint_steps=trainer.steps, checkpoint_episode=progress['episode'],
                    checkpoint_attempt=attempt)
    return True


def _global_rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.random.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def _restore_global_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.random.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('checkpoint CUDA device count differs from runtime')
        torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda']])


def _solver_streams(model):
    return {name: module for name, module in model.named_modules()
            if any(isinstance(getattr(module, key, None), torch.Generator)
                   for key in ('exploration_generator', 'target_noise_generator'))}


def _solver_rng_state(model):
    return {name: {key: getattr(module, key).get_state() for key in
                   ('exploration_generator', 'target_noise_generator')
                   if isinstance(getattr(module, key, None), torch.Generator)}
            for name, module in _solver_streams(model).items()}


def _restore_solver_rng(model, state):
    modules = dict(model.named_modules())
    if set(state) != set(_solver_streams(model)):
        raise ValueError('checkpoint solver RNG configuration differs')
    for name, streams in state.items():
        for key, value in streams.items():
            getattr(modules[name], key).set_state(value.cpu())


def _environment_state(env):
    state = {}
    if isinstance(getattr(env, 'rng', None), np.random.Generator):
        state['rng'] = deepcopy(env.rng.bit_generator.state)
    if hasattr(env, 'checkpoint_state_dict'):
        state['custom'] = deepcopy(env.checkpoint_state_dict())
    return state


def _restore_environment(env, state):
    if 'rng' in state:
        if not isinstance(getattr(env, 'rng', None), np.random.Generator):
            raise ValueError('checkpoint environment RNG is unavailable')
        env.rng.bit_generator.state = deepcopy(state['rng'])
    if 'custom' in state:
        if not hasattr(env, 'load_checkpoint_state_dict'):
            raise ValueError('environment requires load_checkpoint_state_dict hook')
        env.load_checkpoint_state_dict(deepcopy(state['custom']))


def _auxiliary_modules(model):
    # PPO's historical RL helper is not an nn.Module, so its running statistics
    # would otherwise be missing from the behavior model state_dict.
    rl = getattr(model, 'rl', None)
    return {name: value for name, value in vars(rl).items()
            if isinstance(value, torch.nn.Module)} if rl is not None else {}


@contextmanager
def preserve_training_random_state(trainer):
    """Protect global/local training RNGs and module train/eval modes in evaluation.

    Evaluation must use a separate environment; this does not rewind an active
    physical trajectory. Custom environment hooks are restored at the boundary.
    """
    model = trainer.behaviour_net
    global_state, streams = _global_rng_state(), _solver_rng_state(model)
    env_state = _environment_state(trainer.env)
    replay = getattr(trainer, 'replay_buffer', None)
    replay_rng = deepcopy(replay.rng.bit_generator.state) if replay is not None else None
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    modes = {name: module.training for name, module in model.named_modules()}
    aux = _auxiliary_modules(model)
    aux_state = {name: deepcopy(module.state_dict()) for name, module in aux.items()}
    aux_modes = {name: module.training for name, module in aux.items()}
    try:
        yield
    finally:
        _restore_solver_rng(model, streams)
        _restore_environment(trainer.env, env_state)
        if replay is not None:
            replay.rng.bit_generator.state = replay_rng
        with torch.no_grad():
            for name, value in model.named_buffers():
                value.copy_(buffers[name])
        for name, module in model.named_modules():
            module.training = modes[name]
        for name, module in aux.items():
            module.load_state_dict(aux_state[name])
            module.train(aux_modes[name])
        _restore_global_rng(global_state)


def save_training_checkpoint(path, trainer, *, progress: dict, metadata: dict | None = None):
    if not getattr(trainer, 'at_episode_boundary', False):
        raise ValueError('checkpoint is permitted only at a completed episode boundary')
    model = trainer.behaviour_net
    optimizers = {name: value.state_dict() for name, value in vars(trainer).items()
                  if isinstance(value, torch.optim.Optimizer)}
    replay = getattr(trainer, 'replay_buffer', None)
    replay_state = None
    if replay is not None:
        rows = ([[tuple(row) for row in episode] for episode in replay.buffer]
                if trainer.episodic else [tuple(row) for row in replay.buffer])
        replay_state = {'class': type(replay).__name__, 'size': replay.size,
                        'rows': rows, 'rng': deepcopy(replay.rng.bit_generator.state)}
    payload = {'schema': SCHEMA, 'episode_boundary': True,
               'model_class': type(model).__name__, 'model': model.state_dict(),
               'model_modes': {name: module.training for name, module in model.named_modules()},
               'auxiliary': {name: {'state': module.state_dict(), 'training': module.training}
                             for name, module in _auxiliary_modules(model).items()},
               'optimizers': optimizers, 'replay': replay_state,
               'trainer': {key: deepcopy(getattr(trainer, key)) for key in
                           ('steps', 'episodes', 'entr', 'update_counts',
                            'last_episode_reason', 'last_episode_steps')},
               'global_rng': _global_rng_state(), 'solver_rng': _solver_rng_state(model),
               'environment': _environment_state(trainer.env),
               # Selection files can be written ahead of the latest checkpoint.
               # Keep the authoritative best payload in the same atomic unit.
               'artifacts': deepcopy(getattr(trainer, 'checkpoint_artifacts', {})),
               'progress': deepcopy(progress), 'metadata': deepcopy(metadata or {})}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(descriptor)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def load_training_checkpoint(path, trainer, *, expected_metadata: dict | None = None):
    # Load storage on CPU; optimizer.load_state_dict then restores each state to
    # its parameter device while keeping non-capturable RMSprop step counters on
    # CPU. A blanket CUDA map would move those counters and change state layout.
    payload = torch.load(Path(path), map_location='cpu', weights_only=False)
    if payload.get('schema') != SCHEMA or payload.get('episode_boundary') is not True:
        raise ValueError('unsupported or non-boundary checkpoint')
    if expected_metadata is not None and payload['metadata'] != expected_metadata:
        raise ValueError('checkpoint metadata mismatch: source/config/data must match')
    model = trainer.behaviour_net
    if payload['model_class'] != type(model).__name__:
        raise ValueError('checkpoint model class differs')
    optimizers = {name: value for name, value in vars(trainer).items()
                  if isinstance(value, torch.optim.Optimizer)}
    if set(optimizers) != set(payload['optimizers']):
        raise ValueError('checkpoint optimizer configuration differs')
    replay = getattr(trainer, 'replay_buffer', None)
    state = payload['replay']
    if (state is None) != (replay is None):
        raise ValueError('checkpoint replay configuration differs')
    if state is not None and (state['class'] != type(replay).__name__ or state['size'] != replay.size):
        raise ValueError('checkpoint replay kind/capacity differs')
    model.load_state_dict(payload['model'], strict=True)
    for name, module in model.named_modules():
        module.training = payload['model_modes'][name]
    auxiliary = _auxiliary_modules(model)
    if set(auxiliary) != set(payload['auxiliary']):
        raise ValueError('checkpoint auxiliary normalization configuration differs')
    for name, module in auxiliary.items():
        module.load_state_dict(payload['auxiliary'][name]['state'])
        module.train(payload['auxiliary'][name]['training'])
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(payload['optimizers'][name])
    if state is not None:
        make = model.Transition
        replay.buffer = ([[make(*row) for row in episode] for episode in state['rows']]
                         if trainer.episodic else [make(*row) for row in state['rows']])
        replay.rng.bit_generator.state = deepcopy(state['rng'])
    for key, value in payload['trainer'].items():
        setattr(trainer, key, value)
    _restore_environment(trainer.env, payload['environment'])
    _restore_solver_rng(model, payload['solver_rng'])
    _restore_global_rng(payload['global_rng'])
    trainer.at_episode_boundary = True
    trainer.checkpoint_artifacts = deepcopy(payload.get('artifacts', {}))
    return deepcopy(payload['progress'])
