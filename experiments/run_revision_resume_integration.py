"""Real same-source resume comparison from a copied development checkpoint.

The source run is read only. Both copies keep the original plan hash and budget;
the development pause option supplies intermediate episode boundaries. Clone
outputs are diagnostics, never additional independent experimental replicates.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from experiments.run_revision_pilot import json_write, file_hash
from experiments.revision_provenance import training_source_manifest
from experiments.revision_run_plan import canonical_hash
from experiments.revision_checkpointing import filter_committed_history


def compare_nested(left, right, prefix='root'):
    if isinstance(left, torch.Tensor):
        if not torch.equal(left, right):
            raise AssertionError(prefix + ': tensor differs')
    elif isinstance(left, np.ndarray):
        if not np.array_equal(left, right):
            raise AssertionError(prefix + ': array differs')
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise AssertionError(prefix + ': keys differ')
        for key in left:
            compare_nested(left[key], right[key], prefix + '.' + str(key))
    elif isinstance(left, (list, tuple)):
        if len(left) != len(right):
            raise AssertionError(prefix + ': lengths differ')
        for index, (a, b) in enumerate(zip(left, right)):
            compare_nested(a, b, prefix + f'[{index}]')
    elif left != right:
        raise AssertionError(prefix + ': value differs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--source-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    output = options.output.resolve()
    boundary = (ROOT / 'exp/revision_access_41572/diagnostics').resolve()
    if boundary not in output.parents or output.exists():
        raise ValueError('diagnostic output must be a fresh diagnostics child')
    output.mkdir(parents=True)
    source = options.source_run.resolve()
    source_evidence = {name: file_hash(source / name) for name in (
        'training_state.pt', 'manifest.json', 'effective_configuration.json', 'inverter_parameters.csv',
        'attempt_history.jsonl', 'training_history.jsonl', 'resume_history.jsonl',
        'validation_summaries.jsonl') if (source / name).exists()}
    manifest = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    plan = json.loads(options.plan.read_text(encoding='utf-8'))
    if manifest['protocol']['phase'] != 'development':
        raise ValueError('resume probe requires a development source')
    frozen_source = training_source_manifest()['source_sha256']
    shutil.copyfile(source / 'training_state.pt', output / 'origin_state.pt')
    origin = torch.load(output / 'origin_state.pt', map_location='cpu', weights_only=False)
    if not (origin['metadata']['source_sha256'] == manifest['source_sha256'] == frozen_source):
        raise ValueError('probe source/checkpoint/current training hashes differ')
    plan_hash = plan.get('plan_sha256', canonical_hash(plan))
    if not (origin['metadata']['plan_sha256'] == manifest['plan_sha256'] == plan_hash):
        raise ValueError('probe plan/checkpoint/manifest hashes differ')
    if origin['metadata']['run'] != manifest['run'] or manifest['run'] not in plan['runs']:
        raise ValueError('probe run identity differs')
    starting_steps = origin['trainer']['steps']
    budget = manifest['protocol']['training_steps']
    if budget - starting_steps < 960:
        raise ValueError('source snapshot needs at least two more full episodes in its original budget')
    target = starting_steps + 960
    run_id = manifest['run']['run_id']
    branches = [output / 'continuous', output / 'resumed']
    for branch in branches:
        branch.mkdir()
        shutil.copyfile(output / 'origin_state.pt', branch / 'training_state.pt')
        for name in ('manifest.json', 'effective_configuration.json', 'inverter_parameters.csv'):
            shutil.copyfile(source / name, branch / name)
        # Attempt numbers and committed history belong to the copied checkpoint.
        # Retain raw tails too; checkpoint history_segments decides membership.
        for name in ('attempt_history.jsonl', 'resume_history.jsonl', 'training_history.jsonl',
                     'validation_summaries.jsonl'):
            if (source / name).exists():
                shutil.copyfile(source / name, branch / name)
    json_write(output / 'probe_origin.json', {
        'source_run': str(source), 'source_checkpoint_copied_sha256': file_hash(output / 'origin_state.pt'),
        'starting_steps': starting_steps, 'target_steps': target,
        'plan_sha256': origin['metadata']['plan_sha256'], 'source_sha256': frozen_source,
        'plan_file_sha256': file_hash(options.plan),
        'source_manifest_sha256': file_hash(source / 'manifest.json'),
        'source_evidence_sha256': source_evidence,
        'probe_script_sha256': file_hash(Path(__file__)),
        'diagnostic_clones_not_independent_replicates': True})
    invocations = [(branches[0], target, 'continuous'),
                   (branches[1], starting_steps + 480, 'resumed_first'),
                   (branches[1], target, 'resumed_second')]
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    for branch, stop, label in invocations:
        command = [sys.executable, '-u', str(ROOT / 'experiments/run_revision_training.py'),
            '--plan', str(options.plan.resolve()), '--run-id', run_id, '--output', str(branch),
            '--resume', '--development-stop-after-steps', str(stop)]
        with (output / (label + '.log')).open('x', encoding='utf-8') as handle:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        print(json.dumps({'stage': label, 'exit_code': result.returncode}), flush=True)
        if result.returncode:
            raise RuntimeError('real resume integration subprocess failed: ' + label)
    first, second = [torch.load(branch / 'training_state.pt', map_location='cpu', weights_only=False)
                     for branch in branches]
    checked = ('model', 'model_modes', 'auxiliary', 'optimizers', 'replay', 'trainer',
               'global_rng', 'solver_rng', 'environment', 'artifacts', 'metadata')
    for key in checked:
        compare_nested(first[key], second[key], key)
    a, b = deepcopy(first['progress']), deepcopy(second['progress'])
    provenance_only = ('wall_seconds', 'history_segments', 'checkpoint_attempt')
    for key in provenance_only:
        a.pop(key, None)
        b.pop(key, None)
    compare_nested(a, b, 'progress_except_runtime_and_attempt_lineage')
    if first['trainer']['steps'] != target or second['trainer']['steps'] != target:
        raise AssertionError('resume comparison did not reach the exact planned diagnostic boundary')
    histories = []
    for branch, state in zip(branches, (first, second)):
        rows = [json.loads(line) for line in (branch / 'training_history.jsonl').read_text(
            encoding='utf-8').splitlines() if line.strip()]
        rows = filter_committed_history(rows, state['progress']['history_segments'])
        histories.append([{k:v for k,v in row.items() if k not in ('attempt', 'wall_seconds')}
                          for row in rows])
    compare_nested(*histories, 'committed_history_except_attempt_and_runtime')
    if training_source_manifest()['source_sha256'] != frozen_source:
        raise RuntimeError('training dependency source changed during integration probe')
    if any(file_hash(source / name) != digest for name, digest in source_evidence.items()):
        raise RuntimeError('read-only diagnostic source artifacts changed during comparison')
    report = {'status': 'passed', 'kind': 'real_environment_resume_equivalence',
              'source_run_id': run_id, 'network': manifest['run']['scenario'],
              'starting_steps': starting_steps, 'ending_steps': first['trainer']['steps'],
              'ending_episodes': first['trainer']['episodes'], 'update_counts': first['trainer']['update_counts'],
              'fields_exactly_equal': list(checked) + ['progress_except_runtime_and_attempt_lineage',
                                                      'committed_history_except_attempt_and_runtime'],
              'provenance_only_progress_fields_excluded': list(provenance_only),
              'source_sha256': frozen_source,
              'source_artifacts_unchanged': True,
              'probe_origin': {'path': str(output / 'probe_origin.json'),
                               'sha256': file_hash(output / 'probe_origin.json')},
              'bitwise_parameter_equal': True, 'same_backend': 'cpu',
              'diagnostic_clones_not_independent_replicates': True,
              'selection_history_entries': len(first['progress']['validation_history'])}
    json_write(output / 'resume_integration_result.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
