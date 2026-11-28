"""Real training dependency boundary, independent RNG domains, and pool binding."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from experiments.run_revision_pilot import ROOT, file_hash, json_write

TRAINING_EXPERIMENTS = (
    'run_revision_training.py', 'run_revision_pilot.py',
    'revision_training_environment.py', 'revision_scenario_pool.py',
    'revision_checkpointing.py', 'revision_run_plan.py', 'revision_provenance.py',
    'fixed_test_protocol.py', 'run_q1_ml_compare.py',
    'risk_aware_checkpointing.py', 'risk_aware_protocol.py',
    'revision_validation_selection.py',
)
STREAMS = ('initialization', 'learning', 'training_environment',
           'validation_environment', 'replay', 'exploration', 'target_noise', 'scenario_sampler')


def training_source_manifest(root=ROOT):
    root = Path(root)
    files = {}
    for folder in ('agents', 'critics', 'learning_algorithms', 'models',
                   'utilities', 'environments', 'args'):
        for path in (root / folder).rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.yaml', '.yml'):
                files[path.relative_to(root).as_posix()] = file_hash(path)
    for name in TRAINING_EXPERIMENTS:
        path = root / 'experiments' / name
        files[path.relative_to(root).as_posix()] = file_hash(path)
    return {'git_revision': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
            'source_sha256': files,
            'scope': 'training and validation dependencies; standalone reporting is frozen separately'}


def derive_training_streams(variant, scenario, seed):
    identity = {'domain': 'revision-access-41572-independent-training-v1',
                'variant': variant, 'scenario': scenario, 'replicate_seed': int(seed)}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True,
                         separators=(',', ':')).encode('utf-8')).digest()
    children = np.random.SeedSequence(np.frombuffer(digest, dtype='<u4')).spawn(len(STREAMS))
    return {'identity': identity, 'domain_sha256': digest.hex(),
            'streams': {name: int(child.generate_state(1)[0])
                        for name, child in zip(STREAMS, children)}}


def data_hashes(directory):
    return {p.name: file_hash(p) for p in sorted(Path(directory).iterdir()) if p.is_file()}


def bind_screening_pool(original_pool, destination):
    """Bind an existing scan without relabeling it as newly executed code."""
    original_pool, destination = Path(original_pool), Path(destination)
    if destination.exists():
        raise FileExistsError('refusing to overwrite a bound screening pool')
    pool = json.loads(original_pool.read_text(encoding='utf-8'))
    scenario = original_pool.name.removesuffix('_pool.json')
    records, scans = [], []
    for scale in (.5, 1., 1.5):
        path = original_pool.parent / f'{scenario}_k{scale}.json'
        record = json.loads(path.read_text(encoding='utf-8'))
        if record['scenario'] != scenario or record['pv_scale'] != scale:
            raise ValueError('source screening identity differs')
        records.append(record)
        scans.append({'path': str(path.resolve()), 'sha256': file_hash(path)})
    expected_rows = sorted([row for record in records for row in record['rows']],
                           key=lambda row: (row['day'], row['pv_scale']))
    if expected_rows != pool['rows']:
        raise ValueError('aggregate pool differs from original scan rows')
    expected_data = records[0]['source_sha256']
    if any(record['source_sha256'] != expected_data for record in records):
        raise ValueError('different screening scales used different source data')
    if any(record['s_max_mva'] != records[0]['s_max_mva'] for record in records):
        raise ValueError('screening scales used different inverter ratings')
    directory = ROOT / 'environments/var_voltage_control/data' / scenario
    if data_hashes(directory) != expected_data:
        raise ValueError('current data no longer matches original screening')
    result = dict(pool, schema=2, scenario=scenario, data_directory=str(directory.resolve()),
                  data_sha256=expected_data, s_max_mva=records[0]['s_max_mva'],
                  source_scans=scans,
                  original_pool={'path': str(original_pool.resolve()), 'sha256': file_hash(original_pool)},
                  binding_script_sha256=file_hash(Path(__file__)),
                  binding_only_no_rescreening=True)
    json_write(destination, result)
    return destination


def validate_pool_binding(path, *, check_data=True):
    pool = json.loads(Path(path).read_text(encoding='utf-8'))
    if not pool.get('data_sha256') or not pool.get('data_directory'):
        raise ValueError('scenario pool requires bound original data hashes')
    if check_data and data_hashes(pool['data_directory']) != pool['data_sha256']:
        raise ValueError('source data changed since scenario screening')
    for source in pool.get('source_scans', []):
        if file_hash(Path(source['path'])) != source['sha256']:
            raise ValueError('original screening artifact changed')
    if 'original_pool' in pool:
        original = pool['original_pool']
        if file_hash(Path(original['path'])) != original['sha256']:
            raise ValueError('original aggregate pool changed')
    return pool
