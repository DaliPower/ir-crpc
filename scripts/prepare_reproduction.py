"""Relocate the frozen experiment plan without starting an experiment.

The originals in reproduction/ remain byte-identical. Only references to local
files and their dependent hashes change in the generated plan and bound pools.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'reproduction'
DEFAULT_OUTPUT = ROOT / 'exp/revision_access_41572/reproduction'
SOURCE_FOLDERS = ('agents', 'critics', 'learning_algorithms', 'models',
                  'utilities', 'environments', 'args')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + '\n', encoding='utf-8')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode('utf-8')).hexdigest()


def load_originals():
    """Check every archived byte before using its historical metadata."""
    manifest = read_json(BUNDLE / 'bundle_manifest.json')
    original_file = BUNDLE / manifest['original_plan']['file']
    if file_hash(original_file) != manifest['original_plan']['sha256']:
        raise ValueError('The archived original plan has changed.')
    plan = read_json(original_file)
    if canonical_hash({k:v for k,v in plan.items() if k != 'plan_sha256'}) != plan['plan_sha256']:
        raise ValueError('The original plan canonical hash is invalid.')
    if plan['plan_sha256'] != manifest['original_plan']['plan_sha256']:
        raise ValueError('The original plan does not match the bundle manifest.')
    source_zip = BUNDLE / manifest['training_source_zip']['file']
    if file_hash(source_zip) != manifest['training_source_zip']['sha256']:
        raise ValueError('Frozen training source archive has changed.')
    with zipfile.ZipFile(source_zip) as archive:
        expected = plan['source']['source_sha256']
        if set(archive.namelist()) != set(expected) | {'training_source_manifest.json'}:
            raise ValueError('Unexpected frozen source archive contents.')
        for name, sha in expected.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != sha:
                raise ValueError('Frozen source archive hash mismatch: ' + name)
    artifacts = {}
    for entry in manifest['artifacts']:
        path = (BUNDLE / entry['file']).resolve()
        if BUNDLE.resolve() not in path.parents or file_hash(path) != entry['sha256']:
            raise ValueError('Archived artifact is missing or changed: ' + entry['file'])
        if entry['original_path'] in artifacts:
            raise ValueError('Duplicate original artifact reference.')
        artifacts[entry['original_path']] = dict(entry, resolved_path=path)
    return manifest, plan, artifacts


def verify_sources(plan, root):
    """Use the same file boundary as the frozen training source manifest."""
    expected = plan['source']['source_sha256']
    paths = set()
    for folder in SOURCE_FOLDERS:
        paths.update(path.relative_to(root).as_posix()
                     for path in (root / folder).rglob('*')
                     if path.is_file() and path.suffix in ('.py', '.yaml', '.yml'))
    paths.update(name for name in expected if name.startswith('experiments/'))
    if paths != set(expected):
        raise ValueError('Training source file set differs from the frozen snapshot. '
                         f'Missing: {sorted(set(expected)-paths)}; extra: {sorted(paths-set(expected))}')
    bad = [name for name, sha in expected.items()
           if not (root / name).is_file() or file_hash(root / name) != sha]
    if bad:
        raise ValueError('Frozen training source bytes differ: ' + ', '.join(bad))


def artifact_for(reference, artifacts):
    entry = artifacts[reference['path']]
    if reference['sha256'] != entry['sha256']:
        raise ValueError('An original reference disagrees with the bundle manifest.')
    return entry['resolved_path']


def expected_data(plan, artifacts):
    return {scenario: read_json(artifact_for(pool, artifacts))['data_sha256']
            for scenario, pool in plan['pools'].items()}


def verify_data(root, expected):
    for scenario, hashes in expected.items():
        directory = root / scenario
        actual_names = {p.name for p in directory.iterdir() if p.is_file()} if directory.is_dir() else set()
        if actual_names != set(hashes):
            raise ValueError(f'{directory} must contain exactly {sorted(hashes)}; '
                             f'missing: {sorted(set(hashes)-actual_names)}; '
                             f'extra: {sorted(actual_names-set(hashes))}. '
                             'Supply the original full-length profiles with --data-root.')
        for name, sha in hashes.items():
            if file_hash(directory / name) != sha:
                raise ValueError('Dataset hash differs from the frozen experiment: ' + str(directory / name))


def stage_data(source, destination, expected, link=False):
    """Populate the path used by the unchanged environment configuration."""
    destination = destination.resolve()
    if source == destination:
        return
    # Check all existing files before making any changes. Never replace user data.
    for scenario, hashes in expected.items():
        directory = destination / scenario
        if directory.exists():
            extras = {p.name for p in directory.iterdir() if p.is_file()} - set(hashes)
            if extras:
                raise ValueError(f'Unexpected files in {directory}: {sorted(extras)}')
        for name, sha in hashes.items():
            target = directory / name
            if target.exists() and (not target.is_file() or file_hash(target) != sha):
                raise ValueError('Refusing to replace existing data: ' + str(target))
    for scenario, hashes in expected.items():
        directory = destination / scenario
        directory.mkdir(parents=True, exist_ok=True)
        for name in hashes:
            target = directory / name
            if target.exists():
                continue
            if link:
                os.link(source / scenario / name, target)
            else:
                # Exclusive creation avoids overwriting a concurrent writer.
                with (source / scenario / name).open('rb') as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)


def relocated_plan(original, artifacts, output):
    """Change only filesystem references and the hashes that depend on them."""
    plan = deepcopy(original)
    relocations = []
    for scenario, pool_ref in original['pools'].items():
        old_pool = artifact_for(pool_ref, artifacts)
        pool = read_json(old_pool)
        pool['data_directory'] = str((output / 'runtime/environments/var_voltage_control/data' / scenario).resolve())
        for reference in pool['source_scans'] + [pool['original_pool']]:
            old_path = reference['path']
            reference['path'] = str(artifact_for(reference, artifacts))
            relocations.append({'original_path':old_path, 'relocated_path':reference['path'],
                                'sha256':reference['sha256'], 'bytes_changed':False})
        pool_path = output / 'pools' / (scenario + '_pool.json')
        write_json(pool_path, pool)
        plan['pools'][scenario] = {'path':str(pool_path), 'sha256':file_hash(pool_path)}
        relocations.append({'original_path':pool_ref['path'], 'relocated_path':str(pool_path),
                            'original_sha256':pool_ref['sha256'],
                            'relocated_sha256':file_hash(pool_path), 'bytes_changed':True,
                            'changes':'data_directory and source artifact paths only'})
    gate = plan['development_gate']
    for entry in gate['evidence_files']:
        old_path = entry['path']
        entry['path'] = str(artifact_for(entry, artifacts))
        relocations.append({'original_path':old_path, 'relocated_path':entry['path'],
                            'sha256':entry['sha256'], 'bytes_changed':False})
    for values in gate['assertion_evidence'].values():
        values[:] = [str(artifacts[path]['resolved_path']) for path in values]
    for entry in gate['development_runs']:
        entry['path'] = str(artifacts[entry['path']]['resolved_path'])
    plan.pop('plan_sha256')
    plan['plan_sha256'] = canonical_hash(plan)
    return plan, relocations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data',
                        help='Directory containing both case*_3min_final folders and all original data files.')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='Fresh directory for the relocated plan (under exp/revision_access_41572).')
    parser.add_argument('--link-data', action='store_true',
                        help='Hard-link verified local data instead of copying; source and clone must share a filesystem.')
    args = parser.parse_args()
    output = args.output.resolve()
    boundary = (ROOT / 'exp/revision_access_41572').resolve()
    if boundary not in output.parents:
        raise ValueError('Output must be a child of ' + str(boundary))
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing reproduction directory: ' + str(output))
    manifest, original, artifacts = load_originals()
    data = expected_data(original, artifacts)
    data_root = args.data_root.resolve()
    verify_data(data_root, data)
    output.mkdir(parents=True)
    runtime = output / 'runtime'
    runtime.mkdir()
    with zipfile.ZipFile(BUNDLE / manifest['training_source_zip']['file']) as archive:
        # Archive entries were checked against the frozen relative source list.
        for name in original['source']['source_sha256']:
            destination = runtime / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(name))
    for entry in manifest.get('runtime_helpers', []):
        source = BUNDLE / entry['file']
        if file_hash(source) != entry['sha256']:
            raise ValueError('Runtime helper hash mismatch: ' + entry['file'])
        destination = (runtime / entry['runtime_path']).resolve()
        if (runtime / 'experiments').resolve() not in destination.parents:
            raise ValueError('Runtime helper must stay outside the frozen scanned directories.')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('xb') as handle:
            handle.write(source.read_bytes())
    verify_sources(original, runtime)
    data_destination = runtime / 'environments/var_voltage_control/data'
    stage_data(data_root, data_destination, data, link=args.link_data)
    (output / 'pools').mkdir()
    plan, relocations = relocated_plan(original, artifacts, output)
    plan_path = output / 'formal_plan.portable.json'
    write_json(plan_path, plan)
    write_json(output / 'relocation_manifest.json', {
        'schema':1,
        'kind':'filesystem relocation for a new reproduction run; not the historical original plan',
        'original_plan':manifest['original_plan'],
        'relocated_plan':{'file':'formal_plan.portable.json', 'sha256':file_hash(plan_path),
                          'plan_sha256':plan['plan_sha256']},
        'protocol_unchanged':plan['protocol'] == original['protocol'],
        'runs_unchanged':plan['runs'] == original['runs'],
        'source_manifest_unchanged':plan['source'] == original['source'],
        'historical_gate_evidence_unchanged':True,
        'data_source':str(data_root),
        'data_destination':str(data_destination.resolve()),
        'runtime_directory':str(runtime.resolve()),
        'data_staging':'hard-link' if args.link_data else 'copy',
        'references':relocations,
    })
    from check_reproduction import check
    check(plan_path)
    print('Prepared relocated plan:', plan_path)
    print('No training or evaluation was started.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
