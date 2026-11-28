"""Verify archived evidence, source bytes, data, and a relocated plan; no training."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys
import subprocess

sys.dont_write_bytecode = True
from prepare_reproduction import (ROOT, DEFAULT_OUTPUT,
                                  artifact_for, expected_data, file_hash,
                                  load_originals, read_json, verify_data, verify_sources)


def check(plan_path=None, worker=False):
    manifest, original, artifacts = load_originals()
    if plan_path is not None and not worker:
        plan_path = Path(plan_path).resolve()
        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()),
                        '--plan', str(plan_path), '--runtime-worker'],
                       cwd=plan_path.parent / 'runtime', check=True)
        return
    print(f'PASS: original plan, {len(artifacts)} evidence artifacts, '
          f'{len(original["source"]["source_sha256"])} archived frozen source files, '
          f'{len(original["runs"])} registered runs.')
    if plan_path is None:
        print('Archive check only; data and a relocated runnable plan have not been checked.')
        return
    plan_path = Path(plan_path).resolve()
    runtime = plan_path.parent / 'runtime'
    data_destination = runtime / 'environments/var_voltage_control/data'
    verify_sources(original, runtime)
    sys.path.insert(0, str(runtime))
    from experiments.revision_run_plan import validate_protocol_structure, validate_frozen_plan
    validate_protocol_structure(original)
    plan = read_json(plan_path)
    relocation = read_json(plan_path.parent / 'relocation_manifest.json')
    if relocation['original_plan'] != manifest['original_plan']:
        raise ValueError('Relocation manifest does not reference the original archived plan.')
    if file_hash(plan_path) != relocation['relocated_plan']['sha256']:
        raise ValueError('Relocated plan file hash differs from its manifest.')
    # Reverse only the permitted changes; compare every other value, including
    # the complete protocol, 160-run matrix, source and evaluation registries.
    restored = deepcopy(plan)
    restored['pools'] = deepcopy(original['pools'])
    restored['development_gate'] = deepcopy(original['development_gate'])
    restored['plan_sha256'] = original['plan_sha256']
    if restored != original:
        raise ValueError('Relocation changed a field outside pool/gate references or plan hash.')
    expected_gate = deepcopy(original['development_gate'])
    for entry in expected_gate['evidence_files']:
        entry['path'] = str(artifact_for(entry, artifacts))
    for paths in expected_gate['assertion_evidence'].values():
        paths[:] = [str(artifacts[path]['resolved_path']) for path in paths]
    for entry in expected_gate['development_runs']:
        entry['path'] = str(artifacts[entry['path']]['resolved_path'])
    if plan['development_gate'] != expected_gate:
        raise ValueError('Relocation changed development evidence beyond its filesystem paths.')
    for scenario, reference in original['pools'].items():
        expected_pool = read_json(artifact_for(reference, artifacts))
        expected_pool['data_directory'] = str((data_destination / scenario).resolve())
        for source in expected_pool['source_scans'] + [expected_pool['original_pool']]:
            source['path'] = str(artifact_for(source, artifacts))
        if read_json(plan['pools'][scenario]['path']) != expected_pool:
            raise ValueError('Relocation changed a pool beyond its filesystem paths.')
    verify_data(data_destination, expected_data(original, artifacts))
    # The original validator checks canonical hashes, every pool and gate,
    # actual dataset contents, full protocol, and the frozen source manifest.
    validate_frozen_plan(plan, verify_source=True)
    print('PASS: relocated paths, unchanged protocol/pool rows/gate evidence, '
          'all dataset hashes, and original validate_frozen_plan(verify_source=True).')
    print('No training or evaluation was started.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path,
                        help=f'Relocated plan; normally {DEFAULT_OUTPUT / "formal_plan.portable.json"}.')
    parser.add_argument('--runtime-worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    check(args.plan, worker=args.runtime_worker)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(str(error))
