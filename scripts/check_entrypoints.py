"""Check imports and CLI parsers only; no training, evaluation or plotting."""
from __future__ import annotations
import argparse
import ast
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    'experiments.run_revision_training',
    'experiments.revision_evaluation',
    'experiments.round2_ablation',
    'experiments.round2_network_diagnostics_weak_bus',
)
PACKAGES = ('torch', 'pandapower', 'numpy', 'scipy', 'pandas', 'PyYAML',
            'tensorboardX', 'tensorboard', 'matplotlib', 'networkx', 'psutil')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Optional JSON report')
    args = parser.parse_args()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT),
               MPLBACKEND='Agg')
    results = []
    for module in MODULES:
        proc = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', module, '--help'],
            cwd=ROOT, env=env, text=True, encoding='utf-8', errors='replace',
            capture_output=True, timeout=120)
        passed = proc.returncode == 0 and 'usage:' in proc.stdout.lower()
        results.append({'module': module, 'passed': passed,
                        'returncode': proc.returncode,
                        'stdout': proc.stdout, 'stderr': proc.stderr})
        print(('PASS ' if passed else 'FAIL ') + module, flush=True)
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    syntax = []
    for folder in ('agents', 'critics', 'models', 'utilities', 'learning_algorithms',
                   'environments', 'experiments', 'manuscript_revision', 'scripts'):
        for path in sorted((ROOT / folder).rglob('*.py')):
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
            syntax.append(path.relative_to(ROOT).as_posix())
    report = {'scope': 'CLI --help and syntax checks; no experiments executed',
              'python': sys.version, 'packages': versions, 'entrypoints': results,
              'syntax_files': len(syntax), 'passed': all(r['passed'] for r in results)}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'passed': report['passed'], 'syntax_files': len(syntax),
                      'packages': versions}, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
