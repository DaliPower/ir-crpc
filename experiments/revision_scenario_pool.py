"""Training-only coarse risk screening and auditable scenario sampling.

Eight snapshots per day are a sampling proxy, not full-day QSTS risk evidence.
All methods in the sampling ablation use the same complete-day scenario pool.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_revision_pilot import file_hash, finite_json, json_write

SCALES = (0.5, 1.0, 1.5)
HOURS = tuple(range(0, 24, 3))
STRATA = ('low', 'over', 'under', 'mixed', 'powerflow_failure')


def classify_risk(over: float, under: float, failures: int) -> str:
    if failures:
        return 'powerflow_failure'
    if over > 0 and under > 0:
        return 'mixed'
    if over > 0:
        return 'over'
    if under > 0:
        return 'under'
    return 'low'


def validate_pool(rows: list[dict]) -> None:
    if not rows:
        raise ValueError('scenario pool is empty')
    keys = []
    for row in rows:
        if not 1 <= int(row['day']) < 999 or int(row['day']) != row['day']:
            raise ValueError('pool must contain complete training days 1..998 only')
        if float(row['pv_scale']) not in SCALES or row['stratum'] not in STRATA:
            raise ValueError('unknown scale or risk stratum')
        keys.append((int(row['day']), float(row['pv_scale'])))
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate scenario')
    days = {key[0] for key in keys}
    if set(keys) != {(d, k) for d in days for k in SCALES}:
        raise ValueError('all days must have the same three scales')


class ScenarioSampler:
    def __init__(self, rows, mode, seed, mixture=0.5):
        validate_pool(rows)
        if mode not in ('B0', 'B1', 'B2'):
            raise ValueError('sampling mode must be B0, B1 or B2')
        if not np.isfinite(mixture) or not 0 <= mixture <= 1:
            raise ValueError('mixture must be in [0, 1]')
        self.rows = copy.deepcopy(rows)
        self.mode, self.mixture = mode, float(mixture)
        self.rng = np.random.default_rng(seed)
        self.exposures = np.zeros(len(rows), dtype=np.int64)
        eligible = np.array([i for i, r in enumerate(rows)
                             if mode != 'B0' or r['pv_scale'] == 1.5])
        probability = np.zeros(len(rows))
        probability[eligible] = 1.0 / len(eligible)
        if mode == 'B2':
            groups = [np.array([i for i in eligible if rows[i]['stratum'] == s])
                      for s in STRATA]
            groups = [g for g in groups if len(g)]
            stratified = np.zeros(len(rows))
            for group in groups:
                stratified[group] = 1.0 / (len(groups) * len(group))
            probability = (1 - mixture) * probability + mixture * stratified
        self.probability = probability
        self.pool_sha256 = hashlib.sha256(json.dumps(
            rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    def sample(self):
        i = int(self.rng.choice(len(self.rows), p=self.probability))
        self.exposures[i] += 1
        return dict(self.rows[i], pool_index=i)

    def state_dict(self):
        return {'pool_sha256': self.pool_sha256, 'mode': self.mode,
                'mixture': self.mixture, 'rng': copy.deepcopy(self.rng.bit_generator.state),
                'exposures': self.exposures.tolist()}

    def load_state_dict(self, state):
        for name in ('pool_sha256', 'mode', 'mixture'):
            if state[name] != getattr(self, name):
                raise ValueError('scenario sampler protocol mismatch: ' + name)
        exposures = np.asarray(state['exposures'], dtype=np.int64)
        if exposures.shape != self.exposures.shape or np.any(exposures < 0):
            raise ValueError('invalid exposure state')
        self.rng.bit_generator.state = copy.deepcopy(state['rng'])
        self.exposures = exposures.copy()


def scan_scale(scenario, scale, days, output):
    """No learned policy, no future data, no stochastic input perturbations."""
    import pandas as pd
    import pandapower as pp
    from pandapower.auxiliary import ppException

    root = ROOT / 'environments/var_voltage_control/data' / scenario
    initial_data_hashes = {p.name: file_hash(p) for p in root.iterdir() if p.is_file()}
    frames = {}
    for name in ('pv_active', 'load_active', 'load_reactive'):
        data = pd.read_csv(root / (name + '.csv'), index_col=0, parse_dates=True)
        frames[name] = data
    pv = frames['pv_active']
    if not all(pv.index.equals(f.index) for f in frames.values()):
        raise ValueError('source timestamps differ')
    first = pv.index[0].normalize()
    training = pv.loc[pv.index < first + pd.Timedelta(days=999)]
    ratings = training.max().to_numpy() * 1.5 * 1.2
    net = pp.from_pickle(root / 'model.p')
    rows, snapshots = [], []
    for day in days:
        over, under, failed, max_over, max_under = 0., 0., 0, 0., 0.
        for hour in HOURS:
            timestamp = first + pd.Timedelta(days=day, hours=hour)
            active = pv.loc[timestamp].to_numpy() * scale
            if np.any(active > ratings + 1e-12):
                raise ValueError('training screening exceeds fixed inverter rating')
            net.sgen['p_mw'], net.sgen['q_mvar'] = active, 0.
            net.load['p_mw'] = frames['load_active'].loc[timestamp].to_numpy()
            net.load['q_mvar'] = frames['load_reactive'].loc[timestamp].to_numpy()
            item = {'day': day, 'pv_scale': scale, 'hour': hour,
                    'timestamp': timestamp.isoformat()}
            try:
                pp.runpp(net, init='flat')
                v = net.res_bus.vm_pu.to_numpy()
                if not np.all(np.isfinite(v)):
                    raise FloatingPointError('nonfinite voltage after converged power flow')
                hi, lo = float(np.mean(v > 1.05)), float(np.mean(v < .95))
                over += hi
                under += lo
                max_over = max(max_over, float(np.maximum(v - 1.05, 0).max()))
                max_under = max(max_under, float(np.maximum(.95 - v, 0).max()))
                item.update({'converged': True, 'over_rate': hi, 'under_rate': lo,
                             'v_min': float(v.min()), 'v_max': float(v.max())})
            except ppException as exc:
                failed += 1
                item.update({'converged': False, 'error_type': type(exc).__name__,
                             'message': str(exc)})
            snapshots.append(item)
        rows.append({'day': day, 'pv_scale': scale, 'stratum': classify_risk(over, under, failed),
                     'screening_over_rate': over / len(HOURS),
                     'screening_under_rate': under / len(HOURS),
                     'max_sampled_overvoltage_pu': max_over,
                     'max_sampled_undervoltage_pu': max_under,
                     'failed_snapshots': failed, 'planned_snapshots': len(HOURS)})
        if len(rows) % 100 == 0:
            print(json.dumps({'screening': scenario, 'pv_scale': scale,
                              'days_completed': len(rows)}), flush=True)
    final_data_hashes = {p.name: file_hash(p) for p in root.iterdir() if p.is_file()}
    if final_data_hashes != initial_data_hashes:
        raise RuntimeError('source data changed while screening')
    result = {'scenario': scenario, 'pv_scale': scale, 'rows': rows, 'snapshots': snapshots,
              'source_sha256': initial_data_hashes,
              's_max_mva': ratings.tolist()}
    json_write(Path(output), result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--last-day', type=int, default=998)
    args = parser.parse_args()
    boundary = ROOT / 'exp/revision_access_41572'
    destination = args.output.resolve()
    if boundary.resolve() not in destination.parents or destination.exists():
        raise ValueError('screening output must be a fresh revision child')
    if not 1 <= args.last_day < 999 or args.workers < 1:
        raise ValueError('invalid screening days or workers')
    destination.mkdir(parents=True)
    code_hash = file_hash(Path(__file__))
    jobs = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for scenario in ('case33_3min_final', 'case141_3min_final'):
            for scale in SCALES:
                jobs.append(executor.submit(scan_scale, scenario, scale,
                    list(range(1, args.last_day + 1)),
                    str(destination / f'{scenario}_k{scale}.json')))
        for job in as_completed(jobs):
            print(json.dumps({'completed_scan': job.result()}), flush=True)
    if code_hash != file_hash(Path(__file__)):
        raise RuntimeError('screening source changed while running')
    for scenario in ('case33_3min_final', 'case141_3min_final'):
        rows, scale_records = [], []
        for scale in SCALES:
            scale_path = destination / f'{scenario}_k{scale}.json'
            scale_record = json.loads(scale_path.read_text())
            rows += scale_record['rows']
            scale_records.append(scale_record)
        rows.sort(key=lambda r: (r['day'], r['pv_scale']))
        validate_pool(rows)
        if any(r['source_sha256'] != scale_records[0]['source_sha256']
               or r['s_max_mva'] != scale_records[0]['s_max_mva'] for r in scale_records):
            raise RuntimeError('screening scales disagree on source data or fixed ratings')
        json_write(destination / f'{scenario}_pool.json', {
            'schema': 2, 'scenario': scenario,
            'data_directory': str((ROOT / 'environments/var_voltage_control/data' / scenario).resolve()),
            'data_sha256': scale_records[0]['source_sha256'],
            's_max_mva': scale_records[0]['s_max_mva'],
            'source_scans': [{'path': str((destination / f'{scenario}_k{k}.json').resolve()),
                              'sha256': file_hash(destination / f'{scenario}_k{k}.json')} for k in SCALES],
            'phase': 'training_only_scenario_screening',
            'sampling_proxy_only': True, 'not_full_day_qsts': True,
            'sampled_hours': HOURS, 'statistics_end_day_exclusive': 999,
            'incomplete_day_zero_excluded': True, 'rows': rows,
            'script_sha256': code_hash,
            'stratum_counts': {s: sum(r['stratum'] == s for r in rows) for s in STRATA}})


if __name__ == '__main__':
    main()
