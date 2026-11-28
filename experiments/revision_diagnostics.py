"""Same-state feasibility diagnostics; never interprets solver failure as infeasibility.

The CLI selects the lowest- and highest-voltage snapshots from validation-only
pilot trajectories. No model tuning or final test evaluation is performed.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandapower as pp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_q1_fixed_test_traditional_baselines import (
    _env_reactive_limits, _is_known_nonconvergence, _ensure_opf_costs,
    load_env_config, make_env, run_droop_step,
)


def finite_json(value):
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [finite_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def physical_inputs(env):
    net = env.powergrid
    load_columns = [c for c in ('bus', 'p_mw', 'q_mvar', 'scaling', 'in_service') if c in net.load]
    return dict(inverter_p_mw=net.sgen.p_mw.to_numpy().tolist(),
                inverter_s_max_mva=np.asarray(env.s_max).tolist(),
                load=net.load[load_columns].to_dict(orient='list'),
                ext_grid=net.ext_grid[['bus', 'vm_pu', 'va_degree']].to_dict(orient='list'),
                alpha=float(env.args.action_scale),
                night=getattr(env.args, 'nighttime_reactive_power', 'enabled'))


def input_hash(env):
    encoded = json.dumps(finite_json(physical_inputs(env)), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def solution_residuals(env, frozen_inputs):
    """Check returned Q by a separately solved AC flow at frozen P/load/S/alpha."""
    from pandapower.pypower.makeSbus import makeSbus
    from pandapower.pypower.makeYbus import makeYbus
    from pandapower.pypower.idx_bus import VM, VA

    net = env.powergrid
    voltage = net.res_bus.vm_pu.to_numpy(dtype=float)
    q = net.sgen.q_mvar.to_numpy(dtype=float)
    lower, upper = _env_reactive_limits(env)
    ppc = net._ppc
    internal = ppc['internal']
    bus, gen = internal.get('bus', ppc['bus']), internal.get('gen', ppc['gen'])
    vm = bus[:, VM] * np.exp(1j * bus[:, VA] * np.pi / 180.)
    specified = makeSbus(ppc['baseMVA'], bus, gen)
    admittance = internal['Ybus']
    if admittance.shape != (len(vm), len(vm)):
        admittance, _, _ = makeYbus(ppc['baseMVA'], bus, internal.get('branch', ppc['branch']))
    calculated = vm * np.conj(admittance @ vm)
    mismatch = (calculated - specified) * ppc['baseMVA']
    residuals = dict(
        inputs_unchanged=physical_inputs(env) == frozen_inputs,
        voltage_min_pu=float(voltage.min()), voltage_max_pu=float(voltage.max()),
        voltage_violation_max_pu=float(max(0., env.v_lower - voltage.min(), voltage.max() - env.v_upper)),
        control_bound_violation_max_mvar=float(max(0., np.max(lower - q), np.max(q - upper))),
        inverter_circle_violation_max_mva2=float(max(0., np.max(net.sgen.p_mw.to_numpy()**2 + q**2 - env.s_max**2))),
        ac_balance_max_mva=float(np.max(np.abs(mismatch))),
        ac_balance_max_mw=float(np.max(np.abs(mismatch.real))),
        ac_balance_max_mvar=float(np.max(np.abs(mismatch.imag))),
        voltage_violation_fraction=float(np.mean((voltage < env.v_lower) | (voltage > env.v_upper))),
        inverter_q_mvar=q.tolist(), bus_vm_pu=voltage.tolist(),
        network_active_loss_mw=float(net.res_line.pl_mw.sum()),
    )
    # This is a voltage/reactive-domain witness, not a general security claim.
    residuals['feasible_voltage_reactive_witness'] = bool(
        residuals['inputs_unchanged'] and np.all(np.isfinite(voltage)) and
        residuals['voltage_violation_max_pu'] <= 1e-6 and
        residuals['control_bound_violation_max_mvar'] <= 1e-7 and
        residuals['inverter_circle_violation_max_mva2'] <= 1e-7 and
        residuals['ac_balance_max_mva'] <= 1e-6)
    residuals['certificate_tolerances'] = dict(voltage_pu=1e-6, q_mvar=1e-7, circle_mva2=1e-7, ac_mva=1e-6)
    return residuals


def _run_witness_opf(env):
    """Fixed-P Q dispatch, fixed slack voltage, no curtailment or voltage slack."""
    net = env.powergrid
    active = net.sgen.p_mw.to_numpy(copy=True)
    lower, upper = _env_reactive_limits(env)
    net.sgen['min_p_mw'] = active
    net.sgen['max_p_mw'] = active
    net.sgen['min_q_mvar'] = lower
    net.sgen['max_q_mvar'] = upper
    net.sgen['controllable'] = True
    net.load['controllable'] = False
    net.ext_grid['controllable'] = False
    # A small inner margin prevents routine OPF stopping tolerance at the
    # nominal voltage boundary from producing a false strict feasibility claim.
    net.bus['min_vm_pu'] = env.v_lower + 1e-5
    net.bus['max_vm_pu'] = env.v_upper - 1e-5
    _ensure_opf_costs(net)
    pp.runopp(net, init='flat', numba=False, verbose=False,
              OPF_VIOLATION=1e-8, PDIPM_FEASTOL=1e-8, PDIPM_MAX_IT=200)
    raw_q = net.res_sgen.q_mvar.to_numpy(dtype=float, copy=True)
    if not np.all(np.isfinite(raw_q)):
        raise ValueError('nonfinite OPF Q output')
    # Retain raw solution; no hidden clipping may manufacture the certificate.
    net.sgen['q_mvar'] = raw_q
    pp.runpp(net, init='flat', numba=False, tolerance_mva=1e-9, max_iteration=50)


def diagnose_snapshot(env):
    """Return policy, bounded Droop, and AC-OPF outcomes for one unchanged state."""
    frozen = physical_inputs(env)
    outcomes = {}
    for method in ('policy_snapshot', 'droop', 'ac_opf_witness'):
        trial = copy.copy(env)
        trial.powergrid = copy.deepcopy(env.powergrid)
        trial.powerflow_failures = []
        started = time.perf_counter()
        try:
            if method == 'droop':
                converged = run_droop_step(trial)
                if not converged:
                    outcomes[method] = dict(status='solver_or_fixed_point_not_converged',
                                            feasible_voltage_reactive_witness=False,
                                            infeasibility_proven=False)
                    continue
                pp.runpp(trial.powergrid, init='flat', numba=False, tolerance_mva=1e-9, max_iteration=50)
            elif method == 'ac_opf_witness':
                _run_witness_opf(trial)
            else:
                pp.runpp(trial.powergrid, init='flat', numba=False, tolerance_mva=1e-9, max_iteration=50)
            outcomes[method] = dict(status='solved', **solution_residuals(trial, frozen),
                                    infeasibility_proven=False)
        except Exception as error:
            if not _is_known_nonconvergence(error):
                raise
            outcomes[method] = dict(status='solver_not_converged', exception_type=type(error).__name__,
                                    message=str(error), feasible_voltage_reactive_witness=False,
                                    infeasibility_proven=False)
        finally:
            if method in outcomes:
                outcomes[method]['wall_seconds'] = time.perf_counter() - started
                outcomes[method]['input_sha256'] = input_hash(trial)
    return dict(input_sha256=input_hash(env), fixed_inputs=frozen, outcomes=outcomes,
                interpretation='A verified successful solution is a feasibility witness; a failed local solve never proves infeasibility.',
                witness_scope='single-snapshot AC balance, voltage bounds, fixed P/load/S/slack voltage, alpha Q interval and inverter circle; no dynamic stability or global optimality claim')


def diagnose_failure_snapshot(env, failure):
    """Reconstruct newly retained numerical-failure inputs without replacing P/load.

    The caller supplies the matching network/configuration. Historical pilots
    without retained numeric failure inputs cannot be reconstructed this way.
    """
    snapshot = failure['snapshot']
    if float(snapshot['action_scale']) != float(env.args.action_scale):
        raise ValueError('failure alpha does not match diagnostic environment')
    if snapshot['nighttime_reactive_power'] != getattr(env.args, 'nighttime_reactive_power', 'enabled'):
        raise ValueError('failure nighttime mode does not match diagnostic environment')
    if list(env.powergrid.sgen.index) != snapshot['inverter_index'] or list(env.powergrid.load.index) != snapshot['load_index']:
        raise ValueError('failure equipment ordering does not match diagnostic environment')
    trial = copy.copy(env)
    trial.powergrid = copy.deepcopy(env.powergrid)
    trial.s_max = np.asarray(snapshot['inverter_s_max_mva'], dtype=float)
    for column, key in [('p_mw','inverter_p_mw'), ('q_mvar','inverter_q_mvar')]:
        trial.powergrid.sgen[column] = np.asarray(snapshot[key], dtype=float)
    for column, key in [('p_mw','load_p_mw'), ('q_mvar','load_q_mvar'),
                        ('scaling','load_scaling'), ('in_service','load_in_service')]:
        if snapshot.get(key) is not None:
            trial.powergrid.load[column] = np.asarray(snapshot[key], dtype=bool if column == 'in_service' else float)
    trial._last_nominal_pv_mw = np.asarray(snapshot['nominal_pv_mw'], dtype=float)
    result = diagnose_snapshot(trial)
    result['original_failure'] = failure
    return result


def select_validation_snapshots(bundle: Path):
    summary = json.loads((bundle / 'fixed_test_summary.json').read_text(encoding='utf-8'))
    rows = list(csv.DictReader((bundle / 'fixed_test_step_metrics.csv').open(encoding='utf-8', newline='')))
    if any(not 1000 <= int(row['day_index']) < 1030 for row in rows):
        raise ValueError('diagnostic selection accepts validation days only')
    with np.load(bundle / 'fixed_test_node_voltages.npz', allow_pickle=False) as arrays:
        voltage = arrays['node_voltages']
        executed = arrays['executed_mask'].astype(bool)
    if not executed.any():
        raise ValueError('trajectory has no finite executed snapshots; supply retained failure snapshots')
    indices = np.flatnonzero(executed)
    finite = voltage[indices]
    chosen = sorted(set([int(indices[np.argmin(np.min(finite, axis=1))]),
                         int(indices[np.argmax(np.max(finite, axis=1))])]))
    return summary, [(rows[i], voltage[i]) for i in chosen]


def diagnose_bundle(bundle: Path, env):
    summary, selected = select_validation_snapshots(bundle)
    results = []
    for row, old_voltage in selected:
        day, step = int(row['day_index']), int(row['step_index'])
        with contextlib.redirect_stdout(io.StringIO()):
            env.manual_reset(day, int(summary['start_hour']), 0)
        env.steps = step
        env._set_demand_and_pv(add_noise=False)
        env._loaded_step = step
        np.testing.assert_allclose(env.powergrid.sgen.p_mw, json.loads(row['inverter_p_mw']), atol=1e-12, rtol=0)
        np.testing.assert_allclose(env.s_max, json.loads(row['inverter_s_max_mva']), atol=1e-12, rtol=0)
        env.powergrid.sgen['q_mvar'] = np.asarray(json.loads(row['inverter_q_mvar']))
        result = diagnose_snapshot(env)
        result.update(source_bundle=str(bundle), day_index=day, step=step, timestamp=row['timestamp'])
        policy = result['outcomes']['policy_snapshot']
        if policy['status'] == 'solved':
            mismatch = float(np.max(np.abs(np.asarray(policy['bus_vm_pu']) - old_voltage)))
            if mismatch > 1e-6:
                raise ValueError(f'reconstructed policy state does not match stored voltage: {mismatch}')
            result['stored_voltage_reconstruction_max_abs_pu'] = mismatch
        results.append(result)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot-root', type=Path, default=ROOT/'exp/revision_access_41572/pilot/foundation_02')
    parser.add_argument('--scenario', choices=['case33_3min_final', 'case141_3min_final'], default='case141_3min_final')
    parser.add_argument('--solvers', nargs='+', default=['matd3_reference', 'matd3'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    output = args.output.resolve()
    boundary = ROOT / 'exp/revision_access_41572'
    if boundary not in output.parents or output.exists():
        raise ValueError('output must be a fresh child of exp/revision_access_41572')
    output.mkdir(parents=True)
    records = []
    for points, name in ((240, 'validation_best'), (480, 'validation_24h')):
        config = load_env_config(args.scenario, 1.5, strict_revision=True, max_steps=points,
                                 start_hour=6 if points == 240 else 0, days=[1000])
        env = make_env(config)
        for solver in args.solvers:
            bundle = args.pilot_root / args.scenario / solver / name
            records.extend(diagnose_bundle(bundle, env))
            print(f'diagnosed {solver} {name}: {len(records)} selected snapshots', flush=True)
        env.close()
    report = dict(scenario=args.scenario, phase='validation_diagnostic_only', formal_evidence=False,
                  selection='Per solver and time window, the minimum-voltage and maximum-voltage executed snapshots; deduplicated.',
                  source_pilot=str(args.pilot_root.resolve()), snapshots=records,
                  source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in [Path(__file__), ROOT/'experiments/run_q1_fixed_test_traditional_baselines.py',
                                           ROOT/'environments/var_voltage_control/voltage_control_env.py']})
    (output/'diagnostics.json').write_text(json.dumps(finite_json(report), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(str(output/'diagnostics.json'), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
