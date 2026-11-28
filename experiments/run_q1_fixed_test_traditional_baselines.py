"""Evaluate bounded Droop and OPF references on the strict fixed-test protocol."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandapower as pp
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environments.var_voltage_control.voltage_control_env import VoltageControl
from experiments.fixed_test_protocol import (
    POINTS_PER_DAY,
    evaluate_controller_fixed_days,
    write_fixed_test_artifacts,
)
from experiments.traditional_action_limits import (
    bounded_reactive_limits,
    normalized_action_bounds,
    q_to_bounded_actions,
    reactive_capability,
)
from utilities.util import convert


FORMAL_RELATIVE_ROOT = Path("exp/q1_submission_v2_strict")
SMOKE_RELATIVE_PARENT = Path("exp/q1_submission_v2_traditional_smoke")
REVIEW_SMOKE_RELATIVE_PARENT = Path(
    "exp/q1_submission_v2_traditional_review_smoke"
)
ACTION_SCALES = {
    "case33_3min_final": 0.8,
    "case141_3min_final": 0.6,
}
KNOWN_NONCONVERGENCE_NAMES = {"LoadflowNotConverged", "OPFNotConverged"}
DROOP_GAIN = 0.1
DROOP_MAX_ITERATIONS = 100
DROOP_CONVERGENCE_TOLERANCE = 1e-4
DROOP_VOLTAGE_CURVE = {
    "full_injection_at_or_below": 0.95,
    "zero_lower": 1.0,
    "zero_upper": 1.0,
    "full_absorption_at_or_above": 1.05,
}
OPF_SGEN_REACTIVE_QUADRATIC_COEFFICIENT = 1.0
OPF_GRID_ACTIVE_LINEAR_COEFFICIENT = 1.0
CONTROLLER_DEFINITIONS = {
    "droop": {
        "gain": DROOP_GAIN,
        "max_iterations": DROOP_MAX_ITERATIONS,
        "convergence_norm": "l2",
        "convergence_tolerance": DROOP_CONVERGENCE_TOLERANCE,
        "voltage_curve_pu": DROOP_VOLTAGE_CURVE,
    },
    "opf": {
        "objective": {
            "sgen_reactive_quadratic_coefficient": (
                OPF_SGEN_REACTIVE_QUADRATIC_COEFFICIENT
            ),
            "grid_active_linear_coefficient": OPF_GRID_ACTIVE_LINEAR_COEFFICIENT,
            "fixed_exogenous_power": True,
        },
        "solver_calls": {
            "pre_power_flow": {"function": "runpp", "numba": False},
            "optimization": {
                "function": "runopp",
                "init": "results",
                "verbose": False,
                "numba": False,
            },
            "post_power_flow": {
                "function": "runpp",
                "init": "results",
                "numba": False,
            },
        },
    },
}


def droop_q_single(
    p_single: float,
    s_rated: float,
    voltage: float,
    q_max_manual: float,
) -> float:
    """Pure volt-var request used by the bounded Droop controller."""
    va = DROOP_VOLTAGE_CURVE["full_injection_at_or_below"]
    vd = DROOP_VOLTAGE_CURVE["full_absorption_at_or_above"]
    vb = DROOP_VOLTAGE_CURVE["zero_lower"]
    vc = DROOP_VOLTAGE_CURVE["zero_upper"]
    q_max = min(
        float(np.sqrt(max(float(s_rated) ** 2 - float(p_single) ** 2, 0.0))),
        float(q_max_manual),
    )
    if voltage <= va:
        return q_max
    if voltage > vd:
        return -q_max
    if vb <= voltage <= vc:
        return 0.0
    if voltage < vb:
        return q_max / (va - vb) * (voltage - vb)
    return (0.0 - q_max) / (vc - vd) * (vc - voltage)


def _is_known_nonconvergence(error: BaseException) -> bool:
    return any(
        cls.__name__ in KNOWN_NONCONVERGENCE_NAMES
        and cls.__module__.startswith("pandapower")
        for cls in type(error).__mro__
    )


def _run_powerflow_or_false(function: Callable[..., Any], *args, **kwargs) -> bool:
    try:
        function(*args, **kwargs)
    except Exception as error:
        if _is_known_nonconvergence(error):
            return False
        raise
    return True


def _env_capability(env: VoltageControl) -> np.ndarray:
    """Honor the environment's rating, active-domain and nighttime rules."""
    if hasattr(env, 'reactive_power_capacity'):
        return env.reactive_power_capacity()
    return reactive_capability(env.powergrid.sgen['p_mw'].to_numpy(), env.s_max)


def _env_reactive_limits(env: VoltageControl) -> tuple[np.ndarray, np.ndarray]:
    low, high = normalized_action_bounds(env.args)
    capability = _env_capability(env)
    return low * capability, high * capability


def run_droop_step(
    env: VoltageControl,
    max_ite: int = DROOP_MAX_ITERATIONS,
    gain: float = DROOP_GAIN,
) -> bool:
    """Apply bounded volt-var droop at the environment's current timestamp."""
    if not isinstance(max_ite, int) or max_ite <= 0:
        raise ValueError("max_ite must be a positive integer")
    if not np.isfinite(gain) or not 0.0 < gain <= 1.0:
        raise ValueError("gain must be in (0, 1]")

    active = env.powergrid.sgen["p_mw"].to_numpy(dtype=float, copy=True)
    rating = np.asarray(env.s_max, dtype=float)
    inverter_count = active.size
    if rating.shape != active.shape:
        raise ValueError("s_max length must match the number of inverters")
    requested_q = np.zeros(inverter_count, dtype=float)
    previous_voltage = np.full(inverter_count, np.inf, dtype=float)
    inverter_buses = env.powergrid.sgen["bus"].to_numpy(copy=True)

    for _ in range(max_ite):
        current_active = env.powergrid.sgen["p_mw"].to_numpy(dtype=float, copy=True)
        actions = q_to_bounded_actions(
            requested_q, current_active, rating, env.args
        )
        reactive_power, diagnostics = env._map_reactive_action(actions)
        env.powergrid.sgen.loc[:, "q_mvar"] = reactive_power
        q_min, q_max = _env_reactive_limits(env)
        _set_action_diagnostics(
            env,
            np.asarray(reactive_power, dtype=float),
            np.asarray(reactive_power, dtype=float),
            q_min,
            q_max,
            projection_ratio=float(
                diagnostics.get("action_projection_ratio", 0.0)
            ),
        )
        if not _run_powerflow_or_false(pp.runpp, env.powergrid, numba=False):
            return False

        voltage = env.powergrid.res_bus["vm_pu"].sort_index()
        inverter_voltage = voltage.loc[inverter_buses].to_numpy(dtype=float)
        if not np.all(np.isfinite(inverter_voltage)):
            raise ValueError("droop bus voltages must remain finite")
        if (
            np.linalg.norm(previous_voltage - inverter_voltage, ord=2)
            < DROOP_CONVERGENCE_TOLERANCE
        ):
            return True
        previous_voltage = inverter_voltage

        current_active = env.powergrid.sgen["p_mw"].to_numpy(dtype=float, copy=True)
        target_q = np.asarray(
            [
                droop_q_single(
                    current_active[index],
                    rating[index],
                    inverter_voltage[index],
                    rating[index],
                )
                for index in range(inverter_count)
            ],
            dtype=float,
        )
        requested_q = (1.0 - gain) * requested_q + gain * target_q
    return False


def _ensure_opf_costs(net: Any) -> None:
    if len(net.poly_cost):
        net.poly_cost.drop(net.poly_cost.index, inplace=True)
    for index in net.sgen.index:
        pp.create_poly_cost(
            net,
            index,
            "sgen",
            cp0_eur_per_mw=0.0,
            cp1_eur_per_mw=0.0,
            cq2_eur_per_mvar2=OPF_SGEN_REACTIVE_QUADRATIC_COEFFICIENT,
        )
    # With P_PV and load fixed, external-grid import differs from total active
    # network loss by a constant. Pandapower does not map et='line' to a cost
    # variable, so a line cost does not implement the claimed loss objective.
    for index in net.ext_grid.index:
        pp.create_poly_cost(
            net,
            index,
            "ext_grid",
            cp1_eur_per_mw=OPF_GRID_ACTIVE_LINEAR_COEFFICIENT,
        )


def _set_action_diagnostics(
    env: VoltageControl,
    raw_q: np.ndarray,
    q: np.ndarray,
    q_min: np.ndarray,
    q_max: np.ndarray,
    *,
    projection_ratio: float | None = None,
) -> None:
    active = env.powergrid.sgen["p_mw"].to_numpy(dtype=float, copy=True)
    capability = _env_capability(env)
    tolerance = 1e-10
    has_capacity = capability > tolerance
    utilization = np.divide(
        np.abs(q),
        capability,
        out=np.zeros_like(q, dtype=float),
        where=has_capacity,
    )
    has_available_range = (q_max - q_min) > tolerance
    at_available_boundary = (np.abs(q - q_min) <= tolerance) | (
        np.abs(q - q_max) <= tolerance
    )
    if projection_ratio is None:
        projection_ratio = float(np.mean(np.abs(raw_q - q) > tolerance))
    env._last_action_diagnostics = {
        "action_projection_ratio": float(projection_ratio),
        "reactive_capacity_utilization": float(np.mean(utilization)),
        "reactive_saturation_ratio": float(
            np.mean(has_capacity & (np.abs(q) >= capability - tolerance))
        ),
        "control_limit_saturation_ratio": float(
            np.mean(has_available_range & at_available_boundary)
        ),
        "control_limit_utilization": float(np.mean(np.divide(
            np.abs(q), np.maximum(np.abs(q_min), np.abs(q_max)),
            out=np.zeros_like(q), where=has_available_range))),
    }


def run_opf_step(env: VoltageControl) -> bool:
    """Solve one bounded OPF and synchronize the retained q with a power flow."""
    net = env.powergrid
    if not _run_powerflow_or_false(pp.runpp, net, numba=False):
        return False

    active = net.sgen["p_mw"].to_numpy(dtype=float, copy=True)
    q_min, q_max = _env_reactive_limits(env)
    net.sgen.loc[:, "min_p_mw"] = active
    net.sgen.loc[:, "max_p_mw"] = active
    net.sgen.loc[:, "min_q_mvar"] = q_min
    net.sgen.loc[:, "max_q_mvar"] = q_max
    net.sgen.loc[:, "controllable"] = True
    if hasattr(net, 'load'):
        net.load['controllable'] = False
    if hasattr(net, 'ext_grid'):
        net.ext_grid['controllable'] = False
    net.bus.loc[:, "min_vm_pu"] = env.v_lower
    net.bus.loc[:, "max_vm_pu"] = env.v_upper
    _ensure_opf_costs(net)

    if not _run_powerflow_or_false(
        pp.runopp,
        net,
        init="results",
        verbose=False,
        numba=False,
    ):
        return False

    raw_q = net.res_sgen["q_mvar"].to_numpy(dtype=float, copy=True)
    if raw_q.shape != q_min.shape or not np.all(np.isfinite(raw_q)):
        raise ValueError("OPF reactive-power result must be finite and shape-compatible")
    retained_q = np.clip(raw_q, q_min, q_max)
    net.sgen.loc[:, "q_mvar"] = retained_q
    _set_action_diagnostics(env, raw_q, retained_q, q_min, q_max)
    return _run_powerflow_or_false(pp.runpp, net, init="results", numba=False)


CONTROLLERS: dict[str, Callable[[VoltageControl], bool]] = {
    "droop": run_droop_step,
    "opf": run_opf_step,
}


def load_env_config(
    scenario: str,
    pv_scale: float,
    *,
    repo_root: str | Path = ROOT,
    strict_revision: bool = False,
    max_steps: int = POINTS_PER_DAY,
    start_hour: int = 6,
    days: Sequence[int] | None = None,
    nighttime_reactive_power: str = 'enabled',
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    config_path = root / "args/env_args/var_voltage_control.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["env_args"]
    config.update(
        {
            "data_path": str(
                root / "environments/var_voltage_control/data" / scenario
            ),
            "pv_scale": float(pv_scale),
            "mode": "distributed",
            "voltage_barrier_type": "l1",
            "action_mapping": "capacity_adaptive",
            "action_bias": 0.0,
            "action_scale": ACTION_SCALES[scenario],
            "episode_limit": POINTS_PER_DAY,
            "reset_action": False,
        }
    )
    if strict_revision:
        if (max_steps, start_hour) not in {(240, 6), (480, 0)}:
            raise ValueError('revision protocol requires 240@06:00 or 480@00:00')
        if nighttime_reactive_power not in {'enabled', 'disabled'}:
            raise ValueError('unsupported nighttime reactive-power mode')
        config.update({
            'statistics_end_day_exclusive': 999, 'capacity_reference_pv_scale': 1.5,
            'active_power_overflow': 'reject', 'nighttime_reactive_power': nighttime_reactive_power,
            'observation_timing': 'current_pre_control', 'strict_episode_timestamps': True,
            'episode_limit': max_steps, 'start_hour': start_hour, 'start_minute': 0,
            'start_day_candidates': list(days) if days is not None else list(range(1000, 1030)),
            'voltage_weight': 1.0, 'violation_weight': 0.0, 'q_weight': 0.1,
            'add_noise': False,
        })
    return config


def build_revision_traditional_plan(*, repo_root: str | Path, scenario: str,
                                    methods: Sequence[str], days: Sequence[int],
                                    points: int, output: str | Path,
                                    nighttime_reactive_power: str = 'enabled') -> dict[str, Any]:
    """New protocol evidence with explicit split and 12/24-hour boundaries."""
    repository = Path(repo_root).resolve()
    output_root = _resolve_from_repo(output, repository)
    boundary = repository / 'exp/revision_access_41572'
    if boundary not in output_root.parents:
        raise ValueError('revision traditional output must be a child of exp/revision_access_41572')
    selected = list(days)
    if not selected or selected != sorted(set(selected)) or not (
        all(1000 <= d < 1030 for d in selected) or all(1030 <= d < 1060 for d in selected)
    ):
        raise ValueError('days must be unique sorted validation or test days, without mixing splits')
    if points not in (240, 480) or scenario not in ACTION_SCALES:
        raise ValueError('unsupported scenario or point count')
    ordered = list(dict.fromkeys(methods))
    if not ordered or any(m not in CONTROLLERS for m in ordered):
        raise ValueError('methods must be drawn from: droop, opf')
    if nighttime_reactive_power not in {'enabled', 'disabled'}:
        raise ValueError('unsupported nighttime reactive-power mode')
    scale = ACTION_SCALES[scenario]
    return dict(schema_version=2, revision_protocol=True, scenario=scenario, methods=ordered,
                pv_scale=1.5, test_days=selected, max_steps=points, start_hour=6 if points == 240 else 0,
                cadence_minutes=3, reset_action=False, add_noise=False,
                action_mapping='capacity_adaptive', action_scale=scale, action_bias=0.,
                nighttime_reactive_power=nighttime_reactive_power,
                normalized_action_bounds=[-scale, scale], strict_shape=False,
                smoke=all(d < 1030 for d in selected), repo_root=str(repository), output_root=str(output_root),
                runs=[dict(method=m, output_dir=str(output_root / 'traditional' / scenario / m)) for m in ordered])


def make_env(config: Mapping[str, Any]) -> VoltageControl:
    with contextlib.redirect_stdout(io.StringIO()):
        return VoltageControl(convert(dict(config)))


def _resolve_from_repo(path: str | Path, repo_root: Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = repo_root / candidate
    return candidate.resolve()


def build_traditional_plan(
    *,
    repo_root: str | Path,
    scenario: str,
    methods: Sequence[str],
    pv_scale: float,
    test_start_day: int,
    test_days: int,
    max_steps: int,
    start_hour: int,
    smoke: bool,
    save_path: str | Path | None,
) -> dict[str, Any]:
    """Validate the requested evidence boundary without touching the filesystem."""
    repository = Path(repo_root).resolve()
    if scenario not in ACTION_SCALES:
        raise ValueError(f"unsupported scenario: {scenario}")
    ordered_methods = list(dict.fromkeys(methods))
    if not ordered_methods or any(method not in CONTROLLERS for method in ordered_methods):
        raise ValueError("methods must be drawn from: droop, opf")
    if not np.isfinite(pv_scale) or float(pv_scale) != 1.5:
        raise ValueError("strict traditional references require pv_scale=1.5")

    if smoke:
        if test_days != 1 or max_steps != POINTS_PER_DAY or start_hour != 6:
            raise ValueError("smoke mode requires one day of 240 points from 06:00")
        expected_parent = (repository / SMOKE_RELATIVE_PARENT).resolve()
        review_parent = (repository / REVIEW_SMOKE_RELATIVE_PARENT).resolve()
        selected_parent = (
            expected_parent
            if save_path is None
            else _resolve_from_repo(save_path, repository)
        )
        if selected_parent not in {expected_parent, review_parent}:
            raise ValueError(
                "smoke output must use a dedicated smoke or review-smoke root"
            )
        output_root = selected_parent / FORMAL_RELATIVE_ROOT.name
        strict_shape = False
    else:
        if (
            test_start_day != 1030
            or test_days != 30
            or max_steps != POINTS_PER_DAY
            or start_hour != 6
        ):
            raise ValueError(
                "formal traditional references require days 1030-1059 and 240 points from 06:00"
            )
        expected_root = (repository / FORMAL_RELATIVE_ROOT).resolve()
        output_root = (
            expected_root
            if save_path is None
            else _resolve_from_repo(save_path, repository)
        )
        if output_root != expected_root:
            raise ValueError("formal output requires exp/q1_submission_v2_strict")
        strict_shape = True

    action_scale = ACTION_SCALES[scenario]
    low, high = normalized_action_bounds(
        {"action_scale": action_scale, "action_bias": 0.0}
    )
    days = list(range(int(test_start_day), int(test_start_day) + int(test_days)))
    runs = [
        {
            "method": method,
            "output_dir": str(output_root / "traditional" / scenario / method),
        }
        for method in ordered_methods
    ]
    return {
        "schema_version": 1,
        "scenario": scenario,
        "methods": ordered_methods,
        "pv_scale": float(pv_scale),
        "test_days": days,
        "max_steps": int(max_steps),
        "start_hour": int(start_hour),
        "cadence_minutes": 3,
        "reset_action": False,
        "add_noise": False,
        "action_mapping": "capacity_adaptive",
        "action_scale": action_scale,
        "action_bias": 0.0,
        "normalized_action_bounds": [low, high],
        "strict_shape": strict_shape,
        "smoke": bool(smoke),
        "repo_root": str(repository),
        "output_root": str(output_root),
        "runs": runs,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_snapshot(repo_root: Path) -> dict[str, Any]:
    def run_git(*arguments: str) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *arguments],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(arguments)} failed: {completed.stderr.strip()}"
            )
        return completed

    revision = run_git("rev-parse", "HEAD").stdout.strip()
    dirty = bool(
        run_git("status", "--porcelain", "--untracked-files=all").stdout.strip()
    )
    return {"revision": revision, "dirty": dirty}


def _input_record(role: str, path: Path, repo_root: Path) -> dict[str, Any]:
    repository = repo_root.resolve(strict=True)
    absolute = path.resolve(strict=True)
    if not absolute.is_file():
        raise FileNotFoundError(f"required provenance input is missing: {absolute}")
    try:
        repository_path = absolute.relative_to(repository).as_posix()
    except ValueError:
        raise ValueError(
            f"required provenance input resolves outside repository: {absolute}"
        ) from None
    return {
        "role": role,
        "path": repository_path,
        "absolute_path": str(absolute),
        "size_bytes": absolute.stat().st_size,
        "sha256": _sha256(absolute),
    }


def _input_manifest(
    config: Mapping[str, Any], repo_root: Path
) -> list[dict[str, Any]]:
    data_directory = Path(config["data_path"])
    paths = (
        ("model", data_directory / "model.p"),
        ("pv_active", data_directory / "pv_active.csv"),
        ("load_active", data_directory / "load_active.csv"),
        ("load_reactive", data_directory / "load_reactive.csv"),
        (
            "environment_yaml",
            repo_root / "args/env_args/var_voltage_control.yaml",
        ),
        (
            "runner_source",
            repo_root / "experiments/run_q1_fixed_test_traditional_baselines.py",
        ),
        (
            "action_limit_source",
            repo_root / "experiments/traditional_action_limits.py",
        ),
        (
            "fixed_test_protocol_source",
            repo_root / "experiments/fixed_test_protocol.py",
        ),
        (
            "voltage_control_env_source",
            repo_root / "environments/var_voltage_control/voltage_control_env.py",
        ),
    )
    return [_input_record(role, path, repo_root) for role, path in paths]


def _runtime_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandapower": str(pp.__version__),
    }


def _build_method_metadata(
    *,
    plan: Mapping[str, Any],
    method: str,
    summary: Mapping[str, Any],
    artifact_paths: Mapping[str, str],
    git_snapshot: Mapping[str, Any],
    runtime_versions: Mapping[str, str],
    input_manifest: list[dict[str, Any]],
) -> dict[str, Any]:
    scale = float(plan["action_scale"])
    bounds = list(plan["normalized_action_bounds"])
    return {
        "schema_version": 2,
        "method": method,
        "scenario": plan["scenario"],
        "pv_scale": plan["pv_scale"],
        "test_days": plan["test_days"],
        "max_steps": plan["max_steps"],
        "start_hour": plan["start_hour"],
        "cadence_minutes": plan["cadence_minutes"],
        "zero_initial_q": True,
        "reset_action": False,
        "add_noise": False,
        "action_mapping": plan["action_mapping"],
        "action_scale": plan["action_scale"],
        "action_bias": plan["action_bias"],
        "normalized_action_bounds": plan["normalized_action_bounds"],
        "control_protocol": {
            "zero_initial_q": True,
            "action_scale": scale,
            "action_bias": 0.0,
            "normalized_action_bounds": bounds,
            "trajectory_schema": "fixed_test_trajectory_schema.json",
            "step_metrics": "fixed_test_step_metrics.csv",
        },
        "fixed_test_protocol": {
            "date_window": {
                "start_day": min(plan['test_days']),
                "end_day": max(plan['test_days']),
                "day_count": len(plan['test_days']),
            },
            "points_per_day": plan['max_steps'],
            "window": {
                "start": f"{plan['start_hour']:02d}:00",
                "end": f"{(plan['start_hour'] * 60 + (plan['max_steps'] - 1) * 3) // 60:02d}:{((plan['max_steps'] - 1) * 3) % 60:02d}",
                "cadence_minutes": 3,
            },
            "trajectory_schema": {
                "path": "fixed_test_trajectory_schema.json",
                "schema_version": 2,
                "inverter_vector_fields": [
                    "inverter_p_mw",
                    "inverter_q_mvar",
                    "inverter_s_max_mva",
                ],
            },
            "instantaneous_capacity_circle": {
                "equation": "|q_i| <= sqrt(max(S_i^2 - p_i^2, 0)) + 1e-10",
                "tolerance": 1e-10,
            },
        },
        "reactive_limit_equation": (
            "q_bounds = normalized_bounds * sqrt(max(S_max^2 - P^2, 0))"
        ),
        "reactive_saturation_definition": (
            "fraction at the nonzero physical instantaneous reactive capacity"
        ),
        "control_limit_saturation_definition": (
            "fraction at the alpha-bounded instantaneous reactive interval"
        ),
        "strict_shape": plan["strict_shape"],
        "smoke": plan["smoke"],
        "selected_controller": method,
        "controller_definitions": CONTROLLER_DEFINITIONS,
        "summary": dict(summary),
        "artifact_sha256": {
            name: _sha256(Path(path)) for name, path in artifact_paths.items()
        },
        "provenance": {
            "git": dict(git_snapshot),
            "runtime": dict(runtime_versions),
            "inputs": input_manifest,
        },
    }


def _validate_method_bundle(directory: Path) -> None:
    expected = {
        "fixed_test_step_metrics.csv",
        "fixed_test_daily_metrics.csv",
        "fixed_test_node_voltages.npz",
        "fixed_test_trajectory_schema.json",
        "fixed_test_summary.json",
        "method_metadata.json",
    }
    actual = {path.name for path in directory.iterdir() if path.is_file()}
    if actual != expected:
        raise RuntimeError("traditional method bundle is incomplete")


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing overwrite of method metadata: {path}")
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def execute_traditional_plan(
    plan: Mapping[str, Any],
    *,
    env_factory: Callable[[Mapping[str, Any]], Any] | None = None,
    controllers: Mapping[str, Callable[[Any], bool]] | None = None,
) -> list[dict[str, Any]]:
    """Execute each method solely through the shared Task 5 evaluator/writer."""
    runs = list(plan["runs"])
    targets = [Path(run["output_dir"]) for run in runs]
    existing = [path for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"refusing overwrite of traditional output: {existing[0]}")

    controller_table = CONTROLLERS if controllers is None else controllers
    missing_controllers = [
        run["method"] for run in runs if run["method"] not in controller_table
    ]
    if missing_controllers:
        raise ValueError(
            f"no controller registered for method: {missing_controllers[0]}"
        )
    repo_root = Path(plan["repo_root"])
    output_root = Path(plan["output_root"])
    traditional_root = output_root / "traditional"
    scenario = plan["scenario"]
    if scenario not in ACTION_SCALES:
        raise ValueError(f"unsupported scenario: {scenario}")
    scenario_root = traditional_root / scenario
    expected_targets = [scenario_root / run["method"] for run in runs]
    if targets != expected_targets:
        raise ValueError("traditional plan output target is not canonical")
    if scenario_root.exists():
        raise FileExistsError(
            f"refusing overwrite of traditional output: {scenario_root}"
        )
    config = load_env_config(
        plan["scenario"], plan["pv_scale"], repo_root=repo_root,
        strict_revision=bool(plan.get('revision_protocol', False)),
        max_steps=int(plan['max_steps']), start_hour=int(plan['start_hour']),
        days=plan['test_days'], nighttime_reactive_power=plan.get('nighttime_reactive_power', 'enabled'),
    )
    git_snapshot = _git_snapshot(repo_root)
    runtime_versions = _runtime_versions()
    input_manifest = _input_manifest(config, repo_root)

    created_output_root = False
    if not output_root.exists():
        output_root.mkdir(parents=True)
        created_output_root = True
    created_traditional_root = False
    if not traditional_root.exists():
        traditional_root.mkdir()
        created_traditional_root = True
    staging_root = traditional_root / f".{scenario}-{uuid.uuid4().hex[:8]}"
    outputs: list[dict[str, Any]] = []
    try:
        for run in runs:
            method = run["method"]
            if env_factory is None:
                env = make_env(config)
            else:
                env = env_factory(config)
            bundle_dir = staging_root / method
            try:
                result = evaluate_controller_fixed_days(
                    env=env,
                    controller=controller_table[method],
                    days=list(plan["test_days"]),
                    max_steps=int(plan["max_steps"]),
                    start_hour=int(plan["start_hour"]),
                    _strict_shape=bool(plan["strict_shape"]),
                )
                artifact_paths = write_fixed_test_artifacts(
                    result, bundle_dir, "fixed_test"
                )
                metadata = _build_method_metadata(
                    plan=plan,
                    method=method,
                    summary=result.summary,
                    artifact_paths=artifact_paths,
                    git_snapshot=git_snapshot,
                    runtime_versions=runtime_versions,
                    input_manifest=input_manifest,
                )
                metadata['effective_environment_configuration'] = config
                if hasattr(env, 'environment_metadata'):
                    metadata['environment'] = env.environment_metadata()
                metadata['powerflow_failures'] = getattr(env, 'powerflow_failures', [])
                _atomic_write_json(bundle_dir / "method_metadata.json", metadata)
                _validate_method_bundle(bundle_dir)
                outputs.append(
                    {
                        "method": method,
                        "output_dir": str(scenario_root / method),
                        "summary": result.summary,
                    }
                )
            finally:
                close = getattr(env, "close", None)
                if callable(close):
                    close()
        os.replace(staging_root, scenario_root)
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        if created_traditional_root:
            try:
                traditional_root.rmdir()
            except OSError:
                pass
        if created_output_root:
            try:
                output_root.rmdir()
            except OSError:
                pass
        raise
    return outputs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run strict bounded Droop/OPF fixed-date references."
    )
    parser.add_argument(
        "--scenario",
        choices=sorted(ACTION_SCALES),
        default="case33_3min_final",
    )
    parser.add_argument("--methods", nargs="+", choices=sorted(CONTROLLERS), default=["droop", "opf"])
    parser.add_argument("--pv-scale", type=float, default=1.5)
    parser.add_argument("--test-start-day", type=int, default=1030)
    parser.add_argument("--test-days", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=POINTS_PER_DAY)
    parser.add_argument("--start-hour", type=int, default=6)
    parser.add_argument("--save-path", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument('--revision', action='store_true', help='Use fixed-S training-prefix 240/480-point revision protocol')
    parser.add_argument('--nighttime-reactive-power', choices=['enabled', 'disabled'], default='enabled')
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: str | Path = ROOT,
) -> int:
    args = _parser().parse_args(argv)
    if args.revision:
        if args.save_path is None:
            raise ValueError('revision execution requires an explicit fresh --save-path')
        if args.pv_scale != 1.5 or args.start_hour != (0 if args.max_steps == 480 else 6):
            raise ValueError('revision protocol requires kappa=1.5 and matching 240/480-point start hour')
        plan = build_revision_traditional_plan(
            repo_root=repo_root, scenario=args.scenario, methods=args.methods,
            days=list(range(args.test_start_day, args.test_start_day + args.test_days)),
            points=args.max_steps, output=args.save_path,
            nighttime_reactive_power=args.nighttime_reactive_power)
    else:
        plan = build_traditional_plan(
            repo_root=repo_root,
            scenario=args.scenario,
            methods=args.methods,
            pv_scale=args.pv_scale,
            test_start_day=args.test_start_day,
            test_days=args.test_days,
            max_steps=args.max_steps,
            start_hour=args.start_hour,
            smoke=args.smoke,
            save_path=args.save_path,
        )
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, sort_keys=True, indent=2))
        return 0

    outputs = execute_traditional_plan(plan)
    print(json.dumps(outputs, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
