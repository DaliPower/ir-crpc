"""Paired fixed-day uncontrolled voltage-risk scan.

The source CSVs begin at 00:03 and use three-minute samples.  The default
window is therefore the 240 observed timestamps from 06:03 through 18:00,
inclusive, on each fixed day.  Every timestamp is evaluated as an independent
power-flow snapshot with PV reactive power fixed explicitly to zero.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SYSTEMS = ["case33_3min_final", "case141_3min_final"]
DEFAULT_PV_SCALES = [0.5, 1.0, 1.5]
INTERVAL_MINUTES = 3
DEFAULT_SEED = 0
DATA_FILES = {
    "network": "model.p",
    "pv_active": "pv_active.csv",
    "load_active": "load_active.csv",
    "load_reactive": "load_reactive.csv",
}
STEP_METRIC_KEYS = [
    "percentage_of_v_out_of_control",
    "average_voltage_deviation",
    "total_line_loss",
    "totally_controllable_ratio",
    "q_loss",
]
MANUSCRIPT_METRICS = {
    "voltage_violation_rate_pct": "percent of buses outside [0.95, 1.05] pu",
    "mean_voltage_deviation_pu": "pu",
    "mean_total_active_line_loss_mw": "MW",
    "violation_free_period_ratio_pct": "percent of time steps with no voltage violation",
    "mean_reactive_power_mvar": "MVAr",
}


def _scale_label(scale: float) -> str:
    return str(float(scale))


def _window_clock_times(start_hour: int, steps_per_day: int) -> tuple[str, str]:
    first = datetime(2000, 1, 1, start_hour, 0) + timedelta(minutes=INTERVAL_MINUTES)
    last = first + timedelta(minutes=INTERVAL_MINUTES * (steps_per_day - 1))
    if last.date() != first.date():
        raise ValueError("snapshot window must remain within one civil day")
    return first.time().isoformat(), last.time().isoformat()


def build_scan_plan(
    *,
    systems: list[str],
    pv_scales: list[float],
    start_day: int,
    day_count: int,
    start_hour: int,
    steps_per_day: int,
    output_root: str | Path,
) -> list[dict[str, Any]]:
    """Create the ordered paired plan without loading data or power-flow code."""
    if not systems:
        raise ValueError("at least one system is required")
    if not pv_scales or any(scale <= 0 for scale in pv_scales):
        raise ValueError("positive PV scales are required")
    if start_day < 0 or day_count <= 0:
        raise ValueError("start day must be non-negative and day count positive")
    if not 0 <= start_hour < 24 or steps_per_day <= 0:
        raise ValueError("start hour and steps per day are invalid")
    first_time, last_time = _window_clock_times(start_hour, steps_per_day)

    root = Path(output_root)
    days = tuple(range(start_day, start_day + day_count))
    plan = [
        {
            "system": system,
            "pv_scale": float(pv_scale),
            "days": days,
            "nominal_start_hour": int(start_hour),
            "first_sample_time": first_time,
            "last_sample_time": last_time,
            "interval_minutes": INTERVAL_MINUTES,
            "steps_per_day": int(steps_per_day),
            "expected_step_count": len(days) * int(steps_per_day),
            "output_dir": str(
                root / system / f"pv_scale_{_scale_label(float(pv_scale))}"
            ).replace("\\", "/"),
            "control": {"reactive_action": "zero", "add_noise": False},
        }
        for system in systems
        for pv_scale in pv_scales
    ]
    output_dirs = [run["output_dir"] for run in plan]
    if len(output_dirs) != len(set(output_dirs)):
        raise ValueError("every system/scale pair must have a unique output directory")
    return plan


def summarize_step_rows(rows: Iterable[dict[str, Any]]) -> dict[str, float]:
    """Deterministically aggregate step rows using equal snapshot weights."""
    materialized = list(rows)
    if not materialized:
        raise ValueError("cannot summarize an empty step series")
    for row in materialized:
        for key in STEP_METRIC_KEYS:
            if key not in row or not math.isfinite(float(row[key])):
                raise ValueError(f"step metric {key} must be present and finite")
    return {
        "voltage_violation_rate_pct": float(
            np.mean([float(row["percentage_of_v_out_of_control"]) for row in materialized]) * 100
        ),
        "mean_voltage_deviation_pu": float(
            np.mean([float(row["average_voltage_deviation"]) for row in materialized])
        ),
        "mean_total_active_line_loss_mw": float(
            np.mean([float(row["total_line_loss"]) for row in materialized])
        ),
        "violation_free_period_ratio_pct": float(
            np.mean([float(row["totally_controllable_ratio"]) for row in materialized]) * 100
        ),
        "mean_reactive_power_mvar": float(
            np.mean([float(row["q_loss"]) for row in materialized])
        ),
    }


def evaluate_snapshot(
    base_net: Any,
    *,
    pv_active: Sequence[float],
    load_active: Sequence[float],
    load_reactive: Sequence[float],
    v_lower: float,
    v_upper: float,
    run_power_flow: Callable[[Any], None],
) -> dict[str, float]:
    """Solve one independent deterministic snapshot exactly once.

    A failed power flow raises immediately.  There is no reset/retry loop, so a
    deterministic unsolvable timestamp cannot hang the scan.
    """
    net = copy.deepcopy(base_net)
    if len(net.sgen) != len(pv_active):
        raise ValueError("PV data width does not match network sgen count")
    if len(net.load) != len(load_active) or len(net.load) != len(load_reactive):
        raise ValueError("load data width does not match network load count")
    net.sgen["p_mw"] = np.asarray(pv_active, dtype=float)
    net.sgen["q_mvar"] = 0.0
    net.load["p_mw"] = np.asarray(load_active, dtype=float)
    net.load["q_mvar"] = np.asarray(load_reactive, dtype=float)
    try:
        run_power_flow(net)
    except Exception as exc:
        raise RuntimeError(
            "single snapshot power flow failed; no retry was attempted"
        ) from exc

    voltage = net.res_bus["vm_pu"].sort_index().to_numpy(dtype=float, copy=True)
    reactive = net.res_sgen["q_mvar"].sort_index().to_numpy(dtype=float, copy=True)
    violation_rate = float(np.mean((voltage < v_lower) | (voltage > v_upper)))
    return {
        "percentage_of_v_out_of_control": violation_rate,
        "average_voltage_deviation": float(np.mean(np.abs(voltage - 0.5 * (v_lower + v_upper)))),
        "total_line_loss": float(np.sum(net.res_line["pl_mw"].to_numpy(dtype=float))),
        "totally_controllable_ratio": 0.0 if violation_rate > 1e-3 else 1.0,
        "q_loss": float(np.mean(np.abs(reactive))),
        "max_abs_reactive_power_mvar": float(np.max(np.abs(net.sgen["q_mvar"].to_numpy(dtype=float)))),
    }


def _data_dir(system: str) -> Path:
    return ROOT / "environments" / "var_voltage_control" / "data" / system


def _selected_positions(days: Sequence[int], start_hour: int, steps_per_day: int) -> list[int]:
    samples_per_day = 24 * 60 // INTERVAL_MINUTES
    first_slot = start_hour * 60 // INTERVAL_MINUTES
    return [
        day * samples_per_day + first_slot + offset
        for day in days
        for offset in range(steps_per_day)
    ]


def _expected_timestamps(
    first_dataset_timestamp: pd.Timestamp,
    days: Sequence[int],
    start_hour: int,
    steps_per_day: int,
) -> pd.DatetimeIndex:
    result = []
    for day in days:
        first = (
            first_dataset_timestamp.normalize()
            + pd.Timedelta(days=int(day), hours=int(start_hour), minutes=INTERVAL_MINUTES)
        )
        result.extend(pd.date_range(first, periods=steps_per_day, freq=f"{INTERVAL_MINUTES}min"))
    return pd.DatetimeIndex(result)


def _read_selected_data(
    path: Path,
    positions: Sequence[int],
    expected_timestamps: pd.DatetimeIndex,
) -> np.ndarray:
    selected = set(positions)
    frame = pd.read_csv(
        path,
        skiprows=lambda line_number: line_number > 0 and line_number - 1 not in selected,
    )
    timestamps = pd.DatetimeIndex(pd.to_datetime(frame.iloc[:, 0], errors="raise"))
    if not timestamps.equals(expected_timestamps):
        raise ValueError(f"selected timestamps do not match the declared window in {path}")
    values = frame.iloc[:, 1:].to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all():
        raise ValueError(f"non-finite source data in {path}")
    return values


def load_snapshot_inputs(
    system: str,
    days: Sequence[int],
    start_hour: int,
    steps_per_day: int,
) -> dict[str, Any]:
    """Read only the requested timestamp rows and verify their exact cadence."""
    data_dir = _data_dir(system)
    pv_path = data_dir / DATA_FILES["pv_active"]
    timestamp_probe = pd.read_csv(pv_path, usecols=[0], nrows=2)
    first_two = pd.to_datetime(timestamp_probe.iloc[:, 0], errors="raise")
    if len(first_two) != 2 or first_two.iloc[1] - first_two.iloc[0] != pd.Timedelta(minutes=3):
        raise ValueError(f"{pv_path} is not a three-minute dataset")
    positions = _selected_positions(days, start_hour, steps_per_day)
    expected = _expected_timestamps(first_two.iloc[0], days, start_hour, steps_per_day)
    return {
        "timestamps": expected,
        "pv_active": _read_selected_data(pv_path, positions, expected),
        "load_active": _read_selected_data(data_dir / DATA_FILES["load_active"], positions, expected),
        "load_reactive": _read_selected_data(
            data_dir / DATA_FILES["load_reactive"], positions, expected
        ),
    }


def _daily_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_day: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_day.setdefault(int(row["day"]), []).append(row)
    return [
        {"day": day, "step_count": len(by_day[day]), **summarize_step_rows(by_day[day])}
        for day in sorted(by_day)
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_scenario_outputs(run: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    expected = int(run["expected_step_count"])
    if len(rows) != expected:
        raise ValueError(f"expected {expected} step rows, received {len(rows)}")
    timestamps = pd.DatetimeIndex(pd.to_datetime([row["timestamp"] for row in rows]))
    if timestamps.nunique() != expected:
        raise ValueError("snapshot timestamps must be unique")
    if any(abs(float(row["max_abs_reactive_power_mvar"])) > 1e-12 for row in rows):
        raise ValueError("uncontrolled scan produced nonzero PV reactive power")
    output_dir = Path(run["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(output_dir / "step_metrics.csv", rows)
    _write_csv(output_dir / "daily_metrics.csv", _daily_rows(rows))
    summary = {
        "system": run["system"],
        "pv_scale": run["pv_scale"],
        "day_count": len(run["days"]),
        "step_count": len(rows),
        "first_timestamp": timestamps[0].isoformat(),
        "last_timestamp": timestamps[-1].isoformat(),
        "interval_minutes": INTERVAL_MINUTES,
        "control": run["control"],
        "metric_units": MANUSCRIPT_METRICS,
        "metrics": summarize_step_rows(rows),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def run_environment_consistent_power_flow(net: Any) -> None:
    """Match VoltageControl's unmodified ``pandapower.runpp(net)`` call."""
    import pandapower as pp

    pp.runpp(net)


def _run_scenario(run: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
    import pandapower as pp

    base_net = pp.from_pickle(_data_dir(run["system"]) / DATA_FILES["network"])
    rows: list[dict[str, Any]] = []
    for index, timestamp in enumerate(inputs["timestamps"]):
        metrics = evaluate_snapshot(
            base_net,
            pv_active=inputs["pv_active"][index] * run["pv_scale"],
            load_active=inputs["load_active"][index],
            load_reactive=inputs["load_reactive"][index],
            v_lower=0.95,
            v_upper=1.05,
            run_power_flow=run_environment_consistent_power_flow,
        )
        metrics.update(
            {
                "timestamp": timestamp.isoformat(),
                "day": int(run["days"][index // run["steps_per_day"]]),
                "step": int(index % run["steps_per_day"]),
            }
        )
        rows.append(metrics)
    return write_scenario_outputs(run, rows)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dataset_identity(system: str, include_hashes: bool) -> dict[str, Any]:
    files = []
    for role, filename in DATA_FILES.items():
        path = _data_dir(system) / filename
        files.append(
            {
                "role": role,
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "resolved_path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path) if include_hashes else None,
            }
        )
    return {
        "system": system,
        "hash_status": "complete" if include_hashes else "deferred_until_execution",
        "files": files,
    }


def _git_revision() -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return completed.stdout.strip() or "unavailable"


def _software_metadata() -> dict[str, Any]:
    packages = {}
    for distribution in ("numpy", "pandas", "pandapower", "PyYAML"):
        try:
            packages[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = "unavailable"
    runner_path = Path(__file__).resolve()
    return {
        "python": sys.version.split()[0],
        "packages": packages,
        "git_revision": _git_revision(),
        "runner_path": str(runner_path.relative_to(ROOT)).replace("\\", "/"),
        "runner_sha256": _sha256_file(runner_path),
    }


def build_protocol(plan: list[dict[str, Any]], *, include_hashes: bool) -> dict[str, Any]:
    first = plan[0]
    systems = list(dict.fromkeys(run["system"] for run in plan))
    return {
        "systems": systems,
        "pv_scales": list(dict.fromkeys(run["pv_scale"] for run in plan)),
        "days": list(first["days"]),
        "time_convention": {
            "source_first_daily_sample": "00:03:00",
            "interval_minutes": INTERVAL_MINUTES,
            "first_sample_time": first["first_sample_time"],
            "last_sample_time": first["last_sample_time"],
            "endpoint_convention": "inclusive observed CSV timestamps",
        },
        "steps_per_day": first["steps_per_day"],
        "expected_step_count_per_scenario": first["expected_step_count"],
        "control": first["control"],
        "aggregation": "equal-weight arithmetic mean over independent snapshots",
        "environment": {
            "evaluation_semantics": "independent snapshot power flow",
            "power_flow_call": "pandapower.runpp(net)",
            "initialization": "pandapower default; no init argument supplied",
            "failure_policy": "one attempt per timestamp; fail fast without retry",
            "v_lower_pu": 0.95,
            "v_upper_pu": 1.05,
            "mode": "distributed data mapping; no controller instantiated",
            "reset_action": False,
            "episode_limit": None,
            "seed": DEFAULT_SEED,
            "add_noise": False,
        },
        "dataset_identity": {
            system: _dataset_identity(system, include_hashes) for system in systems
        },
        "software": _software_metadata(),
        "output_layout": "{output_root}/{system}/pv_scale_{scale}/",
        "runs": plan,
    }


def _write_json_exclusive(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--systems", nargs="+", default=DEFAULT_SYSTEMS)
    parser.add_argument("--pv-scales", type=float, nargs="+", default=DEFAULT_PV_SCALES)
    parser.add_argument("--start-day", type=int, default=1030)
    parser.add_argument("--day-count", type=int, default=30)
    parser.add_argument("--start-hour", type=int, default=6)
    parser.add_argument("--steps-per-day", type=int, default=240)
    parser.add_argument("--output-root", default="exp/q1_paired_30day_risk_scan")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--protocol-out", help="Dry-run-only explicit protocol output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plan = build_scan_plan(
        systems=args.systems,
        pv_scales=args.pv_scales,
        start_day=args.start_day,
        day_count=args.day_count,
        start_hour=args.start_hour,
        steps_per_day=args.steps_per_day,
        output_root=args.output_root,
    )
    if args.dry_run:
        protocol = build_protocol(plan, include_hashes=False)
        if args.protocol_out:
            _write_json_exclusive(Path(args.protocol_out), protocol)
        print(json.dumps(protocol, ensure_ascii=False, indent=2))
        return
    if args.protocol_out:
        raise ValueError("--protocol-out is valid only with --dry-run")

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    protocol = build_protocol(plan, include_hashes=True)
    _write_json_exclusive(output_root / "protocol.json", protocol)

    summaries = []
    for system in list(dict.fromkeys(run["system"] for run in plan)):
        system_runs = [run for run in plan if run["system"] == system]
        representative = system_runs[0]
        inputs = load_snapshot_inputs(
            system,
            representative["days"],
            representative["nominal_start_hour"],
            representative["steps_per_day"],
        )
        summaries.extend(_run_scenario(run, inputs) for run in system_runs)
    _write_json_exclusive(
        output_root / "summary.json", {"protocol_path": "protocol.json", "scenarios": summaries}
    )
    print(f"Completed {len(summaries)} paired uncontrolled scenarios: {output_root}")


if __name__ == "__main__":
    main()
