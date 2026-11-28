"""Independent evidence audit for the strict IR-CRPC submission study.

The auditor consumes only the frozen plan and persisted evidence.  It never
repairs numerical outputs.  Plot-ready tables are published only after every
structural, provenance, trajectory, and recomputation check passes.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
import shutil
import statistics
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from experiments.fixed_test_protocol import PHYSICAL_METRICS
from experiments.ir_crpc_submission_v2 import (
    CONFIGURATION_RELATIVE_PATHS,
    DATASET_FILE_NAMES,
    FIXED_TEST_FILES,
    RUNTIME_RELATIVE_PATHS,
    SEEDS,
    SYSTEMS,
    build_submission_plan,
)

ABSOLUTE_TOLERANCE = 1e-10
BUS_COUNTS = {"case33_3min_final": 33, "case141_3min_final": 141}
VARIANTS = (
    "full_matd3",
    "nominal_train_matd3",
    "static_projected_matd3",
    "full_maddpg",
    "full_mappo",
    "full_facmaddpg",
)
TRADITIONAL_METHODS = ("droop", "opf")
SAFETY_METRICS = ("vrate", "cr", "destroy")
EXPORTED_METRICS = (
    "vrate",
    "cr",
    "destroy",
    "average_voltage_deviation",
    "q_loss",
    "total_line_loss",
    "action_projection_ratio",
    "reactive_capacity_utilization",
    "reactive_saturation_ratio",
)
IDENTIFIER_COLUMNS = {
    "day_index",
    "day_position",
    "step_index",
    "timestamp",
    "executed",
    "inverter_p_mw",
    "inverter_q_mvar",
    "inverter_s_max_mva",
}
REQUIRED_VECTOR_COLUMNS = (
    "inverter_p_mw",
    "inverter_q_mvar",
    "inverter_s_max_mva",
)
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_OPERATING_METRICS = (
    "average_voltage_deviation",
    "q_loss",
    "total_line_loss",
)
TRADITIONAL_RUNTIME_PATHS = (
    "experiments/run_q1_fixed_test_traditional_baselines.py",
    "experiments/traditional_action_limits.py",
)
TRADITIONAL_PROVENANCE_RUNTIME_PATHS = (
    *TRADITIONAL_RUNTIME_PATHS,
    "experiments/fixed_test_protocol.py",
    "environments/var_voltage_control/voltage_control_env.py",
)


@dataclass(frozen=True)
class AuditIssue:
    code: str
    message: str
    path: str | None = None


@dataclass
class AuditReport:
    status: str = "FAIL"
    errors: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    training_run_count: int = 0
    traditional_run_count: int = 0
    main_equal_time_rank_eligible: bool = True
    fac_failed_steps: list[dict[str, Any]] = field(default_factory=list)
    summary_long: list[dict[str, Any]] = field(default_factory=list)
    daily_long: list[dict[str, Any]] = field(default_factory=list)
    time_of_day_long: list[dict[str, Any]] = field(default_factory=list)

    @property
    def error_codes(self) -> list[str]:
        return [str(issue["code"]) for issue in self.errors]

    def public_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "status": self.status,
            "errors": self.errors,
            "warnings": self.warnings,
            "training_run_count": self.training_run_count,
            "traditional_run_count": self.traditional_run_count,
            "main_equal_time_rank_eligible": self.main_equal_time_rank_eligible,
            "fac_failed_steps": self.fac_failed_steps,
            "table_rows": {
                "summary_long": len(self.summary_long),
                "daily_long": len(self.daily_long),
                "time_of_day_long": len(self.time_of_day_long),
            },
        }


@dataclass(frozen=True)
class _CheckpointEvidence:
    selected_episode: int
    selected_metrics: dict[str, Any]
    best_result: dict[str, Any]
    final_result: dict[str, Any]
    seed_result: dict[str, Any]


class _AuditStop(Exception):
    def __init__(self, code: str, message: str, path: Path | None = None):
        super().__init__(message)
        self.issue = AuditIssue(code, message, str(path) if path is not None else None)


def _fail(code: str, message: str, path: Path | None = None) -> None:
    raise _AuditStop(code, message, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except FileNotFoundError:
        _fail("ARTIFACT_MISSING", f"required artifact is missing: {path}", path)
    return digest.hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _load_json(path: Path, *, code: str = "INVALID_JSON") -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _fail(code, f"required JSON file is missing: {path}", path)
    except json.JSONDecodeError as exc:
        _fail(code, f"invalid JSON at {path}: {exc}", path)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _contained(root: Path, relative: str, *, code: str = "PATH_ESCAPE") -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        _fail(code, f"invalid relative artifact path: {relative!r}")
    candidate = (root / relative).resolve()
    if not _is_within(candidate, root):
        _fail(
            code, f"artifact resolves outside its evidence root: {relative}", candidate
        )
    return candidate


def _reject_linked_components(root: Path, path: Path) -> None:
    """Reject symlink/junction evidence even when its target remains in-root."""
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError:
        _fail("PATH_ESCAPE", "evidence path is outside the formal root", path)
    current = root.absolute()
    is_junction = getattr(os.path, "isjunction", lambda _: False)
    for part in relative.parts:
        current = current / part
        if current.is_symlink() or is_junction(current):
            _fail("PATH_ESCAPE", "linked evidence paths are forbidden", current)


def _validate_physical_tree(root: Path, plan: dict[str, Any]) -> None:
    allowed_root_files = {
        "run_plan.json",
        "run_plan.sha256",
        "execution_preflight.json",
        "resume_metadata.json",
    }
    allowed_root_dirs = {*VARIANTS, "traditional", "audit"}
    for item in root.iterdir():
        if item.is_file() and item.name not in allowed_root_files:
            _fail("EXTRA_EVIDENCE", f"unregistered root evidence: {item.name}", item)
        if item.is_dir() and item.name not in allowed_root_dirs:
            _fail(
                "EXTRA_EVIDENCE", f"unregistered evidence directory: {item.name}", item
            )
    audit_dir = root / "audit"
    if audit_dir.exists():
        allowed_audit_files = {
            "audit_report.json",
            "audit_report.md",
            "summary_long.csv",
            "daily_long.csv",
            "time_of_day_long.csv",
        }
        if not audit_dir.is_dir() or any(
            item.is_dir() or item.name not in allowed_audit_files
            for item in audit_dir.iterdir()
        ):
            _fail(
                "EXTRA_EVIDENCE",
                "audit infrastructure tree is not recognized",
                audit_dir,
            )
    for variant in VARIANTS:
        variant_dir = root / variant
        if not variant_dir.is_dir():
            _fail(
                "MISSING_RUN", f"variant directory is missing: {variant}", variant_dir
            )
        _reject_linked_components(root, variant_dir)
        children = {item.name for item in variant_dir.iterdir() if item.is_dir()}
        files = [item for item in variant_dir.iterdir() if item.is_file()]
        if children != set(SYSTEMS) or files:
            _fail(
                "EXTRA_EVIDENCE", f"variant tree is not exact: {variant}", variant_dir
            )
        for system in SYSTEMS:
            system_dir = variant_dir / system
            _reject_linked_components(root, system_dir)
            seeds = {item.name for item in system_dir.iterdir() if item.is_dir()}
            files = [item for item in system_dir.iterdir() if item.is_file()]
            expected_seeds = {f"seed_{seed}" for seed in SEEDS}
            if not expected_seeds <= seeds:
                _fail(
                    "MISSING_RUN",
                    f"seed tree is incomplete: {variant}/{system}",
                    system_dir,
                )
            if seeds != expected_seeds or files:
                _fail(
                    "EXTRA_EVIDENCE",
                    f"seed tree is not exact: {variant}/{system}",
                    system_dir,
                )
    traditional = root / "traditional"
    if not traditional.is_dir():
        _fail(
            "TRADITIONAL_MISSING", "traditional evidence root is missing", traditional
        )
    _reject_linked_components(root, traditional)
    systems = {item.name for item in traditional.iterdir() if item.is_dir()}
    files = [item for item in traditional.iterdir() if item.is_file()]
    if systems != set(SYSTEMS) or files:
        _fail("EXTRA_EVIDENCE", "traditional system tree is not exact", traditional)
    for system in SYSTEMS:
        system_dir = traditional / system
        _reject_linked_components(root, system_dir)
        methods = {item.name for item in system_dir.iterdir() if item.is_dir()}
        files = [item for item in system_dir.iterdir() if item.is_file()]
        if methods != set(TRADITIONAL_METHODS) or files:
            _fail(
                "EXTRA_EVIDENCE",
                f"traditional method tree is not exact: {system}",
                system_dir,
            )
        for method in TRADITIONAL_METHODS:
            method_dir = system_dir / method
            _reject_linked_components(root, method_dir)
            if any(item.is_dir() for item in method_dir.iterdir()):
                _fail(
                    "EXTRA_EVIDENCE",
                    f"traditional bundle has unregistered subdirectories: {system}/{method}",
                    method_dir,
                )


def _float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _bool(value: Any, *, path: Path) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value)
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    _fail(
        "ROW_SCHEMA", f"executed must be canonical 'true' or 'false': {value!r}", path
    )


def _close(actual: Any, expected: float, *, key: str, path: Path) -> None:
    observed = _float(actual)
    if math.isnan(expected):
        if not math.isnan(observed):
            _fail(
                "SUMMARY_MISMATCH",
                f"{key} must be undefined but stored {observed}",
                path,
            )
        return
    if not math.isfinite(observed) or not math.isclose(
        observed, expected, rel_tol=0.0, abs_tol=ABSOLUTE_TOLERANCE
    ):
        _fail(
            "SUMMARY_MISMATCH",
            f"{key} mismatch: stored={actual!r}, recomputed={expected!r}",
            path,
        )


def _mean(
    rows: Iterable[dict[str, Any]], key: str, *, executed_only: bool
) -> tuple[float, int]:
    values: list[float] = []
    for row in rows:
        if executed_only and not row["_executed"]:
            continue
        value = _float(row.get(key))
        if math.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), 0
    return float(math.fsum(values) / len(values)), len(values)


def _summary_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    planned = len(rows)
    executed = sum(row["_executed"] for row in rows)
    result: dict[str, Any] = {
        "planned_steps": planned,
        "executed_steps": executed,
        "failed_steps": planned - executed,
    }
    denominators: dict[str, int] = {}
    for key in SAFETY_METRICS:
        result[key], denominators[key] = _mean(rows, key, executed_only=False)
    result["percentage_of_v_out_of_control"] = result["vrate"]
    result["totally_controllable_ratio"] = result["cr"]
    denominators["percentage_of_v_out_of_control"] = denominators["vrate"]
    denominators["totally_controllable_ratio"] = denominators["cr"]

    metric_keys = set(PHYSICAL_METRICS)
    for row in rows:
        for key in row:
            if (
                key not in IDENTIFIER_COLUMNS
                and key not in SAFETY_METRICS
                and key
                not in {
                    "percentage_of_v_out_of_control",
                    "totally_controllable_ratio",
                    "_executed",
                    "_timestamp",
                }
            ):
                metric_keys.add(key)
    for key in sorted(metric_keys):
        output = "mean_reward" if key == "reward" else key
        result[output], denominators[output] = _mean(rows, key, executed_only=True)
    result["metric_denominators"] = denominators
    return result


def _parse_mapping(value: Any, *, path: Path) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value in (None, ""):
        return {}
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        _fail("DAILY_SCHEMA", f"invalid denominator mapping: {value!r}", path)
    if not isinstance(parsed, dict):
        _fail("DAILY_SCHEMA", "metric_denominators must be a mapping", path)
    return parsed


def _parse_vector(value: Any, *, label: str, path: Path) -> np.ndarray:
    try:
        vector = np.asarray(json.loads(str(value)), dtype=float)
    except (TypeError, ValueError, json.JSONDecodeError):
        _fail("REACTIVE_CAPACITY", f"invalid {label} JSON vector", path)
    if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
        _fail("REACTIVE_CAPACITY", f"{label} must be a nonempty finite vector", path)
    return vector


def _read_steps(
    path: Path, *, allow_fac_undefined_after_registered_failure: bool = False
) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except FileNotFoundError:
        _fail("STEP_COUNT", "fixed-test step CSV is missing", path)
    if len(rows) != 7200:
        _fail("STEP_COUNT", f"expected 7200 step rows, found {len(rows)}", path)
    required = {
        "day_index",
        "day_position",
        "step_index",
        "timestamp",
        "executed",
        *SAFETY_METRICS,
        *REQUIRED_OPERATING_METRICS,
        *REQUIRED_VECTOR_COLUMNS,
        "action_projection_ratio",
        "reactive_capacity_utilization",
        "reactive_saturation_ratio",
    }
    missing = required - set(rows[0])
    if missing:
        _fail(
            "ROW_SCHEMA",
            f"step CSV lacks required strict-v2 columns: {sorted(missing)}",
            path,
        )

    registered_failure = any(str(row.get("executed")) == "false" for row in rows)
    allow_undefined = (
        allow_fac_undefined_after_registered_failure and registered_failure
    )
    seen_timestamps: set[datetime] = set()
    for position, row in enumerate(rows):
        executed = _bool(row["executed"], path=path)
        row["_executed"] = executed
        try:
            timestamp = datetime.fromisoformat(row["timestamp"])
            day_position = int(row["day_position"])
            day_index = int(row["day_index"])
            step_index = int(row["step_index"])
        except (TypeError, ValueError):
            _fail("TIMESTAMP_GRID", f"invalid trajectory index at row {position}", path)
        expected_day_position, expected_step = divmod(position, 240)
        if (
            day_position != expected_day_position
            or step_index != expected_step
            or day_index != 1030 + expected_day_position
        ):
            _fail(
                "TIMESTAMP_GRID",
                f"trajectory row order is invalid at row {position}",
                path,
            )
        expected_time = datetime.combine(
            timestamp.date(), datetime.min.time()
        ) + timedelta(hours=6, minutes=3 * expected_step)
        if timestamp != expected_time or timestamp in seen_timestamps:
            _fail(
                "TIMESTAMP_GRID", f"timestamp grid is invalid at row {position}", path
            )
        seen_timestamps.add(timestamp)
        row["_timestamp"] = timestamp

        safety = [_float(row[key]) for key in SAFETY_METRICS]
        if not all(math.isfinite(value) for value in safety):
            _fail(
                "SAFETY_DENOMINATOR", f"nonfinite safety value at row {position}", path
            )
        if not executed:
            if not all(
                math.isclose(actual, expected, rel_tol=0.0, abs_tol=ABSOLUTE_TOLERANCE)
                for actual, expected in zip(safety, (1.0, 0.0, 1.0))
            ):
                _fail(
                    "FAILURE_FILL", f"invalid conservative fill at row {position}", path
                )
            for key, value in row.items():
                if (
                    key in IDENTIFIER_COLUMNS
                    or key in SAFETY_METRICS
                    or key
                    in {
                        "percentage_of_v_out_of_control",
                        "totally_controllable_ratio",
                        "_executed",
                        "_timestamp",
                    }
                ):
                    continue
                if math.isfinite(_float(value)):
                    _fail(
                        "FAILURE_FILL",
                        f"failed row retains a finite operating metric {key} at row {position}",
                        path,
                    )
            continue

        invalid_operating = [
            key
            for key in REQUIRED_OPERATING_METRICS
            if not math.isfinite(_float(row.get(key)))
        ]
        if invalid_operating and not allow_undefined:
            _fail(
                "OPERATING_DENOMINATOR",
                f"executed row {position} has undefined required operating metrics: "
                f"{invalid_operating}",
                path,
            )

        diagnostics = [
            _float(row[key])
            for key in (
                "action_projection_ratio",
                "reactive_capacity_utilization",
                "reactive_saturation_ratio",
            )
        ]
        if not all(
            math.isfinite(value)
            and -ABSOLUTE_TOLERANCE <= value <= 1.0 + ABSOLUTE_TOLERANCE
            for value in diagnostics
        ):
            _fail(
                "REACTIVE_CAPACITY",
                f"invalid action diagnostic at row {position}",
                path,
            )
        active = _parse_vector(row["inverter_p_mw"], label="inverter_p_mw", path=path)
        reactive = _parse_vector(
            row["inverter_q_mvar"], label="inverter_q_mvar", path=path
        )
        rating = _parse_vector(
            row["inverter_s_max_mva"], label="inverter_s_max_mva", path=path
        )
        if (
            active.shape != reactive.shape
            or active.shape != rating.shape
            or np.any(rating < 0.0)
        ):
            _fail(
                "REACTIVE_CAPACITY",
                f"inverter vectors are shape-incompatible at row {position}",
                path,
            )
        if np.any(np.abs(active) > rating + ABSOLUTE_TOLERANCE):
            _fail(
                "REACTIVE_CAPACITY",
                f"active power exceeds inverter rating at row {position}",
                path,
            )
        capacity = np.sqrt(np.maximum(rating**2 - active**2, 0.0))
        if np.any(np.abs(reactive) > capacity + ABSOLUTE_TOLERANCE):
            _fail(
                "REACTIVE_CAPACITY",
                f"q exceeds instantaneous capacity at row {position}",
                path,
            )

    dates = {row["_timestamp"].date() for row in rows}
    if len(dates) != 30 or len(seen_timestamps) != 7200:
        _fail(
            "TIMESTAMP_GRID", "trajectory must contain 30 unique 240-point dates", path
        )
    for day_position in range(30):
        day_rows = rows[day_position * 240 : (day_position + 1) * 240]
        failed_positions = [
            index for index, row in enumerate(day_rows) if not row["_executed"]
        ]
        if failed_positions and failed_positions != list(
            range(failed_positions[0], 240)
        ):
            _fail(
                "FAILURE_FILL",
                f"failure fill is not contiguous on day position {day_position}",
                path,
            )
    return rows


def _validate_stored_summary(
    stored: dict[str, Any], recomputed: dict[str, Any], *, path: Path
) -> None:
    for key in ("planned_steps", "executed_steps", "failed_steps"):
        if int(stored.get(key, -1)) != int(recomputed[key]):
            _fail(
                "SUMMARY_MISMATCH",
                f"{key} mismatch: stored={stored.get(key)!r}, recomputed={recomputed[key]}",
                path,
            )
    for key, value in recomputed.items():
        if key in {
            "planned_steps",
            "executed_steps",
            "failed_steps",
            "metric_denominators",
        }:
            continue
        _close(stored.get(key), value, key=key, path=path)
    stored_denominators = stored.get("metric_denominators")
    if not isinstance(stored_denominators, dict):
        _fail("SUMMARY_MISMATCH", "stored metric_denominators is missing", path)
    if {str(key): int(value) for key, value in stored_denominators.items()} != {
        str(key): int(value) for key, value in recomputed["metric_denominators"].items()
    }:
        _fail("SUMMARY_MISMATCH", "metric denominators differ from raw rows", path)


def _validate_daily(path: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            stored_rows = list(csv.DictReader(handle))
    except FileNotFoundError:
        _fail("DAILY_SCHEMA", "daily metrics CSV is missing", path)
    if len(stored_rows) != 30:
        _fail("DAILY_SCHEMA", f"expected 30 daily rows, found {len(stored_rows)}", path)
    results: list[dict[str, Any]] = []
    for day_position, stored in enumerate(stored_rows):
        source = rows[day_position * 240 : (day_position + 1) * 240]
        recomputed = _summary_from_rows(source)
        normalized = dict(stored)
        normalized["metric_denominators"] = _parse_mapping(
            stored.get("metric_denominators"), path=path
        )
        _validate_stored_summary(normalized, recomputed, path=path)
        if (
            int(stored.get("day_position", -1)) != day_position
            or int(stored.get("day_index", -1)) != 1030 + day_position
        ):
            _fail("DAILY_SCHEMA", f"daily index mismatch at row {day_position}", path)
        expected_date = source[0]["_timestamp"].date().isoformat()
        if stored.get("date") != expected_date:
            _fail("DAILY_SCHEMA", f"daily date mismatch at row {day_position}", path)
        failed_positions = [
            index for index, row in enumerate(source) if not row["_executed"]
        ]
        expected_failure = failed_positions[0] if failed_positions else None
        stored_failure = stored.get("failure_step")
        normalized_failure = (
            None if stored_failure in (None, "") else int(stored_failure)
        )
        if normalized_failure != expected_failure:
            _fail(
                "DAILY_SCHEMA",
                f"daily failure position mismatch at row {day_position}",
                path,
            )
        results.append(recomputed)
    return results


def _validate_npz_and_schema(
    *,
    directory: Path,
    scenario: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    npz_path = directory / "fixed_test_node_voltages.npz"
    schema_path = directory / "fixed_test_trajectory_schema.json"
    schema = _load_json(schema_path, code="TRAJECTORY_SCHEMA")
    try:
        with np.load(npz_path, allow_pickle=False) as arrays:
            names = set(arrays.files)
            if names != {"node_voltages", "timestamps", "executed_mask", "bus_order"}:
                _fail(
                    "BUS_MATRIX_SHAPE",
                    f"unexpected NPZ arrays: {sorted(names)}",
                    npz_path,
                )
            voltages = arrays["node_voltages"].copy()
            timestamps = arrays["timestamps"].astype("datetime64[s]")
            mask = arrays["executed_mask"].astype(bool)
            bus_order = arrays["bus_order"].tolist()
    except FileNotFoundError:
        _fail("BUS_MATRIX_SHAPE", "node-voltage NPZ is missing", npz_path)
    bus_count = BUS_COUNTS[scenario]
    if voltages.shape != (7200, bus_count) or len(bus_order) != bus_count:
        _fail(
            "BUS_MATRIX_SHAPE",
            f"expected voltage matrix (7200, {bus_count}), found {voltages.shape}",
            npz_path,
        )
    expected_timestamps = np.asarray(
        [np.datetime64(row["timestamp"], "s") for row in rows], dtype="datetime64[s]"
    )
    expected_mask = np.asarray([row["_executed"] for row in rows], dtype=bool)
    if timestamps.shape != (7200,) or not np.array_equal(
        timestamps, expected_timestamps
    ):
        _fail("TIMESTAMP_GRID", "NPZ timestamps disagree with step CSV", npz_path)
    if mask.shape != (7200,) or not np.array_equal(mask, expected_mask):
        _fail(
            "TRAJECTORY_SCHEMA", "NPZ execution mask disagrees with step CSV", npz_path
        )
    if np.any(~np.isfinite(voltages[mask])) or np.any(~np.isnan(voltages[~mask])):
        _fail(
            "BUS_MATRIX_SHAPE",
            "node-voltage missingness violates execution mask",
            npz_path,
        )
    if schema.get("schema_version") != 2:
        _fail("TRAJECTORY_SCHEMA", "trajectory schema version must be 2", schema_path)
    vector_fields = schema.get("vector_fields")
    if (
        not isinstance(vector_fields, dict)
        or vector_fields.get("fields") != list(REQUIRED_VECTOR_COLUMNS)
        or vector_fields.get("encoding") != "json-array-string"
        or vector_fields.get("capability_constraint", {}).get("tolerance")
        != ABSOLUTE_TOLERANCE
    ):
        _fail(
            "TRAJECTORY_SCHEMA", "strict inverter-vector schema is invalid", schema_path
        )
    if schema.get("planned_count") != 7200 or schema.get("points_per_day") != 240:
        _fail(
            "TRAJECTORY_SCHEMA",
            "trajectory schema planned shape is invalid",
            schema_path,
        )
    if (
        schema.get("executed_count") != summary["executed_steps"]
        or schema.get("failed_count") != summary["failed_steps"]
    ):
        _fail(
            "TRAJECTORY_SCHEMA",
            "trajectory schema counts disagree with raw rows",
            schema_path,
        )
    if schema.get("metric_denominators") != summary.get("metric_denominators"):
        _fail(
            "TRAJECTORY_SCHEMA",
            "trajectory schema denominators disagree with raw rows",
            schema_path,
        )
    if (
        schema.get("bus_order") != summary.get("bus_order")
        or len(schema.get("bus_order", [])) != bus_count
    ):
        _fail(
            "BUS_MATRIX_SHAPE",
            "declared bus order disagrees with network size",
            schema_path,
        )
    declared_shape = schema.get("arrays", {}).get("node_voltages", {}).get("shape")
    if declared_shape != [7200, bus_count]:
        _fail("BUS_MATRIX_SHAPE", "declared node-voltage shape is invalid", schema_path)
    if schema.get("arrays", {}).get("timestamps", {}).get("shape") != [
        7200
    ] or schema.get("arrays", {}).get("executed_mask", {}).get("shape") != [7200]:
        _fail(
            "TRAJECTORY_SCHEMA",
            "declared one-dimensional array shapes are invalid",
            schema_path,
        )
    if schema.get("date_window") != {
        "start_day": 1030,
        "end_day": 1059,
        "day_count": 30,
    }:
        _fail("TRAJECTORY_SCHEMA", "declared date window is invalid", schema_path)


def _source_sha(path: Path) -> str:
    return _sha256(path)


def _bundle_rows(
    *,
    directory: Path,
    system: str,
    variant: str,
    solver: str,
    seed: int | None,
    checkpoint: str,
    method_type: str,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    actual_files = {item.name for item in directory.iterdir() if item.is_file()}
    expected_files = set(FIXED_TEST_FILES)
    if method_type == "traditional":
        expected_files.add("method_metadata.json")
    if actual_files != expected_files:
        _fail("TRAJECTORY_SCHEMA", "fixed-test artifact bundle is not exact", directory)
    for name in expected_files:
        artifact = directory / name
        _reject_linked_components(directory, artifact)
        if not _is_within(artifact.resolve(), directory.resolve()):
            _fail(
                "PATH_ESCAPE",
                f"bundle artifact escapes its directory: {name}",
                artifact,
            )
    step_path = directory / "fixed_test_step_metrics.csv"
    daily_path = directory / "fixed_test_daily_metrics.csv"
    summary_path = directory / "fixed_test_summary.json"
    rows = _read_steps(
        step_path,
        allow_fac_undefined_after_registered_failure=(
            method_type == "learned" and variant == "full_facmaddpg"
        ),
    )
    recomputed = _summary_from_rows(rows)
    stored = _load_json(summary_path, code="SUMMARY_MISMATCH")
    if not isinstance(stored, dict):
        _fail("SUMMARY_MISMATCH", "fixed-test summary must be an object", summary_path)
    _validate_stored_summary(stored, recomputed, path=summary_path)
    registered_failure = any(not row["_executed"] for row in rows)
    strict_operating = not (
        method_type == "learned" and variant == "full_facmaddpg" and registered_failure
    )
    if strict_operating:
        executed = int(recomputed["executed_steps"])
        for metric in REQUIRED_OPERATING_METRICS:
            denominator = int(recomputed["metric_denominators"].get(metric, 0))
            if executed <= 0 or denominator != executed:
                _fail(
                    "OPERATING_DENOMINATOR",
                    f"{metric} denominator must equal {executed} executed rows, "
                    f"found {denominator}",
                    summary_path,
                )
    expected_metadata = {
        "planned_days": 30,
        "start_day": 1030,
        "end_day": 1059,
        "points_per_day": 240,
        "start_hour": 6,
        "cadence_minutes": 3,
    }
    for key, expected in expected_metadata.items():
        if stored.get(key) != expected:
            _fail("SUMMARY_MISMATCH", f"stored {key} is not {expected}", summary_path)
    if len(stored.get("bus_order", [])) != BUS_COUNTS[system]:
        _fail(
            "BUS_MATRIX_SHAPE", "summary bus order has wrong network size", summary_path
        )
    recomputed["bus_order"] = stored["bus_order"]
    completed_days = sum(
        all(row["_executed"] for row in rows[day * 240 : (day + 1) * 240])
        for day in range(30)
    )
    if (
        stored.get("completed_days") != completed_days
        or stored.get("failed_days") != 30 - completed_days
    ):
        _fail(
            "SUMMARY_MISMATCH",
            "stored completed/failed day counts differ from raw rows",
            summary_path,
        )
    recomputed.update(expected_metadata)
    recomputed["completed_days"] = completed_days
    recomputed["failed_days"] = 30 - completed_days
    daily = _validate_daily(daily_path, rows)
    _validate_npz_and_schema(
        directory=directory,
        scenario=system,
        rows=rows,
        summary=recomputed,
    )

    source_path = summary_path.as_posix()
    source_hash = _source_sha(summary_path)
    identity = {
        "system": system,
        "variant": variant,
        "solver": solver,
        "method_type": method_type,
        "seed": seed,
        "checkpoint": checkpoint,
        "source_path": source_path,
        "source_sha256": source_hash,
        "equal_time_rank_eligible": True,
    }
    summary_rows: list[dict[str, Any]] = []
    for metric in EXPORTED_METRICS:
        value = _float(recomputed.get(metric))
        if not math.isfinite(value):
            continue
        denominator = int(recomputed["metric_denominators"].get(metric, 0))
        summary_rows.append(
            {
                **identity,
                "metric": metric,
                "statistic": "seed" if seed is not None else "fixed_reference",
                "value": value,
                "planned_denominator": 7200,
                "operating_denominator": denominator,
            }
        )

    daily_rows: list[dict[str, Any]] = []
    for day_position, metrics in enumerate(daily):
        date = rows[day_position * 240]["_timestamp"].date().isoformat()
        for metric in EXPORTED_METRICS:
            value = _float(metrics.get(metric))
            if math.isfinite(value):
                daily_rows.append(
                    {
                        **identity,
                        "day_index": 1030 + day_position,
                        "date": date,
                        "metric": metric,
                        "value": value,
                        "planned_denominator": 240,
                        "operating_denominator": int(
                            metrics["metric_denominators"].get(metric, 0)
                        ),
                    }
                )

    time_rows: list[dict[str, Any]] = []
    for step in range(240):
        source = [rows[day * 240 + step] for day in range(30)]
        metrics = _summary_from_rows(source)
        time_of_day = source[0]["_timestamp"].strftime("%H:%M")
        for metric in EXPORTED_METRICS:
            value = _float(metrics.get(metric))
            if math.isfinite(value):
                time_rows.append(
                    {
                        **identity,
                        "step_index": step,
                        "time_of_day": time_of_day,
                        "metric": metric,
                        "value": value,
                        "planned_denominator": 30,
                        "operating_denominator": int(
                            metrics["metric_denominators"].get(metric, 0)
                        ),
                    }
                )
    failed = [
        {
            "system": system,
            "variant": variant,
            "solver": solver,
            "seed": seed,
            "checkpoint": checkpoint,
            "day_index": int(row["day_index"]),
            "step_index": int(row["step_index"]),
            "timestamp": row["timestamp"],
        }
        for row in rows
        if not row["_executed"]
    ]
    return recomputed, summary_rows, daily_rows, time_rows, failed


def _validated_plan(root: Path) -> dict[str, Any]:
    plan_path = root / "run_plan.json"
    plan = _load_json(plan_path, code="PLAN_HASH")
    if not isinstance(plan, dict):
        _fail("PLAN_HASH", "run plan must be a JSON object", plan_path)
    claimed = plan.get("plan_sha256")
    payload = {key: value for key, value in plan.items() if key != "plan_sha256"}
    actual = hashlib.sha256(_canonical_bytes(payload)).hexdigest()
    if not isinstance(claimed, str) or claimed != actual:
        _fail("PLAN_HASH", "run plan hash does not match canonical content", plan_path)
    expected = build_submission_plan(root)
    if payload != {
        key: value for key, value in expected.items() if key != "plan_sha256"
    }:
        _fail(
            "PLAN_MATRIX",
            "run plan is not the exact registered 36-run matrix",
            plan_path,
        )
    if plan.get("training_run_count") != 36 or len(plan.get("runs", [])) != 36:
        _fail("PLAN_MATRIX", "run plan must contain exactly 36 runs", plan_path)
    combinations = {
        (run.get("variant_id"), run.get("scenario"), run.get("seed"))
        for run in plan["runs"]
    }
    expected_combinations = {
        (variant, system, seed)
        for variant in VARIANTS
        for system in SYSTEMS
        for seed in SEEDS
    }
    if combinations != expected_combinations:
        _fail(
            "PLAN_MATRIX",
            "variant/system/seed matrix is incomplete or duplicated",
            plan_path,
        )
    try:
        hash_file = (root / "run_plan.sha256").read_text("ascii").strip()
    except FileNotFoundError:
        _fail("PLAN_HASH", "run_plan.sha256 is missing", root / "run_plan.sha256")
    if hash_file != claimed:
        _fail(
            "PLAN_HASH",
            "run_plan.sha256 disagrees with run_plan.json",
            root / "run_plan.sha256",
        )
    return plan


def _validated_preflight(
    root: Path, plan: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    path = root / "execution_preflight.json"
    preflight = _load_json(path, code="PREFLIGHT_HASH")
    if not isinstance(preflight, dict) or preflight.get("schema_version") != 1:
        _fail("PREFLIGHT_HASH", "execution preflight schema must be 1", path)
    if preflight.get("plan_sha256") != plan["plan_sha256"]:
        _fail("PREFLIGHT_HASH", "execution preflight plan hash mismatch", path)
    claimed = preflight.get("preflight_sha256")
    payload = {
        key: value for key, value in preflight.items() if key != "preflight_sha256"
    }
    if claimed != hashlib.sha256(_canonical_bytes(payload)).hexdigest():
        _fail("PREFLIGHT_HASH", "execution preflight hash mismatch", path)
    git = preflight.get("git")
    if (
        not isinstance(git, dict)
        or git.get("dirty_paths") != []
        or not git.get("revision")
    ):
        _fail(
            "PREFLIGHT_HASH", "formal preflight must freeze a clean Git revision", path
        )
    entries: dict[str, dict[str, Any]] = {}
    for group in ("configuration_files", "dataset_files", "runtime_files"):
        values = preflight.get(group)
        if not isinstance(values, list):
            _fail("PREFLIGHT_HASH", f"invalid preflight group: {group}", path)
        for item in values:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("path"), str)
                or not isinstance(item.get("sha256"), str)
                or item["path"] in entries
                or not isinstance(item.get("size"), int)
                or item["size"] < 0
                or len(item["sha256"]) != 64
            ):
                _fail(
                    "PREFLIGHT_HASH",
                    f"invalid or duplicate preflight entry in {group}",
                    path,
                )
            entries[item["path"]] = item
    expected_paths = {
        *CONFIGURATION_RELATIVE_PATHS,
        *RUNTIME_RELATIVE_PATHS,
        *TRADITIONAL_RUNTIME_PATHS,
        *(
            f"environments/var_voltage_control/data/{system}/{name}"
            for system in SYSTEMS
            for name in DATASET_FILE_NAMES
        ),
    }
    if set(entries) != expected_paths:
        _fail(
            "PREFLIGHT_HASH",
            "preflight does not contain the exact frozen code/config/data set",
            path,
        )
    return preflight, entries


def _validate_provenance(
    *,
    path: Path,
    run: dict[str, Any],
    run_dir: Path,
    plan_hash: str,
    preflight: dict[str, Any],
    frozen_entries: dict[str, dict[str, Any]],
    selected_episode: int,
) -> None:
    value = _load_json(path, code="PROVENANCE_HASH")
    if not isinstance(value, dict) or value.get("schema_version") != "1.0":
        _fail("PROVENANCE_HASH", "provenance schema must be 1.0", path)
    if (
        value.get("protocol_id") != "ir-crpc-submission-v2-strict"
        or value.get("run_plan_sha256") != plan_hash
    ):
        _fail("PROVENANCE_HASH", "provenance protocol or plan hash mismatch", path)
    if value.get("git") != {
        "revision": preflight["git"]["revision"],
        "dirty": False,
    }:
        _fail("PROVENANCE_HASH", "run Git provenance differs from preflight", path)
    checkpoints = value.get("checkpoints")
    if not isinstance(checkpoints, dict) or set(checkpoints) != {"best", "final"}:
        _fail("PROVENANCE_HASH", "both checkpoint roles are required", path)
    if (
        checkpoints["best"].get("episode") != selected_episode
        or checkpoints["final"].get("episode") != 1000
    ):
        _fail("PROVENANCE_HASH", "checkpoint episode provenance is invalid", path)
    files = value.get("files")
    if not isinstance(files, dict):
        _fail("PROVENANCE_HASH", "provenance file map is missing", path)
    expected_config = {
        "args/default.yaml",
        "args/env_args/var_voltage_control.yaml",
        f"args/alg_args/{run['solver']}.yaml",
    }
    expected_data = {
        f"environments/var_voltage_control/data/{run['scenario']}/{name}"
        for name in ("model.p", "pv_active.csv", "load_active.csv", "load_reactive.csv")
    }
    for group, expected in (("config", expected_config), ("data", expected_data)):
        records = files.get(group)
        if (
            not isinstance(records, list)
            or {item.get("path") for item in records} != expected
        ):
            _fail("PROVENANCE_HASH", f"provenance {group} set is incomplete", path)
        for item in records:
            frozen = frozen_entries.get(item["path"])
            if frozen is None or item.get("sha256") != frozen.get("sha256"):
                _fail(
                    "PROVENANCE_HASH", f"{group} hash changed for {item['path']}", path
                )
    weights = files.get("weights")
    if not isinstance(weights, list) or len(weights) != 2:
        _fail("MISSING_WEIGHT", "provenance must record best and final weights", path)
    roles = {item.get("role"): item for item in weights}
    expected_roles = {
        "validation-selected": "best_model.pt",
        "terminal-training-state": "final_model.pt",
    }
    if set(roles) != set(expected_roles):
        _fail("MISSING_WEIGHT", "weight provenance roles are incomplete", path)
    for role, name in expected_roles.items():
        item = roles[role]
        weight_path = _contained(run_dir, item.get("path", ""), code="PATH_ESCAPE")
        if item.get("relative_to") != "run_dir" or weight_path != run_dir / name:
            _fail("MISSING_WEIGHT", f"invalid {role} weight path", path)
        if not weight_path.is_file():
            _fail("MISSING_WEIGHT", f"retained weight is missing: {name}", weight_path)
        if item.get("sha256") != _sha256(weight_path):
            _fail("PROVENANCE_HASH", f"retained weight hash mismatch: {name}", path)
        expected_episode = selected_episode if role == "validation-selected" else 1000
        if item.get("episode") != expected_episode:
            _fail(
                "CHECKPOINT_SELECTION",
                f"{role} provenance episode contradicts checkpoint selection",
                path,
            )


def _validate_completion(
    *, root: Path, run: dict[str, Any], entry: dict[str, Any], plan_hash: str
) -> Path:
    run_dir = _contained(root, run["output_dir"])
    if not run_dir.is_dir():
        _fail("MISSING_RUN", f"run directory is missing: {run['run_id']}", run_dir)
    for name in ("best_model.pt", "final_model.pt"):
        if not (run_dir / name).is_file():
            _fail(
                "MISSING_WEIGHT", f"retained weight is missing: {name}", run_dir / name
            )
    expected_manifest = f"{run['output_dir']}/completion_manifest.json"
    if (
        entry.get("run_id") != run["run_id"]
        or entry.get("completion_manifest") != expected_manifest
    ):
        _fail("COMPLETION_MANIFEST", f"completion entry mismatch for {run['run_id']}")
    manifest_path = _contained(root, expected_manifest)
    if entry.get("completion_manifest_sha256") != _sha256(manifest_path):
        _fail(
            "COMPLETION_MANIFEST",
            f"completion manifest hash mismatch for {run['run_id']}",
            manifest_path,
        )
    manifest = _load_json(manifest_path, code="COMPLETION_MANIFEST")
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != 2
        or manifest.get("status") != "completed"
        or manifest.get("run_id") != run["run_id"]
        or manifest.get("plan_sha256") != plan_hash
    ):
        _fail(
            "COMPLETION_MANIFEST",
            f"invalid completion manifest for {run['run_id']}",
            manifest_path,
        )
    expected = {
        "best_model.pt",
        "final_model.pt",
        "validation_history.json",
        "seed_result_best.json",
        "seed_result_final.json",
        "provenance.json",
        *(f"test_best/{name}" for name in FIXED_TEST_FILES),
    }
    if run["evaluate_terminal"]:
        expected.update(f"test_final/{name}" for name in FIXED_TEST_FILES)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != expected:
        _fail(
            "COMPLETION_MANIFEST",
            f"completion artifact set is not exact for {run['run_id']}",
            manifest_path,
        )
    for relative, claimed in artifacts.items():
        artifact = _contained(run_dir, relative)
        if claimed != _sha256(artifact):
            _fail("ARTIFACT_HASH", f"artifact hash mismatch: {relative}", artifact)
    actual_files = {
        item.relative_to(run_dir).as_posix()
        for item in run_dir.rglob("*")
        if item.is_file()
    }
    actual_dirs = {
        item.relative_to(run_dir).as_posix()
        for item in run_dir.rglob("*")
        if item.is_dir()
    }
    expected_files = {*expected, "completion_manifest.json", "seed_result.json"}
    expected_dirs = {"test_best"} | (
        {"test_final"} if run["evaluate_terminal"] else set()
    )
    if actual_files != expected_files or actual_dirs != expected_dirs:
        _fail(
            "EXTRA_EVIDENCE",
            f"run evidence tree is not exact for {run['run_id']}",
            run_dir,
        )
    marker = _load_json(run_dir / "seed_result.json", code="COMPLETION_MANIFEST")
    if (
        not isinstance(marker, dict)
        or marker.get("status") != "completed"
        or marker.get("run_id") != run["run_id"]
    ):
        _fail(
            "COMPLETION_MANIFEST",
            "final seed_result marker is invalid",
            run_dir / "seed_result.json",
        )
    return run_dir


def _contains_parameter_value(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return value.numel() > 0
    if isinstance(value, Mapping):
        return any(_contains_parameter_value(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_parameter_value(item) for item in value)
    return False


def _validate_model_state(payload: Any, *, path: Path) -> None:
    state = payload.get("model_state_dict") if isinstance(payload, Mapping) else None
    if (
        not isinstance(state, Mapping)
        or not state
        or not _contains_parameter_value(state)
    ):
        _fail(
            "CHECKPOINT_STATE",
            "checkpoint model_state_dict must be a nonempty mapping containing parameters",
            path,
        )


def _result_identity_matches(value: Any, run: dict[str, Any]) -> bool:
    expected = {
        "status": "completed",
        "run_id": run["run_id"],
        "variant_id": run["variant_id"],
        "scenario": run["scenario"],
        "algorithm": run["solver"],
        "seed": int(run["seed"]),
    }
    return isinstance(value, dict) and all(
        value.get(key) == expected_value for key, expected_value in expected.items()
    )


def _validate_history_and_results(
    run: dict[str, Any], run_dir: Path
) -> _CheckpointEvidence:
    history_path = run_dir / "validation_history.json"
    history = _load_json(history_path, code="VALIDATION_COUNT")
    episodes = (
        [item.get("episode") for item in history] if isinstance(history, list) else []
    )
    if episodes != list(range(50, 1001, 50)):
        _fail(
            "VALIDATION_COUNT",
            "validation history must contain exactly 20 registered candidates",
            history_path,
        )
    ranked: list[tuple[tuple[float, float, float, int], dict[str, Any]]] = []
    for item in history:
        metrics = item.get("validation_metrics") if isinstance(item, dict) else None
        if not isinstance(metrics, dict):
            _fail(
                "CHECKPOINT_SELECTION", "validation metrics are missing", history_path
            )
        try:
            rank = (
                float(metrics["percentage_of_v_out_of_control"]),
                float(metrics["average_voltage_deviation"]),
                float(metrics["q_loss"]),
                int(item["episode"]),
            )
        except (KeyError, TypeError, ValueError):
            _fail("CHECKPOINT_SELECTION", "validation rank is malformed", history_path)
        if not all(math.isfinite(value) for value in rank[:3]):
            _fail(
                "CHECKPOINT_SELECTION", "validation rank must be finite", history_path
            )
        ranked.append((rank, item))
    selected_record = min(ranked, key=lambda pair: pair[0])[1]
    selected_episode = int(selected_record["episode"])

    best = _load_json(run_dir / "seed_result_best.json", code="CHECKPOINT_RESULT")
    final = _load_json(run_dir / "seed_result_final.json", code="CHECKPOINT_RESULT")
    if (
        not _result_identity_matches(best, run)
        or best.get("checkpoint") != "best"
        or best.get("evaluated") is not True
        or best.get("episode") != selected_episode
        or best.get("validation_metrics") != selected_record["validation_metrics"]
    ):
        _fail(
            "CHECKPOINT_RESULT",
            "best checkpoint result is invalid",
            run_dir / "seed_result_best.json",
        )
    if (
        not _result_identity_matches(final, run)
        or final.get("checkpoint") != "final"
        or final.get("episode") != 1000
        or final.get("evaluated") is not bool(run["evaluate_terminal"])
        or final.get("validation_metrics") is not None
    ):
        _fail(
            "CHECKPOINT_RESULT",
            "final checkpoint result is invalid",
            run_dir / "seed_result_final.json",
        )
    expected_note = "terminal fixed testing was not registered for this run"
    if (
        not run["evaluate_terminal"] and final.get("evaluation_note") != expected_note
    ) or (run["evaluate_terminal"] and "evaluation_note" in final):
        _fail(
            "CHECKPOINT_RESULT",
            "final checkpoint evaluation note contradicts the registered condition",
            run_dir / "seed_result_final.json",
        )
    if (run_dir / "test_final").is_dir() is not bool(run["evaluate_terminal"]):
        _fail(
            "CHECKPOINT_RESULT",
            "test_final presence violates registered terminal condition",
            run_dir,
        )
    try:
        checkpoint = torch.load(
            run_dir / "best_model.pt", map_location="cpu", weights_only=True
        )
    except Exception as exc:
        _fail(
            "CHECKPOINT_SELECTION",
            f"best checkpoint payload is unreadable: {type(exc).__name__}",
            run_dir / "best_model.pt",
        )
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("episode") != selected_episode
        or checkpoint.get("validation_metrics") != selected_record["validation_metrics"]
    ):
        _fail(
            "CHECKPOINT_SELECTION",
            "best checkpoint payload contradicts validation selection",
            run_dir / "best_model.pt",
        )
    _validate_model_state(checkpoint, path=run_dir / "best_model.pt")
    try:
        final_checkpoint = torch.load(
            run_dir / "final_model.pt", map_location="cpu", weights_only=True
        )
    except Exception as exc:
        _fail(
            "CHECKPOINT_SELECTION",
            f"final checkpoint payload is unreadable: {type(exc).__name__}",
            run_dir / "final_model.pt",
        )
    if (
        not isinstance(final_checkpoint, dict)
        or final_checkpoint.get("episode") != 1000
    ):
        _fail(
            "CHECKPOINT_SELECTION",
            "final checkpoint payload does not identify episode 1000",
            run_dir / "final_model.pt",
        )
    _validate_model_state(final_checkpoint, path=run_dir / "final_model.pt")
    marker = _load_json(run_dir / "seed_result.json", code="CHECKPOINT_RESULT")
    if (
        not _result_identity_matches(marker, run)
        or marker.get("selected_episode") != selected_episode
        or marker.get("terminal_episode") != 1000
        or marker.get("evaluate_terminal") is not bool(run["evaluate_terminal"])
        or marker.get("validation_metrics") != selected_record["validation_metrics"]
        or marker.get("reward_weights")
        != {
            "voltage_weight": 1.0,
            "violation_weight": 0.0,
            "q_weight": 0.1,
        }
    ):
        _fail(
            "CHECKPOINT_RESULT",
            "seed_result identity or selection evidence is invalid",
            run_dir / "seed_result.json",
        )
    return _CheckpointEvidence(
        selected_episode=selected_episode,
        selected_metrics=dict(selected_record["validation_metrics"]),
        best_result=best,
        final_result=final,
        seed_result=marker,
    )


def _numeric_test_summary(recomputed: Mapping[str, Any]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in recomputed.items()
        if isinstance(value, (int, float, np.number))
        and not isinstance(value, (bool, np.bool_))
    }


def _validate_result_metric_mapping(
    actual: Any, expected: dict[str, float], *, label: str, path: Path
) -> None:
    if not isinstance(actual, Mapping) or set(actual) != set(expected):
        _fail(
            "CHECKPOINT_RESULT",
            f"{label} metric fields differ from the raw fixed-test summary",
            path,
        )
    for key, expected_value in expected.items():
        raw = actual.get(key)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            _fail(
                "CHECKPOINT_RESULT",
                f"{label}.{key} must be a JSON numeric value",
                path,
            )
        if math.isnan(expected_value):
            matched = isinstance(raw, float) and math.isnan(raw)
        else:
            matched = math.isfinite(raw) and math.isclose(
                raw,
                expected_value,
                rel_tol=0.0,
                abs_tol=ABSOLUTE_TOLERANCE,
            )
        if not matched:
            _fail(
                "CHECKPOINT_RESULT",
                f"{label}.{key} differs from raw fixed-test evidence",
                path,
            )


def _validate_checkpoint_result_bundle(
    *,
    evidence: _CheckpointEvidence,
    run: dict[str, Any],
    run_dir: Path,
    checkpoint: str,
    recomputed_summary: Mapping[str, Any],
) -> None:
    expected = _numeric_test_summary(recomputed_summary)
    if checkpoint == "best":
        _validate_result_metric_mapping(
            evidence.best_result.get("test_metrics"),
            expected,
            label="seed_result_best.test_metrics",
            path=run_dir / "seed_result_best.json",
        )
        _validate_result_metric_mapping(
            evidence.seed_result.get("test_metrics"),
            expected,
            label="seed_result.test_metrics",
            path=run_dir / "seed_result.json",
        )
        if not run["evaluate_terminal"]:
            if evidence.final_result.get("test_metrics") is not None or (
                "terminal_test_metrics" in evidence.seed_result
            ):
                _fail(
                    "CHECKPOINT_RESULT",
                    "unregistered terminal metrics must remain absent",
                    run_dir / "seed_result.json",
                )
        return
    _validate_result_metric_mapping(
        evidence.final_result.get("test_metrics"),
        expected,
        label="seed_result_final.test_metrics",
        path=run_dir / "seed_result_final.json",
    )
    _validate_result_metric_mapping(
        evidence.seed_result.get("terminal_test_metrics"),
        expected,
        label="seed_result.terminal_test_metrics",
        path=run_dir / "seed_result.json",
    )


def _validate_traditional_metadata(
    *,
    directory: Path,
    system: str,
    method: str,
    frozen_entries: dict[str, dict[str, Any]],
    preflight: dict[str, Any],
) -> None:
    path = directory / "method_metadata.json"
    expected_files = {*FIXED_TEST_FILES, "method_metadata.json"}
    if {item.name for item in directory.iterdir() if item.is_file()} != expected_files:
        _fail(
            "TRADITIONAL_METADATA",
            "traditional evidence bundle is not exact",
            directory,
        )
    value = _load_json(path, code="TRADITIONAL_METADATA")
    required_values = {
        "schema_version": 2,
        "method": method,
        "selected_controller": method,
        "scenario": system,
        "pv_scale": 1.5,
        "max_steps": 240,
        "start_hour": 6,
        "cadence_minutes": 3,
        "reset_action": False,
        "add_noise": False,
        "action_mapping": "capacity_adaptive",
        "strict_shape": True,
        "smoke": False,
        "zero_initial_q": True,
    }
    if not isinstance(value, dict) or any(
        value.get(key) != expected for key, expected in required_values.items()
    ):
        _fail("TRADITIONAL_METADATA", f"invalid {method} metadata contract", path)
    if value.get("test_days") != list(range(1030, 1060)):
        _fail("TRADITIONAL_METADATA", "traditional test date window is invalid", path)
    scale = 0.8 if system == "case33_3min_final" else 0.6
    bounds = [-scale, scale]
    if (
        value.get("action_scale") != scale
        or value.get("action_bias") != 0.0
        or value.get("normalized_action_bounds") != bounds
    ):
        _fail("TRADITIONAL_METADATA", "traditional action contract is invalid", path)
    protocol = value.get("control_protocol")
    if protocol != {
        "zero_initial_q": True,
        "action_scale": scale,
        "action_bias": 0.0,
        "normalized_action_bounds": bounds,
        "trajectory_schema": "fixed_test_trajectory_schema.json",
        "step_metrics": "fixed_test_step_metrics.csv",
    }:
        _fail(
            "TRADITIONAL_METADATA",
            "traditional control protocol is not linked to persisted step/schema evidence",
            path,
        )
    mapping = {
        "step_metrics": "fixed_test_step_metrics.csv",
        "daily_metrics": "fixed_test_daily_metrics.csv",
        "node_voltages": "fixed_test_node_voltages.npz",
        "trajectory_schema": "fixed_test_trajectory_schema.json",
        "summary": "fixed_test_summary.json",
    }
    hashes = value.get("artifact_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(mapping):
        _fail("ARTIFACT_HASH", "traditional artifact hash map is incomplete", path)
    for key, name in mapping.items():
        if hashes[key] != _sha256(directory / name):
            _fail("ARTIFACT_HASH", f"traditional artifact hash mismatch: {name}", path)
    provenance = value.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("git") != {
        "revision": preflight["git"]["revision"],
        "dirty": False,
    }:
        _fail(
            "PROVENANCE_HASH", "traditional Git provenance differs from preflight", path
        )
    inputs = provenance.get("inputs")
    if not isinstance(inputs, list):
        _fail("PROVENANCE_HASH", "traditional input provenance is missing", path)
    by_path = {item.get("path"): item for item in inputs if isinstance(item, dict)}
    required = {
        f"environments/var_voltage_control/data/{system}/{name}"
        for name in ("model.p", "pv_active.csv", "load_active.csv", "load_reactive.csv")
    } | {
        "args/env_args/var_voltage_control.yaml",
        *TRADITIONAL_PROVENANCE_RUNTIME_PATHS,
    }
    if len(inputs) != len(required) or set(by_path) != required:
        _fail(
            "PROVENANCE_HASH", "traditional data/config provenance is incomplete", path
        )
    for relative in required:
        if (
            Path(relative).is_absolute()
            or "\\" in relative
            or ".." in Path(relative).parts
        ):
            _fail(
                "PATH_ESCAPE", f"unsafe traditional provenance path: {relative}", path
            )
        expected_absolute = (REPOSITORY_ROOT / relative).resolve()
        try:
            recorded_absolute = Path(
                by_path[relative].get("absolute_path", "")
            ).resolve()
        except (OSError, TypeError):
            _fail("PATH_ESCAPE", f"invalid provenance absolute path: {relative}", path)
        if recorded_absolute != expected_absolute or not _is_within(
            recorded_absolute, REPOSITORY_ROOT
        ):
            _fail(
                "PATH_ESCAPE",
                f"traditional provenance path escapes repository: {relative}",
                path,
            )
        frozen = frozen_entries.get(relative)
        if (
            frozen is None
            or by_path[relative].get("sha256") != frozen.get("sha256")
            or by_path[relative].get("size_bytes") != frozen.get("size")
        ):
            _fail(
                "PROVENANCE_HASH", f"traditional input hash changed: {relative}", path
            )
    stored_summary = value.get("summary")
    file_summary = _load_json(
        directory / "fixed_test_summary.json", code="SUMMARY_MISMATCH"
    )
    if stored_summary != file_summary:
        _fail("SUMMARY_MISMATCH", "traditional embedded summary was tampered", path)


def _append_seed_aggregates(report: AuditReport) -> None:
    individual = [
        row
        for row in report.summary_long
        if row["method_type"] == "learned" and row["statistic"] == "seed"
    ]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in individual:
        key = (
            row["system"],
            row["variant"],
            row["solver"],
            row["checkpoint"],
            row["metric"],
        )
        groups.setdefault(key, []).append(row)
    aggregates: list[dict[str, Any]] = []
    for key, rows in groups.items():
        complete = {row["seed"] for row in rows} == set(SEEDS) and len(rows) == 3
        if (
            not complete
            and key[1] == "full_facmaddpg"
            and not report.main_equal_time_rank_eligible
        ):
            continue
        if not complete:
            _fail("MISSING_RUN", f"seed aggregation group is incomplete: {key}")
        values = [float(row["value"]) for row in rows]
        base = {
            field: rows[0][field]
            for field in ("system", "variant", "solver", "method_type", "checkpoint")
        }
        common = {
            **base,
            "seed": None,
            "metric": key[-1],
            "source_path": "|".join(sorted(row["source_path"] for row in rows)),
            "source_sha256": "|".join(sorted(row["source_sha256"] for row in rows)),
            "planned_denominator": sum(int(row["planned_denominator"]) for row in rows),
            "operating_denominator": sum(
                int(row["operating_denominator"]) for row in rows
            ),
            "equal_time_rank_eligible": all(
                row["equal_time_rank_eligible"] for row in rows
            ),
        }
        aggregates.extend(
            (
                {**common, "statistic": "mean", "value": statistics.fmean(values)},
                {**common, "statistic": "sample_sd", "value": statistics.stdev(values)},
            )
        )
    report.summary_long.extend(aggregates)


def audit_run_root(root: str | Path) -> AuditReport:
    """Audit one strict formal root without changing it."""
    report = AuditReport()
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        report.errors.append(
            asdict(AuditIssue("ROOT", "formal run root is missing", str(root_path)))
        )
        return report
    try:
        plan = _validated_plan(root_path)
        preflight, frozen_entries = _validated_preflight(root_path, plan)
        metadata_path = root_path / "resume_metadata.json"
        metadata = _load_json(metadata_path, code="COMPLETION_MANIFEST")
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
            _fail(
                "COMPLETION_MANIFEST", "resume metadata schema must be 1", metadata_path
            )
        if (
            metadata.get("plan_sha256") != plan["plan_sha256"]
            or metadata.get("preflight_sha256") != preflight["preflight_sha256"]
        ):
            _fail(
                "COMPLETION_MANIFEST",
                "resume metadata hash linkage is invalid",
                metadata_path,
            )
        if (
            metadata.get("execution_state") != "completed"
            or metadata.get("pending_run_ids") != []
            or metadata.get("git_snapshot")
            != {"revision": preflight["git"]["revision"], "dirty": False}
        ):
            _fail(
                "EXECUTION_STATE",
                "formal execution must be completed with no pending runs and the preflight Git snapshot",
                metadata_path,
            )
        completed = metadata.get("completed_runs")
        failed = metadata.get("failed_runs")
        if not isinstance(completed, list) or not isinstance(failed, list) or failed:
            _fail(
                "MISSING_RUN",
                "formal training matrix contains failed or malformed runs",
                metadata_path,
            )
        entries = {
            item.get("run_id"): item for item in completed if isinstance(item, dict)
        }
        expected_ids = {run["run_id"] for run in plan["runs"]}
        if len(completed) != 36 or set(entries) != expected_ids:
            _fail(
                "MISSING_RUN",
                "completion metadata does not contain the exact 36 runs",
                metadata_path,
            )

        _validate_physical_tree(root_path, plan)

        for run in plan["runs"]:
            run_dir = _validate_completion(
                root=root_path,
                run=run,
                entry=entries[run["run_id"]],
                plan_hash=plan["plan_sha256"],
            )
            checkpoint_evidence = _validate_history_and_results(run, run_dir)
            _validate_provenance(
                path=run_dir / "provenance.json",
                run=run,
                run_dir=run_dir,
                plan_hash=plan["plan_sha256"],
                preflight=preflight,
                frozen_entries=frozen_entries,
                selected_episode=checkpoint_evidence.selected_episode,
            )
            checkpoints = ["best"] + (["final"] if run["evaluate_terminal"] else [])
            for checkpoint in checkpoints:
                result, summary_rows, daily_rows, time_rows, failed_steps = (
                    _bundle_rows(
                        directory=run_dir / f"test_{checkpoint}",
                        system=run["scenario"],
                        variant=run["variant_id"],
                        solver=run["solver"],
                        seed=int(run["seed"]),
                        checkpoint=checkpoint,
                        method_type="learned",
                    )
                )
                report.summary_long.extend(summary_rows)
                report.daily_long.extend(daily_rows)
                report.time_of_day_long.extend(time_rows)
                _validate_checkpoint_result_bundle(
                    evidence=checkpoint_evidence,
                    run=run,
                    run_dir=run_dir,
                    checkpoint=checkpoint,
                    recomputed_summary=result,
                )
                if (
                    run["variant_id"] == "full_facmaddpg"
                    and checkpoint == "best"
                    and result["failed_steps"]
                ):
                    report.main_equal_time_rank_eligible = False
                    report.fac_failed_steps.extend(failed_steps)
            report.training_run_count += 1

        for system in SYSTEMS:
            for method in TRADITIONAL_METHODS:
                relative = f"traditional/{system}/{method}"
                directory = _contained(root_path, relative, code="PATH_ESCAPE")
                _reject_linked_components(root_path, root_path / relative)
                if not directory.is_dir():
                    _fail(
                        "TRADITIONAL_MISSING",
                        f"traditional reference is missing: {system}/{method}",
                        directory,
                    )
                _validate_traditional_metadata(
                    directory=directory,
                    system=system,
                    method=method,
                    frozen_entries=frozen_entries,
                    preflight=preflight,
                )
                _, summary_rows, daily_rows, time_rows, _ = _bundle_rows(
                    directory=directory,
                    system=system,
                    variant=method,
                    solver=method,
                    seed=None,
                    checkpoint="fixed",
                    method_type="traditional",
                )
                report.summary_long.extend(summary_rows)
                report.daily_long.extend(daily_rows)
                report.time_of_day_long.extend(time_rows)
                report.traditional_run_count += 1

        if not report.main_equal_time_rank_eligible:
            for collection in (
                report.summary_long,
                report.daily_long,
                report.time_of_day_long,
            ):
                for row in collection:
                    if row.get("variant") == "full_facmaddpg":
                        row["equal_time_rank_eligible"] = False
        _append_seed_aggregates(report)
        report.status = "PASS"
    except _AuditStop as exc:
        report.errors.append(asdict(exc.issue))
        report.status = "FAIL"
    except Exception as exc:
        report.errors.append(
            asdict(AuditIssue("AUDITOR_INTERNAL", f"{type(exc).__name__}: {exc}"))
        )
        report.status = "FAIL"
    return report


def _csv_text(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                fields.append(key)
                seen.add(key)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, extrasaction="raise")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _markdown(report: AuditReport) -> str:
    lines = [
        "# IR-CRPC submission-v2 audit",
        "",
        f"Status: **{report.status}**",
        "",
        f"Training runs: {report.training_run_count}/36",
        f"Traditional references: {report.traditional_run_count}/4",
        f"Main equal-time rank eligible: {str(report.main_equal_time_rank_eligible).lower()}",
        "",
    ]
    if report.errors:
        lines.extend(["## Errors", ""])
        for issue in report.errors:
            location = f" ({issue['path']})" if issue.get("path") else ""
            lines.append(f"- `{issue['code']}` {issue['message']}{location}")
        lines.append("")
    if report.fac_failed_steps:
        lines.extend(
            [
                "## FAC conservative failures",
                "",
                f"Recorded failed planned steps: {len(report.fac_failed_steps)}",
                "",
            ]
        )
    return "\n".join(lines)


def _publish_audit(root: Path, report: AuditReport) -> None:
    destination = root / "audit"
    if destination.exists():
        raise FileExistsError(f"refusing overwrite of audit output: {destination}")
    staging = Path(tempfile.mkdtemp(prefix=".audit.tmp-", dir=root))
    try:
        (staging / "audit_report.json").write_text(
            json.dumps(
                report.public_dict(), ensure_ascii=False, sort_keys=True, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
        (staging / "audit_report.md").write_text(_markdown(report), encoding="utf-8")
        if report.status == "PASS":
            (staging / "summary_long.csv").write_text(
                _csv_text(report.summary_long), encoding="utf-8", newline=""
            )
            (staging / "daily_long.csv").write_text(
                _csv_text(report.daily_long), encoding="utf-8", newline=""
            )
            (staging / "time_of_day_long.csv").write_text(
                _csv_text(report.time_of_day_long), encoding="utf-8", newline=""
            )
        expected = {"audit_report.json", "audit_report.md"}
        if report.status == "PASS":
            expected.update(
                {"summary_long.csv", "daily_long.csv", "time_of_day_long.csv"}
            )
        if {path.name for path in staging.iterdir()} != expected:
            raise RuntimeError("staged audit output set is incomplete")
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit strict IR-CRPC evidence before plotting."
    )
    parser.add_argument("--root", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.root.resolve()
    report = audit_run_root(root)
    _publish_audit(root, report)
    print(json.dumps(report.public_dict(), ensure_ascii=False, sort_keys=True))
    return 0 if report.status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
