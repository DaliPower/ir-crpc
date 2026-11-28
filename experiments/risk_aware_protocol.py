"""Pure helpers for risk-aware voltage-control experiments."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def _finite_array(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite values")
    return array


def squared_voltage_violation(
    voltage: Any,
    v_lower: float,
    v_upper: float,
) -> np.ndarray:
    """Return the element-wise squared distance outside the voltage band."""
    v = _finite_array(voltage, "voltage")
    if not np.isfinite(v_lower) or not np.isfinite(v_upper) or v_lower >= v_upper:
        raise ValueError("voltage limits must be finite and ordered")
    lower = np.maximum(0.0, v_lower - v)
    upper = np.maximum(0.0, v - v_upper)
    return lower**2 + upper**2


def reward_components(
    voltage: Any,
    reactive_power: Any,
    *,
    v_lower: float,
    v_upper: float,
    voltage_weight: float,
    violation_weight: float,
    q_weight: float,
) -> dict[str, float]:
    """Calculate auditable terms of the risk-aware training reward."""
    v = _finite_array(voltage, "voltage")
    q = _finite_array(reactive_power, "reactive_power")
    weights = np.asarray(
        [voltage_weight, violation_weight, q_weight], dtype=np.float64
    )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("reward weights must be finite and non-negative")

    v_ref = 0.5 * (v_lower + v_upper)
    voltage_deviation_loss = float(np.mean(np.abs(v - v_ref)) * voltage_weight)
    voltage_violation_loss = float(
        np.mean(squared_voltage_violation(v, v_lower, v_upper)) * violation_weight
    )
    q_loss = float(np.mean(np.abs(q)))
    q_loss_weighted = q_loss * q_weight
    total_loss = voltage_deviation_loss + voltage_violation_loss + q_loss_weighted
    return {
        "voltage_deviation_loss": voltage_deviation_loss,
        "voltage_violation_loss": voltage_violation_loss,
        "q_loss": q_loss,
        "q_loss_weighted": q_loss_weighted,
        "total_loss": total_loss,
        "reward": -total_loss,
    }


def validation_rank(metrics: dict[str, Any], episode: int) -> tuple[float, ...]:
    """Finite ordering is unchanged; explicitly all-failed physics ranks worst."""
    from experiments.revision_validation_selection import validation_rank as supported_rank
    return supported_rank(metrics, episode)


def select_best_checkpoint(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Select a checkpoint solely from its validation metrics."""
    candidates = list(records)
    if not candidates:
        raise ValueError("at least one checkpoint record is required")
    return min(
        candidates,
        key=lambda record: validation_rank(
            record["validation_metrics"], int(record["episode"])
        ),
    )


def aggregate_seed_results(
    records: Sequence[dict[str, Any]],
    metric_keys: Sequence[str],
) -> dict[str, Any]:
    """Aggregate seed-level records with mean and sample standard deviation."""
    if not records:
        raise ValueError("at least one seed record is required")
    metrics: dict[str, dict[str, float]] = {}
    for key in metric_keys:
        values = _finite_array([record[key] for record in records], key)
        metrics[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        }
    return {"metrics": metrics, "records": list(records)}
