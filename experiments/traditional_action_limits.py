"""Validated action limits shared by the strict conventional controllers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


def _argument(args: Any, name: str) -> float:
    try:
        value = args[name] if isinstance(args, Mapping) else getattr(args, name)
        numeric = float(value)
    except (KeyError, AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite scalar") from error
    if not np.isfinite(numeric):
        raise ValueError(f"{name} must be a finite scalar")
    return numeric


def normalized_action_bounds(args: Any) -> tuple[float, float]:
    """Return the same affine action interval used by learned policies."""
    scale = _argument(args, "action_scale")
    bias = _argument(args, "action_bias")
    if scale < 0.0:
        raise ValueError("action_scale must be non-negative")
    return bias - scale, bias + scale


def _finite_vector(value: Any, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite one-dimensional vector") from error
    if array.ndim == 0:
        array = array.reshape(1)
    if array.ndim != 1 or array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite non-empty one-dimensional vector")
    return array


def _capability_inputs(active_power: Any, s_max: Any) -> tuple[np.ndarray, np.ndarray]:
    active = _finite_vector(active_power, "active_power")
    rating = _finite_vector(s_max, "s_max")
    if active.shape != rating.shape:
        raise ValueError("active_power and s_max must have identical shapes")
    if np.any(rating < 0.0):
        raise ValueError("s_max must contain non-negative values")
    return active, rating


def reactive_capability(active_power: Any, s_max: Any) -> np.ndarray:
    """Compute sqrt(max(S^2-P^2, 0)) without permitting malformed inputs."""
    active, rating = _capability_inputs(active_power, s_max)
    with np.errstate(over="ignore", invalid="ignore"):
        capability = np.sqrt(np.maximum(rating**2 - active**2, 0.0))
    if not np.all(np.isfinite(capability)):
        raise ValueError("reactive capability must remain finite")
    return capability


def q_to_bounded_actions(
    q_mvar: Any,
    active_power: Any,
    s_max: Any,
    args: Any,
) -> np.ndarray:
    """Translate requested reactive power to finite, bounded normalized actions."""
    requested = _finite_vector(q_mvar, "q_mvar")
    capability = reactive_capability(active_power, s_max)
    if requested.shape != capability.shape:
        raise ValueError("q_mvar and inverter capability must have identical shapes")
    low, high = normalized_action_bounds(args)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        action = np.divide(
            requested,
            capability,
            out=np.zeros_like(requested),
            where=capability > 0.0,
        )
    action = np.clip(action, low, high)
    if not np.all(np.isfinite(action)):
        raise ValueError("normalized reactive actions must remain finite")
    return action


def bounded_reactive_limits(
    active_power: Any,
    s_max: Any,
    args: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return instantaneous physical q limits induced by normalized bounds."""
    capability = reactive_capability(active_power, s_max)
    low, high = normalized_action_bounds(args)
    with np.errstate(over="ignore", invalid="ignore"):
        q_min = low * capability
        q_max = high * capability
    if not np.all(np.isfinite(q_min)) or not np.all(np.isfinite(q_max)):
        raise ValueError("bounded reactive limits must remain finite")
    return q_min, q_max
