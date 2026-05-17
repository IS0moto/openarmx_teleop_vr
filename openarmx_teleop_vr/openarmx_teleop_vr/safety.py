"""Safety helpers for OpenArm teleoperation commands."""

from typing import Iterable, List, Sequence, Tuple

import numpy as np


def limit_joint_step(target: Iterable[float], reference: Iterable[float], max_step_rad: float) -> List[float]:
    target_array = np.asarray(list(target), dtype=np.float64)
    reference_array = np.asarray(list(reference), dtype=np.float64)
    if target_array.shape != reference_array.shape:
        raise ValueError("target and reference joint arrays must have the same shape")
    max_step = abs(float(max_step_rad))
    delta = np.clip(target_array - reference_array, -max_step, max_step)
    return (reference_array + delta).astype(float).tolist()


def all_finite(values: Iterable[float]) -> bool:
    return bool(np.all(np.isfinite(np.asarray(list(values), dtype=np.float64))))


def clamp_xyz(values: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> Tuple[List[float], bool]:
    values_array = np.asarray(list(values), dtype=np.float64)
    lower_array = np.asarray(list(lower), dtype=np.float64)
    upper_array = np.asarray(list(upper), dtype=np.float64)
    clamped = np.minimum(np.maximum(values_array, lower_array), upper_array)
    changed = bool(np.any(np.abs(clamped - values_array) > 1e-12))
    return clamped.astype(float).tolist(), changed


def within_xyz(values: Sequence[float], lower: Sequence[float], upper: Sequence[float]) -> bool:
    values_array = np.asarray(list(values), dtype=np.float64)
    lower_array = np.asarray(list(lower), dtype=np.float64)
    upper_array = np.asarray(list(upper), dtype=np.float64)
    return bool(np.all(values_array >= lower_array) and np.all(values_array <= upper_array))


def enforce_joint_limits(
    target: Iterable[float],
    reference: Iterable[float],
    lower: Iterable[float],
    upper: Iterable[float],
    *,
    margin_rad: float,
    stop_margin_rad: float,
    base_max_step_rad: float,
    min_scale: float = 0.1,
) -> Tuple[List[float], bool, str]:
    target_array = np.asarray(list(target), dtype=np.float64)
    reference_array = np.asarray(list(reference), dtype=np.float64)
    lower_array = np.asarray(list(lower), dtype=np.float64)
    upper_array = np.asarray(list(upper), dtype=np.float64)
    if not (target_array.shape == reference_array.shape == lower_array.shape == upper_array.shape):
        return [], False, "joint limit arrays must have the same shape"
    if not all_finite(target_array) or not all_finite(reference_array):
        return [], False, "joint command contains non-finite values"
    if np.any(target_array < lower_array) or np.any(target_array > upper_array):
        return [], False, "IK solution exceeds hard joint limits"

    stop_margin = max(0.0, float(stop_margin_rad))
    slowdown_margin = max(0.0, float(margin_rad), stop_margin)
    scale = 1.0
    distance_to_limit = np.minimum(target_array - lower_array, upper_array - target_array)
    if slowdown_margin > 0.0:
        near_limit = distance_to_limit < slowdown_margin
        if np.any(near_limit):
            scale = float(np.min(distance_to_limit[near_limit] / slowdown_margin))
            scale = max(float(min_scale), min(1.0, scale))

    max_step = abs(float(base_max_step_rad)) * scale
    limited = limit_joint_step(target_array, reference_array, max_step)
    limited_array = np.minimum(np.maximum(np.asarray(limited), lower_array), upper_array)
    reason = "near joint limit; command slowed" if scale < 1.0 else ""
    if stop_margin > 0.0 and np.any(distance_to_limit < stop_margin):
        reason = "inside joint stop margin; command heavily slowed"
    return limited_array.astype(float).tolist(), True, reason
