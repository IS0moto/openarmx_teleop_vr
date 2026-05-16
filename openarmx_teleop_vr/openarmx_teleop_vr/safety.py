"""Safety helpers for OpenArm teleoperation commands."""

from typing import Iterable, List

import numpy as np


def limit_joint_step(target: Iterable[float], reference: Iterable[float], max_step_rad: float) -> List[float]:
    target_array = np.asarray(list(target), dtype=np.float64)
    reference_array = np.asarray(list(reference), dtype=np.float64)
    if target_array.shape != reference_array.shape:
        raise ValueError("target and reference joint arrays must have the same shape")
    max_step = abs(float(max_step_rad))
    delta = np.clip(target_array - reference_array, -max_step, max_step)
    return (reference_array + delta).astype(float).tolist()
