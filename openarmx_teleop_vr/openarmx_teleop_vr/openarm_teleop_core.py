"""Deprecated compatibility module.

The OpenArm teleoperation path now uses MoveIt /compute_ik through
openarm_moveit_ik_backend.py. This legacy module is not imported by the
teleop node.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class PoseInput:
    pos: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=np.float64))
    quat: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))


@dataclass
class RelativeTeleopInputFrame:
    left_pose: Optional[PoseInput] = None
    right_pose: Optional[PoseInput] = None
    left_grip: float = 0.0
    right_grip: float = 0.0
    left_trigger: float = 0.0
    right_trigger: float = 0.0


@dataclass
class AbsoluteTeleopInputFrame:
    head_pose: Optional[PoseInput] = None
    left_pose: Optional[PoseInput] = None
    right_pose: Optional[PoseInput] = None
    left_grip: float = 0.0
    right_grip: float = 0.0
    left_trigger: float = 0.0
    right_trigger: float = 0.0
    mode_selected: Optional[str] = None


@dataclass
class TeleopConfig:
    grip_threshold: float = 0.5
