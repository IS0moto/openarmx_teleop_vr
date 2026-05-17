"""HMD/body anchored absolute VR pose mapping helpers."""

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from geometry_msgs.msg import PoseStamped

try:
    from .geometry_utils import matrix_to_quat, pose_position_array, quat_to_matrix
except ImportError:
    from geometry_utils import matrix_to_quat, pose_position_array, quat_to_matrix


@dataclass
class BodyAnchorConfig:
    base_frame: str
    use_head_yaw_only: bool = True
    body_anchor_offset: tuple[float, float, float] = (0.0, -0.18, 0.08)
    position_mapping_mode: str = "calibrated_delta"
    use_calibrated_controller_origin: bool = True
    left_shoulder_body_offset: tuple[float, float, float] = (0.0, 0.18, 0.0)
    right_shoulder_body_offset: tuple[float, float, float] = (0.0, -0.18, 0.0)
    left_robot_arm_reach_m: float = 0.55
    right_robot_arm_reach_m: float = 0.55
    use_controller_arm_length_ratio: bool = True
    arm_length_ratio_limits: tuple[float, float] = (0.65, 1.15)
    left_hand_body_offset: tuple[float, float, float] = (0.25, 0.25, -0.25)
    right_hand_body_offset: tuple[float, float, float] = (0.25, -0.25, -0.25)
    position_scale_xyz: tuple[float, float, float] = (1.0, 1.0, 0.9)
    orientation_mode: str = "keep_current"
    rotation_scale: float = 0.0
    require_grip: bool = True


@dataclass
class BodyFrame:
    rotation: np.ndarray
    translation: np.ndarray
    source_frame_id: str


@dataclass
class ControllerBodyPose:
    position: np.ndarray
    orientation: np.ndarray


@dataclass
class CalibrationState:
    body_frame_world: BodyFrame
    left_controller_body: ControllerBodyPose
    right_controller_body: ControllerBodyPose
    left_robot_ee_pose: PoseStamped
    right_robot_ee_pose: PoseStamped


@dataclass
class HmdAbsoluteMappingResult:
    left_target: Optional[PoseStamped]
    right_target: Optional[PoseStamped]
    body_frame_pose: PoseStamped
    left_controller_body_pose: PoseStamped
    right_controller_body_pose: PoseStamped


class HmdAbsoluteTeleopMapper:
    def __init__(self, config: BodyAnchorConfig):
        self.config = config
        self.calibration: Optional[CalibrationState] = None

    @property
    def is_calibrated(self) -> bool:
        return self.calibration is not None

    def calibrate(
        self,
        head_pose: PoseStamped,
        left_controller_pose: PoseStamped,
        right_controller_pose: PoseStamped,
        left_robot_ee_pose: PoseStamped,
        right_robot_ee_pose: PoseStamped,
    ) -> None:
        body_frame = self.estimate_body_frame(head_pose)
        self.calibration = CalibrationState(
            body_frame_world=body_frame,
            left_controller_body=self.controller_pose_in_body(body_frame, left_controller_pose),
            right_controller_body=self.controller_pose_in_body(body_frame, right_controller_pose),
            left_robot_ee_pose=left_robot_ee_pose,
            right_robot_ee_pose=right_robot_ee_pose,
        )

    def recapture_side(
        self,
        side: str,
        head_pose: PoseStamped,
        controller_pose: PoseStamped,
        robot_ee_pose: PoseStamped,
    ) -> bool:
        if self.calibration is None:
            return False
        body_frame = self.estimate_body_frame(head_pose)
        controller_body = self.controller_pose_in_body(body_frame, controller_pose)
        self.calibration.body_frame_world = body_frame
        if side == "left":
            self.calibration.left_controller_body = controller_body
            self.calibration.left_robot_ee_pose = robot_ee_pose
        else:
            self.calibration.right_controller_body = controller_body
            self.calibration.right_robot_ee_pose = robot_ee_pose
        return True

    def map(
        self,
        head_pose: PoseStamped,
        left_controller_pose: PoseStamped,
        right_controller_pose: PoseStamped,
        left_grip_pressed: bool,
        right_grip_pressed: bool,
        stamp,
    ) -> Optional[HmdAbsoluteMappingResult]:
        if self.calibration is None:
            return None
        body_frame = self.estimate_body_frame(head_pose)
        left_body = self.controller_pose_in_body(body_frame, left_controller_pose)
        right_body = self.controller_pose_in_body(body_frame, right_controller_pose)
        return HmdAbsoluteMappingResult(
            left_target=self._target_for_side("left", left_body, left_grip_pressed, stamp),
            right_target=self._target_for_side("right", right_body, right_grip_pressed, stamp),
            body_frame_pose=self.body_frame_pose(body_frame, stamp),
            left_controller_body_pose=self.controller_body_pose(left_body, stamp),
            right_controller_body_pose=self.controller_body_pose(right_body, stamp),
        )

    def estimate_body_frame(self, head_pose: PoseStamped) -> BodyFrame:
        head_pos = pose_position_array(head_pose)
        head_rot = quat_to_matrix(_pose_quat(head_pose))
        if self.config.use_head_yaw_only:
            yaw = math.atan2(head_rot[1, 0], head_rot[0, 0])
            body_rot = np.array(
                [
                    [math.cos(yaw), -math.sin(yaw), 0.0],
                    [math.sin(yaw), math.cos(yaw), 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
        else:
            body_rot = head_rot
        offset = np.asarray(self.config.body_anchor_offset, dtype=np.float64)
        return BodyFrame(
            rotation=body_rot,
            translation=head_pos + body_rot @ offset,
            source_frame_id=head_pose.header.frame_id,
        )

    def controller_pose_in_body(self, body_frame: BodyFrame, controller_pose: PoseStamped) -> ControllerBodyPose:
        controller_pos_world = pose_position_array(controller_pose)
        controller_rot_world = quat_to_matrix(_pose_quat(controller_pose))
        body_rot_inv = body_frame.rotation.T
        return ControllerBodyPose(
            position=body_rot_inv @ (controller_pos_world - body_frame.translation),
            orientation=matrix_to_quat(body_rot_inv @ controller_rot_world),
        )

    def body_frame_pose(self, body_frame: BodyFrame, stamp) -> PoseStamped:
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = body_frame.source_frame_id
        pose.pose.position.x = float(body_frame.translation[0])
        pose.pose.position.y = float(body_frame.translation[1])
        pose.pose.position.z = float(body_frame.translation[2])
        quat = matrix_to_quat(body_frame.rotation)
        _assign_quat(pose, quat)
        return pose

    def controller_body_pose(self, controller_body: ControllerBodyPose, stamp) -> PoseStamped:
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = "hmd_body"
        pose.pose.position.x = float(controller_body.position[0])
        pose.pose.position.y = float(controller_body.position[1])
        pose.pose.position.z = float(controller_body.position[2])
        _assign_quat(pose, controller_body.orientation)
        return pose

    def _target_for_side(
        self,
        side: str,
        controller_body: ControllerBodyPose,
        grip_pressed: bool,
        stamp,
    ) -> Optional[PoseStamped]:
        if self.config.require_grip and not grip_pressed:
            return None
        calibration = self.calibration
        if calibration is None:
            return None

        if side == "left":
            calibrated_controller = calibration.left_controller_body
            calibrated_robot_pose = calibration.left_robot_ee_pose
            hand_offset = np.asarray(self.config.left_hand_body_offset, dtype=np.float64)
        else:
            calibrated_controller = calibration.right_controller_body
            calibrated_robot_pose = calibration.right_robot_ee_pose
            hand_offset = np.asarray(self.config.right_hand_body_offset, dtype=np.float64)

        scale = np.asarray(self.config.position_scale_xyz, dtype=np.float64)
        if self.config.position_mapping_mode == "arm_vector":
            target_position = self._arm_vector_target_position(
                side,
                controller_body.position,
                calibrated_controller.position,
                pose_position_array(calibrated_robot_pose),
            )
        elif self.config.use_calibrated_controller_origin:
            delta = controller_body.position - calibrated_controller.position
            target_position = pose_position_array(calibrated_robot_pose) + scale * delta
        else:
            target_position = hand_offset + scale * controller_body.position

        target = PoseStamped()
        target.header.stamp = stamp
        target.header.frame_id = self.config.base_frame
        target.pose.position.x = float(target_position[0])
        target.pose.position.y = float(target_position[1])
        target.pose.position.z = float(target_position[2])
        target_orientation = self._target_orientation(
            controller_body.orientation,
            calibrated_controller.orientation,
            _pose_quat(calibrated_robot_pose),
        )
        _assign_quat(target, target_orientation)
        return target

    def _arm_vector_target_position(
        self,
        side: str,
        controller_body_position: np.ndarray,
        calibrated_controller_body_position: np.ndarray,
        calibrated_robot_position: np.ndarray,
    ) -> np.ndarray:
        if side == "left":
            shoulder_body = np.asarray(self.config.left_shoulder_body_offset, dtype=np.float64)
            robot_reach = float(self.config.left_robot_arm_reach_m)
        else:
            shoulder_body = np.asarray(self.config.right_shoulder_body_offset, dtype=np.float64)
            robot_reach = float(self.config.right_robot_arm_reach_m)

        calibrated_human_vec = calibrated_controller_body_position - shoulder_body
        current_human_vec = controller_body_position - shoulder_body
        calibrated_direction = _safe_normalize(calibrated_human_vec, np.array([0.0, 0.0, -1.0]))
        current_direction = _safe_normalize(current_human_vec, calibrated_direction)

        robot_shoulder = calibrated_robot_position - robot_reach * calibrated_direction
        length_ratio = 1.0
        if self.config.use_controller_arm_length_ratio:
            calibrated_len = max(float(np.linalg.norm(calibrated_human_vec)), 1e-6)
            current_len = float(np.linalg.norm(current_human_vec))
            min_ratio, max_ratio = self.config.arm_length_ratio_limits
            length_ratio = max(float(min_ratio), min(float(max_ratio), current_len / calibrated_len))
        return robot_shoulder + robot_reach * length_ratio * current_direction

    def _target_orientation(
        self,
        controller_body_q: np.ndarray,
        calibrated_controller_q: np.ndarray,
        calibrated_robot_q: np.ndarray,
    ) -> np.ndarray:
        mode = self.config.orientation_mode
        if mode == "keep_current":
            return calibrated_robot_q
        if mode == "controller_delta":
            delta = _quat_multiply(controller_body_q, _quat_inverse(calibrated_controller_q))
            scaled_delta = _quat_slerp(np.array([0.0, 0.0, 0.0, 1.0]), delta, self.config.rotation_scale)
            return _quat_multiply(calibrated_robot_q, scaled_delta)
        if mode == "controller_absolute":
            return _quat_slerp(calibrated_robot_q, controller_body_q, self.config.rotation_scale)
        return calibrated_robot_q


def _pose_quat(pose: PoseStamped) -> np.ndarray:
    return _quat_normalize(
        np.array(
            [
                pose.pose.orientation.x,
                pose.pose.orientation.y,
                pose.pose.orientation.z,
                pose.pose.orientation.w,
            ],
            dtype=np.float64,
        )
    )


def _assign_quat(pose: PoseStamped, quat: np.ndarray) -> None:
    quat = _quat_normalize(quat)
    pose.pose.orientation.x = float(quat[0])
    pose.pose.orientation.y = float(quat[1])
    pose.pose.orientation.z = float(quat[2])
    pose.pose.orientation.w = float(quat[3])


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def _safe_normalize(vector: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        return _safe_normalize(fallback, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    return vector / norm


def _quat_inverse(q: np.ndarray) -> np.ndarray:
    q = _quat_normalize(q)
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = _quat_normalize(a)
    bx, by, bz, bw = _quat_normalize(b)
    return _quat_normalize(
        np.array(
            [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ],
            dtype=np.float64,
        )
    )


def _quat_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    t = max(0.0, min(1.0, float(t)))
    a = _quat_normalize(a)
    b = _quat_normalize(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        return _quat_normalize(a + t * (b - a))
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    return _quat_normalize(
        (math.sin(theta_0 - theta) / sin_theta_0) * a
        + (math.sin(theta) / sin_theta_0) * b
    )
