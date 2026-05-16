"""Relative VR controller pose mapping helpers."""

import math
from typing import Sequence

import numpy as np
from geometry_msgs.msg import PoseStamped


def map_relative_pose(
    anchor_robot_pose: PoseStamped,
    anchor_vr_pose: PoseStamped,
    current_vr_pose: PoseStamped,
    base_frame: str,
    stamp,
    *,
    position_scale: float,
    position_scale_xyz: Sequence[float],
    axis_matrix: np.ndarray,
    orientation_axis_matrix: np.ndarray,
    orientation_rotvec_scale: Sequence[float],
    orientation_mapping_method: str,
    orientation_delta_frame: str,
    rotation_scale: float,
    invert_rotation: bool = False,
) -> PoseStamped:
    delta_vr = _position(current_vr_pose) - _position(anchor_vr_pose)
    scaled_delta = delta_vr * float(position_scale) * np.asarray(position_scale_xyz, dtype=np.float64)
    delta_robot = np.asarray(axis_matrix, dtype=np.float64).reshape(3, 3) @ scaled_delta
    target_position = _position(anchor_robot_pose) + delta_robot

    if orientation_delta_frame == "local":
        q_delta = _quat_multiply(_quat_inverse(_orientation(anchor_vr_pose)), _orientation(current_vr_pose))
    else:
        q_delta = _quat_multiply(_orientation(current_vr_pose), _quat_inverse(_orientation(anchor_vr_pose)))
    if invert_rotation:
        q_delta = _quat_inverse(q_delta)

    if orientation_mapping_method == "rotvec":
        q_delta = _map_quat_delta_with_rotvec(
            q_delta,
            orientation_axis_matrix,
            orientation_rotvec_scale,
            rotation_scale,
        )
    else:
        q_delta = _change_quat_basis(q_delta, orientation_axis_matrix)
        q_delta = _quat_slerp(np.array([0.0, 0.0, 0.0, 1.0]), q_delta, float(rotation_scale))
    if orientation_delta_frame == "local":
        target_orientation = _quat_multiply(_orientation(anchor_robot_pose), q_delta)
    else:
        target_orientation = _quat_multiply(q_delta, _orientation(anchor_robot_pose))

    target = PoseStamped()
    target.header.stamp = stamp
    target.header.frame_id = base_frame
    target.pose.position.x = float(target_position[0])
    target.pose.position.y = float(target_position[1])
    target.pose.position.z = float(target_position[2])
    target.pose.orientation.x = float(target_orientation[0])
    target.pose.orientation.y = float(target_orientation[1])
    target.pose.orientation.z = float(target_orientation[2])
    target.pose.orientation.w = float(target_orientation[3])
    return target


def _position(pose: PoseStamped) -> np.ndarray:
    return np.array(
        [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z],
        dtype=np.float64,
    )


def _orientation(pose: PoseStamped) -> np.ndarray:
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


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm <= 0.0:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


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


def _change_quat_basis(q: np.ndarray, basis_matrix: np.ndarray) -> np.ndarray:
    basis = np.asarray(basis_matrix, dtype=np.float64).reshape(3, 3)
    rot = _quat_to_matrix(q)
    mapped_rot = basis @ rot @ np.linalg.inv(basis)
    return _matrix_to_quat(mapped_rot)


def _map_quat_delta_with_rotvec(
    q: np.ndarray,
    axis_matrix: np.ndarray,
    rotvec_scale: Sequence[float],
    rotation_scale: float,
) -> np.ndarray:
    rotvec_vr = _quat_to_rotvec(q)
    mapped_rotvec = np.asarray(axis_matrix, dtype=np.float64).reshape(3, 3) @ rotvec_vr
    mapped_rotvec *= np.asarray(list(rotvec_scale), dtype=np.float64)
    return _rotvec_to_quat(mapped_rotvec * float(rotation_scale))


def _quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    q = _quat_normalize(q)
    if q[3] < 0.0:
        q = -q
    vector_norm = float(np.linalg.norm(q[:3]))
    if vector_norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(vector_norm, float(q[3]))
    return q[:3] / vector_norm * angle


def _rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    axis = np.asarray(rotvec, dtype=np.float64) / angle
    half_angle = 0.5 * angle
    return _quat_normalize(
        np.array(
            [
                axis[0] * math.sin(half_angle),
                axis[1] * math.sin(half_angle),
                axis[2] * math.sin(half_angle),
                math.cos(half_angle),
            ],
            dtype=np.float64,
        )
    )


def _quat_to_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = _quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _matrix_to_quat(rot: np.ndarray) -> np.ndarray:
    rot = np.asarray(rot, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        return _quat_normalize(
            np.array(
                [
                    (rot[2, 1] - rot[1, 2]) / s,
                    (rot[0, 2] - rot[2, 0]) / s,
                    (rot[1, 0] - rot[0, 1]) / s,
                    0.25 * s,
                ],
                dtype=np.float64,
            )
        )
    if rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        return _quat_normalize(
            np.array(
                [
                    0.25 * s,
                    (rot[0, 1] + rot[1, 0]) / s,
                    (rot[0, 2] + rot[2, 0]) / s,
                    (rot[2, 1] - rot[1, 2]) / s,
                ],
                dtype=np.float64,
            )
        )
    if rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        return _quat_normalize(
            np.array(
                [
                    (rot[0, 1] + rot[1, 0]) / s,
                    0.25 * s,
                    (rot[1, 2] + rot[2, 1]) / s,
                    (rot[0, 2] - rot[2, 0]) / s,
                ],
                dtype=np.float64,
            )
        )
    s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
    return _quat_normalize(
        np.array(
            [
                (rot[0, 2] + rot[2, 0]) / s,
                (rot[1, 2] + rot[2, 1]) / s,
                0.25 * s,
                (rot[1, 0] - rot[0, 1]) / s,
            ],
            dtype=np.float64,
        )
    )


def _quat_slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    t = max(0.0, min(1.0, t))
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
    scale_a = math.sin(theta_0 - theta) / sin_theta_0
    scale_b = math.sin(theta) / sin_theta_0
    return _quat_normalize(scale_a * a + scale_b * b)
