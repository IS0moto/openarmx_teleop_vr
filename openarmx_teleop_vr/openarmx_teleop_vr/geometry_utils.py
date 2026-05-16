import numpy as np
from geometry_msgs.msg import Point, PoseStamped


def pose_position_array(pose: PoseStamped) -> np.ndarray:
    return np.array(
        [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z],
        dtype=np.float64,
    )


def pose_values(pose: PoseStamped) -> list[float]:
    return [
        pose.pose.position.x,
        pose.pose.position.y,
        pose.pose.position.z,
        pose.pose.orientation.x,
        pose.pose.orientation.y,
        pose.pose.orientation.z,
        pose.pose.orientation.w,
    ]


def point_from_array(values) -> Point:
    point = Point()
    point.x = float(values[0])
    point.y = float(values[1])
    point.z = float(values[2])
    return point


def controller_axes(pose: PoseStamped) -> dict[str, np.ndarray]:
    q = np.array(
        [
            pose.pose.orientation.x,
            pose.pose.orientation.y,
            pose.pose.orientation.z,
            pose.pose.orientation.w,
        ],
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        rot = np.eye(3)
    else:
        x, y, z, w = q / norm
        rot = np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
    return {
        'x': rot[:, 0],
        'y': rot[:, 1],
        'z': rot[:, 2],
    }


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3)
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_quat(rot: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rot))
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        quat = np.array(
            [
                (rot[2, 1] - rot[1, 2]) / scale,
                (rot[0, 2] - rot[2, 0]) / scale,
                (rot[1, 0] - rot[0, 1]) / scale,
                0.25 * scale,
            ],
            dtype=np.float64,
        )
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        scale = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        quat = np.array(
            [
                0.25 * scale,
                (rot[0, 1] + rot[1, 0]) / scale,
                (rot[0, 2] + rot[2, 0]) / scale,
                (rot[2, 1] - rot[1, 2]) / scale,
            ],
            dtype=np.float64,
        )
    elif rot[1, 1] > rot[2, 2]:
        scale = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        quat = np.array(
            [
                (rot[0, 1] + rot[1, 0]) / scale,
                0.25 * scale,
                (rot[1, 2] + rot[2, 1]) / scale,
                (rot[0, 2] - rot[2, 0]) / scale,
            ],
            dtype=np.float64,
        )
    else:
        scale = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        quat = np.array(
            [
                (rot[0, 2] + rot[2, 0]) / scale,
                (rot[1, 2] + rot[2, 1]) / scale,
                0.25 * scale,
                (rot[1, 0] - rot[0, 1]) / scale,
            ],
            dtype=np.float64,
        )
    norm = float(np.linalg.norm(quat))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return quat / norm


def change_quat_basis(q: np.ndarray, basis_matrix: np.ndarray) -> np.ndarray:
    basis = np.asarray(basis_matrix, dtype=np.float64).reshape(3, 3)
    rot = quat_to_matrix(q)
    mapped_rot = basis @ rot @ np.linalg.inv(basis)
    return matrix_to_quat(mapped_rot)


def normalize_vr_pose(pose: PoseStamped, position_matrix: np.ndarray, orientation_matrix: np.ndarray) -> PoseStamped:
    normalized = PoseStamped()
    normalized.header = pose.header
    position = position_matrix @ pose_position_array(pose)
    orientation = change_quat_basis(
        np.array(
            [
                pose.pose.orientation.x,
                pose.pose.orientation.y,
                pose.pose.orientation.z,
                pose.pose.orientation.w,
            ],
            dtype=np.float64,
        ),
        orientation_matrix,
    )
    normalized.pose.position.x = float(position[0])
    normalized.pose.position.y = float(position[1])
    normalized.pose.position.z = float(position[2])
    normalized.pose.orientation.x = float(orientation[0])
    normalized.pose.orientation.y = float(orientation[1])
    normalized.pose.orientation.z = float(orientation[2])
    normalized.pose.orientation.w = float(orientation[3])
    return normalized
