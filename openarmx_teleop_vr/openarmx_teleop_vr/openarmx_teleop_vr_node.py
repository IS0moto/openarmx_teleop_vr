#!/usr/bin/env python3
"""VR teleoperation node for OpenArm using MoveIt /compute_ik."""

import copy
import threading
from typing import Dict, List, Optional

import numpy as np
import rclpy
import tf2_ros
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from visualization_msgs.msg import Marker, MarkerArray

try:
    from .openarm_gripper_action import GripperActionClient
    from .openarm_moveit_ik_backend import MoveItIKBackend
    from .safety import all_finite, clamp_xyz, enforce_joint_limits, limit_joint_step, within_xyz
    from .vr_relative_mapper import map_relative_pose
    from .vr_body_anchor_mapper import BodyAnchorConfig, HmdAbsoluteTeleopMapper
    from .geometry_utils import (
        controller_axes,
        normalize_vr_pose,
        point_from_array,
        pose_position_array,
        pose_values,
    )
except ImportError:
    from openarm_gripper_action import GripperActionClient
    from openarm_moveit_ik_backend import MoveItIKBackend
    from safety import all_finite, clamp_xyz, enforce_joint_limits, limit_joint_step, within_xyz
    from vr_relative_mapper import map_relative_pose
    from vr_body_anchor_mapper import BodyAnchorConfig, HmdAbsoluteTeleopMapper
    from geometry_utils import (
        controller_axes,
        normalize_vr_pose,
        point_from_array,
        pose_position_array,
        pose_values,
    )

DEFAULT_PARAMETER_VALUES = {
    'teleop_mapping_mode': 'relative',
    'base_frame': 'openarm_body_link0',
    'left_ee_frame': 'openarm_left_hand',
    'right_ee_frame': 'openarm_right_hand',
    'left_moveit_group': 'left_arm',
    'right_moveit_group': 'right_arm',
    'ik_service_name': '/compute_ik',
    'ik_timeout_sec': 0.05,
    'enable_collision_aware_ik': True,

    'left_cmd_topic': '/left_joint_trajectory_controller/joint_trajectory',
    'right_cmd_topic': '/right_joint_trajectory_controller/joint_trajectory',
    'trajectory_time_from_start_sec': 0.1,

    'left_arm_joint_names': [f'openarm_left_joint{i}' for i in range(1, 8)],
    'right_arm_joint_names': [f'openarm_right_joint{i}' for i in range(1, 8)],

    'vr_head_topic': '/vr/head/pose',
    'vr_left_pose_topic': '/vr/left/pose_relative',
    'vr_right_pose_topic': '/vr/right/pose_relative',
    'vr_left_grip_topic': '/vr/left/grip',
    'vr_right_grip_topic': '/vr/right/grip',
    'vr_left_trigger_topic': '/vr/left/trigger',
    'vr_right_trigger_topic': '/vr/right/trigger',
    'absolute_button_a_topic': '/vr/right/button_a',
    'absolute_button_b_topic': '/vr/right/button_b',
    'absolute_button_x_topic': '/vr/left/button_x',
    'absolute_button_y_topic': '/vr/left/button_y',

    'hmd_absolute.require_grip': True,
    'hmd_absolute.recapture_on_grip_start': False,
    'hmd_absolute.require_home_pose_for_calibration': True,
    'hmd_absolute.home_calibration_tolerance_rad': 0.15,
    'hmd_absolute.left_pose_topic': '/vr/left/pose_absolute',
    'hmd_absolute.right_pose_topic': '/vr/right/pose_absolute',
    'hmd_absolute.robot_base_frame': 'openarm_body_link0',
    'hmd_absolute.left_ee_frame': 'openarm_left_hand',
    'hmd_absolute.right_ee_frame': 'openarm_right_hand',
    'hmd_absolute.use_head_yaw_only': True,
    'hmd_absolute.body_anchor_offset': [0.0, -0.18, 0.08],
    'hmd_absolute.position_mapping_mode': 'arm_vector',
    'hmd_absolute.use_calibrated_controller_origin': True,
    'hmd_absolute.left_shoulder_body_offset': [0.0, 0.18, 0.0],
    'hmd_absolute.right_shoulder_body_offset': [0.0, -0.18, 0.0],
    'hmd_absolute.left_robot_arm_reach_m': 0.55,
    'hmd_absolute.right_robot_arm_reach_m': 0.55,
    'hmd_absolute.use_controller_arm_length_ratio': True,
    'hmd_absolute.arm_length_ratio_limits': [0.65, 1.15],
    'hmd_absolute.left_hand_body_offset': [0.25, 0.25, -0.25],
    'hmd_absolute.right_hand_body_offset': [0.25, -0.25, -0.25],
    'hmd_absolute.position_scale_xyz': [1.0, 1.0, 0.9],
    'hmd_absolute.orientation_mode': 'controller_delta',
    'hmd_absolute.rotation_scale': 0.5,
    'hmd_absolute.body_frame_debug_topic': '/debug/hmd_absolute/body_frame',
    'hmd_absolute.left_target_debug_topic': '/debug/hmd_absolute/left_target_pose',
    'hmd_absolute.right_target_debug_topic': '/debug/hmd_absolute/right_target_pose',
    'hmd_absolute.left_controller_body_debug_topic': '/debug/hmd_absolute/left_controller_body_pose',
    'hmd_absolute.right_controller_body_debug_topic': '/debug/hmd_absolute/right_controller_body_pose',

    'moveit_ik.seed_policy': 'last_command',

    'grip_threshold': 0.5,
    'position_scale': 1.0,
    'position_scale_xyz': [1.0, 1.0, 1.0],
    'rotation_scale': 1.0,
    'left_axis_matrix': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    'right_axis_matrix': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    'left_orientation_axis_matrix': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
    'right_orientation_axis_matrix': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0],
    'orientation_mapping_method': 'rotvec',
    'orientation_delta_frame': 'local',
    'left_orientation_rotvec_scale': [-1.0, -1.0, 1.0],
    'right_orientation_rotvec_scale': [-1.0, -1.0, 1.0],
    'left_invert_rotation': False,
    'right_invert_rotation': False,
    'max_joint_step_rad': 0.05,
    'teleop_rate_hz': 20.0,
    'control_rate': 20.0,
    'enable_gripper': True,
    'left_gripper_action_name': '/left_gripper_controller/gripper_cmd',
    'right_gripper_action_name': '/right_gripper_controller/gripper_cmd',
    'gripper_open_position': 0.044,
    'gripper_closed_position': 0.0,
    'gripper_max_effort': 333.0,
    'gripper_command_rate_hz': 20.0,
    'gripper_command_position_tolerance': 0.001,

    'enable_input_safety': True,
    'max_vr_pose_age_sec': 0.25,
    'max_trigger_age_sec': 0.5,
    'max_joint_state_age_sec': 0.5,
    'max_vr_linear_velocity_mps': 5.0,
    'max_vr_linear_accel_mps2': 0.0,
    'enable_vr_debug_markers': True,
    'vr_left_debug_marker_topic': '/debug/vr/left_controller_axes',
    'vr_right_debug_marker_topic': '/debug/vr/right_controller_axes',
    'vr_debug_axis_length': 0.15,
    'vr_debug_axis_radius': 0.01,
    'vr_normalize_input_pose': True,
    'vr_input_position_matrix': [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    'vr_input_orientation_matrix': [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    'workspace_min_xyz': [-1.0, -1.0, -0.2],
    'workspace_max_xyz': [1.0, 1.0, 1.2],
    'workspace_violation_behavior': 'reject',
    'require_arm_controller_subscribers': True,
    'left_joint_lower_limits': [-3.490659, -3.316125, -1.570796, 0.0, -1.570796, -0.785398, -1.570796],
    'left_joint_upper_limits': [1.396263, 0.174533, 1.570796, 2.443461, 1.570796, 0.785398, 1.570796],
    'right_joint_lower_limits': [-1.396263, -0.174533, -1.570796, 0.0, -1.570796, -0.785398, -1.570796],
    'right_joint_upper_limits': [3.490659, 3.316125, 1.570796, 2.443461, 1.570796, 0.785398, 1.570796],
    'joint_limit_margin_rad': 0.10,
    'joint_limit_stop_margin_rad': 0.0,
    'joint_limit_min_step_scale': 0.1,
    'home_left_joint_positions': [0.0] * 7,
    'home_right_joint_positions': [0.0] * 7,
    'hands_up_left_joint_positions': [0.0] * 7,
    'hands_up_right_joint_positions': [0.0] * 7,
    'button_motion_tolerance_rad': 0.02,
}


class ArmState:
    def __init__(self):
        self.pose: Optional[PoseStamped] = None
        self.pose_received_time: Optional[float] = None
        self.absolute_pose: Optional[PoseStamped] = None
        self.absolute_pose_received_time: Optional[float] = None
        self.grip = 0.0
        self.trigger = 0.0
        self.trigger_received_time: Optional[float] = None
        self.anchor_active = False
        self.anchor_vr_pose: Optional[PoseStamped] = None
        self.anchor_robot_pose: Optional[PoseStamped] = None
        self.last_command: Optional[List[float]] = None
        self.prev_vr_position: Optional[np.ndarray] = None
        self.prev_vr_velocity: Optional[np.ndarray] = None
        self.prev_vr_time: Optional[float] = None
        self.input_fault_reason: Optional[str] = None


class OpenArmTeleopVRNode(Node):
    """Maps /vr/* controller motion to OpenArm JointTrajectory commands."""

    def __init__(self):
        super().__init__("openarmx_teleop_vr_node")

        self.cb_group = ReentrantCallbackGroup()
        self.state_lock = threading.Lock()
        self.control_lock = threading.Lock()

        self._declare_parameters()
        self._load_parameters()

        self.left = ArmState()
        self.right = ArmState()
        self.head_pose: Optional[PoseStamped] = None
        self.head_pose_received_time: Optional[float] = None
        self.joint_positions: Dict[str, float] = {}
        self.latest_joint_state: Optional[JointState] = None
        self.joint_state_received_time: Optional[float] = None
        self.pending_home = False
        self.pending_hands_up = False
        self.motion_goal: Optional[Dict[str, List[float]]] = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.hmd_absolute_mapper = HmdAbsoluteTeleopMapper(
            BodyAnchorConfig(
                base_frame=self.hmd_absolute_robot_base_frame,
                use_head_yaw_only=self.hmd_absolute_use_head_yaw_only,
                body_anchor_offset=tuple(self.hmd_absolute_body_anchor_offset),
                position_mapping_mode=self.hmd_absolute_position_mapping_mode,
                use_calibrated_controller_origin=self.hmd_absolute_use_calibrated_controller_origin,
                left_shoulder_body_offset=tuple(self.hmd_absolute_left_shoulder_body_offset),
                right_shoulder_body_offset=tuple(self.hmd_absolute_right_shoulder_body_offset),
                left_robot_arm_reach_m=self.hmd_absolute_left_robot_arm_reach_m,
                right_robot_arm_reach_m=self.hmd_absolute_right_robot_arm_reach_m,
                use_controller_arm_length_ratio=self.hmd_absolute_use_controller_arm_length_ratio,
                arm_length_ratio_limits=tuple(self.hmd_absolute_arm_length_ratio_limits),
                left_hand_body_offset=tuple(self.hmd_absolute_left_hand_body_offset),
                right_hand_body_offset=tuple(self.hmd_absolute_right_hand_body_offset),
                position_scale_xyz=tuple(self.hmd_absolute_position_scale_xyz),
                orientation_mode=self.hmd_absolute_orientation_mode,
                rotation_scale=self.hmd_absolute_rotation_scale,
                require_grip=self.hmd_absolute_require_grip,
            )
        )

        self.ik = MoveItIKBackend(
            self,
            self.left_moveit_group,
            self.right_moveit_group,
            self.left_ee_frame,
            self.right_ee_frame,
            self.left_arm_joint_names,
            self.right_arm_joint_names,
            ik_service_name=self.ik_service_name,
            ik_timeout_sec=self.ik_timeout_sec,
            avoid_collisions=self.enable_collision_aware_ik,
        )
        self.left_gripper = self._create_gripper_client(self.left_gripper_action_name)
        self.right_gripper = self._create_gripper_client(self.right_gripper_action_name)

        self._setup_ros_io()
        self.timer = self.create_timer(
            1.0 / self.teleop_rate_hz,
            self._control_loop,
            callback_group=self.cb_group,
        )
        self.get_logger().info(
            f"OpenArm MoveIt teleop ready: base={self.base_frame}, "
            f"left_group={self.left_moveit_group}, right_group={self.right_moveit_group}"
        )

    def _declare_parameters(self):
        for name, default_value in DEFAULT_PARAMETER_VALUES.items():
            self.declare_parameter(name, default_value)

    def _load_parameters(self):
        p = self.get_parameter

        def _value(name):
            return p(name).value

        def _assign(names, caster):
            for name in names:
                setattr(self, name, caster(_value(name)))

        _assign(
            [
                'teleop_mapping_mode',
                'base_frame',
                'left_ee_frame',
                'right_ee_frame',
                'left_moveit_group',
                'right_moveit_group',
                'ik_service_name',
                'orientation_mapping_method',
                'orientation_delta_frame',
                'left_gripper_action_name',
                'right_gripper_action_name',
                'vr_left_debug_marker_topic',
                'vr_right_debug_marker_topic',
                'workspace_violation_behavior',
                'hmd_absolute.robot_base_frame',
                'hmd_absolute.left_ee_frame',
                'hmd_absolute.right_ee_frame',
                'hmd_absolute.left_pose_topic',
                'hmd_absolute.right_pose_topic',
                'hmd_absolute.position_mapping_mode',
                'hmd_absolute.orientation_mode',
                'hmd_absolute.body_frame_debug_topic',
                'hmd_absolute.left_target_debug_topic',
                'hmd_absolute.right_target_debug_topic',
                'hmd_absolute.left_controller_body_debug_topic',
                'hmd_absolute.right_controller_body_debug_topic',
                'moveit_ik.seed_policy',
            ],
            lambda value: str(value),
        )

        _assign(
            [
                'ik_timeout_sec',
                'trajectory_time_from_start_sec',
                'grip_threshold',
                'position_scale',
                'rotation_scale',
                'max_joint_step_rad',
                'gripper_open_position',
                'gripper_closed_position',
                'gripper_max_effort',
                'gripper_command_rate_hz',
                'gripper_command_position_tolerance',
                'max_vr_pose_age_sec',
                'max_trigger_age_sec',
                'max_joint_state_age_sec',
                'max_vr_linear_velocity_mps',
                'max_vr_linear_accel_mps2',
                'vr_debug_axis_length',
                'vr_debug_axis_radius',
                'joint_limit_margin_rad',
                'joint_limit_stop_margin_rad',
                'joint_limit_min_step_scale',
                'button_motion_tolerance_rad',
                'hmd_absolute.rotation_scale',
                'hmd_absolute.home_calibration_tolerance_rad',
                'hmd_absolute.left_robot_arm_reach_m',
                'hmd_absolute.right_robot_arm_reach_m',
            ],
            float,
        )

        _assign(
            [
                'enable_collision_aware_ik',
                'left_invert_rotation',
                'right_invert_rotation',
                'enable_gripper',
                'enable_input_safety',
                'enable_vr_debug_markers',
                'vr_normalize_input_pose',
                'require_arm_controller_subscribers',
                'hmd_absolute.require_grip',
                'hmd_absolute.recapture_on_grip_start',
                'hmd_absolute.require_home_pose_for_calibration',
                'hmd_absolute.use_head_yaw_only',
                'hmd_absolute.use_calibrated_controller_origin',
                'hmd_absolute.use_controller_arm_length_ratio',
            ],
            bool,
        )

        self.left_arm_joint_names = list(_value('left_arm_joint_names'))
        self.right_arm_joint_names = list(_value('right_arm_joint_names'))
        self.position_scale_xyz = np.asarray(list(_value('position_scale_xyz')), dtype=np.float64)
        self.hmd_absolute_body_anchor_offset = self._vector3_parameter('hmd_absolute.body_anchor_offset')
        self.hmd_absolute_left_shoulder_body_offset = self._vector3_parameter(
            'hmd_absolute.left_shoulder_body_offset'
        )
        self.hmd_absolute_right_shoulder_body_offset = self._vector3_parameter(
            'hmd_absolute.right_shoulder_body_offset'
        )
        self.hmd_absolute_arm_length_ratio_limits = self._vector2_parameter(
            'hmd_absolute.arm_length_ratio_limits'
        )
        self.hmd_absolute_left_hand_body_offset = self._vector3_parameter('hmd_absolute.left_hand_body_offset')
        self.hmd_absolute_right_hand_body_offset = self._vector3_parameter('hmd_absolute.right_hand_body_offset')
        self.hmd_absolute_position_scale_xyz = self._vector3_parameter('hmd_absolute.position_scale_xyz')
        self.hmd_absolute_require_grip = bool(_value('hmd_absolute.require_grip'))
        self.hmd_absolute_recapture_on_grip_start = bool(_value('hmd_absolute.recapture_on_grip_start'))
        self.hmd_absolute_require_home_pose_for_calibration = bool(
            _value('hmd_absolute.require_home_pose_for_calibration')
        )
        self.hmd_absolute_home_calibration_tolerance_rad = float(
            _value('hmd_absolute.home_calibration_tolerance_rad')
        )
        self.hmd_absolute_robot_base_frame = str(_value('hmd_absolute.robot_base_frame') or self.base_frame)
        self.hmd_absolute_left_ee_frame = str(_value('hmd_absolute.left_ee_frame') or self.left_ee_frame)
        self.hmd_absolute_right_ee_frame = str(_value('hmd_absolute.right_ee_frame') or self.right_ee_frame)
        self.hmd_absolute_left_pose_topic = str(_value('hmd_absolute.left_pose_topic'))
        self.hmd_absolute_right_pose_topic = str(_value('hmd_absolute.right_pose_topic'))
        self.hmd_absolute_position_mapping_mode = str(_value('hmd_absolute.position_mapping_mode'))
        self.hmd_absolute_use_head_yaw_only = bool(_value('hmd_absolute.use_head_yaw_only'))
        self.hmd_absolute_use_calibrated_controller_origin = bool(
            _value('hmd_absolute.use_calibrated_controller_origin')
        )
        self.hmd_absolute_left_robot_arm_reach_m = float(_value('hmd_absolute.left_robot_arm_reach_m'))
        self.hmd_absolute_right_robot_arm_reach_m = float(_value('hmd_absolute.right_robot_arm_reach_m'))
        self.hmd_absolute_use_controller_arm_length_ratio = bool(
            _value('hmd_absolute.use_controller_arm_length_ratio')
        )
        self.hmd_absolute_orientation_mode = str(_value('hmd_absolute.orientation_mode'))
        self.hmd_absolute_rotation_scale = float(_value('hmd_absolute.rotation_scale'))
        self.hmd_absolute_body_frame_debug_topic = str(_value('hmd_absolute.body_frame_debug_topic'))
        self.hmd_absolute_left_target_debug_topic = str(_value('hmd_absolute.left_target_debug_topic'))
        self.hmd_absolute_right_target_debug_topic = str(_value('hmd_absolute.right_target_debug_topic'))
        self.hmd_absolute_left_controller_body_debug_topic = str(
            _value('hmd_absolute.left_controller_body_debug_topic')
        )
        self.hmd_absolute_right_controller_body_debug_topic = str(
            _value('hmd_absolute.right_controller_body_debug_topic')
        )
        self.moveit_ik_seed_policy = str(_value('moveit_ik.seed_policy'))

        self.left_axis_matrix = self._matrix_from_parameter('left_axis_matrix')
        self.right_axis_matrix = self._matrix_from_parameter('right_axis_matrix')
        self.left_orientation_axis_matrix = self._matrix_from_parameter('left_orientation_axis_matrix')
        self.right_orientation_axis_matrix = self._matrix_from_parameter('right_orientation_axis_matrix')
        self.left_orientation_rotvec_scale = self._vector3_parameter('left_orientation_rotvec_scale')
        self.right_orientation_rotvec_scale = self._vector3_parameter('right_orientation_rotvec_scale')
        self.vr_input_position_matrix = self._matrix_from_parameter('vr_input_position_matrix')
        self.vr_input_orientation_matrix = self._matrix_from_parameter('vr_input_orientation_matrix')
        self.workspace_min_xyz = self._vector3_parameter('workspace_min_xyz')
        self.workspace_max_xyz = self._vector3_parameter('workspace_max_xyz')

        self.left_joint_lower_limits = self._joint_list_parameter('left_joint_lower_limits')
        self.left_joint_upper_limits = self._joint_list_parameter('left_joint_upper_limits')
        self.right_joint_lower_limits = self._joint_list_parameter('right_joint_lower_limits')
        self.right_joint_upper_limits = self._joint_list_parameter('right_joint_upper_limits')

        self.home_left = self._joint_list_parameter('home_left_joint_positions')
        self.home_right = self._joint_list_parameter('home_right_joint_positions')
        self.hands_up_left = self._joint_list_parameter('hands_up_left_joint_positions')
        self.hands_up_right = self._joint_list_parameter('hands_up_right_joint_positions')

        self.teleop_rate_hz = float(_value('teleop_rate_hz') or _value('control_rate'))

    def _matrix_from_parameter(self, name: str) -> np.ndarray:
        values = np.asarray(list(self.get_parameter(name).value), dtype=np.float64)
        if values.size != 9:
            raise ValueError(f"{name} must contain 9 values")
        return values.reshape(3, 3)

    def _joint_list_parameter(self, name: str) -> List[float]:
        values = [float(v) for v in self.get_parameter(name).value]
        if len(values) != 7:
            raise ValueError(f"{name} must contain 7 joint positions")
        return values

    def _vector3_parameter(self, name: str) -> List[float]:
        values = [float(v) for v in self.get_parameter(name).value]
        if len(values) != 3:
            raise ValueError(f"{name} must contain 3 values")
        return values

    def _vector2_parameter(self, name: str) -> List[float]:
        values = [float(v) for v in self.get_parameter(name).value]
        if len(values) != 2:
            raise ValueError(f"{name} must contain 2 values")
        return values

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _validate_vr_pose_msg(self, msg: PoseStamped, arm: ArmState, now: float):
        valid, reason = self._validate_pose_values(msg)
        if not valid:
            return valid, reason
        if not self.enable_input_safety:
            return True, ""
        if arm.prev_vr_position is None or arm.prev_vr_time is None:
            return True, ""
        dt = now - arm.prev_vr_time
        if dt <= 1e-6:
            return True, ""
        position = pose_position_array(msg)
        velocity = (position - arm.prev_vr_position) / dt
        speed = float(np.linalg.norm(velocity))
        if self.max_vr_linear_velocity_mps > 0.0 and speed > self.max_vr_linear_velocity_mps:
            return False, f"VR linear speed {speed:.3f} m/s exceeds limit"
        if self.max_vr_linear_accel_mps2 > 0.0 and arm.prev_vr_velocity is not None:
            accel = float(np.linalg.norm((velocity - arm.prev_vr_velocity) / dt))
            if accel > self.max_vr_linear_accel_mps2:
                return False, f"VR linear accel {accel:.3f} m/s^2 exceeds limit"
        return True, ""

    def _validate_pose_values(self, msg: PoseStamped):
        if not self.enable_input_safety:
            return True, ""
        if not all_finite(pose_values(msg)):
            return False, "non-finite pose value"
        quat_norm = float(
            np.linalg.norm(
                [
                    msg.pose.orientation.x,
                    msg.pose.orientation.y,
                    msg.pose.orientation.z,
                    msg.pose.orientation.w,
                ]
            )
        )
        if quat_norm < 1e-6 or not np.isfinite(quat_norm):
            return False, "invalid quaternion norm"
        return True, ""

    def _create_gripper_client(self, action_name: str) -> Optional[GripperActionClient]:
        if not self.enable_gripper:
            return None
        return GripperActionClient(
            self,
            action_name,
            open_position=self.gripper_open_position,
            closed_position=self.gripper_closed_position,
            max_effort=self.gripper_max_effort,
            command_rate_hz=self.gripper_command_rate_hz,
            position_tolerance=self.gripper_command_position_tolerance,
        )

    def _setup_ros_io(self):
        p = self.get_parameter
        self.create_subscription(PoseStamped, p("vr_head_topic").value, self._head_callback, 10, callback_group=self.cb_group)
        self.create_subscription(PoseStamped, p("vr_left_pose_topic").value, self._left_pose_callback, 10, callback_group=self.cb_group)
        self.create_subscription(PoseStamped, p("vr_right_pose_topic").value, self._right_pose_callback, 10, callback_group=self.cb_group)
        self.create_subscription(
            PoseStamped,
            self.hmd_absolute_left_pose_topic,
            self._left_absolute_pose_callback,
            10,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            PoseStamped,
            self.hmd_absolute_right_pose_topic,
            self._right_absolute_pose_callback,
            10,
            callback_group=self.cb_group,
        )
        self.create_subscription(Float32, p("vr_left_grip_topic").value, self._left_grip_callback, 10, callback_group=self.cb_group)
        self.create_subscription(Float32, p("vr_right_grip_topic").value, self._right_grip_callback, 10, callback_group=self.cb_group)
        self.create_subscription(Float32, p("vr_left_trigger_topic").value, self._left_trigger_callback, 10, callback_group=self.cb_group)
        self.create_subscription(Float32, p("vr_right_trigger_topic").value, self._right_trigger_callback, 10, callback_group=self.cb_group)
        self.create_subscription(Bool, p("absolute_button_a_topic").value, self._button_a_callback, 10, callback_group=self.cb_group)
        self.create_subscription(Bool, p("absolute_button_b_topic").value, self._button_b_callback, 10, callback_group=self.cb_group)
        self.create_subscription(Bool, p("absolute_button_x_topic").value, self._button_x_callback, 10, callback_group=self.cb_group)
        self.create_subscription(Bool, p("absolute_button_y_topic").value, self._button_y_callback, 10, callback_group=self.cb_group)
        self.create_subscription(JointState, "/joint_states", self._joint_state_callback, 10, callback_group=self.cb_group)

        self.left_cmd_pub = self.create_publisher(JointTrajectory, p("left_cmd_topic").value, 10)
        self.right_cmd_pub = self.create_publisher(JointTrajectory, p("right_cmd_topic").value, 10)
        self.left_vr_debug_pub = None
        self.right_vr_debug_pub = None
        self.hmd_absolute_body_debug_pub = self.create_publisher(
            PoseStamped,
            self.hmd_absolute_body_frame_debug_topic,
            10,
        )
        self.hmd_absolute_left_target_debug_pub = self.create_publisher(
            PoseStamped,
            self.hmd_absolute_left_target_debug_topic,
            10,
        )
        self.hmd_absolute_right_target_debug_pub = self.create_publisher(
            PoseStamped,
            self.hmd_absolute_right_target_debug_topic,
            10,
        )
        self.hmd_absolute_left_controller_body_debug_pub = self.create_publisher(
            PoseStamped,
            self.hmd_absolute_left_controller_body_debug_topic,
            10,
        )
        self.hmd_absolute_right_controller_body_debug_pub = self.create_publisher(
            PoseStamped,
            self.hmd_absolute_right_controller_body_debug_topic,
            10,
        )
        if self.enable_vr_debug_markers:
            self.left_vr_debug_pub = self.create_publisher(MarkerArray, self.vr_left_debug_marker_topic, 10)
            self.right_vr_debug_pub = self.create_publisher(MarkerArray, self.vr_right_debug_marker_topic, 10)

    def _head_callback(self, msg: PoseStamped):
        now = self._now_sec()
        normalized_msg = msg
        if self.vr_normalize_input_pose:
            normalized_msg = normalize_vr_pose(
                msg,
                self.vr_input_position_matrix,
                self.vr_input_orientation_matrix,
            )
        valid, reason = self._validate_pose_values(normalized_msg)
        with self.state_lock:
            if not valid:
                self.head_pose = None
                self.head_pose_received_time = None
                self.get_logger().warn(f"head VR pose rejected: {reason}", throttle_duration_sec=1.0)
                return
            self.head_pose = normalized_msg
            self.head_pose_received_time = now

    def _left_pose_callback(self, msg: PoseStamped):
        self._pose_callback("left", msg)

    def _right_pose_callback(self, msg: PoseStamped):
        self._pose_callback("right", msg)

    def _left_absolute_pose_callback(self, msg: PoseStamped):
        self._absolute_pose_callback("left", msg)

    def _right_absolute_pose_callback(self, msg: PoseStamped):
        self._absolute_pose_callback("right", msg)

    def _pose_callback(self, side: str, msg: PoseStamped):
        now = self._now_sec()
        arm = self.left if side == "left" else self.right
        normalized_msg = msg
        if self.vr_normalize_input_pose:
            normalized_msg = normalize_vr_pose(
                msg,
                self.vr_input_position_matrix,
                self.vr_input_orientation_matrix,
            )
        valid, reason = self._validate_vr_pose_msg(normalized_msg, arm, now)
        if valid:
            self._publish_vr_debug_markers(side, normalized_msg)
        with self.state_lock:
            if not valid:
                arm.input_fault_reason = reason
                arm.anchor_active = False
                arm.anchor_vr_pose = None
                arm.anchor_robot_pose = None
                self.get_logger().warn(f"{side} VR pose rejected: {reason}", throttle_duration_sec=1.0)
                return
            position = pose_position_array(normalized_msg)
            if arm.prev_vr_time is not None:
                dt = max(now - arm.prev_vr_time, 1e-6)
                arm.prev_vr_velocity = (position - arm.prev_vr_position) / dt
            arm.prev_vr_position = position
            arm.prev_vr_time = now
            arm.pose = normalized_msg
            arm.pose_received_time = now
            arm.input_fault_reason = None

    def _absolute_pose_callback(self, side: str, msg: PoseStamped):
        now = self._now_sec()
        arm = self.left if side == "left" else self.right
        normalized_msg = msg
        if self.vr_normalize_input_pose:
            normalized_msg = normalize_vr_pose(
                msg,
                self.vr_input_position_matrix,
                self.vr_input_orientation_matrix,
            )
        valid, reason = self._validate_pose_values(normalized_msg)
        with self.state_lock:
            if not valid:
                arm.absolute_pose = None
                arm.absolute_pose_received_time = None
                arm.input_fault_reason = reason
                self.get_logger().warn(f"{side} absolute VR pose rejected: {reason}", throttle_duration_sec=1.0)
                return
            arm.absolute_pose = normalized_msg
            arm.absolute_pose_received_time = now

    def _publish_vr_debug_markers(self, side: str, pose: PoseStamped):
        publisher = self.left_vr_debug_pub if side == "left" else self.right_vr_debug_pub
        if publisher is None:
            return
        axes = controller_axes(pose)
        origin = np.array(
            [pose.pose.position.x, pose.pose.position.y, pose.pose.position.z],
            dtype=np.float64,
        )
        marker_array = MarkerArray()
        colors = {
            "x": (1.0, 0.0, 0.0, 1.0),
            "y": (0.0, 1.0, 0.0, 1.0),
            "z": (0.1, 0.35, 1.0, 1.0),
        }
        for marker_id, axis_name in enumerate(["x", "y", "z"]):
            marker = Marker()
            marker.header = pose.header
            marker.ns = f"vr_{side}_controller_axes"
            marker.id = marker_id
            marker.type = Marker.ARROW
            marker.action = Marker.ADD
            marker.scale.x = self.vr_debug_axis_radius
            marker.scale.y = self.vr_debug_axis_radius * 2.5
            marker.scale.z = self.vr_debug_axis_radius * 2.5
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = colors[axis_name]
            marker.points.append(point_from_array(origin))
            marker.points.append(point_from_array(origin + axes[axis_name] * self.vr_debug_axis_length))
            marker_array.markers.append(marker)

            label = Marker()
            label.header = pose.header
            label.ns = f"vr_{side}_controller_axis_labels"
            label.id = marker_id + 10
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position = point_from_array(origin + axes[axis_name] * (self.vr_debug_axis_length * 1.18))
            label.pose.orientation.w = 1.0
            label.scale.z = self.vr_debug_axis_length * 0.25
            label.color.r, label.color.g, label.color.b, label.color.a = colors[axis_name]
            label.text = axis_name.upper()
            marker_array.markers.append(label)
        publisher.publish(marker_array)

    def _left_grip_callback(self, msg: Float32):
        with self.state_lock:
            self.left.grip = self._clamp01(msg.data)

    def _right_grip_callback(self, msg: Float32):
        with self.state_lock:
            self.right.grip = self._clamp01(msg.data)

    def _left_trigger_callback(self, msg: Float32):
        with self.state_lock:
            self.left.trigger = self._clamp01(msg.data)
            self.left.trigger_received_time = self._now_sec()

    def _right_trigger_callback(self, msg: Float32):
        with self.state_lock:
            self.right.trigger = self._clamp01(msg.data)
            self.right.trigger_received_time = self._now_sec()

    def _button_a_callback(self, msg: Bool):
        if bool(msg.data):
            self._clear_anchors()
            if self.teleop_mapping_mode == "hmd_absolute":
                self._calibrate_hmd_absolute()
            else:
                self.get_logger().info("Button A: teleop anchors cleared")

    def _button_b_callback(self, msg: Bool):
        if bool(msg.data):
            self.pending_home = True

    def _button_x_callback(self, msg: Bool):
        if bool(msg.data):
            self._clear_anchors()
            self.get_logger().info("Button X: teleop anchors cleared")

    def _button_y_callback(self, msg: Bool):
        if bool(msg.data):
            self.pending_hands_up = True

    def _joint_state_callback(self, msg: JointState):
        with self.state_lock:
            self.latest_joint_state = msg
            self.joint_state_received_time = self._now_sec()
            for name, position in zip(msg.name, msg.position):
                self.joint_positions[name] = float(position)

    def _control_loop(self):
        if not self.control_lock.acquire(blocking=False):
            return
        try:
            snapshot = self._snapshot_state()
            self._run_grippers(snapshot)
            if snapshot["joint_state"] is None:
                self.get_logger().info("Waiting for /joint_states", throttle_duration_sec=2.0)
                return
            if not self._joint_state_is_fresh(snapshot):
                self._clear_anchors()
                return

            if self.pending_home:
                self.pending_home = False
                self.motion_goal = {"left": self.home_left, "right": self.home_right}
                self._clear_anchors()
                self.get_logger().info("Starting home joint motion")
            if self.pending_hands_up:
                self.pending_hands_up = False
                self.motion_goal = {"left": self.hands_up_left, "right": self.hands_up_right}
                self._clear_anchors()
                self.get_logger().info("Starting hands-up joint motion")

            if self.motion_goal is not None:
                if snapshot["left"].grip > self.grip_threshold or snapshot["right"].grip > self.grip_threshold:
                    self.motion_goal = None
                    self.get_logger().info("Button motion cancelled by grip input")
                else:
                    self._run_joint_motion(snapshot)
                    return

            if self.teleop_mapping_mode == "relative":
                self._run_arm_teleop("left", snapshot)
                self._run_arm_teleop("right", snapshot)
            elif self.teleop_mapping_mode == "hmd_absolute":
                self._run_hmd_absolute_teleop(snapshot)
            else:
                self.get_logger().error(
                    f"Unsupported teleop_mapping_mode '{self.teleop_mapping_mode}'",
                    throttle_duration_sec=2.0,
                )
        except Exception as exc:
            self.get_logger().error(f"Control loop error: {exc}")
        finally:
            self.control_lock.release()

    def _run_grippers(self, snapshot):
        now = self._now_sec()
        if self.left_gripper is not None:
            trigger = self._safe_trigger_value(snapshot["left"], now, "left")
            self.left_gripper.command_from_trigger(trigger)
        if self.right_gripper is not None:
            trigger = self._safe_trigger_value(snapshot["right"], now, "right")
            self.right_gripper.command_from_trigger(trigger)

    def _safe_trigger_value(self, arm: ArmState, now: float, side: str) -> float:
        if not self.enable_input_safety:
            return arm.trigger
        if arm.trigger_received_time is None:
            return 0.0
        age = now - arm.trigger_received_time
        if age > self.max_trigger_age_sec:
            self.get_logger().warn(
                f"{side} trigger input stale ({age:.3f}s); commanding gripper open",
                throttle_duration_sec=2.0,
            )
            return 0.0
        return arm.trigger

    def _joint_state_is_fresh(self, snapshot) -> bool:
        if not self.enable_input_safety:
            return True
        stamp = snapshot["joint_state_received_time"]
        if stamp is None:
            return False
        age = self._now_sec() - stamp
        if age > self.max_joint_state_age_sec:
            self.get_logger().warn(
                f"/joint_states stale ({age:.3f}s); stopping arm command updates",
                throttle_duration_sec=1.0,
            )
            return False
        return True

    def _snapshot_state(self):
        with self.state_lock:
            left = ArmState()
            left.__dict__.update(self.left.__dict__)
            right = ArmState()
            right.__dict__.update(self.right.__dict__)
            return {
                "left": left,
                "right": right,
                "head_pose": self.head_pose,
                "head_pose_received_time": self.head_pose_received_time,
                "joint_state": self.latest_joint_state,
                "joint_state_received_time": self.joint_state_received_time,
                "joint_positions": dict(self.joint_positions),
            }

    def _run_hmd_absolute_teleop(self, snapshot):
        head_pose = snapshot["head_pose"]
        if head_pose is None:
            self.get_logger().warn("hmd_absolute waiting for /vr/head/pose", throttle_duration_sec=1.0)
            self._clear_anchors()
            return
        if not self._head_pose_is_fresh(snapshot):
            self._clear_anchors()
            return
        left_controller_pose = snapshot["left"].absolute_pose
        right_controller_pose = snapshot["right"].absolute_pose
        if left_controller_pose is None or right_controller_pose is None:
            self.get_logger().warn(
                "hmd_absolute waiting for both absolute controller poses",
                throttle_duration_sec=1.0,
            )
            return
        if not self._absolute_pose_is_fresh("left", snapshot["left"]) or not self._absolute_pose_is_fresh("right", snapshot["right"]):
            self._clear_anchors()
            return
        if not self.hmd_absolute_mapper.is_calibrated:
            self.get_logger().warn(
                "hmd_absolute is not calibrated; press right A to calibrate",
                throttle_duration_sec=1.0,
            )
            return

        left_grip_pressed = snapshot["left"].grip > self.grip_threshold
        right_grip_pressed = snapshot["right"].grip > self.grip_threshold
        self._maybe_recapture_hmd_absolute_on_grip_start("left", snapshot, left_grip_pressed)
        self._maybe_recapture_hmd_absolute_on_grip_start("right", snapshot, right_grip_pressed)

        mapping = self.hmd_absolute_mapper.map(
            head_pose,
            left_controller_pose,
            right_controller_pose,
            left_grip_pressed,
            right_grip_pressed,
            self.get_clock().now().to_msg(),
        )
        if mapping is None:
            return
        self._publish_hmd_absolute_debug(mapping)
        self._run_hmd_absolute_arm("left", mapping.left_target, snapshot, left_grip_pressed)
        self._run_hmd_absolute_arm("right", mapping.right_target, snapshot, right_grip_pressed)

    def _run_hmd_absolute_arm(self, side: str, target_pose: Optional[PoseStamped], snapshot, grip_pressed: bool):
        live_arm = self.left if side == "left" else self.right
        if not grip_pressed:
            if live_arm.anchor_active:
                self._clear_arm_anchor(live_arm)
                self.get_logger().info(f"{side} grip released; hmd_absolute command updates stopped")
            return
        if target_pose is None:
            return
        target_pose = self._apply_workspace_limit(side, target_pose)
        if target_pose is None:
            self._clear_arm_anchor(live_arm)
            return

        if side == "left":
            joint_names = self.left_arm_joint_names
            publisher = self.left_cmd_pub
            ik_solution = self.ik.solve_left(
                target_pose,
                self._ik_seed_joint_state(side, snapshot["joint_state"], snapshot["joint_positions"]),
            )
        else:
            joint_names = self.right_arm_joint_names
            publisher = self.right_cmd_pub
            ik_solution = self.ik.solve_right(
                target_pose,
                self._ik_seed_joint_state(side, snapshot["joint_state"], snapshot["joint_positions"]),
            )

        if ik_solution is None:
            self.get_logger().warn(f"{side} IK failed; holding previous command", throttle_duration_sec=1.0)
            return
        reference = live_arm.last_command or self._current_arm_positions(joint_names, snapshot["joint_positions"])
        if reference is None:
            self.get_logger().warn(f"{side} current arm joint positions are incomplete", throttle_duration_sec=1.0)
            return
        command = self._apply_joint_safety(side, ik_solution, reference)
        if command is None:
            self._clear_arm_anchor(live_arm)
            return
        if not self._publisher_has_controller(side, publisher):
            self._clear_arm_anchor(live_arm)
            return
        self._publish_arm_command(side, publisher, joint_names, command)
        live_arm.last_command = command

    def _maybe_recapture_hmd_absolute_on_grip_start(self, side: str, snapshot, grip_pressed: bool):
        live_arm = self.left if side == "left" else self.right
        if not grip_pressed:
            return
        if live_arm.anchor_active:
            return
        if not self.hmd_absolute_recapture_on_grip_start:
            live_arm.anchor_active = True
            return
        robot_pose = self._lookup_ee_pose(side, base_frame=self.hmd_absolute_robot_base_frame)
        controller_pose = snapshot[side].absolute_pose
        head_pose = snapshot["head_pose"]
        if robot_pose is None or controller_pose is None or head_pose is None:
            return
        if self.hmd_absolute_mapper.recapture_side(side, head_pose, controller_pose, robot_pose):
            live_arm.anchor_active = True
            self.get_logger().info(f"{side} hmd_absolute local anchor recaptured")

    def _publish_hmd_absolute_debug(self, mapping):
        self.hmd_absolute_body_debug_pub.publish(mapping.body_frame_pose)
        self.hmd_absolute_left_controller_body_debug_pub.publish(mapping.left_controller_body_pose)
        self.hmd_absolute_right_controller_body_debug_pub.publish(mapping.right_controller_body_pose)
        if mapping.left_target is not None:
            self.hmd_absolute_left_target_debug_pub.publish(mapping.left_target)
        if mapping.right_target is not None:
            self.hmd_absolute_right_target_debug_pub.publish(mapping.right_target)

    def _calibrate_hmd_absolute(self):
        snapshot = self._snapshot_state()
        if snapshot["head_pose"] is None or snapshot["left"].absolute_pose is None or snapshot["right"].absolute_pose is None:
            self.get_logger().warn(
                "Cannot calibrate hmd_absolute: head and both absolute controller poses are required",
                throttle_duration_sec=1.0,
            )
            return
        if not self._hmd_absolute_home_pose_ready(snapshot):
            return
        left_robot_pose = self._lookup_ee_pose("left", base_frame=self.hmd_absolute_robot_base_frame)
        right_robot_pose = self._lookup_ee_pose("right", base_frame=self.hmd_absolute_robot_base_frame)
        if left_robot_pose is None or right_robot_pose is None:
            self.get_logger().warn("Cannot calibrate hmd_absolute: current EE TF is unavailable")
            return
        self.hmd_absolute_mapper.calibrate(
            snapshot["head_pose"],
            snapshot["left"].absolute_pose,
            snapshot["right"].absolute_pose,
            left_robot_pose,
            right_robot_pose,
        )
        with self.state_lock:
            self._clear_arm_anchor(self.left)
            self._clear_arm_anchor(self.right)
        self.get_logger().info("HMD absolute calibration captured")
        self._log_hmd_absolute_calibration_summary(snapshot)

    def _hmd_absolute_home_pose_ready(self, snapshot) -> bool:
        if not self.hmd_absolute_require_home_pose_for_calibration:
            return True
        left_current = self._current_arm_positions(self.left_arm_joint_names, snapshot["joint_positions"])
        right_current = self._current_arm_positions(self.right_arm_joint_names, snapshot["joint_positions"])
        if left_current is None or right_current is None:
            self.get_logger().warn(
                "Cannot calibrate hmd_absolute: joint state is incomplete, so home posture cannot be checked"
            )
            return False
        left_err = float(np.max(np.abs(np.asarray(left_current) - np.asarray(self.home_left))))
        right_err = float(np.max(np.abs(np.asarray(right_current) - np.asarray(self.home_right))))
        tolerance = self.hmd_absolute_home_calibration_tolerance_rad
        if left_err > tolerance or right_err > tolerance:
            self.get_logger().warn(
                "Cannot calibrate hmd_absolute: move robot to home posture first "
                f"(max error left={left_err:.3f} rad, right={right_err:.3f} rad, tolerance={tolerance:.3f} rad)"
            )
            return False
        return True

    def _log_hmd_absolute_calibration_summary(self, snapshot):
        calibration = self.hmd_absolute_mapper.calibration
        if calibration is None:
            return
        body_offset = np.asarray(self.hmd_absolute_body_anchor_offset, dtype=np.float64)
        left_hmd_to_controller = calibration.left_controller_body.position + body_offset
        right_hmd_to_controller = calibration.right_controller_body.position + body_offset
        left_shoulder_to_controller = (
            calibration.left_controller_body.position
            - np.asarray(self.hmd_absolute_left_shoulder_body_offset, dtype=np.float64)
        )
        right_shoulder_to_controller = (
            calibration.right_controller_body.position
            - np.asarray(self.hmd_absolute_right_shoulder_body_offset, dtype=np.float64)
        )
        left_len = float(np.linalg.norm(left_hmd_to_controller))
        right_len = float(np.linalg.norm(right_hmd_to_controller))
        left_arm_len = float(np.linalg.norm(left_shoulder_to_controller))
        right_arm_len = float(np.linalg.norm(right_shoulder_to_controller))
        head_pose = snapshot["head_pose"]
        body_rot = calibration.body_frame_world.rotation
        yaw = float(np.arctan2(body_rot[1, 0], body_rot[0, 0]))
        self.get_logger().info(
            "HMD absolute home calibration: "
            f"position_mapping_mode={self.hmd_absolute_position_mapping_mode}, "
            f"head_yaw={yaw:.3f} rad, "
            f"left_hmd_to_controller=({left_hmd_to_controller[0]:.3f}, "
            f"{left_hmd_to_controller[1]:.3f}, {left_hmd_to_controller[2]:.3f}) m "
            f"|len|={left_len:.3f} m, "
            f"right_hmd_to_controller=({right_hmd_to_controller[0]:.3f}, "
            f"{right_hmd_to_controller[1]:.3f}, {right_hmd_to_controller[2]:.3f}) m "
            f"|len|={right_len:.3f} m, "
            f"left_shoulder_to_controller_len={left_arm_len:.3f} m, "
            f"right_shoulder_to_controller_len={right_arm_len:.3f} m, "
            f"head_frame={head_pose.header.frame_id}"
        )

    def _head_pose_is_fresh(self, snapshot) -> bool:
        if not self.enable_input_safety:
            return True
        stamp = snapshot["head_pose_received_time"]
        if stamp is None:
            return False
        age = self._now_sec() - stamp
        if age > self.max_vr_pose_age_sec:
            self.get_logger().warn(
                f"head VR pose stale ({age:.3f}s); stopping hmd_absolute command updates",
                throttle_duration_sec=1.0,
            )
            return False
        return True

    def _absolute_pose_is_fresh(self, side: str, arm: ArmState) -> bool:
        if not self.enable_input_safety:
            return True
        if arm.absolute_pose_received_time is None:
            return False
        age = self._now_sec() - arm.absolute_pose_received_time
        if age > self.max_vr_pose_age_sec:
            self.get_logger().warn(
                f"{side} absolute VR pose stale ({age:.3f}s); stopping hmd_absolute command updates",
                throttle_duration_sec=1.0,
            )
            return False
        return True

    def _run_arm_teleop(self, side: str, snapshot):
        arm = snapshot[side]
        live_arm = self.left if side == "left" else self.right
        if arm.input_fault_reason:
            self.get_logger().warn(
                f"{side} teleop stopped because input is invalid: {arm.input_fault_reason}",
                throttle_duration_sec=1.0,
            )
            self._clear_arm_anchor(live_arm)
            return
        if arm.grip <= self.grip_threshold:
            if live_arm.anchor_active:
                self._clear_arm_anchor(live_arm)
                self.get_logger().info(f"{side} grip released; command updates stopped")
            return

        if arm.pose is None:
            self.get_logger().warn(f"{side} grip is active but VR pose has not arrived", throttle_duration_sec=1.0)
            return
        if not self._arm_pose_is_fresh(side, arm):
            self._clear_arm_anchor(live_arm)
            return

        if not live_arm.anchor_active:
            robot_pose = self._lookup_ee_pose(side)
            if robot_pose is None:
                return
            with self.state_lock:
                live_arm.anchor_active = True
                live_arm.anchor_vr_pose = arm.pose
                live_arm.anchor_robot_pose = robot_pose
            self.get_logger().info(f"{side} teleop anchor captured")

        anchor_vr_pose = live_arm.anchor_vr_pose
        anchor_robot_pose = live_arm.anchor_robot_pose
        if anchor_vr_pose is None or anchor_robot_pose is None:
            return

        target_pose = map_relative_pose(
            anchor_robot_pose,
            anchor_vr_pose,
            arm.pose,
            self.base_frame,
            self.get_clock().now().to_msg(),
            position_scale=self.position_scale,
            position_scale_xyz=self.position_scale_xyz,
            axis_matrix=self.left_axis_matrix if side == "left" else self.right_axis_matrix,
            orientation_axis_matrix=(
                self.left_orientation_axis_matrix if side == "left" else self.right_orientation_axis_matrix
            ),
            orientation_rotvec_scale=(
                self.left_orientation_rotvec_scale if side == "left" else self.right_orientation_rotvec_scale
            ),
            orientation_mapping_method=self.orientation_mapping_method,
            orientation_delta_frame=self.orientation_delta_frame,
            rotation_scale=self.rotation_scale,
            invert_rotation=self.left_invert_rotation if side == "left" else self.right_invert_rotation,
        )
        target_pose = self._apply_workspace_limit(side, target_pose)
        if target_pose is None:
            self._clear_arm_anchor(live_arm)
            return

        if side == "left":
            ik_solution = self.ik.solve_left(
                target_pose,
                self._ik_seed_joint_state(side, snapshot["joint_state"], snapshot["joint_positions"]),
            )
            joint_names = self.left_arm_joint_names
            publisher = self.left_cmd_pub
        else:
            ik_solution = self.ik.solve_right(
                target_pose,
                self._ik_seed_joint_state(side, snapshot["joint_state"], snapshot["joint_positions"]),
            )
            joint_names = self.right_arm_joint_names
            publisher = self.right_cmd_pub

        if ik_solution is None:
            self.get_logger().warn(f"{side} IK failed; skipping command", throttle_duration_sec=1.0)
            return

        reference = live_arm.last_command or self._current_arm_positions(joint_names, snapshot["joint_positions"])
        if reference is None:
            self.get_logger().warn(f"{side} current arm joint positions are incomplete", throttle_duration_sec=1.0)
            return

        command = self._apply_joint_safety(side, ik_solution, reference)
        if command is None:
            self._clear_arm_anchor(live_arm)
            return
        if not self._publisher_has_controller(side, publisher):
            self._clear_arm_anchor(live_arm)
            return
        self._publish_arm_command(side, publisher, joint_names, command)
        live_arm.last_command = command

    def _arm_pose_is_fresh(self, side: str, arm: ArmState) -> bool:
        if not self.enable_input_safety:
            return True
        if arm.pose_received_time is None:
            return False
        age = self._now_sec() - arm.pose_received_time
        if age > self.max_vr_pose_age_sec:
            self.get_logger().warn(
                f"{side} VR pose stale ({age:.3f}s); stopping arm command updates",
                throttle_duration_sec=1.0,
            )
            return False
        return True

    def _apply_workspace_limit(self, side: str, target_pose: PoseStamped) -> Optional[PoseStamped]:
        xyz = [
            target_pose.pose.position.x,
            target_pose.pose.position.y,
            target_pose.pose.position.z,
        ]
        if not all_finite(xyz):
            self.get_logger().warn(f"{side} target pose contains non-finite position", throttle_duration_sec=1.0)
            return None
        if within_xyz(xyz, self.workspace_min_xyz, self.workspace_max_xyz):
            return target_pose
        if self.workspace_violation_behavior == "clamp":
            clamped, _changed = clamp_xyz(xyz, self.workspace_min_xyz, self.workspace_max_xyz)
            target_pose.pose.position.x = clamped[0]
            target_pose.pose.position.y = clamped[1]
            target_pose.pose.position.z = clamped[2]
            self.get_logger().warn(f"{side} target pose clamped to workspace", throttle_duration_sec=1.0)
            return target_pose
        self.get_logger().warn(f"{side} target pose outside workspace; command skipped", throttle_duration_sec=1.0)
        return None

    def _apply_joint_safety(self, side: str, target, reference) -> Optional[List[float]]:
        lower = self.left_joint_lower_limits if side == "left" else self.right_joint_lower_limits
        upper = self.left_joint_upper_limits if side == "left" else self.right_joint_upper_limits
        command, ok, reason = enforce_joint_limits(
            target,
            reference,
            lower,
            upper,
            margin_rad=self.joint_limit_margin_rad,
            stop_margin_rad=self.joint_limit_stop_margin_rad,
            base_max_step_rad=self.max_joint_step_rad,
            min_scale=self.joint_limit_min_step_scale,
        )
        if not ok:
            self.get_logger().warn(f"{side} joint command rejected: {reason}", throttle_duration_sec=1.0)
            return None
        if reason:
            self.get_logger().warn(f"{side} {reason}", throttle_duration_sec=1.0)
        return command

    def _publisher_has_controller(self, side: str, publisher) -> bool:
        if not self.require_arm_controller_subscribers:
            return True
        if publisher.get_subscription_count() > 0:
            return True
        self.get_logger().warn(
            f"{side} arm command publisher has no subscribers; stopping command updates",
            throttle_duration_sec=1.0,
        )
        return False

    def _run_joint_motion(self, snapshot):
        all_reached = True
        for side, target in self.motion_goal.items():
            joint_names = self.left_arm_joint_names if side == "left" else self.right_arm_joint_names
            live_arm = self.left if side == "left" else self.right
            publisher = self.left_cmd_pub if side == "left" else self.right_cmd_pub
            reference = live_arm.last_command or self._current_arm_positions(joint_names, snapshot["joint_positions"])
            if reference is None:
                all_reached = False
                continue
            command = self._apply_joint_safety(side, target, reference)
            if command is None or not self._publisher_has_controller(side, publisher):
                all_reached = False
                continue
            self._publish_arm_command(side, publisher, joint_names, command)
            live_arm.last_command = command
            all_reached = all_reached and np.allclose(command, target, atol=self.button_motion_tolerance_rad)
        if all_reached:
            self.motion_goal = None
            self.get_logger().info("Button joint motion completed")

    def _lookup_ee_pose(self, side: str, *, base_frame: Optional[str] = None) -> Optional[PoseStamped]:
        use_hmd_frames = base_frame is not None
        base_frame = base_frame or self.base_frame
        if use_hmd_frames:
            ee_frame = self.hmd_absolute_left_ee_frame if side == "left" else self.hmd_absolute_right_ee_frame
        else:
            ee_frame = self.left_ee_frame if side == "left" else self.right_ee_frame
        try:
            transform = self.tf_buffer.lookup_transform(
                base_frame,
                ee_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.05),
            )
        except Exception as exc:
            self.get_logger().warn(
                f"Cannot get TF {base_frame} -> {ee_frame}: {exc}",
                throttle_duration_sec=1.0,
            )
            return None
        return self._pose_from_transform(transform)

    def _pose_from_transform(self, transform: TransformStamped) -> PoseStamped:
        pose = PoseStamped()
        pose.header.stamp = transform.header.stamp
        pose.header.frame_id = transform.header.frame_id
        pose.pose.position.x = transform.transform.translation.x
        pose.pose.position.y = transform.transform.translation.y
        pose.pose.position.z = transform.transform.translation.z
        pose.pose.orientation = transform.transform.rotation
        return pose

    def _current_arm_positions(self, joint_names: List[str], joint_positions: Dict[str, float]) -> Optional[List[float]]:
        values = []
        for name in joint_names:
            if name not in joint_positions:
                return None
            values.append(float(joint_positions[name]))
        return values

    def _ik_seed_joint_state(self, side: str, joint_state: JointState, joint_positions: Dict[str, float]) -> JointState:
        if self.moveit_ik_seed_policy == "current_joint_state":
            return joint_state
        seed = copy.deepcopy(joint_state)
        joint_names = self.left_arm_joint_names if side == "left" else self.right_arm_joint_names
        live_arm = self.left if side == "left" else self.right
        if self.moveit_ik_seed_policy == "home":
            seed_values = self.home_left if side == "left" else self.home_right
        elif self.moveit_ik_seed_policy == "last_command" and live_arm.last_command is not None:
            seed_values = live_arm.last_command
        else:
            current = self._current_arm_positions(joint_names, joint_positions)
            if current is None:
                return joint_state
            seed_values = current
        positions = list(seed.position)
        index_by_name = {name: index for index, name in enumerate(seed.name)}
        for name, value in zip(joint_names, seed_values):
            index = index_by_name.get(name)
            if index is not None and index < len(positions):
                positions[index] = float(value)
        seed.position = positions
        return seed

    def _publish_arm_command(self, side: str, publisher, joint_names: List[str], positions: List[float]):
        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = list(joint_names)

        point = JointTrajectoryPoint()
        point.positions = [float(value) for value in positions]
        point.time_from_start = self._duration_msg(self.trajectory_time_from_start_sec)
        msg.points.append(point)

        publisher.publish(msg)
        self.get_logger().debug(
            f"Published {side} JointTrajectory with {len(msg.joint_names)} arm joints",
            throttle_duration_sec=1.0,
        )

    def _duration_msg(self, seconds_float: float):
        seconds = max(0.0, float(seconds_float))
        sec = int(seconds)
        nanosec = int((seconds - sec) * 1_000_000_000)
        duration = Duration(seconds=0.0).to_msg()
        duration.sec = sec
        duration.nanosec = nanosec
        return duration

    def _clear_anchors(self):
        with self.state_lock:
            for arm in (self.left, self.right):
                self._clear_arm_anchor(arm)

    def _clear_arm_anchor(self, arm: ArmState):
        arm.anchor_active = False
        arm.anchor_vr_pose = None
        arm.anchor_robot_pose = None

    @staticmethod
    def _clamp01(value: float) -> float:
        return max(0.0, min(1.0, float(value)))


def main(args=None):
    rclpy.init(args=args)
    node = OpenArmTeleopVRNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.remove_node(node)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
