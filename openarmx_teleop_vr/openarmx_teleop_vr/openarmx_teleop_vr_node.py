#!/usr/bin/env python3
"""ROS2 adapter layer for the OpenArmX Pinocchio teleop core."""

import ast
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
try:
    from .openarm_teleop_core import (
        AbsoluteTeleopInputFrame,
        OpenArmIKCore as PinocchioTeleopCore,
        PoseInput,
        RelativeTeleopInputFrame,
        TeleopConfig,
    )
except ImportError:
    from openarm_teleop_core import (
        AbsoluteTeleopInputFrame,
        OpenArmIKCore as PinocchioTeleopCore,
        PoseInput,
        RelativeTeleopInputFrame,
        TeleopConfig,
    )
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float32, Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class OpenArmTeleopVRNode(Node):
    """ROS node that wraps the closed teleop core."""

    def __init__(self):
        super().__init__("openarmx_teleop_vr_node")

        self.cb_group = ReentrantCallbackGroup()
        self._declare_parameters()

        import os
        urdf_path = self.get_parameter("urdf_path").value
        if not urdf_path or not os.path.exists(urdf_path):
            # Fallback to known paths
            fallback_paths = [
                "/home/d2301/openarm_isolate_teleop/openarm_wifi_bimanual_teleop/urdf/openarm_right.urdf",
                "/home/d2301/openarm-ws/src/openarm_description/urdf/robot/v10.urdf"
            ]
            for p in fallback_paths:
                if os.path.exists(p):
                    urdf_path = p
                    break
            
            if not urdf_path or not os.path.exists(str(urdf_path)):
                self.get_logger().warn("URDF path not provided and fallbacks not found. Using empty path.")
                urdf_path = ""

        self.control_rate = float(self.get_parameter("control_rate").value)
        self.grip_threshold = float(self.get_parameter("grip_threshold").value)
        
        self.pose_mutex = threading.Lock()
        self.control_lock = threading.Lock()
        self.button_lock = threading.Lock()

        self.joint_positions = {}
        self.joint_states_received = False

        self.current_mode = None
        self.relative_is_full_speed = False
        self.absolute_is_full_speed = False
        self._init_pose_state()
        self._init_button_state()

        urdf_r = self.get_parameter("urdf_path_r").value
        urdf_l = self.get_parameter("urdf_path_l").value
        if not urdf_r or not os.path.exists(urdf_r):
             urdf_r = "/home/d2301/openarm_isolate_teleop/openarm_wifi_bimanual_teleop/urdf/openarm_right.urdf"
        if not urdf_l or not os.path.exists(urdf_l):
             urdf_l = "/home/d2301/openarm_isolate_teleop/openarm_wifi_bimanual_teleop/urdf/openarm_left.urdf"

        self.core = PinocchioTeleopCore(urdf_r, urdf_l)
        
        # Initialize step limits based on model size and mapping
        nq = self.core.model_l.nq
        self.max_step_rad_per_joint = np.full(nq, 1.0, dtype=np.float64) # Default large
        self.fast_max_step_rad_per_joint = np.full(nq, 1.0, dtype=np.float64)
        self.step_limit_enable_threshold_rad_per_joint = np.full(nq, 0.0, dtype=np.float64)

        # Re-read parameters for step limits
        p = self.get_parameter
        base_max_step_rad = np.array([np.deg2rad(p(f"max_step_deg_joint{i}").value) for i in range(1, 8)])
        base_fast_max_step_rad = np.array([np.deg2rad(p(f"fast_max_step_deg_joint{i}").value) for i in range(1, 8)])
        base_threshold_rad = np.array([np.deg2rad(p(f"step_limit_enable_threshold_deg_joint{i}").value) for i in range(1, 8)])

        for i, idx in enumerate(self.core.q_idx_l):
            if i < len(base_max_step_rad):
                self.max_step_rad_per_joint[idx] = base_max_step_rad[i]
                self.fast_max_step_rad_per_joint[idx] = base_fast_max_step_rad[i]
                self.step_limit_enable_threshold_rad_per_joint[idx] = base_threshold_rad[i]
        
        for i, idx in enumerate(self.core.q_idx_r):
            if i < len(base_max_step_rad):
                self.max_step_rad_per_joint[idx] = base_max_step_rad[i]
                self.fast_max_step_rad_per_joint[idx] = base_fast_max_step_rad[i]
                self.step_limit_enable_threshold_rad_per_joint[idx] = base_threshold_rad[i]

        self.get_logger().info("Pinocchio teleop core initialized successfully")

        self._setup_ros_io()
        self.timer = self.create_timer(
            1.0 / self.control_rate,
            self._control_loop,
            callback_group=self.cb_group,
        )
        self.get_logger().info(f"Joint Mapping - Left: {self.core.q_idx_l}, Right: {self.core.q_idx_r}")
        self.get_logger().info(f"Node initialized - control rate: {self.control_rate} Hz")

    def _declare_parameters(self):
        self.declare_parameter("urdf_path", "")
        self.declare_parameter("urdf_path_r", "")
        self.declare_parameter("urdf_path_l", "")
        self.declare_parameter("control_rate", 100.0)
        self.declare_parameter("grip_threshold", 0.5)
        for i in range(1, 8):
            self.declare_parameter(f"max_step_deg_joint{i}", 4.0)
            self.declare_parameter(f"fast_max_step_deg_joint{i}", 12.0)
            self.declare_parameter(f"step_limit_enable_threshold_deg_joint{i}", 10.0)

        self.declare_parameter("button_motion_step_deg", 0.5)
        self.declare_parameter("button_motion_done_tolerance_deg", 1.0)
        self.declare_parameter("vr_head_topic", "/vr/head/pose")
        self.declare_parameter("vr_left_pose_topic", "/vr/left/pose_relative")
        self.declare_parameter("vr_right_pose_topic", "/vr/right/pose_relative")
        self.declare_parameter("vr_left_grip_topic", "/vr/left/grip")
        self.declare_parameter("vr_right_grip_topic", "/vr/right/grip")
        self.declare_parameter("vr_left_trigger_topic", "/vr/left/trigger")
        self.declare_parameter("vr_right_trigger_topic", "/vr/right/trigger")
        self.declare_parameter("vr_calibrate_topic", "/vr/calibrate_done")
        self.declare_parameter("vr_control_mode_topic", "/vr/control_mode")
        self.declare_parameter("vr_rate_topic", "/vr/rate")
        self.declare_parameter("button_b_topic", "/pico_right_controller/button_b")
        self.declare_parameter("button_y_topic", "/pico_left_controller/button_y")
        self.declare_parameter("absolute_button_a_topic", "/vr/right/button_a")
        self.declare_parameter("absolute_button_b_topic", "/vr/right/button_b")
        self.declare_parameter("absolute_button_x_topic", "/vr/left/button_x")
        self.declare_parameter("absolute_button_y_topic", "/vr/left/button_y")

        self.declare_parameter("left_cmd_topic", "/left_joint_trajectory_controller/joint_trajectory")
        self.declare_parameter("right_cmd_topic", "/right_joint_trajectory_controller/joint_trajectory")
        self.declare_parameter("left_gripper_cmd_topic", "/left_gripper_controller/commands")
        self.declare_parameter("right_gripper_cmd_topic", "/right_gripper_controller/commands")

        self.declare_parameter("body_anchor_offset", [0.0, -0.18, 0.08])
        self.declare_parameter("position_scale_xyz", [1.0, 1.0, 0.9])
        self.declare_parameter("left_axis_matrix", [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.declare_parameter("right_axis_matrix", [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.declare_parameter("left_orientation_matrix", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
        self.declare_parameter("right_orientation_matrix", [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])

    def _init_pose_state(self):
        self.absolute_head_pose = None
        self.absolute_left_pose = None
        self.absolute_right_pose = None
        self.relative_left_pose = None
        self.relative_right_pose = None
        self.absolute_left_grip = 0.0
        self.absolute_right_grip = 0.0
        self.absolute_left_trigger = 0.0
        self.absolute_right_trigger = 0.0
        self.relative_left_grip = 0.0
        self.relative_right_grip = 0.0
        self.relative_left_trigger = 0.0
        self.relative_right_trigger = 0.0

    def _init_button_state(self):
        self.relative_button_b_pressed = False
        self.relative_button_y_pressed = False
        self.absolute_button_b_pressed = False
        self.absolute_button_x_pressed = False
        self.absolute_button_y_pressed = False
        self.pending_go_home = False
        self.pending_hands_up = False
        self.pending_absolute_capture = False
        self.button_motion_active = False
        self.button_motion_name = None
        self.button_motion_kind = None
        self.button_desired_target_q = None
        self.button_command_target_q = None
        self.button_target_left_transform = None
        self.button_target_right_transform = None
        self.button_target_reached_count = 0
        self.button_target_stable_cycles_required = 5
        self.relative_manual_override_position_threshold_m = 0.01
        self.relative_manual_override_rotation_threshold_rad = np.deg2rad(5.0)
        self.button_motion_initial_grips = {"l": 0.0, "r": 0.0}

    def _matrix_from_parameter(self, name: str) -> np.ndarray:
        raw_value = self.get_parameter(name).value
        if isinstance(raw_value, str):
            raw_value = ast.literal_eval(raw_value)
        values = np.asarray(list(raw_value), dtype=np.float64)
        if values.size != 9:
            raise ValueError(f"{name} must contain 9 values, got {values.size}")
        return values.reshape(3, 3)

    def _pose_from_msg(self, msg: PoseStamped) -> PoseInput:
        position = np.array([float(msg.pose.position.x), float(msg.pose.position.y), float(msg.pose.position.z)], dtype=np.float64)
        orientation_xyzw = np.array([float(msg.pose.orientation.x), float(msg.pose.orientation.y), float(msg.pose.orientation.z), float(msg.pose.orientation.w)], dtype=np.float64)
        pose = PoseInput()
        pose.pos = position
        pose.quat = orientation_xyzw
        return pose

    def _setup_ros_io(self):
        p = self.get_parameter
        self.absolute_head_sub = self.create_subscription(PoseStamped, p("vr_head_topic").value, self._absolute_head_callback, 10, callback_group=self.cb_group)
        self.absolute_left_pose_sub = self.create_subscription(PoseStamped, p("vr_left_pose_topic").value, self._absolute_left_pose_callback, 10, callback_group=self.cb_group)
        self.absolute_right_pose_sub = self.create_subscription(PoseStamped, p("vr_right_pose_topic").value, self._absolute_right_pose_callback, 10, callback_group=self.cb_group)
        self.absolute_left_grip_sub = self.create_subscription(Float32, "/vr/left/grip", self._absolute_left_grip_callback, 10, callback_group=self.cb_group)
        self.absolute_right_grip_sub = self.create_subscription(Float32, "/vr/right/grip", self._absolute_right_grip_callback, 10, callback_group=self.cb_group)
        self.absolute_left_trigger_sub = self.create_subscription(Float32, "/vr/left/trigger", self._absolute_left_trigger_callback, 10, callback_group=self.cb_group)
        self.absolute_right_trigger_sub = self.create_subscription(Float32, "/vr/right/trigger", self._absolute_right_trigger_callback, 10, callback_group=self.cb_group)
        self.absolute_calibrate_sub = self.create_subscription(Bool, p("vr_calibrate_topic").value, self._absolute_calibrate_callback, 10, callback_group=self.cb_group)
        self.absolute_mode_sub = self.create_subscription(String, p("vr_control_mode_topic").value, self._absolute_mode_callback, 10, callback_group=self.cb_group)
        self.absolute_rate_sub = self.create_subscription(Float32, p("vr_rate_topic").value, self._absolute_rate_callback, 10, callback_group=self.cb_group)
        self.absolute_button_a_sub = self.create_subscription(Bool, p("absolute_button_a_topic").value, self._absolute_button_a_callback, 10, callback_group=self.cb_group)
        self.absolute_button_b_sub = self.create_subscription(Bool, p("absolute_button_b_topic").value, self._absolute_button_b_callback, 10, callback_group=self.cb_group)
        self.absolute_button_x_sub = self.create_subscription(Bool, p("absolute_button_x_topic").value, self._absolute_button_x_callback, 10, callback_group=self.cb_group)
        self.absolute_button_y_sub = self.create_subscription(Bool, p("absolute_button_y_topic").value, self._absolute_button_y_callback, 10, callback_group=self.cb_group)

        self.relative_left_pose_sub = self.create_subscription(PoseStamped, "/vr/left/pose_relative", self._relative_left_pose_callback, 10, callback_group=self.cb_group)
        self.relative_right_pose_sub = self.create_subscription(PoseStamped, "/vr/right/pose_relative", self._relative_right_pose_callback, 10, callback_group=self.cb_group)
        self.relative_left_grip_sub = self.create_subscription(Float32, "/vr/left/grip", self._relative_left_grip_callback, 10, callback_group=self.cb_group)
        self.relative_right_grip_sub = self.create_subscription(Float32, "/vr/right/grip", self._relative_right_grip_callback, 10, callback_group=self.cb_group)
        self.relative_left_trigger_sub = self.create_subscription(Float32, "/vr/left/trigger", self._relative_left_trigger_callback, 10, callback_group=self.cb_group)
        self.relative_right_trigger_sub = self.create_subscription(Float32, "/vr/right/trigger", self._relative_right_trigger_callback, 10, callback_group=self.cb_group)
        self.relative_rate_sub = self.create_subscription(Float32, p("vr_rate_topic").value, self._relative_rate_callback, 10, callback_group=self.cb_group)
        self.relative_button_b_sub = self.create_subscription(Bool, p("button_b_topic").value, self._relative_button_b_callback, 10, callback_group=self.cb_group)
        self.relative_button_y_sub = self.create_subscription(Bool, p("button_y_topic").value, self._relative_button_y_callback, 10, callback_group=self.cb_group)

        self.joint_state_sub = self.create_subscription(JointState, "/joint_states", self._joint_state_callback, 10, callback_group=self.cb_group)
        self.left_cmd_pub = self.create_publisher(JointTrajectory, p("left_cmd_topic").value, 10)
        self.right_cmd_pub = self.create_publisher(JointTrajectory, p("right_cmd_topic").value, 10)
        self.left_gripper_pub = self.create_publisher(Float64MultiArray, p("left_gripper_cmd_topic").value, 10)
        self.right_gripper_pub = self.create_publisher(Float64MultiArray, p("right_gripper_cmd_topic").value, 10)
        self.get_logger().info("ROS2 interfaces configured")

    def _absolute_head_callback(self, msg: PoseStamped):
        with self.pose_mutex:
            self.absolute_head_pose = self._pose_from_msg(msg)

    def _absolute_left_pose_callback(self, msg: PoseStamped):
        with self.pose_mutex:
            self.absolute_left_pose = self._pose_from_msg(msg)

    def _absolute_right_pose_callback(self, msg: PoseStamped):
        with self.pose_mutex:
            self.absolute_right_pose = self._pose_from_msg(msg)

    def _absolute_left_grip_callback(self, msg: Float32):
        self.absolute_left_grip = max(0.0, min(1.0, float(msg.data)))

    def _absolute_right_grip_callback(self, msg: Float32):
        self.absolute_right_grip = max(0.0, min(1.0, float(msg.data)))

    def _absolute_left_trigger_callback(self, msg: Float32):
        self.absolute_left_trigger = max(0.0, min(1.0, float(msg.data)))

    def _absolute_right_trigger_callback(self, msg: Float32):
        self.absolute_right_trigger = max(0.0, min(1.0, float(msg.data)))

    def _absolute_mode_callback(self, msg: String):
        self.core.update_absolute_mode(msg.data)

    def _absolute_calibrate_callback(self, msg: Bool):
        if not bool(msg.data):
            return
        abs_input = self._current_absolute_input()
        if self.core.calibrate_absolute(abs_input):
            self.get_logger().info("Absolute calibration completed successfully")
        else:
            self.get_logger().warn("Absolute calibration skipped - absolute poses are incomplete")

    def _absolute_rate_callback(self, msg: Float32):
        self.absolute_is_full_speed = float(msg.data) >= 0.999

    def _absolute_button_a_callback(self, msg: Bool):
        if bool(msg.data):
             self.get_logger().info("Button A pressed - triggering absolute calibration")
             abs_input = self._current_absolute_input()
             self.core.calibrate_absolute(abs_input)

    def _absolute_button_b_callback(self, msg: Bool):
        self._handle_button_edge("absolute_button_b_pressed", "pending_go_home", bool(msg.data))

    def _absolute_button_x_callback(self, msg: Bool):
        self._handle_button_edge("absolute_button_x_pressed", "pending_absolute_capture", bool(msg.data))

    def _absolute_button_y_callback(self, msg: Bool):
        self._handle_button_edge("absolute_button_y_pressed", "pending_hands_up", bool(msg.data))

    def _relative_left_pose_callback(self, msg: PoseStamped):
        with self.pose_mutex:
            self.relative_left_pose = self._pose_from_msg(msg)

    def _relative_right_pose_callback(self, msg: PoseStamped):
        with self.pose_mutex:
            self.relative_right_pose = self._pose_from_msg(msg)

    def _relative_left_grip_callback(self, msg: Float32):
        self.relative_left_grip = max(0.0, min(1.0, float(msg.data)))

    def _relative_right_grip_callback(self, msg: Float32):
        self.relative_right_grip = max(0.0, min(1.0, float(msg.data)))

    def _relative_left_trigger_callback(self, msg: Float32):
        self.relative_left_trigger = max(0.0, min(1.0, float(msg.data)))

    def _relative_right_trigger_callback(self, msg: Float32):
        self.relative_right_trigger = max(0.0, min(1.0, float(msg.data)))

    def _relative_rate_callback(self, msg: Float32):
        self.relative_is_full_speed = float(msg.data) >= 0.999

    def _relative_button_b_callback(self, msg: Bool):
        self._handle_button_edge("relative_button_b_pressed", "pending_go_home", bool(msg.data))

    def _relative_button_y_callback(self, msg: Bool):
        self._handle_button_edge("relative_button_y_pressed", "pending_hands_up", bool(msg.data))

    def _handle_button_edge(self, state_attr: str, pending_attr: str, current_state: bool):
        with self.button_lock:
            previous_state = getattr(self, state_attr)
            setattr(self, state_attr, current_state)
            if current_state and not previous_state:
                setattr(self, pending_attr, True)

    def _joint_state_callback(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            self.joint_positions[name] = float(pos)
        self.joint_states_received = True
        model = self.core.model_l
        current_q = []
        for i in range(1, model.njoints):
            name = model.names[i]
            current_q.append(self.joint_positions.get(name, 0.0))
        current_q = np.array(current_q)
        if len(current_q) != model.nq:
            tmp = np.zeros(model.nq)
            tmp[:len(current_q)] = current_q
            current_q = tmp
        self.core.update_joint_states(list(model.names)[1:], current_q.tolist())

    def _current_relative_input(self) -> RelativeTeleopInputFrame:
        with self.pose_mutex:
            frame = RelativeTeleopInputFrame()
            frame.left_pose = self.relative_left_pose
            frame.right_pose = self.relative_right_pose
            frame.left_grip = self.relative_left_grip
            frame.right_grip = self.relative_right_grip
            frame.left_trigger = self.relative_left_trigger
            frame.right_trigger = self.relative_right_trigger
            return frame

    def _current_absolute_input(self) -> AbsoluteTeleopInputFrame:
        with self.pose_mutex:
            frame = AbsoluteTeleopInputFrame()
            frame.head_pose = self.absolute_head_pose
            frame.left_pose = self.absolute_left_pose
            frame.right_pose = self.absolute_right_pose
            frame.left_grip = self.absolute_left_grip
            frame.right_grip = self.absolute_right_grip
            frame.left_trigger = self.absolute_left_trigger
            frame.right_trigger = self.absolute_right_trigger
            frame.mode_selected = self.core.absolute_mode_selected
            return frame

    def _manual_override_requested(self):
        # If we were already gripping when the motion started, don't override unless we release and re-grip
        # or if we are not in a button motion, use the simple threshold
        if not self.button_motion_active:
             return (self.relative_left_grip > self.grip_threshold or self.relative_right_grip > self.grip_threshold or
                     self.absolute_left_grip > self.grip_threshold or self.absolute_right_grip > self.grip_threshold)
        
        # During button motion: only override if grip goes from "low" to "high" 
        # (i.e. a new deliberate squeeze)
        curr_l = max(self.relative_left_grip, self.absolute_left_grip)
        curr_r = max(self.relative_right_grip, self.absolute_right_grip)
        
        init_l = self.button_motion_initial_grips["l"]
        init_r = self.button_motion_initial_grips["r"]

        # If it was low and now is high -> override
        if init_l < self.grip_threshold and curr_l > self.grip_threshold: return True
        if init_r < self.grip_threshold and curr_r > self.grip_threshold: return True
        
        return False

    def _consume_pending_button_events(self):
        with self.button_lock:
            pending_go_home = self.pending_go_home
            pending_hands_up = self.pending_hands_up
            pending_absolute_capture = self.pending_absolute_capture
            self.pending_go_home = False
            self.pending_hands_up = False
            self.pending_absolute_capture = False
        return pending_go_home, pending_hands_up, pending_absolute_capture

    def _start_button_joint_motion(self, *, name: str, target_q):
        self.button_motion_active = True
        self.button_motion_name = name
        self.button_motion_kind = "joint"
        self.button_desired_target_q = np.asarray(target_q, dtype=np.float64)
        self.button_command_target_q = None
        self.button_motion_initial_grips = {
            "l": max(self.relative_left_grip, self.absolute_left_grip),
            "r": max(self.relative_right_grip, self.absolute_right_grip)
        }
        self.get_logger().info(f"Starting button motion '{name}'")

    def _cancel_button_motion(self, *, reason: str):
        if not self.button_motion_active:
            return
        self.get_logger().info(f"Cancelling button motion '{self.button_motion_name}' because {reason}")
        self.button_motion_active = False

    def _process_button_events(self):
        pending_go_home, pending_hands_up, pending_absolute_capture = self._consume_pending_button_events()
        if pending_go_home:
            self._start_button_joint_motion(name="go_home", target_q=np.zeros(self.core.model_l.nq))
        if pending_hands_up:
            target = np.zeros(self.core.model_l.nq)
            self._start_button_joint_motion(name="hands_up", target_q=target)

    def _run_button_motion(self):
        current_q = self._get_current_joint_positions()
        if current_q is None:
            return
        if self._manual_override_requested():
            self._cancel_button_motion(reason="manual override")
            return

        if self.button_motion_kind == "joint":
            target_q = self.button_desired_target_q
            next_q = self._limit_joint_step(target_q, current_q, False, max_step_override=np.deg2rad(0.5))
            self._publish_joint_commands(
                [next_q[i] for i in self.core.q_idx_l],
                [next_q[i] for i in self.core.q_idx_r],
                0.0, 0.0
            )
            if np.allclose(current_q, target_q, atol=0.01):
                self._cancel_button_motion(reason="reached")

    def _control_loop(self):
        if not self.control_lock.acquire(blocking=False):
            return
        try:
            self._process_button_events()
            if self.button_motion_active:
                self._run_button_motion()
                return

            relative_input = self._current_relative_input()
            absolute_input = self._current_absolute_input()
            
            result = self.core.step(relative_input, absolute_input)
            
            js_wait = "JS" if result.waiting_for_joint_states else ""
            cal_wait = "CAL" if result.calibration_required else ""
            no_target = "NOQ" if result.target_q is None else ""
            inactive = "INA" if (not result.left_active and not result.right_active) else ""
            blockers = "/".join(filter(None, [js_wait, cal_wait, no_target, inactive]))
            self.get_logger().info(f"Step: {blockers or 'READY'} | Mode={result.active_mode} L_Grip={relative_input.left_grip:.2f}", throttle_duration_sec=1.0)

            if result.waiting_for_joint_states or result.calibration_required or result.target_q is None:
                return

            current_q = self._get_current_joint_positions()
            if current_q is None:
                return
            
            q_diff = np.abs(result.target_q - current_q)
            self.get_logger().info(f"IK Stats: Max Diff={np.max(q_diff):.4f} rad", throttle_duration_sec=1.0)

            is_full_speed = (self.relative_is_full_speed if result.active_mode == "relative" else self.absolute_is_full_speed)
            limited_q = self._limit_joint_step(result.target_q, current_q, is_full_speed)

            if result.left_active or result.right_active:
                left_gripper = self._map_trigger_to_gripper(relative_input.left_trigger if result.active_mode == "relative" else absolute_input.left_trigger)
                right_gripper = self._map_trigger_to_gripper(relative_input.right_trigger if result.active_mode == "relative" else absolute_input.right_trigger)
                
                self._publish_joint_commands(
                    [limited_q[i] for i in self.core.q_idx_l],
                    [limited_q[i] for i in self.core.q_idx_r],
                    left_gripper,
                    right_gripper,
                )
        except Exception as e:
            self.get_logger().error(f"Control loop error: {e}")
        finally:
            self.control_lock.release()

    def _get_current_joint_positions(self):
        if not self.joint_states_received:
            return None
        joint_names = list(self.core.model_l.names)[1:]
        values = []
        for name in joint_names:
            values.append(float(self.joint_positions.get(name, 0.0)))
        return np.asarray(values, dtype=np.float64)

    def _limit_joint_step(self, target_q, current_q, is_full_speed, threshold_rad=None, max_step_override=None):
        if max_step_override is not None:
            max_step = np.full(len(target_q), float(max_step_override), dtype=np.float64)
        else:
            max_step = self.fast_max_step_rad_per_joint if is_full_speed else self.max_step_rad_per_joint
        
        if threshold_rad is None:
            threshold_rad = self.step_limit_enable_threshold_rad_per_joint
            
        delta = target_q - current_q
        apply_limit_mask = np.abs(delta) > threshold_rad
        limited_delta = np.clip(delta, -max_step, max_step)
        delta = np.where(apply_limit_mask, limited_delta, delta)
        return current_q + delta

    def _map_trigger_to_gripper(self, trigger_value):
        return max(0.0, min(1.0, float(trigger_value))) * 0.04

    def _publish_joint_commands(self, left_joints, right_joints, left_gripper, right_gripper):
        now = self.get_clock().now().to_msg()
        # Left Arm
        l_msg = JointTrajectory()
        l_msg.header.stamp = now
        l_msg.joint_names = [f"openarm_left_joint{i+1}" for i in range(7)]
        l_pt = JointTrajectoryPoint(positions=[float(j) for j in left_joints])
        l_pt.time_from_start.nanosec = 30000000 # 30ms
        l_msg.points.append(l_pt)
        self.left_cmd_pub.publish(l_msg)

        # Right Arm
        r_msg = JointTrajectory()
        r_msg.header.stamp = now
        r_msg.joint_names = [f"openarm_right_joint{i+1}" for i in range(7)]
        r_pt = JointTrajectoryPoint(positions=[float(j) for j in right_joints])
        r_pt.time_from_start.nanosec = 30000000 # 30ms
        r_msg.points.append(r_pt)
        self.right_cmd_pub.publish(r_msg)
        
        self.get_logger().info(f"Published Trajectory: L[0]={left_joints[0]:.4f}, R[0]={right_joints[0]:.4f}", throttle_duration_sec=1.0)

        # Grippers
        lg = Float64MultiArray(data=[float(left_gripper)])
        self.left_gripper_pub.publish(lg)
        rg = Float64MultiArray(data=[float(right_gripper)])
        self.right_gripper_pub.publish(rg)

    def _get_current_gripper_command(self, arm: str) -> float:
        return float(self.joint_positions.get(f"openarm_{arm}_finger_joint1", 0.0))


def main(args=None):
    rclpy.init(args=args)
    node = OpenArmTeleopVRNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
