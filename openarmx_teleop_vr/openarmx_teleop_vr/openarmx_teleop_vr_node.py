#!/usr/bin/env python3
"""VR teleoperation node for OpenArm using MoveIt /compute_ik."""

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

try:
    from .openarm_moveit_ik_backend import MoveItIKBackend
    from .safety import limit_joint_step
    from .vr_relative_mapper import map_relative_pose
except ImportError:
    from openarm_moveit_ik_backend import MoveItIKBackend
    from safety import limit_joint_step
    from vr_relative_mapper import map_relative_pose


class ArmState:
    def __init__(self):
        self.pose: Optional[PoseStamped] = None
        self.grip = 0.0
        self.trigger = 0.0
        self.anchor_active = False
        self.anchor_vr_pose: Optional[PoseStamped] = None
        self.anchor_robot_pose: Optional[PoseStamped] = None
        self.last_command: Optional[List[float]] = None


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
        self.joint_positions: Dict[str, float] = {}
        self.latest_joint_state: Optional[JointState] = None
        self.pending_home = False
        self.pending_hands_up = False
        self.motion_goal: Optional[Dict[str, List[float]]] = None

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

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
        )

        self._setup_ros_io()
        self.timer = self.create_timer(
            1.0 / self.teleop_rate_hz,
            self._control_loop,
            callback_group=self.cb_group,
        )
        if self.enable_gripper:
            self.get_logger().warn(
                "enable_gripper is true, but gripper action output is not implemented yet; "
                "trigger values are subscribed and arm trajectories remain arm-only."
            )
        self.get_logger().info(
            f"OpenArm MoveIt teleop ready: base={self.base_frame}, "
            f"left_group={self.left_moveit_group}, right_group={self.right_moveit_group}"
        )

    def _declare_parameters(self):
        self.declare_parameter("base_frame", "openarm_body_link0")
        self.declare_parameter("left_ee_frame", "openarm_left_hand")
        self.declare_parameter("right_ee_frame", "openarm_right_hand")
        self.declare_parameter("left_moveit_group", "left_arm")
        self.declare_parameter("right_moveit_group", "right_arm")
        self.declare_parameter("ik_service_name", "/compute_ik")
        self.declare_parameter("ik_timeout_sec", 0.05)

        self.declare_parameter("left_cmd_topic", "/left_joint_trajectory_controller/joint_trajectory")
        self.declare_parameter("right_cmd_topic", "/right_joint_trajectory_controller/joint_trajectory")
        self.declare_parameter("trajectory_time_from_start_sec", 0.1)

        self.declare_parameter("left_arm_joint_names", [f"openarm_left_joint{i}" for i in range(1, 8)])
        self.declare_parameter("right_arm_joint_names", [f"openarm_right_joint{i}" for i in range(1, 8)])

        self.declare_parameter("vr_head_topic", "/vr/head/pose")
        self.declare_parameter("vr_left_pose_topic", "/vr/left/pose_relative")
        self.declare_parameter("vr_right_pose_topic", "/vr/right/pose_relative")
        self.declare_parameter("vr_left_grip_topic", "/vr/left/grip")
        self.declare_parameter("vr_right_grip_topic", "/vr/right/grip")
        self.declare_parameter("vr_left_trigger_topic", "/vr/left/trigger")
        self.declare_parameter("vr_right_trigger_topic", "/vr/right/trigger")
        self.declare_parameter("absolute_button_a_topic", "/vr/right/button_a")
        self.declare_parameter("absolute_button_b_topic", "/vr/right/button_b")
        self.declare_parameter("absolute_button_x_topic", "/vr/left/button_x")
        self.declare_parameter("absolute_button_y_topic", "/vr/left/button_y")

        self.declare_parameter("grip_threshold", 0.5)
        self.declare_parameter("position_scale", 1.0)
        self.declare_parameter("position_scale_xyz", [1.0, 1.0, 1.0])
        self.declare_parameter("rotation_scale", 1.0)
        self.declare_parameter("left_axis_matrix", [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.declare_parameter("right_axis_matrix", [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.declare_parameter("left_orientation_axis_matrix", [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.declare_parameter("right_orientation_axis_matrix", [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.declare_parameter("orientation_mapping_method", "rotvec")
        self.declare_parameter("orientation_delta_frame", "local")
        self.declare_parameter("left_orientation_rotvec_scale", [1.0, -1.0, 1.0])
        self.declare_parameter("right_orientation_rotvec_scale", [1.0, -1.0, 1.0])
        self.declare_parameter("left_invert_rotation", False)
        self.declare_parameter("right_invert_rotation", False)
        self.declare_parameter("max_joint_step_rad", 0.05)
        self.declare_parameter("teleop_rate_hz", 20.0)
        self.declare_parameter("control_rate", 20.0)
        self.declare_parameter("enable_gripper", False)

        self.declare_parameter("home_left_joint_positions", [0.0] * 7)
        self.declare_parameter("home_right_joint_positions", [0.0] * 7)
        self.declare_parameter("hands_up_left_joint_positions", [0.0] * 7)
        self.declare_parameter("hands_up_right_joint_positions", [0.0] * 7)
        self.declare_parameter("button_motion_tolerance_rad", 0.02)

    def _load_parameters(self):
        p = self.get_parameter
        self.base_frame = str(p("base_frame").value)
        self.left_ee_frame = str(p("left_ee_frame").value)
        self.right_ee_frame = str(p("right_ee_frame").value)
        self.left_moveit_group = str(p("left_moveit_group").value)
        self.right_moveit_group = str(p("right_moveit_group").value)
        self.ik_service_name = str(p("ik_service_name").value)
        self.ik_timeout_sec = float(p("ik_timeout_sec").value)

        self.left_arm_joint_names = list(p("left_arm_joint_names").value)
        self.right_arm_joint_names = list(p("right_arm_joint_names").value)
        self.trajectory_time_from_start_sec = float(p("trajectory_time_from_start_sec").value)

        self.grip_threshold = float(p("grip_threshold").value)
        self.position_scale = float(p("position_scale").value)
        self.position_scale_xyz = np.asarray(list(p("position_scale_xyz").value), dtype=np.float64)
        self.rotation_scale = float(p("rotation_scale").value)
        self.left_axis_matrix = self._matrix_from_parameter("left_axis_matrix")
        self.right_axis_matrix = self._matrix_from_parameter("right_axis_matrix")
        self.left_orientation_axis_matrix = self._matrix_from_parameter("left_orientation_axis_matrix")
        self.right_orientation_axis_matrix = self._matrix_from_parameter("right_orientation_axis_matrix")
        self.orientation_mapping_method = str(p("orientation_mapping_method").value)
        self.orientation_delta_frame = str(p("orientation_delta_frame").value)
        self.left_orientation_rotvec_scale = self._vector3_parameter("left_orientation_rotvec_scale")
        self.right_orientation_rotvec_scale = self._vector3_parameter("right_orientation_rotvec_scale")
        self.left_invert_rotation = bool(p("left_invert_rotation").value)
        self.right_invert_rotation = bool(p("right_invert_rotation").value)
        self.max_joint_step_rad = float(p("max_joint_step_rad").value)
        self.teleop_rate_hz = float(p("teleop_rate_hz").value or p("control_rate").value)
        self.enable_gripper = bool(p("enable_gripper").value)
        self.button_motion_tolerance_rad = float(p("button_motion_tolerance_rad").value)

        self.home_left = self._joint_list_parameter("home_left_joint_positions")
        self.home_right = self._joint_list_parameter("home_right_joint_positions")
        self.hands_up_left = self._joint_list_parameter("hands_up_left_joint_positions")
        self.hands_up_right = self._joint_list_parameter("hands_up_right_joint_positions")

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

    def _setup_ros_io(self):
        p = self.get_parameter
        self.create_subscription(PoseStamped, p("vr_head_topic").value, self._head_callback, 10, callback_group=self.cb_group)
        self.create_subscription(PoseStamped, p("vr_left_pose_topic").value, self._left_pose_callback, 10, callback_group=self.cb_group)
        self.create_subscription(PoseStamped, p("vr_right_pose_topic").value, self._right_pose_callback, 10, callback_group=self.cb_group)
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

    def _head_callback(self, _msg: PoseStamped):
        return

    def _left_pose_callback(self, msg: PoseStamped):
        with self.state_lock:
            self.left.pose = msg

    def _right_pose_callback(self, msg: PoseStamped):
        with self.state_lock:
            self.right.pose = msg

    def _left_grip_callback(self, msg: Float32):
        with self.state_lock:
            self.left.grip = self._clamp01(msg.data)

    def _right_grip_callback(self, msg: Float32):
        with self.state_lock:
            self.right.grip = self._clamp01(msg.data)

    def _left_trigger_callback(self, msg: Float32):
        with self.state_lock:
            # TODO: send trigger values via a GripperCommand action client.
            self.left.trigger = self._clamp01(msg.data)

    def _right_trigger_callback(self, msg: Float32):
        with self.state_lock:
            # TODO: send trigger values via a GripperCommand action client.
            self.right.trigger = self._clamp01(msg.data)

    def _button_a_callback(self, msg: Bool):
        if bool(msg.data):
            self._clear_anchors()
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
            for name, position in zip(msg.name, msg.position):
                self.joint_positions[name] = float(position)

    def _control_loop(self):
        if not self.control_lock.acquire(blocking=False):
            return
        try:
            snapshot = self._snapshot_state()
            if snapshot["joint_state"] is None:
                self.get_logger().info("Waiting for /joint_states", throttle_duration_sec=2.0)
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

            self._run_arm_teleop("left", snapshot)
            self._run_arm_teleop("right", snapshot)
        except Exception as exc:
            self.get_logger().error(f"Control loop error: {exc}")
        finally:
            self.control_lock.release()

    def _snapshot_state(self):
        with self.state_lock:
            left = ArmState()
            left.__dict__.update(self.left.__dict__)
            right = ArmState()
            right.__dict__.update(self.right.__dict__)
            return {
                "left": left,
                "right": right,
                "joint_state": self.latest_joint_state,
                "joint_positions": dict(self.joint_positions),
            }

    def _run_arm_teleop(self, side: str, snapshot):
        arm = snapshot[side]
        live_arm = self.left if side == "left" else self.right
        if arm.grip <= self.grip_threshold:
            if live_arm.anchor_active:
                live_arm.anchor_active = False
                live_arm.anchor_vr_pose = None
                live_arm.anchor_robot_pose = None
                self.get_logger().info(f"{side} grip released; command updates stopped")
            return

        if arm.pose is None:
            self.get_logger().warn(f"{side} grip is active but VR pose has not arrived", throttle_duration_sec=1.0)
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

        if side == "left":
            ik_solution = self.ik.solve_left(target_pose, snapshot["joint_state"])
            joint_names = self.left_arm_joint_names
            publisher = self.left_cmd_pub
        else:
            ik_solution = self.ik.solve_right(target_pose, snapshot["joint_state"])
            joint_names = self.right_arm_joint_names
            publisher = self.right_cmd_pub

        if ik_solution is None:
            self.get_logger().warn(f"{side} IK failed; skipping command", throttle_duration_sec=1.0)
            return

        reference = live_arm.last_command or self._current_arm_positions(joint_names, snapshot["joint_positions"])
        if reference is None:
            self.get_logger().warn(f"{side} current arm joint positions are incomplete", throttle_duration_sec=1.0)
            return

        command = limit_joint_step(ik_solution, reference, self.max_joint_step_rad)
        self._publish_arm_command(side, publisher, joint_names, command)
        live_arm.last_command = command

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
            command = limit_joint_step(target, reference, self.max_joint_step_rad)
            self._publish_arm_command(side, publisher, joint_names, command)
            live_arm.last_command = command
            all_reached = all_reached and np.allclose(command, target, atol=self.button_motion_tolerance_rad)
        if all_reached:
            self.motion_goal = None
            self.get_logger().info("Button joint motion completed")

    def _lookup_ee_pose(self, side: str) -> Optional[PoseStamped]:
        ee_frame = self.left_ee_frame if side == "left" else self.right_ee_frame
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame,
                ee_frame,
                rclpy.time.Time(),
                timeout=Duration(seconds=0.05),
            )
        except Exception as exc:
            self.get_logger().warn(
                f"Cannot get TF {self.base_frame} -> {ee_frame}: {exc}",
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

    def _publish_arm_command(self, side: str, publisher, joint_names: List[str], positions: List[float]):
        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = list(joint_names)

        point = JointTrajectoryPoint()
        point.positions = [float(value) for value in positions]
        point.time_from_start = self._duration_msg(self.trajectory_time_from_start_sec)
        msg.points.append(point)

        publisher.publish(msg)
        self.get_logger().info(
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
