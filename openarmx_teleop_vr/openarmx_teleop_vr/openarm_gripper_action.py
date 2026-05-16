"""GripperCommand action helpers for OpenArm teleoperation."""

import time
from typing import Optional

from control_msgs.action import GripperCommand
from rclpy.action import ActionClient


class GripperActionClient:
    def __init__(
        self,
        node,
        action_name: str,
        *,
        open_position: float,
        closed_position: float,
        max_effort: float,
        command_rate_hz: float,
        position_tolerance: float,
    ):
        self.node = node
        self.action_name = action_name
        self.open_position = float(open_position)
        self.closed_position = float(closed_position)
        self.max_effort = float(max_effort)
        self.min_period_sec = 1.0 / max(float(command_rate_hz), 0.1)
        self.position_tolerance = abs(float(position_tolerance))
        self.client = ActionClient(node, GripperCommand, action_name, callback_group=node.cb_group)
        self.last_position: Optional[float] = None
        self.last_send_time = 0.0
        self.pending_goal = None
        self.faulted = False
        self.fault_reason = ""

    def command_from_trigger(self, trigger_value: float):
        trigger = max(0.0, min(1.0, float(trigger_value)))
        position = self.open_position + trigger * (self.closed_position - self.open_position)
        self.send_position(position)

    def send_position(self, position: float):
        if self.faulted:
            self.node.get_logger().warn(
                f"Gripper action stopped after fault on {self.action_name}: {self.fault_reason}",
                throttle_duration_sec=2.0,
            )
            return
        now = time.monotonic()
        if now - self.last_send_time < self.min_period_sec:
            return
        if self.last_position is not None and abs(position - self.last_position) < self.position_tolerance:
            return
        if not self.client.server_is_ready():
            self.node.get_logger().warn(
                f"Gripper action server is not ready: {self.action_name}",
                throttle_duration_sec=2.0,
            )
            return

        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = self.max_effort
        self.pending_goal = self.client.send_goal_async(goal)
        self.pending_goal.add_done_callback(self._goal_response_callback)
        self.last_position = float(position)
        self.last_send_time = now

    def _goal_response_callback(self, future):
        try:
            goal_handle = future.result()
        except Exception as exc:
            self._set_fault(f"send_goal failed: {exc}")
            return
        if not goal_handle.accepted:
            self._set_fault("goal rejected")
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._result_callback)

    def _result_callback(self, future):
        try:
            future.result()
        except Exception as exc:
            self._set_fault(f"result failed: {exc}")

    def _set_fault(self, reason: str):
        self.faulted = True
        self.fault_reason = reason
        self.node.get_logger().error(f"Gripper action fault on {self.action_name}: {reason}")
