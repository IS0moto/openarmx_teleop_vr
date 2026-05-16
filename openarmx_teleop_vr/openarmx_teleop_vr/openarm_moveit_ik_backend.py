"""MoveIt /compute_ik client used by the OpenArm VR teleop node."""

import time
from typing import List, Optional

from builtin_interfaces.msg import Duration as DurationMsg
from moveit_msgs.msg import MoveItErrorCodes, PositionIKRequest
from moveit_msgs.srv import GetPositionIK


class MoveItIKBackend:
    def __init__(
        self,
        node,
        left_group: str,
        right_group: str,
        left_ee_link: str,
        right_ee_link: str,
        left_joint_names: List[str],
        right_joint_names: List[str],
        *,
        ik_service_name: str = "/compute_ik",
        ik_timeout_sec: float = 0.05,
        avoid_collisions: bool = True,
    ):
        self.node = node
        self.left_group = left_group
        self.right_group = right_group
        self.left_ee_link = left_ee_link
        self.right_ee_link = right_ee_link
        self.left_joint_names = list(left_joint_names)
        self.right_joint_names = list(right_joint_names)
        self.ik_timeout_sec = float(ik_timeout_sec)
        self.avoid_collisions = bool(avoid_collisions)
        self.client = node.create_client(GetPositionIK, ik_service_name, callback_group=node.cb_group)
        if not self.client.wait_for_service(timeout_sec=1.0):
            node.get_logger().warn(f"MoveIt IK service {ik_service_name} is not available yet")

    def solve_left(self, target_pose_stamped, current_joint_state) -> Optional[List[float]]:
        return self._solve(
            self.left_group,
            self.left_ee_link,
            self.left_joint_names,
            target_pose_stamped,
            current_joint_state,
        )

    def solve_right(self, target_pose_stamped, current_joint_state) -> Optional[List[float]]:
        return self._solve(
            self.right_group,
            self.right_ee_link,
            self.right_joint_names,
            target_pose_stamped,
            current_joint_state,
        )

    def _solve(
        self,
        group_name: str,
        ee_link: str,
        joint_names: List[str],
        target_pose_stamped,
        current_joint_state,
    ) -> Optional[List[float]]:
        if current_joint_state is None:
            return None
        if not self.client.service_is_ready():
            self.node.get_logger().warn("MoveIt IK service is not ready", throttle_duration_sec=1.0)
            return None

        request = GetPositionIK.Request()
        request.ik_request = PositionIKRequest()
        request.ik_request.group_name = group_name
        request.ik_request.ik_link_name = ee_link
        request.ik_request.pose_stamped = target_pose_stamped
        request.ik_request.robot_state.joint_state = current_joint_state
        request.ik_request.timeout = self._duration_msg(self.ik_timeout_sec)
        request.ik_request.avoid_collisions = self.avoid_collisions

        future = self.client.call_async(request)
        deadline = time.monotonic() + max(0.1, self.ik_timeout_sec + 0.25)
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.001)
        if not future.done():
            self.node.get_logger().warn(f"MoveIt IK service timed out for {group_name}", throttle_duration_sec=1.0)
            return None

        response = future.result()
        if response is None:
            return None
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            self.node.get_logger().warn(
                f"MoveIt IK failed for {group_name}: error_code={response.error_code.val}",
                throttle_duration_sec=1.0,
            )
            return None

        return self._extract_joint_positions(response.solution.joint_state, joint_names)

    def _extract_joint_positions(self, joint_state, joint_names: List[str]) -> Optional[List[float]]:
        positions_by_name = {
            name: float(position)
            for name, position in zip(joint_state.name, joint_state.position)
        }
        missing = [name for name in joint_names if name not in positions_by_name]
        if missing:
            self.node.get_logger().warn(
                f"IK solution is missing expected joints: {missing}",
                throttle_duration_sec=1.0,
            )
            return None
        return [positions_by_name[name] for name in joint_names]

    @staticmethod
    def _duration_msg(seconds_float: float) -> DurationMsg:
        seconds = max(0.0, float(seconds_float))
        sec = int(seconds)
        nanosec = int((seconds - sec) * 1_000_000_000)
        return DurationMsg(sec=sec, nanosec=nanosec)
