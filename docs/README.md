# OpenArmX VR Teleop Notes

この `docs/` は、現在の `openarmx_teleop_vr` の実装仕様を追うための作業用ドキュメントです。

## Files

- [bridge_system.md](bridge_system.md)
  - Quest2/OpenXR sender から ROS 2 topic へ変換する bridge の仕様
  - UDP packet layout と publish/subscription topic

- [target_pose_mapping.md](target_pose_mapping.md)
  - OpenArm の目標手先 pose をどう作るか
  - pose mapping
  - 姿勢追従

- [safety_and_components.md](safety_and_components.md)
  - 入力 safety
  - workspace / joint limit / step limit
  - MoveIt IK
  - gripper action
  - button operation
  - debug topic

## Current Configuration

現在の `openarmx_teleop_vr/config/teleop_params.yaml` は、デフォルトで次の構成です。

```yaml
vr_left_pose_topic: "/vr/left/pose"
vr_right_pose_topic: "/vr/right/pose"
```

つまり、Grip 開始時を基準にした VR controller の相対移動・相対姿勢を robot EE target に反映します。現在の 256 byte packet では、この pose は sender 側で HMD yaw-only frame に変換済みです。

## Main Runtime Flow

```text
quest2_openxr_logger/openxr_relative_sender
        |
        | UDP OVR2 packet
        v
openarm_vr_bridge
        |
        | /vr/left/pose
        | /vr/right/pose
        | /vr/*/grip, trigger, buttons
        v
openarmx_teleop_vr_node
        |
        | target PoseStamped
        v
MoveIt /compute_ik
        |
        | JointTrajectory
        v
/left_joint_trajectory_controller/joint_trajectory
/right_joint_trajectory_controller/joint_trajectory
```
