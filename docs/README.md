# OpenArmX VR Teleop Notes

この `docs/` は、現在の `openarmx_teleop_vr` の実装仕様を追うための作業用ドキュメントです。

## Files

- [bridge_system.md](bridge_system.md)
  - Quest2/OpenXR sender から ROS 2 topic へ変換する bridge の仕様
  - UDP packet layout と publish/subscription topic

- [target_pose_mapping.md](target_pose_mapping.md)
  - OpenArm の目標手先 pose をどう作るか
  - `relative`
  - `hmd_absolute`
  - `arm_vector`
  - 姿勢追従 mode

- [safety_and_components.md](safety_and_components.md)
  - 入力 safety
  - workspace / joint limit / step limit
  - MoveIt IK
  - gripper action
  - button operation
  - debug topic

## Current Default

現在の `openarmx_teleop_vr/config/teleop_params.yaml` は、デフォルトで次の構成です。

```yaml
teleop_mapping_mode: "hmd_absolute"

hmd_absolute:
  position_mapping_mode: "arm_vector"
  orientation_mode: "controller_delta"
  rotation_scale: 0.5
```

つまり、位置は HMD/body frame 内の肩から controller への腕ベクトルを使い、姿勢は calibration 時の controller 姿勢からの差分を robot EE 姿勢へ反映します。

## Main Runtime Flow

```text
quest2_openxr_logger/openxr_relative_sender
        |
        | UDP OVR2 packet
        v
openarm_vr_bridge
        |
        | /vr/head/pose
        | /vr/left/pose_relative
        | /vr/right/pose_relative
        | /vr/left/pose_absolute
        | /vr/right/pose_absolute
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
