# Target Pose Mapping

このファイルは、VR 入力から OpenArm の目標手先 pose をどのように作るかをまとめます。

## Coordinate Frames

### Normalized VR Frame

`openarmx_teleop_vr_node.py` は、必要に応じて VR/OpenXR pose を正規化します。

現在の設定では以下の意味で扱います。

```text
+X: forward
+Y: left
+Z: up
```

### Robot Base Frame

OpenArm の目標 pose は `openarm_body_link0` frame で生成します。

```yaml
base_frame: "openarm_body_link0"
```

## Pose Mapping

Grip 開始時の VR pose と robot EE pose を anchor として保存し、以降の controller 差分を robot EE 差分に変換します。

現在の 256 byte `OVR2` packet では、bridge が `/vr/left/pose` と `/vr/right/pose` に sender 側の `*_delta_pos_hmd` / `*_delta_rot_hmd_xyzw` を流します。つまり controller の相対移動は、OpenXR world frame ではなく、grip 開始時の HMD yaw-only frame を基準にした値です。

入力:

```text
/vr/left/pose
/vr/right/pose
/vr/left/grip
/vr/right/grip
```

## Anchor Capture

各腕ごとに grip が threshold を超えた最初の周期で anchor を取ります。

```text
anchor_vr_pose    = current controller pose
anchor_robot_pose = current robot EE pose from TF
```

Grip を離すと anchor はクリアされます。

sender 側の HMD yaw delta は grip 開始時にほぼゼロになるため、この anchor は robot EE の現在位置を固定するためのロボット側 anchor として機能します。

## Position Mapping

```python
delta_vr = current_vr_position - anchor_vr_position
scaled_delta = delta_vr * position_scale * position_scale_xyz
delta_robot = axis_matrix @ scaled_delta
target_position = anchor_robot_position + delta_robot
```

左右で別の axis matrix を持てます。

```yaml
left_axis_matrix: [...]
right_axis_matrix: [...]
```

## Orientation Mapping

Controller の回転差分も使います。

基本:

```python
q_delta = inv(anchor_vr_q) * current_vr_q
```

現在の設定では `rotvec` 方式で robot 側へ写像します。

```yaml
orientation_mapping_method: "rotvec"
orientation_delta_frame: "local"
rotation_scale: 0.5
left_orientation_rotvec_scale: [-1.0, -1.0, 1.0]
right_orientation_rotvec_scale: [-1.0, -1.0, 1.0]
```

最終姿勢:

```python
target_orientation = anchor_robot_orientation * mapped_q_delta
```
