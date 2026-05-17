# Target Pose Mapping

このファイルは、VR入力から OpenArm の目標手先 pose をどのように作るかをまとめます。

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

OpenArm の目標 pose は通常 `openarm_body_link0` frame で生成します。

```yaml
base_frame: "openarm_body_link0"
hmd_absolute.robot_base_frame: "openarm_body_link0"
```

## Mode Selection

`teleop_mapping_mode` で mapping 全体を切り替えます。

```yaml
teleop_mapping_mode: "relative"      # relative mode
teleop_mapping_mode: "hmd_absolute"  # HMD/body anchored absolute mode
```

現在のデフォルトは `hmd_absolute` です。

## Relative Mode

Relative mode は grip 開始時の VR pose と robot EE pose を anchor として保存し、以降の controller 差分を robot EE 差分に変換します。

現在の 256 byte `OVR2` packet では、bridge が `/vr/left/pose_relative` と `/vr/right/pose_relative` に sender 側の `*_delta_pos_hmd` / `*_delta_rot_hmd_xyzw` を流します。つまり controller の相対移動は、OpenXR world frame ではなく、grip 開始時の HMD yaw-only frame を基準にした値です。

入力:

```text
/vr/left/pose_relative
/vr/right/pose_relative
/vr/left/grip
/vr/right/grip
```

### Anchor Capture

各腕ごとに grip が threshold を超えた最初の周期で anchor を取ります。

```text
anchor_vr_pose    = current controller relative pose
anchor_robot_pose = current robot EE pose from TF
```

Grip を離すと anchor はクリアされます。

sender 側の HMD relative delta は grip 開始時にほぼゼロになるため、この anchor は robot EE の現在位置を固定するためのロボット側 anchor として機能します。

### Position Mapping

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

### Orientation Mapping

Relative mode は controller の回転差分も使えます。

基本:

```python
q_delta = inv(anchor_vr_q) * current_vr_q    # local mode
```

その後、以下のどちらかで robot 側へ写像します。

- `orientation_mapping_method: "rotvec"`
- それ以外: quaternion basis change + slerp

現在の設定では `rotvec` が使われます。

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

## HMD Absolute Mode

HMD absolute mode は `/vr/head/pose` から body frame を推定し、controller absolute pose を body frame 内の手位置として扱います。

入力:

```text
/vr/head/pose
/vr/left/pose_absolute
/vr/right/pose_absolute
/vr/left/grip
/vr/right/grip
```

### Body Frame Estimation

HMD pose の yaw のみを使うのがデフォルトです。

```python
head_pos = pose_position(head_pose)
head_rot = quat_to_matrix(head_q)
yaw = extract_yaw(head_rot)
body_rot = rotation_matrix_from_yaw(yaw)
body_origin = head_pos + body_rot @ body_anchor_offset
```

設定:

```yaml
hmd_absolute:
  use_head_yaw_only: true
  body_anchor_offset: [0.0, -0.18, 0.08]
```

Yaw のみを使う理由は、HMD を上下に向けたり少し傾けたりしても、body frame が大きく崩れないようにするためです。

### Controller Pose In Body Frame

```python
controller_pos_body = body_rot.T @ (controller_pos_world - body_origin)
controller_rot_body = body_rot.T @ controller_rot_world
```

Debug topic:

```text
/debug/hmd_absolute/left_controller_body_pose
/debug/hmd_absolute/right_controller_body_pose
```

この frame では:

```text
+X: body forward
+Y: body left
+Z: up
```

### Calibration

Right A button で calibration します。

保存するもの:

```text
calibrated_body_frame_world
calibrated_left_controller_pose_body
calibrated_right_controller_pose_body
calibrated_left_robot_ee_pose
calibrated_right_robot_ee_pose
```

現在は home pose 前提の calibration です。

```yaml
hmd_absolute:
  require_home_pose_for_calibration: true
  home_calibration_tolerance_rad: 0.15
```

Calibration 時の想定:

1. ロボットを home posture にする
2. 人も腕をまっすぐ下ろした姿勢を取る
3. HMD を体の正面方向に向ける
4. 右 A ボタンを押す

Calibration 成功時には、以下が log されます。

```text
position_mapping_mode
head_yaw
left_hmd_to_controller
right_hmd_to_controller
left_shoulder_to_controller_len
right_shoulder_to_controller_len
```

## HMD Absolute Position Mapping: `calibrated_delta`

`position_mapping_mode: "calibrated_delta"` は、calibration 時の controller body position からの差分を robot EE に加えます。

```python
controller_delta_body = current_controller_body - calibrated_controller_body
target_position = calibrated_robot_ee_position + position_scale_xyz * controller_delta_body
```

この方式は素直ですが、腕の向きや肩からの radial direction をあまり使いません。

## HMD Absolute Position Mapping: Direct Body Offset

`use_calibrated_controller_origin: false` の場合は、calibration 差分ではなく controller body position そのものを使います。

```python
target_position = hand_body_offset + position_scale_xyz * controller_pos_body
```

設定:

```yaml
hmd_absolute:
  use_calibrated_controller_origin: false
  left_hand_body_offset: [0.25, 0.25, -0.25]
  right_hand_body_offset: [0.25, -0.25, -0.25]
```

この方式は現在の主用途ではありません。

## HMD Absolute Position Mapping: `arm_vector`

現在のデフォルトです。

```yaml
hmd_absolute:
  position_mapping_mode: "arm_vector"
```

狙い:

- Calibration 時の「腕を下ろした姿勢」を robot home posture と対応させる
- HMD/body frame 内の肩から controller への方向を、robot shoulder から EE への方向として使う
- HMD と同じ高さで controller を前に向けると robot 腕も前へ伸びる
- HMD と同じ高さで controller を左右に広げると robot 腕も横に広がる

### Human Arm Vector

左右の仮想肩位置:

```yaml
left_shoulder_body_offset: [0.0, 0.18, 0.0]
right_shoulder_body_offset: [0.0, -0.18, 0.0]
```

Body frame 内で:

```python
calibrated_human_vec = calibrated_controller_body - shoulder_body
current_human_vec = current_controller_body - shoulder_body
```

### Robot Shoulder Estimate

Calibration 時の robot EE position と、設定された robot arm reach から robot shoulder を逆算します。

```python
calibrated_direction = normalize(calibrated_human_vec)
robot_shoulder = calibrated_robot_ee_position - robot_reach * calibrated_direction
```

設定:

```yaml
left_robot_arm_reach_m: 0.55
right_robot_arm_reach_m: 0.55
```

### Target Position

現在の controller 方向を使って target EE を作ります。

```python
current_direction = normalize(current_human_vec)
target_position = robot_shoulder + robot_reach * length_ratio * current_direction
```

`use_controller_arm_length_ratio: true` の場合、controller が肩から遠い/近いことも少し反映します。

```yaml
use_controller_arm_length_ratio: true
arm_length_ratio_limits: [0.65, 1.15]
```

`arm_length_ratio_limits` は、人側の距離変化で robot arm が伸び縮みしすぎるのを抑えます。

## Orientation Modes

HMD absolute mode の姿勢は `orientation_mode` で切り替えます。

### `keep_current`

Calibration 時の robot EE orientation を維持します。

```yaml
orientation_mode: "keep_current"
rotation_scale: 0.0
```

```python
target_orientation = calibrated_robot_ee_orientation
```

位置写像だけを検証したい場合はこの mode が一番安定します。

### `controller_delta`

現在のデフォルトです。

Calibration 時の controller body orientation からの差分だけを robot EE に反映します。

```python
delta_q = current_controller_q_body * inverse(calibrated_controller_q_body)
scaled_delta = slerp(identity, delta_q, rotation_scale)
target_q = calibrated_robot_ee_q * scaled_delta
```

初期設定では `rotation_scale: 0.5` から始め、動作を見ながら 1.0 に近づけます。

### `controller_absolute`

Controller body orientation を absolute orientation として使います。

```python
target_q = slerp(calibrated_robot_ee_q, controller_body_q, rotation_scale)
```

姿勢が calibration 姿勢に対する差分ではなく controller body frame の絶対姿勢寄りになるため、不安定になりやすく、デフォルトにはしていません。
