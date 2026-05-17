# Safety And Components

このファイルは、teleop node の安全機構と周辺コンポーネントをまとめます。

## Main Node

`openarmx_teleop_vr_node.py` が中心です。

主な責務:

- VR topic を購読
- relative / hmd absolute mapping を選択
- target `PoseStamped` を生成
- MoveIt `/compute_ik` を呼ぶ
- joint command に safety filter をかける
- `JointTrajectory` を publish
- gripper action を trigger から制御

## Grip Gating

腕の motion command は grip 中だけ更新されます。

```yaml
grip_threshold: 0.5
hmd_absolute.require_grip: true
```

動作:

- grip <= threshold: その腕の command update は停止
- grip > threshold: mapping と IK を実行
- grip release: anchor をクリア

Relative mode では grip 開始時に relative anchor を取ります。

HMD absolute mode では、デフォルトで `recapture_on_grip_start: false` です。これは、home calibration で得た腕ベクトルを有効に使うためです。

## Button Operations

| Button | Mode | 動作 |
|---|---|---|
| Right A | `hmd_absolute` | HMD absolute calibration |
| Right A | `relative` | relative anchors clear |
| Right B | both | home joint motion request |
| Left X | both | anchors clear |
| Left Y | both | hands-up joint motion request |

Home / hands-up motion は grip 入力が入るとキャンセルされます。

## HMD Absolute Calibration Safety

現在の HMD absolute calibration は home posture 前提です。

```yaml
hmd_absolute:
  require_home_pose_for_calibration: true
  home_calibration_tolerance_rad: 0.15
```

A button を押した時に、現在の `/joint_states` が `home_left_joint_positions` / `home_right_joint_positions` に十分近いか確認します。

条件を満たさない場合:

- calibration は実行しない
- warning を出す

## Input Pose Validation

`enable_input_safety: true` の場合、VR pose に対して以下を確認します。

- position / orientation に NaN / inf がない
- quaternion norm が小さすぎない
- controller pose が古すぎない
- controller linear velocity が大きすぎない
- 任意で linear acceleration も見る

主な設定:

```yaml
enable_input_safety: true
max_vr_pose_age_sec: 0.25
max_vr_linear_velocity_mps: 5.0
max_vr_linear_accel_mps2: 0.0
```

`max_vr_linear_accel_mps2: 0.0` は acceleration rejection 無効を意味します。

## Stale Data Handling

次の入力が古い場合、command update を止めます。

- `/joint_states`
- `/vr/head/pose`
- controller pose
- trigger input

設定:

```yaml
max_joint_state_age_sec: 0.5
max_vr_pose_age_sec: 0.25
max_trigger_age_sec: 0.5
```

Trigger が stale の場合、gripper は open 側に倒します。

## Workspace Limit

IK target pose の position が workspace 内か確認します。

```yaml
workspace_min_xyz: [-1.0, -1.0, -0.2]
workspace_max_xyz: [1.0, 1.0, 1.2]
workspace_violation_behavior: "reject"  # reject | clamp
```

`reject`:

- workspace 外 target は捨てる
- command は更新しない

`clamp`:

- workspace 内へ position を clamp する

## MoveIt IK

IK backend:

```text
openarm_moveit_ik_backend.py
```

使う service:

```yaml
ik_service_name: "/compute_ik"
ik_timeout_sec: 0.05
enable_collision_aware_ik: true
```

左右 group / EE:

```yaml
left_moveit_group: "left_arm"
right_moveit_group: "right_arm"
left_ee_frame: "openarm_left_hand"
right_ee_frame: "openarm_right_hand"
```

IK が失敗した場合:

- command は publish しない
- 前回 command を保持する

## IK Seed Policy

IK request に渡す seed joint state は設定できます。

```yaml
moveit_ik:
  seed_policy: "last_command"  # current_joint_state | last_command | home
```

意味:

- `current_joint_state`: 受信した `/joint_states` をそのまま使う
- `last_command`: 直近に publish した command を優先して seed にする
- `home`: home joint positions を seed にする

現在のデフォルトは `last_command` です。IK 解が急に別姿勢へ飛ぶのを減らす狙いです。

## Joint Limit And Step Limit

IK solution はそのまま publish せず、joint safety filter を通します。

設定:

```yaml
max_joint_step_rad: 0.05
joint_limit_margin_rad: 0.10
joint_limit_stop_margin_rad: 0.0
joint_limit_min_step_scale: 0.1
```

処理:

1. hard joint limit 外の IK solution は reject
2. joint limit に近いほど step size を小さくする
3. 1周期あたりの joint step を `max_joint_step_rad` 以内に制限
4. limit 内に clamp して publish

Joint limit は左右それぞれ設定されています。

```yaml
left_joint_lower_limits: [...]
left_joint_upper_limits: [...]
right_joint_lower_limits: [...]
right_joint_upper_limits: [...]
```

## Controller Subscriber Check

```yaml
require_arm_controller_subscribers: true
```

有効な場合、JointTrajectory publisher に subscriber がいなければ command update を止めます。

出力:

```text
/left_joint_trajectory_controller/joint_trajectory
/right_joint_trajectory_controller/joint_trajectory
```

## Gripper Component

Gripper は arm command とは分離されています。

実装:

```text
openarm_gripper_action.py
```

入力:

```text
/vr/left/trigger
/vr/right/trigger
```

出力:

```yaml
left_gripper_action_name: "/left_gripper_controller/gripper_cmd"
right_gripper_action_name: "/right_gripper_controller/gripper_cmd"
```

Trigger mapping:

```python
position = open_position + trigger * (closed_position - open_position)
```

設定:

```yaml
enable_gripper: true
gripper_open_position: 0.044
gripper_closed_position: 0.0
gripper_max_effort: 333.0
gripper_command_rate_hz: 20.0
gripper_command_position_tolerance: 0.001
```

Gripper action server が未接続の場合は warning を出し、arm command とは独立して動作します。

## Debug Topics

### HMD Absolute Debug

```text
/debug/hmd_absolute/body_frame
/debug/hmd_absolute/left_target_pose
/debug/hmd_absolute/right_target_pose
/debug/hmd_absolute/left_controller_body_pose
/debug/hmd_absolute/right_controller_body_pose
```

すべて `geometry_msgs/PoseStamped` です。

### Controller Axis Markers

```yaml
enable_vr_debug_markers: true
vr_left_debug_marker_topic: "/debug/vr/left_controller_axes"
vr_right_debug_marker_topic: "/debug/vr/right_controller_axes"
```

`visualization_msgs/MarkerArray` で controller の X/Y/Z 軸を RViz 上に表示します。

## Configuration File

主な設定ファイル:

```text
openarmx_teleop_vr/config/teleop_params.yaml
```

Launch:

```bash
ros2 launch openarmx_teleop_vr teleop_vr.launch.py
```

Bridge も同時に起動する場合:

```bash
ros2 launch openarmx_teleop_vr openarm_teleop.launch.py
```

Mode を変える場合は、`teleop_params.yaml` を編集するか、別の YAML を用意して `config_file` で渡します。

```bash
ros2 launch openarmx_teleop_vr openarm_teleop.launch.py \
  config_file:=/path/to/teleop_params_relative.yaml
```
