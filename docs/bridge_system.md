# Bridge System

このファイルは、Quest2/OpenXR sender から ROS 2 topic へ変換する bridge 周りの仕様をまとめます。

## Components

### `quest2_openxr_logger/openxr_relative_sender`

外部リポジトリ側の OpenXR sender です。

主な役割:

- Quest/OpenXR から HMD pose、左右 controller pose、入力値を読む
- relative teleop 用の controller delta pose を生成する
- hmd absolute 用の controller absolute pose も packet に入れる
- relative teleop 用に、HMD yaw-only 座標系へ変換済みの controller delta pose も packet に入れる
- UDP で `VrRelativeTeleopPacketV2` を送る

現在の packet size は `256 bytes` です。

### `openarm_vr_bridge.py`

このリポジトリ側の ROS 2 bridge です。

主な役割:

- UDP `OVR2` packet を受信
- packet size が現在の 256 byte layout と一致することを確認
- relative / absolute / HMD / input topic を publish

## UDP Packet

現在の `VrRelativeTeleopPacketV2` の意味的な layout は次の通りです。

```text
magic                         uint32  'OVR2'
version                       uint16  2
packet_size                   uint16  sizeof(packet)
seq                           uint32
timestamp_sec                 double

hmd_abs_pos_world             float[3]
hmd_abs_quat_world_xyzw       float[4]

left_delta_pos_world          float[3]
left_delta_rot_world_xyzw     float[4]
left_delta_pos_hmd            float[3]
left_delta_rot_hmd_xyzw       float[4]
left_abs_pos_world            float[3]
left_abs_rot_world_xyzw       float[4]
left_grip                     float
left_trigger                  float
left_thumbstick               float[2]
left_buttons                  uint8

right_delta_pos_world         float[3]
right_delta_rot_world_xyzw    float[4]
right_delta_pos_hmd           float[3]
right_delta_rot_hmd_xyzw      float[4]
right_abs_pos_world           float[3]
right_abs_rot_world_xyzw      float[4]
right_grip                    float
right_trigger                 float
right_thumbstick              float[2]
right_buttons                 uint8

reserved                      uint16

crc32                         uint32
```

Button bit layout:

```text
right_buttons bit 0: A
right_buttons bit 1: B
right_buttons bit 2: Menu

left_buttons bit 0: X
left_buttons bit 1: Y
left_buttons bit 2: Menu
```

## Packet Size

`openarm_vr_bridge.py` は現在の 256 byte packet のみを読みます。

| Packet | Size | 内容 |
|---|---:|---|
| hmd_relative | 256 | absolute + HMD-yaw controller delta pose |

`/vr/left/pose_relative` と `/vr/right/pose_relative` には `*_delta_pos_hmd` / `*_delta_rot_hmd_xyzw` を publish します。これにより relative mode の IK target は、OpenXR room/world frame ではなく、grip 開始時の HMD yaw-only frame を基準に生成されます。

## ROS 2 Topics Published By Bridge

### Pose

| Topic | Type | Packet source | 用途 |
|---|---|---|---|
| `/vr/head/pose` | `geometry_msgs/PoseStamped` | `hmd_abs_pos_world`, `hmd_abs_quat_world_xyzw` | HMD/body frame 推定 |
| `/vr/left/pose_relative` | `geometry_msgs/PoseStamped` | `left_delta_*_hmd` on 256 byte packet | `relative` mode |
| `/vr/right/pose_relative` | `geometry_msgs/PoseStamped` | `right_delta_*_hmd` on 256 byte packet | `relative` mode |
| `/vr/left/pose_absolute` | `geometry_msgs/PoseStamped` | `left_abs_*_world` | `hmd_absolute` mode |
| `/vr/right/pose_absolute` | `geometry_msgs/PoseStamped` | `right_abs_*_world` | `hmd_absolute` mode |

### Inputs

| Topic | Type | 内容 |
|---|---|---|
| `/vr/left/grip` | `std_msgs/Float32` | left grip value |
| `/vr/right/grip` | `std_msgs/Float32` | right grip value |
| `/vr/left/trigger` | `std_msgs/Float32` | left trigger value |
| `/vr/right/trigger` | `std_msgs/Float32` | right trigger value |
| `/vr/left/thumbstick` | `geometry_msgs/Vector3` | x/y thumbstick, z=0 |
| `/vr/right/thumbstick` | `geometry_msgs/Vector3` | x/y thumbstick, z=0 |
| `/vr/right/button_a` | `std_msgs/Bool` | A |
| `/vr/right/button_b` | `std_msgs/Bool` | B |
| `/vr/left/button_x` | `std_msgs/Bool` | X |
| `/vr/left/button_y` | `std_msgs/Bool` | Y |
| `/vr/right/button_menu` | `std_msgs/Bool` | right menu |
| `/vr/left/button_menu` | `std_msgs/Bool` | left menu |

Button topics are latched in the bridge: they are only published when the button state changes.

## Coordinate Normalization

Bridge は packet の値をそのまま `frame_id: world` で publish します。256 byte packet の relative pose は sender 側ですでに HMD yaw-only frame に回転済みですが、軸の定義は OpenXR と同じく `+X right, +Y up, +Z backward` です。

`openarmx_teleop_vr_node.py` 側で `vr_normalize_input_pose: true` の場合、次の matrix で VR/OpenXR pose を ROS/RViz 系に正規化します。

```yaml
vr_input_position_matrix:
  [0.0, 0.0, -1.0,
   -1.0, 0.0, 0.0,
   0.0, 1.0, 0.0]
```

現在の想定:

```text
raw OpenXR: +X right, +Y up, +Z backward
normalized: +X forward, +Y left, +Z up
```

以降の mapping docs の X/Y/Z は、基本的にこの normalized frame で説明します。256 byte packet の relative pose も teleop node 側で同じ matrix により `+X forward, +Y left, +Z up` へ正規化されてから IK target へ渡されます。

## Topic Consumption By Teleop Node

`relative` mode:

```yaml
vr_left_pose_topic: "/vr/left/pose_relative"
vr_right_pose_topic: "/vr/right/pose_relative"
```

`hmd_absolute` mode:

```yaml
hmd_absolute:
  left_pose_topic: "/vr/left/pose_absolute"
  right_pose_topic: "/vr/right/pose_absolute"
```

この分離により、`relative` mode は relative pose を使い、`hmd_absolute` mode は absolute pose を使います。
