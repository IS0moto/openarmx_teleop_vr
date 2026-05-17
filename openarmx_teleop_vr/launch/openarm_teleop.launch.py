from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config_file_arg = DeclareLaunchArgument(
        "config_file",
        default_value=PathJoinSubstitution([
            FindPackageShare("openarmx_teleop_vr"),
            "config",
            "teleop_params.yaml",
        ]),
        description="Path to OpenArm VR teleop configuration",
    )
    bridge_listen_ip_arg = DeclareLaunchArgument(
        "bridge_listen_ip",
        default_value="0.0.0.0",
        description="UDP listen address for the Quest/OpenXR bridge",
    )
    bridge_listen_port_arg = DeclareLaunchArgument(
        "bridge_listen_port",
        default_value="54002",
        description="UDP listen port for the Quest/OpenXR bridge",
    )
    bridge_frame_id_arg = DeclareLaunchArgument(
        "bridge_frame_id",
        default_value="world",
        description="Frame id for raw VR poses published by the bridge",
    )

    bridge_node = Node(
        package="openarmx_teleop_vr",
        executable="openarm_vr_bridge",
        name="openarm_vr_bridge",
        output="screen",
        parameters=[{
            "listen_ip": LaunchConfiguration("bridge_listen_ip"),
            "listen_port": ParameterValue(LaunchConfiguration("bridge_listen_port"), value_type=int),
            "frame_id": LaunchConfiguration("bridge_frame_id"),
        }],
    )

    teleop_node = Node(
        package="openarmx_teleop_vr",
        executable="openarmx_teleop_vr_node",
        name="openarmx_teleop_vr_node",
        output="screen",
        parameters=[LaunchConfiguration("config_file")],
    )

    return LaunchDescription([
        config_file_arg,
        bridge_listen_ip_arg,
        bridge_listen_port_arg,
        bridge_frame_id_arg,
        bridge_node,
        teleop_node,
    ])
