from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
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

    bridge_node = Node(
        package="openarmx_teleop_vr",
        executable="openarm_vr_bridge",
        name="openarm_vr_bridge",
        output="screen",
        parameters=[{
            "listen_ip": "127.0.0.1",
            "listen_port": 54002,
            "frame_id": "world",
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
        bridge_node,
        teleop_node,
    ])
