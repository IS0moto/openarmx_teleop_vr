import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    # Paths
    pkg_teleop = get_package_share_directory('openarmx_teleop_vr')
    
    # Arguments
    pkg_description = get_package_share_directory('openarm_description')
    default_urdf = os.path.join(pkg_description, 'urdf', 'robot', 'v10.urdf.xacro')

    urdf_path_arg = DeclareLaunchArgument(
        'urdf_path',
        default_value=default_urdf,
        description='Path to robot URDF file'
    )
    
    # Bridge Node
    bridge_node = Node(
        package='openarmx_teleop_vr',
        executable='openarm_vr_bridge',
        name='openarm_vr_bridge',
        output='screen',
        parameters=[{
            'listen_ip': '127.0.0.1',
            'listen_port': 54002,
            'frame_id': 'world'
        }]
    )
    
    # Teleop Node
    teleop_node = Node(
        package='openarmx_teleop_vr',
        executable='openarmx_teleop_vr_node',
        name='openarm_teleop_vr_node',
        output='screen',
        parameters=[{
            'urdf_path': LaunchConfiguration('urdf_path'),
            'control_rate': 100.0,
            'grip_threshold': 0.5,
            'left_cmd_topic': '/left_joint_trajectory_controller/joint_trajectory',
            'right_cmd_topic': '/right_joint_trajectory_controller/joint_trajectory',
            'left_gripper_cmd_topic': '/left_gripper_controller/commands',
            'right_gripper_cmd_topic': '/right_gripper_controller/commands',
        }]
    )
    
    return LaunchDescription([
        urdf_path_arg,
        bridge_node,
        teleop_node
    ])
