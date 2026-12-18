"""Launch the standalone MPPI adapter and the navigation command guard."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_nodes(context):
    """Resolve the selected profile and construct the launch actions."""
    config = Path(LaunchConfiguration('config').perform(context))
    if not config.is_absolute():
        share = Path(get_package_share_directory('mppi_local_planner'))
        config = share / 'config' / config

    legacy_share = Path(get_package_share_directory('local_planner'))
    safety_file = legacy_share / 'config' / 'navigation_safety.yaml'
    guard_parameters = [str(safety_file)] if safety_file.is_file() else []
    sim_time = {
        'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
    }
    return [
        Node(
            package='mppi_local_planner', executable='mppi_local_planner_node',
            name='mppi_local_planner_node', output='screen',
            parameters=[str(config), sim_time, {
                'obstacle_snapshot_enabled': ParameterValue(
                    LaunchConfiguration('obstacle_snapshot_enabled'), value_type=bool),
            }],
        ),
        Node(
            package='local_planner', executable='cmd_vel_guard', name='cmd_vel_guard',
            output='screen', parameters=[*guard_parameters, str(config), sim_time],
        ),
        Node(
            package='tf2_ros', executable='static_transform_publisher',
            name='static_transform_publisher',
            arguments=['--frame-id', 'map', '--child-frame-id', 'gravity'],
            parameters=[sim_time],
        ),
        Node(
            package='rviz2', executable='rviz2', name='rviz2',
            condition=IfCondition(LaunchConfiguration('start_rviz')),
            parameters=[sim_time],
        ),
    ]


def generate_launch_description():
    """Declare the selectable planner profile and launch options."""
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('start_rviz', default_value='false'),
        DeclareLaunchArgument('config', default_value='d1m_mppi.yaml'),
        DeclareLaunchArgument('obstacle_snapshot_enabled', default_value='false'),
        OpaqueFunction(function=launch_nodes),
    ])
