"""Launch MPPI with path following or direct velocity output."""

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
        share = Path(get_package_share_directory('gmppi_local_planner'))
        config = share / 'config' / config

    output_mode = LaunchConfiguration('output_mode').perform(context)
    sim_time = {
        'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
    }
    follower_nodes = []
    if output_mode == 'path':
        local_planner_config = Path(get_package_share_directory('local_planner')) / 'config'
        follower_config = local_planner_config / LaunchConfiguration(
            'follower_config').perform(context)
        follower_nodes.append(Node(
            package='local_planner', executable='pathFollower', name='pathFollower',
            output='screen', parameters=[str(follower_config), sim_time],
        ))
    return [
        Node(
            package='gmppi_local_planner', executable='gmppi_local_planner_node',
            name='gmppi_local_planner_node', output='screen',
            parameters=[str(config), sim_time, {
                'output_mode': output_mode,
                'obstacle_snapshot_enabled': ParameterValue(
                    LaunchConfiguration('obstacle_snapshot_enabled'), value_type=bool),
            }],
        ),
        *follower_nodes,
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
        DeclareLaunchArgument('follower_config', default_value='d1m.yaml'),
        DeclareLaunchArgument('output_mode', default_value='path', choices=['path', 'cmd_vel']),
        DeclareLaunchArgument('obstacle_snapshot_enabled', default_value='false'),
        OpaqueFunction(function=launch_nodes),
    ])
