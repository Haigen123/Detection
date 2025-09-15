#!/usr/bin/env python3
"""
Unified Autonomous Launch
- SLAM
- Nav2
- Mission Controller
- RViz
"""

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    bringup_dir = get_package_share_directory('robot_bringup')
    nav2_dir = get_package_share_directory('nav2_bringup')

    slam_params = os.path.join(bringup_dir, 'config', 'slam_toolbox_params.yaml')
    nav2_params = os.path.join(bringup_dir, 'config', 'nav2_params.yaml')
    rviz_config = os.path.join(os.path.expanduser('~/robot_rviz'), 'robot_navigation.rviz')

    return LaunchDescription([
        # TFs
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=["0", "0", "0.06", "0", "0", "0", "base_footprint", "base_link"],
            name='static_tf_base_footprint_to_base_link'
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=["0.10", "0", "0.15", "0", "0", "0", "base_link", "laser_frame"],
            name='static_tf_base_to_laser'
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=["0", "0", "0.05", "0", "0", "0", "base_link", "imu_link"],
            name='static_tf_base_to_imu'
        ),

        # SLAM
        Node(
            package='slam_toolbox',
            executable='sync_slam_toolbox_node',
            name='slam_toolbox',
            output='screen',
            parameters=[slam_params],
            remappings=[('/odom', '/slam_odom')]
        ),

        # Nav2
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_dir, 'launch', 'navigation_launch.py')
            ),
            launch_arguments={
                'params_file': nav2_params,
                'use_sim_time': 'false',
                'autostart': 'true'
            }.items()
        ),

        # Mission Controller
        Node(
            package='robot_bringup',
            executable='mission_controller',
            name='mission_controller',
            output='screen'
        ),

        # RViz2
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config],
            output='screen',
            parameters=[{'use_sim_time': False}]
        )
    ])

