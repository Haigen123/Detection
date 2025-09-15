#!/usr/bin/env python3
"""
Mission Controller for robot_bringup package
Now listens to /cmd_vel (from Nav2 or itself) and can enforce safety.
Also relays /cmd_vel -> /robot/cmd_vel for motor controllers.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup

import yaml
import time
from enum import Enum
from typing import List, Dict, Any
import math

# ROS2 message types
from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import String, Bool
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry


class MissionState(Enum):
    IDLE = "idle"
    PLANNING = "planning"
    NAVIGATING = "navigating"
    AT_WAYPOINT = "at_waypoint"
    EXECUTING_TASK = "executing_task"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    EMERGENCY_STOP = "emergency_stop"


class MissionController(Node):
    def __init__(self):
        super().__init__('mission_controller')

        # Callback group for async clients/subs
        self.callback_group = ReentrantCallbackGroup()

        # State variables
        self.current_state = MissionState.IDLE
        self.current_waypoint_index = 0
        self.waypoints: List[Dict[str, Any]] = []
        self.mission_start_time = None
        self.task_start_time = None
        self.is_paused = False
        self.emergency_stop = False
        self.battery_level = 100.0
        self.current_pose = None
        self.obstacle_detected = False

        # Declare parameters
        self.declare_parameters()

        # Setup ROS 2 interfaces
        self.setup_action_clients()
        self.setup_publishers()
        self.setup_subscribers()
        self.setup_timers()

        # Load mission waypoints
        self.load_mission_config()

        self.get_logger().info("✅ Mission Controller initialized")

    # ---------------- Parameters ----------------
    def declare_parameters(self):
        self.declare_parameter('waypoints_file', 'config/mission_waypoints.yaml')
        self.declare_parameter('loop_mission', True)
        self.declare_parameter('mission_timeout', 600.0)
        self.declare_parameter('auto_start', False)
        self.declare_parameter('max_linear_vel', 0.3)
        self.declare_parameter('max_angular_vel', 0.5)
        self.declare_parameter('battery_threshold', 20.0)
        self.declare_parameter('obstacle_distance', 0.5)

    # ---------------- ROS Setup ----------------
    def setup_action_clients(self):
        self.nav_to_pose_client = ActionClient(
            self, NavigateToPose, 'navigate_to_pose',
            callback_group=self.callback_group
        )

    def setup_publishers(self):
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.cmd_vel_relay_pub = self.create_publisher(Twist, 'robot/cmd_vel', 10)
        self.mission_status_pub = self.create_publisher(String, 'mission/status', 10)
        self.emergency_stop_pub = self.create_publisher(Bool, 'emergency_stop', 10)

    def setup_subscribers(self):
        self.odom_sub = self.create_subscription(
            Odometry, 'odom', self.odometry_callback, 10,
            callback_group=self.callback_group
        )
        self.laser_sub = self.create_subscription(
            LaserScan, 'scan', self.laser_callback, 10,
            callback_group=self.callback_group
        )
        self.mission_cmd_sub = self.create_subscription(
            String, 'mission/command', self.mission_command_callback, 10,
            callback_group=self.callback_group
        )
        # ✅ Listen to /cmd_vel
        self.cmd_vel_sub = self.create_subscription(
            Twist, 'cmd_vel', self.cmd_vel_callback, 10,
            callback_group=self.callback_group
        )

    def setup_timers(self):
        self.mission_timer = self.create_timer(1.0, self.mission_callback)
        self.status_timer = self.create_timer(0.5, self.publish_status)

    # ---------------- Waypoints ----------------
    def load_mission_config(self):
        try:
            waypoints_file = self.get_parameter('waypoints_file').value
            from ament_index_python.packages import get_package_share_directory
            pkg_dir = get_package_share_directory('robot_bringup')
            waypoints_path = f"{pkg_dir}/{waypoints_file}"
            with open(waypoints_path, 'r') as file:
                config = yaml.safe_load(file)
                self.waypoints = config.get('waypoints', [])
                self.get_logger().info(f"📌 Loaded {len(self.waypoints)} waypoints")
        except Exception as e:
            self.get_logger().error(f"Failed to load waypoints: {e}")
            self.waypoints = []

    def create_pose_stamped(self, waypoint: Dict[str, Any]) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = float(waypoint.get('x', 0.0))
        pose.pose.position.y = float(waypoint.get('y', 0.0))
        pose.pose.position.z = 0.0
        yaw = float(waypoint.get('yaw', 0.0))
        pose.pose.orientation.z = math.sin(yaw / 2.0)
        pose.pose.orientation.w = math.cos(yaw / 2.0)
        return pose

    # ---------------- Navigation ----------------
    def navigate_to_waypoint(self, waypoint_index: int) -> bool:
        if waypoint_index >= len(self.waypoints):
            return False
        waypoint = self.waypoints[waypoint_index]
        pose = self.create_pose_stamped(waypoint)
        if not self.nav_to_pose_client.wait_for_server(timeout_sec=3.0):
            self.get_logger().error("Nav2 not available")
            return False
        goal = NavigateToPose.Goal()
        goal.pose = pose
        waypoint_name = waypoint.get('name', f'waypoint_{waypoint_index}')
        self.get_logger().info(f"🚀 Navigating to: {waypoint_name}")
        future = self.nav_to_pose_client.send_goal_async(goal)
        future.add_done_callback(self.navigation_response_callback)
        self.current_state = MissionState.NAVIGATING
        return True

    def navigation_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Navigation goal rejected")
            self.current_state = MissionState.FAILED
            return
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.navigation_result_callback)

    def navigation_result_callback(self, future):
        result = future.result().result
        if result:
            self.get_logger().info("✅ Reached waypoint")
            self.current_state = MissionState.AT_WAYPOINT
            self.task_start_time = time.time()
        else:
            self.get_logger().warn("⚠️ Navigation failed")
            self.current_state = MissionState.FAILED

    # ---------------- Tasks ----------------
    def execute_waypoint_task(self):
        if self.current_waypoint_index >= len(self.waypoints):
            return
        waypoint = self.waypoints[self.current_waypoint_index]
        task_duration = waypoint.get('duration', 2.0)
        task_type = waypoint.get('task', 'wait')
        if self.task_start_time and (time.time() - self.task_start_time) >= task_duration:
            self.get_logger().info(f"Task '{task_type}' completed")
            self.advance_to_next_waypoint()
            return
        self.current_state = MissionState.EXECUTING_TASK
        if task_type == 'scan':
            twist = Twist()
            twist.angular.z = 0.3
            self.cmd_vel_pub.publish(twist)
        else:  # wait or unknown
            self.cmd_vel_pub.publish(Twist())

    def advance_to_next_waypoint(self):
        self.current_waypoint_index += 1
        if self.current_waypoint_index >= len(self.waypoints):
            if self.get_parameter('loop_mission').value:
                self.current_waypoint_index = 0
                self.mission_start_time = time.time()
                self.current_state = MissionState.PLANNING
                self.get_logger().info("🔄 Mission loop restarting")
            else:
                self.current_state = MissionState.COMPLETED
                self.get_logger().info("🏁 Mission completed")
        else:
            self.current_state = MissionState.PLANNING

    # ---------------- State Machine ----------------
    def mission_callback(self):
        if self.emergency_stop or self.is_paused:
            return
        mission_timeout = self.get_parameter('mission_timeout').value
        if self.mission_start_time and (time.time() - self.mission_start_time) > mission_timeout:
            self.current_state = MissionState.FAILED
            self.get_logger().warn("⏳ Mission timeout")
            return
        if self.check_safety_conditions():
            self.emergency_stop_mission()
            return
        if self.current_state == MissionState.IDLE:
            if self.get_parameter('auto_start').value and self.waypoints:
                self.start_mission()
        elif self.current_state == MissionState.PLANNING:
            self.navigate_to_waypoint(self.current_waypoint_index)
        elif self.current_state == MissionState.AT_WAYPOINT:
            self.execute_waypoint_task()
        elif self.current_state in [MissionState.COMPLETED, MissionState.FAILED]:
            self.cmd_vel_pub.publish(Twist())

    # ---------------- Safety ----------------
    def check_safety_conditions(self) -> bool:
        if self.battery_level < self.get_parameter('battery_threshold').value:
            self.get_logger().error("🔋 Battery too low!")
            return True
        return False

    def emergency_stop_mission(self):
        self.emergency_stop = True
        self.current_state = MissionState.EMERGENCY_STOP
        stop_twist = Twist()
        self.cmd_vel_pub.publish(stop_twist)
        self.cmd_vel_relay_pub.publish(stop_twist)
        emergency_msg = Bool()
        emergency_msg.data = True
        self.emergency_stop_pub.publish(emergency_msg)
        self.get_logger().error("🛑 EMERGENCY STOP ACTIVATED")

    # ---------------- Callbacks ----------------
    def odometry_callback(self, msg):
        self.current_pose = msg.pose.pose

    def laser_callback(self, msg):
        try:
            front_ranges = msg.ranges[len(msg.ranges)//4:3*len(msg.ranges)//4]
            min_distance = min(r for r in front_ranges if r > msg.range_min and r < msg.range_max)
            self.obstacle_detected = min_distance < self.get_parameter('obstacle_distance').value
        except ValueError:
            self.obstacle_detected = False

    def mission_command_callback(self, msg):
        cmd = msg.data.lower()
        if cmd == 'start':
            self.start_mission()
        elif cmd == 'pause':
            self.pause_mission()
        elif cmd == 'resume':
            self.resume_mission()
        elif cmd == 'stop':
            self.stop_mission()
        elif cmd == 'emergency_stop':
            self.emergency_stop_mission()
        else:
            self.get_logger().warn(f"Unknown command: {cmd}")

    def cmd_vel_callback(self, msg: Twist):
        """Listen to /cmd_vel and relay to robot motors"""
        self.get_logger().debug(
            f"cmd_vel received: linear=({msg.linear.x:.2f}), angular=({msg.angular.z:.2f})"
        )
        if not self.emergency_stop:
            # Relay to motor driver topic
            self.cmd_vel_relay_pub.publish(msg)

    # ---------------- Mission Control ----------------
    def start_mission(self):
        if not self.waypoints:
            self.get_logger().error("No waypoints to execute")
            return
        self.mission_start_time = time.time()
        self.current_waypoint_index = 0
        self.current_state = MissionState.PLANNING
        self.is_paused = False
        self.emergency_stop = False
        self.get_logger().info("▶️ Starting mission")

    def pause_mission(self):
        self.is_paused = True
        self.current_state = MissionState.PAUSED
        self.cmd_vel_pub.publish(Twist())
        self.get_logger().info("⏸️ Mission paused")

    def resume_mission(self):
        self.is_paused = False
        if self.current_state == MissionState.PAUSED:
            self.current_state = MissionState.PLANNING
        self.get_logger().info("⏯️ Mission resumed")

    def stop_mission(self):
        self.current_state = MissionState.IDLE
        self.is_paused = False
        self.mission_start_time = None
        self.current_waypoint_index = 0
        self.cmd_vel_pub.publish(Twist())
        self.get_logger().info("⏹️ Mission stopped")

    def publish_status(self):
        status_msg = String()
        status_msg.data = f"{self.current_state.value}|{self.current_waypoint_index}|{len(self.waypoints)}"
        self.mission_status_pub.publish(status_msg)


def main(args=None):
    rclpy.init(args=args)
    node = MissionController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

