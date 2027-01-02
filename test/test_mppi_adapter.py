"""Exercise the standalone adapter through its public ROS interfaces."""

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest

from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PolygonStamped, PoseStamped, Twist
from inspection_interfaces.srv import LocalPlannerConfigure, NavigationTask
from nav2_msgs.msg import Costmap, CostmapUpdate
from nav_msgs.msg import Odometry, Path as NavPath
from rcl_interfaces.srv import GetParameters, ListParameters
from rcl_interfaces.srv import SetParameters, SetParametersAtomically
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from rclpy.time import Time as RosTime
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py.point_cloud2 import create_cloud
from std_msgs.msg import Bool, Header, Int32, String, UInt8
import yaml


class Adapter:
    """Publish deterministic robot inputs while spinning service and topic callbacks."""

    def __init__(self, process, time_steps, rotated_pose=False, *, odom_frame='map'):
        """Create publishers and observers."""
        self.process = process
        self.time_steps = time_steps
        self.odom_frame = odom_frame
        self.x, self.y, self.z, self.yaw = (
            (1.0, -0.5, 0.3, math.pi / 2) if rotated_pose else (0.0, 0.0, 0.0, 0.0))
        self.vx = 0.0
        self.wz = 0.0
        self.node = rclpy.create_node('mppi_adapter_integration')
        self.odom = self.node.create_publisher(
            Odometry, '/odometry_horizon', qos_profile_sensor_data)
        self.terrain = self.node.create_publisher(
            PointCloud2, '/terrain_map', qos_profile_sensor_data)
        self.health = self.node.create_publisher(DiagnosticArray, '/localization_health', 1)
        self.plan = self.node.create_publisher(NavPath, '/plan', 5)
        self.event_plan = self.node.create_publisher(NavPath, '/multi_map_nav/event_plan', 5)
        self.lease = self.node.create_publisher(
            DiagnosticStatus, '/multi_map_nav/event_path_lease', 5)
        self.gait = self.node.create_publisher(Int32, '/robot_gait_state', 1)
        self.guard = self.node.create_publisher(Bool, '/intent_safety_guard/stop_request', 1)
        self.cmd = self.path = self.state = self.speed = self.policy = self.goal = None
        self.block = self.replan = self.preview = self.clear_preview = None
        self.motion_profile = None
        self.sequence = 0
        self.obstacle = False
        self.side_obstacle = False
        self.terrain_obstacles = []
        self.active_plan = None
        self.active_lease = None

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        for message, topic, qos, attr in [
            (Twist, '/cmd_vel_nav', 1, 'cmd'),
            (NavPath, '/local_path', 5, 'path'),
            (Header, '/local_planner/turn_path_preview', 5, 'preview'),
            (Header, '/local_planner/clear_path_preview', 5, 'clear_preview'),
            (UInt8, '/local_planner/navigation_state', latched, 'state'),
            (String, '/navigation/speed_limit_state', latched, 'speed'),
            (String, '/navigation/obstacle_policy_state', latched, 'policy'),
            (String, '/navigation/motion_profile_state', latched, 'motion_profile'),
            (String, '/local_planner/goal_state', latched, 'goal'),
            (DiagnosticStatus, '/local_planner/motion_block_state', 10, 'block'),
            (DiagnosticStatus, '/local_planner/replan_request', 10, 'replan'),
        ]:
            self.node.create_subscription(
                message, topic, lambda msg, key=attr: setattr(self, key, msg), qos)

    def pulse(self, *, odom_stamp=None):
        """Refresh the synthetic odometry, terrain and localization heartbeat."""
        header = Header(stamp=self.node.get_clock().now().to_msg(), frame_id='map')
        odom_header = Header(
            stamp=header.stamp if odom_stamp is None else odom_stamp, frame_id=self.odom_frame)
        odom = Odometry(header=odom_header, child_frame_id='horizon')
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = self.z
        odom.pose.pose.orientation.z = math.sin(self.yaw / 2)
        odom.pose.pose.orientation.w = math.cos(self.yaw / 2)
        odom.twist.twist.linear.x = self.vx
        odom.twist.twist.angular.z = self.wz
        self.odom.publish(odom)
        points = [(0.0, 2.0, self.z, 1.0)]
        points.extend((x, y, self.z, 0.0) for x, y in self.terrain_obstacles)
        if self.obstacle:
            points.append((self.x + 1.5 * math.cos(self.yaw),
                           self.y + 1.5 * math.sin(self.yaw), self.z, 0.0))
        if self.side_obstacle:
            points.append((self.x + 2.0 * math.sin(self.yaw),
                           self.y - 2.0 * math.cos(self.yaw), self.z, 0.0))
        fields = [
            PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate(('x', 'y', 'z', 'intensity'))
        ]
        self.terrain.publish(create_cloud(header, fields, points))
        self.sequence += 1
        self.health.publish(DiagnosticArray(header=header, status=[
            DiagnosticStatus(name='localization/navigation_health', values=[
                KeyValue(key=name, value=value) for name, value in {
                    'schema_version': '1', 'mode': '1', 'reason': 'test',
                    'source_instance': 'synthetic', 'sequence': str(self.sequence),
                    'state_id': '1',
                }.items()
            ]),
        ]))
        if self.active_plan is not None:
            self.plan.publish(self.active_plan)
        if self.active_lease is not None:
            self.lease.publish(self.active_lease)

    def wait(self, predicate, duration=6.0, *, publish_inputs=True, odom_stamp=None):
        """Spin until the expected state is observed, optionally refreshing inputs."""
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            assert self.process.poll() is None, 'Adapter exited during integration test'
            if publish_inputs:
                self.pulse(odom_stamp=odom_stamp)
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if predicate():
                return True
            time.sleep(0.01)
        return False

    def call(self, service, name, request):
        """Call a service while keeping the sensor input fresh."""
        client = self.node.create_client(service, name)
        try:
            assert self.wait(client.service_is_ready), name
            future = client.call_async(request)
            assert self.wait(future.done), name
            return future.result()
        finally:
            self.node.destroy_client(client)

    def configure(self, segment, follower_first=True, plan=None, planner_only=False,
                  *, speed_limit=0.35):
        """Send the segment to the selected configuration services."""
        request = LocalPlannerConfigure.Request(
            task_id=1, segment_id=segment, arrival_mode='coarse', reset_task_state=segment == 1,
            terminal_xy_tolerance=0.2, terminal_yaw_tolerance=0.3, speed_limit_mps=speed_limit,
            terminal_pose=(plan or self.make_plan()).poses[-1],
        )
        services = ['/local_planner/configure']
        if not planner_only:
            services.insert(0, '/path_follower/configure')
        if not follower_first:
            services.reverse()
        for name in services:
            response = self.call(LocalPlannerConfigure, name, request)
            assert response.success, response.message
        return request

    def make_plan(self, steps=30, *, heading_offset=0.0):
        """Create a straight reference plan with 0.1 m waypoint spacing."""
        plan = NavPath(header=Header(frame_id='map'))
        heading = self.yaw + heading_offset
        for i in range(steps + 1):
            pose = PoseStamped(header=plan.header)
            pose.pose.orientation.z = math.sin(heading / 2)
            pose.pose.orientation.w = math.cos(heading / 2)
            pose.pose.position.x = self.x + i / 10.0 * math.cos(heading)
            pose.pose.position.y = self.y + i / 10.0 * math.sin(heading)
            pose.pose.position.z = self.z
            plan.poses.append(pose)
        return plan

    def body_point(self, forward, lateral):
        """Convert a body-relative terrain sample to world coordinates."""
        return (self.x + forward * math.cos(self.yaw) - lateral * math.sin(self.yaw),
                self.y + forward * math.sin(self.yaw) + lateral * math.cos(self.yaw))

    def atomic(self, name, **values):
        """Send one atomic policy update."""
        request = SetParametersAtomically.Request(parameters=[
            Parameter(key, value=value).to_parameter_msg() for key, value in values.items()
        ])
        return self.call(SetParametersAtomically, '/navigation/' + name, request).result

    def moving(self):
        """Check for a nonzero planar command."""
        return self.cmd is not None and math.hypot(self.cmd.linear.x, self.cmd.linear.y) > 0.001

    def stopped(self):
        """Check that both the command and path were cleared."""
        return (self.cmd is not None and self.cmd == Twist() and
                self.path is not None and not self.path.poses)

    def has_rollout(self):
        """Check for motion with the complete configured MPPI rollout."""
        return (self.moving() and self.path is not None and
                len(self.path.poses) == self.time_steps + 1)

    def next_path(self):
        """Request one control tick with a fresh odometry stamp."""
        stamp = self.node.get_clock().now().to_msg()
        assert self.wait(lambda: self.path and self.path.header.stamp == stamp, odom_stamp=stamp)
        return self.path


def arc_length(path):
    """Measure the planar arc length of a published path."""
    positions = [sample.pose.position for sample in path.poses]
    return sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(positions, positions[1:]))


@contextmanager
def run_adapter(tmp_path, output_mode='cmd_vel', *, odom_frame='map',
                overrides=None):
    """Start the real executable in an isolated DDS domain."""
    os.environ.setdefault('ROS_DOMAIN_ID', str(100 + os.getpid() % 100))
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    executable = os.environ['MPPI_ADAPTER_EXECUTABLE']
    config = Path(os.environ['MPPI_ADAPTER_CONFIG'])
    with config.open() as config_file:
        parameters = yaml.safe_load(config_file)['gmppi_local_planner_node']['ros__parameters']
    time_steps = parameters['FollowPath']['time_steps']
    overrides = overrides or {}
    time_steps = overrides.get('FollowPath.time_steps', time_steps)
    rclpy.init()
    log = tmp_path / 'adapter.log'
    with log.open('w') as output:
        process = subprocess.Popen(
            [executable, '--ros-args', '--params-file', config,
             '-p', f'output_mode:={output_mode}',
             '-p', 'obstacle_stop_clear_time:=0.15',
             *[arg for name, value in overrides.items() for arg in ('-p', f'{name}:={value}')]],
            stdout=output, stderr=subprocess.STDOUT,
            env={**os.environ, 'ROS_LOG_DIR': str(tmp_path)},
        )
        harness = Adapter(
            process, time_steps, rotated_pose=output_mode == 'path', odom_frame=odom_frame)
        try:
            assert harness.wait(
                lambda: harness.state is not None, publish_inputs=False), log.read_text()
            frequency = harness.call(
                GetParameters, '/gmppi_local_planner_node/local_costmap/get_parameters',
                GetParameters.Request(names=['update_frequency']))
            assert frequency.values[0].double_value == 0.0
            for topic in ('/tf', '/tf_static'):
                assert harness.node.count_subscribers(topic) == 0, topic
                assert harness.node.count_publishers(topic) == 0, topic
            yield harness
        finally:
            harness.node.destroy_node()
            rclpy.shutdown()
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            print(log.read_text())
        assert process.returncode == 0, log.read_text()


def check_navigation_services_and_stop(adapter):
    """Apply segment policy and verify MPPI stops on each required handoff."""
    request = adapter.configure(1)
    assert adapter.call(LocalPlannerConfigure, '/local_planner/configure', request).success
    stale = LocalPlannerConfigure.Request(task_id=0)
    assert not adapter.call(LocalPlannerConfigure, '/local_planner/configure', stale).success

    assert adapter.atomic(
        'set_speed_limit', reset=False, speed_limit_mps=0.25, command_id='limit-1',
    ).successful
    assert adapter.wait(lambda: adapter.speed and json.loads(adapter.speed.data) == {
        'schema_version': 1, 'command_id': 'limit-1', 'speed_limit_mps': 0.25,
        'effective_limit_mps': 0.25,
    })

    for gait, expected_profile in [(6, 'stair'), (33, 'normal')]:
        adapter.gait.publish(Int32(data=gait))
        assert adapter.wait(
            lambda expected=expected_profile: adapter.motion_profile is not None
            and json.loads(adapter.motion_profile.data)['profile'] == expected
            and json.loads(adapter.motion_profile.data)['source'] == 'gait',
        )

    adapter.active_plan = adapter.make_plan()
    assert adapter.wait(adapter.has_rollout)
    assert adapter.path.header.frame_id == 'horizon'
    assert all(point.header.frame_id == 'horizon' for point in adapter.path.poses)
    assert adapter.path.poses[-1].pose.position.x > adapter.path.poses[0].pose.position.x
    assert math.hypot(adapter.cmd.linear.x, adapter.cmd.linear.y) <= 0.250001
    assert adapter.wait(lambda: adapter.goal and json.loads(adapter.goal.data)['segment_id'] == 1)

    adapter.guard.publish(Bool(data=True))
    assert adapter.wait(adapter.stopped)
    assert adapter.path.header.frame_id == 'horizon'
    assert not adapter.wait(adapter.moving, duration=0.65)
    adapter.guard.publish(Bool(data=False))
    assert adapter.wait(adapter.has_rollout)

    task = NavigationTask.Request(task_id=1)
    assert adapter.call(NavigationTask, '/local_planner/quiesce', task).success
    assert adapter.wait(lambda: adapter.state.data == 2 and adapter.stopped())
    assert adapter.path.header.frame_id == 'horizon'
    assert not adapter.wait(adapter.moving, duration=0.25)
    assert not adapter.call(NavigationTask, '/local_planner/finish', task).success

    assert adapter.atomic('set_obstacle_policy', policy='stop', command_id='stop-1').successful
    assert adapter.wait(
        lambda: adapter.policy and json.loads(adapter.policy.data)['policy'] == 'stop')
    adapter.active_plan = None
    adapter.configure(2, follower_first=False)
    adapter.active_plan = adapter.make_plan()
    assert adapter.wait(adapter.has_rollout)
    adapter.obstacle = True
    assert adapter.wait(adapter.stopped)
    assert not adapter.wait(adapter.moving, duration=0.25)
    adapter.obstacle = False
    assert adapter.wait(adapter.has_rollout)
    assert adapter.call(NavigationTask, '/local_planner/finish', task).success
    assert adapter.wait(lambda: adapter.state.data == 2 and adapter.stopped())
    assert adapter.path.header.frame_id == 'horizon'


def check_event_paths_require_matching_lease(adapter):
    """Accept event paths only when their session and revision have a live lease."""
    adapter.configure(1)
    values = {
        'task_id': 1, 'segment_id': 1, 'session_id': 'integration',
        'wait_timeout': 8.0, 'deviation_distance': 1.0, 'deviation_confirm_time': 2.0,
    }
    response = adapter.call(
        SetParameters, '/local_planner/enable_event_replanning',
        SetParameters.Request(parameters=[
            Parameter(key, value=value).to_parameter_msg() for key, value in values.items()
        ]),
    )
    assert response.results[0].successful
    adapter.active_plan = adapter.make_plan()
    path = adapter.make_plan()
    path.header.stamp = Time(nanosec=1)
    adapter.event_plan.publish(path)
    assert not adapter.wait(adapter.moving, duration=0.25)
    adapter.active_lease = DiagnosticStatus(name='event_replanning', message='tracking', values=[
        KeyValue(key=key, value=value) for key, value in {
            'task_id': '1', 'segment_id': '1', 'revision': '1', 'session_id': 'incorrect',
        }.items()
    ])
    assert not adapter.wait(adapter.moving, duration=0.25)
    adapter.active_lease.values[-1].value = 'integration'
    assert adapter.wait(adapter.has_rollout)
    adapter.active_lease = None
    assert adapter.wait(adapter.stopped, duration=2.0)
    assert not adapter.wait(adapter.moving, duration=0.25)


class TestMppiAdapter(unittest.TestCase):
    """Black-box tests for the standalone adapter and its configured profile."""

    # A 0.4 s horizon at the configured segment speed is too short to cover 0.35 m.
    short_rollout = {'FollowPath.time_steps': 8, 'FollowPath.wz_max': 0.4}

    def test_configured_cmd_smoothing_alpha(self):
        """Verify the adapter exposes the configured command smoothing coefficient."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                result = adapter.call(
                    GetParameters, '/gmppi_local_planner_node/get_parameters',
                    GetParameters.Request(names=['cmd_smoothing_alpha']),
                )
                self.assertEqual(result.values[0].double_value, 0.5)

    def test_configured_cmd_min_effective_speed(self):
        """Verify the legacy floor is exposed and the legacy adapter moves."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                result = adapter.call(
                    GetParameters, '/gmppi_local_planner_node/get_parameters',
                    GetParameters.Request(names=['cmd_min_effective_speed']),
                )
                floor = result.values[0].double_value
                self.assertEqual(floor, 0.17)
                adapter.configure(1)
                adapter.active_plan = adapter.make_plan()

                self.assertTrue(adapter.wait(adapter.moving))

    def test_cmd_min_effective_speed_rejects_negative(self):
        """Reject a negative speed floor during node startup."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            result = subprocess.run(
                [os.environ['MPPI_ADAPTER_EXECUTABLE'], '--ros-args',
                 '-p', 'cmd_min_effective_speed:=-0.01'],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=5,
                env={**os.environ, 'ROS_LOG_DIR': directory},
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('invalid parameter cmd_min_effective_speed', result.stdout)

    def test_unified_effective_speed_is_shared_and_read_only(self):
        """Expose independent limits and publish only effective motion."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            overrides = {
                'FollowPath.min_effective_linear_speed': 0.15,
                'FollowPath.min_effective_angular_speed': 0.15,
            }
            with run_adapter(Path(directory), overrides=overrides) as adapter:
                node = '/gmppi_local_planner_node'
                actual = adapter.call(
                    GetParameters, node + '/get_parameters',
                    GetParameters.Request(names=list(overrides)),
                )
                self.assertEqual([p.double_value for p in actual.values], list(overrides.values()))
                change = SetParameters.Request(parameters=[
                    Parameter(
                        'FollowPath.min_effective_linear_speed', value=0.03).to_parameter_msg(),
                ])
                updated = adapter.call(SetParameters, node + '/set_parameters', change)
                self.assertFalse(updated.results[0].successful)
                adapter.configure(1)
                adapter.active_plan = adapter.make_plan()
                self.assertTrue(adapter.wait(adapter.moving))
                cmd = adapter.cmd
                self.assertGreaterEqual(math.hypot(cmd.linear.x, cmd.linear.y), 0.15)

    def test_cmd_odom_jitter_keeps_every_plan(self):
        """Accept each 97–103 ms odometry interval and publish one plan per frame."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                adapter.configure(1)
                adapter.active_plan = adapter.make_plan()
                self.assertTrue(adapter.wait(adapter.has_rollout))

                plans = []
                adapter.node.create_subscription(
                    NavPath, '/local_path',
                    lambda path: plans.append(path) if path.poses else None, 10)
                start = time.monotonic_ns() + 125_000_000
                stamp = adapter.node.get_clock().now().nanoseconds + 125_000_000
                offset = 0
                for index, interval in enumerate((0, 97, 103, 98, 102, 99, 101, 100, 97, 103)):
                    offset += interval * 1_000_000
                    while time.monotonic_ns() < start + offset:
                        rclpy.spin_once(adapter.node, timeout_sec=0.002)
                    adapter.pulse(odom_stamp=RosTime(nanoseconds=stamp + offset).to_msg())
                    self.assertTrue(adapter.wait(
                        lambda: len(plans) > index, duration=0.09, publish_inputs=False),
                        f'No plan for odometry interval {interval} ms')
                    self.assertEqual(len(plans), index + 1)

    def test_cmd_aligns_backward_path_with_hysteresis(self):
        """Keep turning below the entry angle and resume MPPI below the exit angle."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                plan = adapter.make_plan(30, heading_offset=math.pi)
                adapter.configure(1, plan=plan)
                adapter.active_plan = plan

                def turning_in_place():
                    return (adapter.path and len(adapter.path.poses) == 2
                            and all(p.pose.position == adapter.path.poses[0].pose.position
                                    for p in adapter.path.poses)
                            and adapter.cmd and adapter.cmd.linear.x == 0.0
                            and adapter.cmd.linear.y == 0.0 and adapter.cmd.angular.z > 0.1)

                self.assertTrue(adapter.wait(turning_in_place))
                adapter.yaw = math.pi - 1.0
                previous = adapter.path.header.stamp
                self.assertTrue(adapter.wait(
                    lambda: turning_in_place() and adapter.path.header.stamp != previous))
                adapter.yaw = math.pi - 0.4
                self.assertTrue(adapter.wait(adapter.has_rollout))
                self.assertGreaterEqual(adapter.cmd.linear.x, 0.0)

    def test_cmd_uses_route_heading_during_a_detour(self):
        """Keep using MPPI when the route is ahead but the centreline is off to the side."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                plan = adapter.make_plan(60)
                adapter.configure(1, plan=plan)
                adapter.x, adapter.y, adapter.yaw = 1.0, 1.5, math.pi / 4
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == adapter.time_steps + 1))

    def test_cmd_aligns_terminal_yaw_in_place(self):
        """Within position tolerance, correct final yaw and finish without reversing."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                plan = adapter.make_plan(1, heading_offset=-math.pi / 2)
                adapter.configure(1, plan=plan)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == 2
                    and adapter.cmd and adapter.cmd.angular.z < -0.1))
                self.assertEqual(adapter.cmd.linear.x, 0.0)
                self.assertEqual(adapter.cmd.linear.y, 0.0)
                self.assertEqual(adapter.path.poses[0].pose.position,
                                 adapter.path.poses[-1].pose.position)
                self.assertEqual(adapter.path.header.frame_id, 'horizon')
                self.assertTrue(
                    all(point.header.frame_id == 'horizon' for point in adapter.path.poses))
                start_q = adapter.path.poses[0].pose.orientation
                end_q = adapter.path.poses[-1].pose.orientation
                self.assertAlmostEqual(
                    2 * math.atan2(start_q.z, start_q.w), 0.0, places=5)
                self.assertLess(2 * math.atan2(end_q.z, end_q.w), 0.0)
                self.assertGreater(2 * math.atan2(end_q.z, end_q.w), -math.pi / 2)
                adapter.yaw = -math.pi / 2
                self.assertTrue(adapter.wait(
                    lambda: adapter.state.data == 2 and adapter.stopped()))

    def test_cmd_obstructed_terminal_yaw_recovers_via_mppi(self):
        """Fall back to MPPI and align cleanly when a corner blocks in-place terminal rotation."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                goal_x, goal_y, goal_yaw = 5.59, -7.70, -math.pi / 2
                xy_tol, yaw_tol = 0.10, 0.08726646
                adapter.x, adapter.y, adapter.yaw = 5.58, -7.65, math.radians(-132.7)
                # Place the real bag corner (+0.186, +0.551) plus adjacent wall cells.
                wall_body = [(0.186, 0.551), (0.186, 0.601), (0.136, 0.551), (0.086, 0.551)]
                adapter.terrain_obstacles = [adapter.body_point(bx, by) for bx, by in wall_body]
                plan = NavPath(header=Header(frame_id='map'))
                for i in range(4):
                    pose = PoseStamped(header=plan.header)
                    pose.pose.position.x = goal_x - (3 - i) * 0.1 * math.cos(goal_yaw)
                    pose.pose.position.y = goal_y - (3 - i) * 0.1 * math.sin(goal_yaw)
                    pose.pose.orientation.z = math.sin(goal_yaw / 2)
                    pose.pose.orientation.w = math.cos(goal_yaw / 2)
                    plan.poses.append(pose)
                request = LocalPlannerConfigure.Request(
                    task_id=1, segment_id=1, arrival_mode='coarse', reset_task_state=True,
                    terminal_xy_tolerance=xy_tol, terminal_yaw_tolerance=yaw_tol,
                    speed_limit_mps=0.35, terminal_pose=plan.poses[-1])
                for srv in ('/path_follower/configure', '/local_planner/configure'):
                    response = adapter.call(LocalPlannerConfigure, srv, request)
                    self.assertTrue(response.success, response.message)
                adapter.active_plan = plan

                # Close the loop using published /cmd_vel_nav commands.
                deadline = time.monotonic() + 8.0
                last_t = time.monotonic()
                collided = False
                saw_mppi_rollout = False
                while time.monotonic() < deadline:
                    adapter.pulse()
                    rclpy.spin_once(adapter.node, timeout_sec=0.01)
                    now_t = time.monotonic()
                    dt = min(now_t - last_t, 0.05)
                    last_t = now_t
                    if adapter.path and len(adapter.path.poses) == adapter.time_steps + 1:
                        saw_mppi_rollout = True
                    if adapter.cmd is not None:
                        vx = adapter.cmd.linear.x
                        vy = adapter.cmd.linear.y
                        wz = adapter.cmd.angular.z
                        adapter.vx, adapter.wz = vx, wz
                        c, s = math.cos(adapter.yaw), math.sin(adapter.yaw)
                        adapter.x += (vx * c - vy * s) * dt
                        adapter.y += (vx * s + vy * c) * dt
                        adapter.yaw = math.atan2(
                            math.sin(adapter.yaw + wz * dt), math.cos(adapter.yaw + wz * dt))
                    c, s = math.cos(adapter.yaw), math.sin(adapter.yaw)
                    for ox, oy in adapter.terrain_obstacles:
                        rx = c * (ox - adapter.x) + s * (oy - adapter.y)
                        ry = -s * (ox - adapter.x) + c * (oy - adapter.y)
                        if abs(rx) <= 0.50 and abs(ry) <= 0.235:
                            collided = True
                    if adapter.state and adapter.state.data == 2:
                        drain = time.monotonic() + 0.1
                        while time.monotonic() < drain:
                            rclpy.spin_once(adapter.node, timeout_sec=0.01)
                        break
                    time.sleep(0.01)

                dist = math.hypot(goal_x - adapter.x, goal_y - adapter.y)
                yerr = abs(math.atan2(
                    math.sin(goal_yaw - adapter.yaw), math.cos(goal_yaw - adapter.yaw)))
                self.assertTrue(saw_mppi_rollout)
                self.assertFalse(collided)
                self.assertEqual(adapter.state.data, 2)
                self.assertLessEqual(dist, xy_tol)
                self.assertLessEqual(yerr, yaw_tol)
                self.assertIsNone(adapter.block)
                log_text = (Path(directory) / 'adapter.log').read_text()
                self.assertIn('falling back to MPPI adjustment', log_text)
                self.assertNotIn('terminal heading alignment obstructed\n', log_text)

    def test_cmd_obstructed_terminal_yaw_dead_end_reports_blocked(self):
        """Avoid colliding and report blockage when boxed in at the terminal pose."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                goal_x, goal_y, goal_yaw = 5.59, -7.70, -math.pi / 2
                adapter.x, adapter.y, adapter.yaw = 5.58, -7.65, math.radians(-132.7)
                box_body = (
                    [(i * 0.05, 0.31) for i in range(-12, 13)] +
                    [(i * 0.05, -0.31) for i in range(-12, 13)] +
                    [(0.61, j * 0.05) for j in range(-6, 7)] +
                    [(-0.61, j * 0.05) for j in range(-6, 7)]
                )
                adapter.terrain_obstacles = [adapter.body_point(bx, by) for bx, by in box_body]
                plan = NavPath(header=Header(frame_id='map'))
                for i in range(4):
                    pose = PoseStamped(header=plan.header)
                    pose.pose.position.x = goal_x - (3 - i) * 0.1 * math.cos(goal_yaw)
                    pose.pose.position.y = goal_y - (3 - i) * 0.1 * math.sin(goal_yaw)
                    pose.pose.orientation.z = math.sin(goal_yaw / 2)
                    pose.pose.orientation.w = math.cos(goal_yaw / 2)
                    plan.poses.append(pose)
                request = LocalPlannerConfigure.Request(
                    task_id=1, segment_id=1, arrival_mode='coarse', reset_task_state=True,
                    terminal_xy_tolerance=0.10, terminal_yaw_tolerance=0.08726646,
                    speed_limit_mps=0.35, terminal_pose=plan.poses[-1])
                for srv in ('/path_follower/configure', '/local_planner/configure'):
                    response = adapter.call(LocalPlannerConfigure, srv, request)
                    self.assertTrue(response.success, response.message)
                adapter.active_plan = plan

                deadline = time.monotonic() + 8.0
                last_t = time.monotonic()
                collided = False
                while time.monotonic() < deadline:
                    adapter.pulse()
                    rclpy.spin_once(adapter.node, timeout_sec=0.01)
                    now_t = time.monotonic()
                    dt = min(now_t - last_t, 0.05)
                    last_t = now_t
                    if adapter.cmd is not None:
                        vx = adapter.cmd.linear.x
                        vy = adapter.cmd.linear.y
                        wz = adapter.cmd.angular.z
                        adapter.vx, adapter.wz = vx, wz
                        c, s = math.cos(adapter.yaw), math.sin(adapter.yaw)
                        adapter.x += (vx * c - vy * s) * dt
                        adapter.y += (vx * s + vy * c) * dt
                        adapter.yaw = math.atan2(
                            math.sin(adapter.yaw + wz * dt), math.cos(adapter.yaw + wz * dt))
                    c, s = math.cos(adapter.yaw), math.sin(adapter.yaw)
                    for ox, oy in adapter.terrain_obstacles:
                        rx = c * (ox - adapter.x) + s * (oy - adapter.y)
                        ry = -s * (ox - adapter.x) + c * (oy - adapter.y)
                        if abs(rx) <= 0.50 and abs(ry) <= 0.235:
                            collided = True
                    if (adapter.state and adapter.state.data == 2
                            and adapter.block and adapter.replan):
                        break
                    time.sleep(0.01)

                self.assertFalse(collided)
                self.assertIsNotNone(adapter.block)
                self.assertEqual(adapter.block.message, 'low_motion')
                self.assertIsNotNone(adapter.replan)
                self.assertEqual(adapter.replan.message, 'blocked')
                self.assertEqual(adapter.state.data, 2)

    def test_passive_gait_and_motion_handoff(self):
        """Check the ROS graph, immediate handoff and stationary-robot diagnosis."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                node_name = 'gmppi_local_planner_node'
                clients = adapter.node.get_client_names_and_types_by_node(node_name, '/')
                self.assertNotIn('/nav_bridge_node/set_gait', dict(clients))
                parameters = adapter.call(
                    ListParameters, f'/{node_name}/list_parameters', ListParameters.Request())
                names = set(parameters.result.names)
                legacy_parameters = {
                    'gait_switch_enabled', 'cruise_gait_switch_enabled', 'cruise_gait',
                    'final_goal_gait', 'final_gait_enter_distance', 'final_gait_exit_distance',
                    'gait_request_cooldown', 'gait_confirm_timeout',
                }
                self.assertFalse(names & legacy_parameters)
                self.assertIn('stair_gaits', names)

                plan = adapter.make_plan(9)
                adapter.configure(1, plan=plan)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(adapter.has_rollout))
                task = NavigationTask.Request(task_id=1)
                response = adapter.call(NavigationTask, '/local_planner/finish', task)
                self.assertTrue(response.success)
                self.assertTrue(adapter.wait(
                    lambda: adapter.state.data == 2 and adapter.stopped()))

                adapter.active_plan = None
                adapter.configure(2)
                adapter.active_plan = adapter.make_plan()
                assert adapter.wait(adapter.has_rollout)
                assert adapter.wait(
                    lambda: adapter.block and adapter.block.message == 'low_motion')
                assert adapter.wait(lambda: adapter.replan and adapter.replan.message == 'blocked')
                assert adapter.wait(lambda: adapter.state.data == 2 and adapter.stopped())

    def test_navigation_services_and_stop(self):
        """Exercise the services and independent motion stop paths."""
        # Keep the single synthetic obstacle point lethal for stop-policy testing.
        overrides = {'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), odom_frame='world', overrides=overrides) as adapter:
                check_navigation_services_and_stop(adapter)

    def test_clear_preview_requires_clear_terrain(self):
        """Keep publishing rollouts while withholding clear previews for an off-route obstacle."""
        # Keep the single synthetic side-obstacle point lethal for clear-preview testing.
        overrides = {'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                costmap_has_obstacle = False

                def observe_costmap(message):
                    nonlocal costmap_has_obstacle
                    costmap_has_obstacle = 254 in message.data

                topic = '/gmppi_local_planner_node/costmap_raw'
                adapter.node.create_subscription(Costmap, topic, observe_costmap, 5)
                adapter.node.create_subscription(
                    CostmapUpdate, topic + '_updates', observe_costmap, 5)

                def has_clear_preview():
                    return (adapter.path and adapter.path.poses
                            and adapter.clear_preview == adapter.path.poses[0].header)

                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(has_clear_preview))

                adapter.side_obstacle = True
                self.assertTrue(adapter.wait(lambda: costmap_has_obstacle))
                previous_preview = adapter.preview
                self.assertTrue(adapter.wait(
                    lambda: adapter.preview != previous_preview and adapter.path.poses
                    and adapter.preview == adapter.path.poses[0].header))
                previous_clear = adapter.clear_preview
                self.assertFalse(adapter.wait(
                    lambda: adapter.clear_preview != previous_clear, duration=0.35))
                self.assertEqual(adapter.state.data, 1)
                self.assertNotEqual(adapter.clear_preview, adapter.path.poses[0].header)

                adapter.side_obstacle = False
                self.assertTrue(adapter.wait(has_clear_preview))

    def test_arrival_requires_matching_floor(self):
        """Keep running until vertical separation is within the FollowPath tolerance."""
        overrides = {'FollowPath.max_vertical_distance': 1.2}
        for goal_z in (3.0, -3.0):
            with self.subTest(goal_z=goal_z), tempfile.TemporaryDirectory(
                    dir=Path.cwd()) as directory:
                with run_adapter(Path(directory), overrides=overrides) as adapter:
                    plan = adapter.make_plan(0)
                    plan.poses[-1].pose.position.z = goal_z
                    adapter.configure(1, plan=plan)
                    adapter.active_plan = plan
                    self.assertTrue(adapter.wait(lambda: adapter.goal is not None))
                    self.assertFalse(json.loads(adapter.goal.data)['final_approach'])
                    self.assertEqual(adapter.state.data, 1)
                    self.assertFalse(adapter.wait(lambda: adapter.state.data == 2, duration=0.35))

                    adapter.z = goal_z * 2.0 / 3.0
                    self.assertTrue(adapter.wait(
                        lambda: adapter.state.data == 2
                        and json.loads(adapter.goal.data)['final_approach']))

    def test_path_output_uses_same_floor_follower_goal(self):
        """Publish the last reachable-height waypoint when the terminal pose is overhead."""
        overrides = {'FollowPath.max_vertical_distance': 1.2}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(
                    Path(directory), output_mode='path', odom_frame='world',
                    overrides=overrides) as adapter:
                plan = adapter.make_plan(10)
                terminal_plan = adapter.make_plan(0)
                terminal_plan.poses[-1].pose.position.z += 3.0
                adapter.configure(1, plan=terminal_plan, planner_only=True)
                adapter.active_plan = plan

                self.assertTrue(adapter.wait(lambda: adapter.goal is not None))
                goal = json.loads(adapter.goal.data)
                waypoint = plan.poses[-1].pose.position
                self.assertFalse(goal['final_approach'])
                self.assertEqual(goal['terminal_pose']['frame_id'], 'world')
                self.assertEqual(goal['terminal_pose']['position'],
                                 [waypoint.x, waypoint.y, waypoint.z])

    def test_path_output_2d_plan_elevated_robot_vertical_filter_disabled(self):
        """Track z=0 plans, align final yaw, and finish when max_vertical_distance <= 0."""
        for robot_z in (1.54, 3.5):
            with self.subTest(robot_z=robot_z), tempfile.TemporaryDirectory(
                    dir=Path.cwd()) as directory:
                with run_adapter(Path(directory), output_mode='path') as adapter:
                    param = adapter.call(
                        GetParameters, '/gmppi_local_planner_node/get_parameters',
                        GetParameters.Request(names=['FollowPath.max_vertical_distance']),
                    )
                    self.assertEqual(param.values[0].double_value, 0.0)

                    # Build a 2D global plan at z=0.0 while robot odometry is elevated.
                    plan = adapter.make_plan(25)
                    for pose in plan.poses:
                        pose.pose.position.z = 0.0
                    adapter.z = robot_z
                    adapter.configure(1, plan=plan, planner_only=True)
                    adapter.active_plan = plan

                    self.assertTrue(adapter.wait(
                        lambda: adapter.path and len(adapter.path.poses) >= 6
                        and arc_length(adapter.path) > 0.5))

                    # Near the 2D goal, verify final_approach and terminal yaw alignment.
                    goal = PoseStamped(header=Header(frame_id='map'))
                    goal.pose.position.x = adapter.x + 0.3 * math.cos(adapter.yaw)
                    goal.pose.position.y = adapter.y + 0.3 * math.sin(adapter.yaw)
                    goal.pose.position.z = 0.0
                    goal_yaw = adapter.yaw + math.pi / 2
                    goal.pose.orientation.z = math.sin(goal_yaw / 2)
                    goal.pose.orientation.w = math.cos(goal_yaw / 2)
                    near_plan = adapter.make_plan(3)
                    for pose in near_plan.poses:
                        pose.pose.position.z = 0.0
                    near_plan.poses[-1] = goal
                    adapter.active_plan = None
                    adapter.configure(2, plan=near_plan, planner_only=True)
                    adapter.active_plan = near_plan
                    stamp = adapter.node.get_clock().now().to_msg()
                    self.assertTrue(adapter.wait(
                        lambda: adapter.goal is not None
                        and json.loads(adapter.goal.data)['segment_id'] == 2
                        and json.loads(adapter.goal.data)['final_approach']
                        and adapter.path is not None
                        and adapter.path.header.stamp == stamp
                        and len(adapter.path.poses) >= 2,
                        odom_stamp=stamp))
                    for point in adapter.path.poses:
                        orientation = point.pose.orientation
                        body_yaw = 2 * math.atan2(orientation.z, orientation.w)
                        self.assertAlmostEqual(body_yaw, math.pi / 2, places=3)

                    # Move onto the 2D goal xy/yaw while remaining elevated at robot_z.
                    adapter.x = goal.pose.position.x
                    adapter.y = goal.pose.position.y
                    adapter.yaw = goal_yaw
                    self.assertTrue(adapter.wait(lambda: adapter.state.data == 2))

    def test_path_output_near_goal_yaw_with_planner_policy(self):
        """Use the configured terminal yaw or mark it optional according to arrival mode."""
        for arrival_mode in ('coarse', 'position_only'):
            with self.subTest(arrival_mode=arrival_mode), tempfile.TemporaryDirectory(
                    dir=Path.cwd()) as directory:
                with run_adapter(Path(directory), output_mode='path') as adapter:
                    plan = adapter.make_plan(3)
                    goal = plan.poses[-1]
                    body_goal_yaw = math.pi / 2
                    goal_yaw = adapter.yaw + body_goal_yaw
                    goal.pose.orientation.z = math.sin(goal_yaw / 2)
                    goal.pose.orientation.w = math.cos(goal_yaw / 2)
                    request = LocalPlannerConfigure.Request(
                        task_id=1, segment_id=1, arrival_mode=arrival_mode,
                        reset_task_state=True, terminal_xy_tolerance=0.2,
                        terminal_yaw_tolerance=0.3, speed_limit_mps=0.35, terminal_pose=goal)
                    response = adapter.call(
                        LocalPlannerConfigure, '/local_planner/configure', request)
                    self.assertTrue(response.success, response.message)
                    adapter.active_plan = plan

                    self.assertTrue(adapter.wait(
                        lambda: adapter.path and len(adapter.path.poses) >= 2))
                    if arrival_mode == 'position_only':
                        self.assertEqual(adapter.path.poses[0].pose.orientation.w, 98.0)
                    else:
                        for point in adapter.path.poses:
                            orientation = point.pose.orientation
                            yaw = 2 * math.atan2(orientation.z, orientation.w)
                            self.assertAlmostEqual(yaw, body_goal_yaw)

    def test_path_output_guides_turn_for_short_rollout(self):
        """Publish four evenly spaced points facing the plan behind the robot."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(
                    Path(directory), output_mode='path', overrides=self.short_rollout) as adapter:
                plan = adapter.make_plan(heading_offset=math.pi)
                adapter.configure(1, plan=plan, planner_only=True)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(lambda: adapter.path and adapter.path.poses))
                self.assertTrue(adapter.wait(lambda: adapter.goal is not None))
                self.assertFalse(json.loads(adapter.goal.data)['final_approach'])

                def check_turn_guide(length):
                    self.assertEqual(adapter.path.header.frame_id, 'horizon')
                    self.assertEqual(len(adapter.path.poses), 4)
                    for i, point in enumerate(adapter.path.poses):
                        self.assertAlmostEqual(point.pose.position.x, -length * i / 3)
                        self.assertAlmostEqual(point.pose.position.y, 0.0)
                        orientation = point.pose.orientation
                        yaw = 2 * math.atan2(orientation.z, orientation.w)
                        self.assertAlmostEqual(abs(yaw), math.pi)

                check_turn_guide(0.24)

                # Keep the previous heading through hysteresis while the new plan ray is clear.
                adapter.active_plan = adapter.make_plan(heading_offset=math.pi / 2)
                stamp = adapter.node.get_clock().now().to_msg()
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and adapter.path.header.stamp == stamp,
                    odom_stamp=stamp))
                check_turn_guide(0.24)

                adapter.terrain_obstacles = [
                    adapter.body_point(-0.23, offset) for offset in (-0.05, 0.0, 0.075)]
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == 4
                    and adapter.path.poses[-1].pose.position.y > 0.15))
                end = adapter.path.poses[-1].pose.position
                self.assertAlmostEqual(end.x, 0.24 * math.cos(math.pi / 3))
                self.assertAlmostEqual(end.y, 0.24 * math.sin(math.pi / 3))

    def test_path_output_turn_guide_latches_around_close_obstacle(self):
        """Hold the open heading as a wall moves, then exit once facing the detour."""
        overrides = {
            'FollowPath.time_steps': 20, 'FollowPath.vx_min': 0.45,
            'FollowPath.vx_max': 0.45, 'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.active_plan = plan
                path = adapter.next_path()
                self.assertGreaterEqual(arc_length(path), 0.35)
                self.assertLess(arc_length(path), 0.50)

                def wall(shift):
                    return [adapter.body_point(0.60, i * 0.025 + shift) for i in range(-20, 18)]

                def guide_heading(path):
                    end = path.poses[-1].pose.position
                    return math.atan2(end.y, end.x)

                adapter.terrain_obstacles = wall(0.0)
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == 4))
                initial_heading = guide_heading(adapter.path)
                self.assertAlmostEqual(initial_heading, math.pi / 3)
                self.assertAlmostEqual(arc_length(adapter.path), 0.16)

                # Shift the edge enough to open a nearer heading.
                adapter.terrain_obstacles = wall(-0.15)
                previous_stamp = adapter.path.header.stamp
                adapter.wait(lambda: False, duration=0.15, odom_stamp=previous_stamp)
                for _ in range(3):
                    path = adapter.next_path()
                    self.assertEqual(len(path.poses), 4)
                    self.assertLessEqual(arc_length(path), 0.17)
                    self.assertAlmostEqual(guide_heading(path), initial_heading)

                # Keep the original route blocked and face the latched detour.
                adapter.yaw += initial_heading
                path = adapter.next_path()
                self.assertAlmostEqual(arc_length(path), 0.45, places=5)
                self.assertAlmostEqual(guide_heading(path), 0.0, places=5)

    def test_path_output_turn_guide_detects_front_right_obstacle(self):
        """Shorten and steer the guide when the front-right corridor is blocked."""
        overrides = {
            **self.short_rollout, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
            # Keep the single synthetic obstacle cell lethal for turn-guide testing.
            'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.vx = 0.25
                adapter.active_plan = plan
                path = adapter.next_path()
                self.assertAlmostEqual(path.poses[-1].pose.position.y, 0.0)

                adapter.terrain_obstacles = [adapter.body_point(0.72, -0.20)]
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == 4
                    and adapter.path.poses[-1].pose.position.y > 0.05))
                self.assertAlmostEqual(arc_length(adapter.path), 0.16)
                end = adapter.path.poses[-1].pose.position
                self.assertAlmostEqual(math.atan2(end.y, end.x), math.pi / 6)

    def test_path_output_turn_guide_extends_after_alignment(self):
        """Extend the guide along a clear detour once the robot faces it."""
        overrides = {
            'FollowPath.time_steps': 20, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.vx = 0.25  # Keep the rollout below the guide's exit threshold.
                adapter.terrain_obstacles = [
                    adapter.body_point(0.60, i * 0.025) for i in range(-20, 18)
                ]
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.plan.publish(plan)
                short_guide = adapter.next_path()
                self.assertEqual(len(short_guide.poses), 4)
                self.assertLessEqual(arc_length(short_guide), 0.24 + 1e-6)
                end = short_guide.poses[-1].pose.position
                turn = math.atan2(end.y, end.x)
                self.assertGreater(abs(turn), 0.35)

                adapter.yaw += turn
                aligned_guide = adapter.next_path()
                length = arc_length(aligned_guide)
                self.assertGreater(length, 0.24)
                self.assertLessEqual(length, 0.75 + 1e-6)
                self.assertEqual(len(aligned_guide.poses), math.floor(length / 0.08 + 0.5) + 1)
                for i, sample in enumerate(aligned_guide.poses):
                    self.assertAlmostEqual(sample.pose.position.x,
                                           i * length / (len(aligned_guide.poses) - 1))
                    self.assertAlmostEqual(sample.pose.position.y, 0.0)

    def test_path_output_turn_guide_extension_holds_while_accelerating(self):
        """Keep an aligned extension at speed and require low speed to latch it."""
        # A 0.5 s rollout stays below the guide's exit threshold at all test speeds.
        overrides = {
            'FollowPath.time_steps': 10, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
            # Keep the single synthetic obstacle cell lethal for turn-guide testing.
            'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.terrain_obstacles = [adapter.body_point(0.68, 0.0)]
                adapter.yaw += math.pi / 6
                adapter.vx = 0.60
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.active_plan = plan

                first_guide = adapter.next_path()
                self.assertEqual(len(first_guide.poses), 4)
                self.assertAlmostEqual(arc_length(first_guide), 0.24)
                self.assertAlmostEqual(first_guide.poses[-1].pose.position.y, 0.0)
                self.assertAlmostEqual(arc_length(adapter.next_path()), 0.24)

                adapter.vx = 0.25
                aligned_guide = adapter.next_path()
                self.assertAlmostEqual(arc_length(aligned_guide), 0.75)
                adapter.vx = 0.55
                for _ in range(3):
                    accelerated_guide = adapter.next_path()
                    self.assertEqual(len(accelerated_guide.poses), len(aligned_guide.poses))
                    self.assertAlmostEqual(arc_length(accelerated_guide), 0.75)

    def test_path_output_turn_guide_commits_to_avoidance_side(self):
        """Keep the recent detour side on reentry and switch when that side is blocked."""
        overrides = {
            'FollowPath.time_steps': 10, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
            # Keep isolated synthetic obstacle cells lethal for turn-guide testing.
            'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                front = adapter.body_point(0.68, 0.0)
                angle = math.pi / 6
                adapter.terrain_obstacles = [
                    front, adapter.body_point(0.55 * math.cos(angle), -0.55 * math.sin(angle)),
                ]
                adapter.vx = 0.25
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.active_plan = plan

                def check_guide(path, side):
                    self.assertEqual(len(path.poses), 4)
                    self.assertAlmostEqual(arc_length(path), 0.16)
                    end = path.poses[-1].pose.position
                    self.assertGreater(side * end.y, 0.05)

                check_guide(adapter.next_path(), 1)
                adapter.terrain_obstacles = []
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and math.isclose(arc_length(adapter.path), 0.125)))

                # Leave the left 30-degree corridor between 0.75 m and 0.85 m clear.
                adapter.terrain_obstacles = [
                    front, adapter.body_point(0.82 * math.cos(angle), 0.82 * math.sin(angle)),
                ]
                adapter.wait(lambda: False, duration=0.15, odom_stamp=adapter.path.header.stamp)
                check_guide(adapter.next_path(), 1)

                adapter.terrain_obstacles = [front] + [
                    adapter.body_point(i * 0.025, 0.225) for i in range(6, 36)
                ]
                adapter.wait(lambda: False, duration=0.15, odom_stamp=adapter.path.header.stamp)
                check_guide(adapter.next_path(), -1)

    def test_path_output_turn_guide_steers_short_retreat_into_open_side(self):
        """Replace a short retreat with a guide around the blocked plan heading."""
        # Hold the measured reverse speed over the 1.60 s prediction horizon.
        overrides = {
            'FollowPath.time_steps': 32, 'FollowPath.vx_min': -0.25,
            'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.vx = -0.25
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and 0.35 < arc_length(adapter.path) < 0.50
                    and adapter.path.poses[-1].pose.position.x < -0.35))

                # The forward ray and the right 30-degree ray hit obstacles.
                adapter.terrain_obstacles = [
                    adapter.body_point(0.70, side * 0.025) for side in range(-19, 3)
                ]
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == 4))
                self.assertAlmostEqual(arc_length(adapter.path), 0.16)
                end = adapter.path.poses[-1].pose
                self.assertAlmostEqual(end.position.x, 0.16 * math.cos(math.pi / 6))
                self.assertAlmostEqual(end.position.y, 0.16 * math.sin(math.pi / 6))
                self.assertAlmostEqual(
                    2 * math.atan2(end.orientation.z, end.orientation.w), math.pi / 6)

    def test_path_output_turn_guide_continues_current_turn(self):
        """Continue measured rotation when the plan would reverse a clear turn."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(
                    Path(directory), output_mode='path', overrides=self.short_rollout) as adapter:
                plan = adapter.make_plan(heading_offset=math.radians(-145))
                adapter.configure(1, plan=plan, planner_only=True)
                adapter.wz = 0.5
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == 4))
                self.assertAlmostEqual(arc_length(adapter.path), 0.24)
                end = adapter.path.poses[-1].pose
                self.assertAlmostEqual(end.position.x, 0.24 * math.cos(0.8))
                self.assertAlmostEqual(end.position.y, 0.24 * math.sin(0.8))
                self.assertAlmostEqual(2 * math.atan2(end.orientation.z, end.orientation.w), 0.8)

    def test_path_output_turn_guide_hysteresis(self):
        """Require two consecutive recovered rollouts or immediate clear alignment."""
        # Coast at the measured speed over a 1 s horizon.
        overrides = {
            'FollowPath.time_steps': 20, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                start_yaw = adapter.yaw
                plan = adapter.make_plan(heading_offset=math.pi)
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)

                def check_length(expected):
                    self.assertAlmostEqual(arc_length(adapter.next_path()), expected, places=5)

                adapter.plan.publish(plan)
                adapter.vx = 0.25
                check_length(0.24)
                adapter.vx = 0.45
                check_length(0.24)

                adapter.yaw = start_yaw + math.pi - 0.27
                check_length(0.24)
                adapter.yaw = start_yaw + math.pi - 0.15
                check_length(0.45)
                adapter.yaw = start_yaw
                check_length(0.45)

                adapter.vx = 0.25
                check_length(0.24)
                adapter.vx = 0.75
                check_length(0.24)
                adapter.vx = 0.68
                check_length(0.24)
                adapter.vx = 0.75
                check_length(0.24)
                check_length(0.75)

    def test_path_output_turn_guide_keeps_turning_until_front_is_clear(self):
        """Keep the guide through long rollouts with blocked forward clearance."""
        overrides = {
            'FollowPath.time_steps': 20, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
            # Keep the single synthetic obstacle cell lethal for turn-guide testing.
            'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan(heading_offset=math.pi)
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.active_plan = plan
                adapter.vx = 0.25
                adapter.terrain_obstacles = [adapter.body_point(0.60, 0.0)]
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and math.isclose(arc_length(adapter.path), 0.16)))

                adapter.vx = 0.75
                for _ in range(3):
                    path = adapter.next_path()
                    self.assertEqual(len(path.poses), 4)
                    self.assertAlmostEqual(arc_length(path), 0.16)
                    self.assertAlmostEqual(path.poses[-1].pose.position.x, -0.16)

                # Face the plan and keep the rollout below the length-based exit threshold.
                adapter.yaw += math.pi
                adapter.vx = 0.45
                path = adapter.next_path()
                self.assertAlmostEqual(arc_length(path), 0.45, places=5)
                self.assertAlmostEqual(path.poses[-1].pose.position.x, 0.45, places=5)

    def test_path_output_turn_guide_prefers_plan_direction(self):
        """Follow the plan despite opposite rollout yaw and retain the active heading."""
        # Hold the measured yaw rate so the rollout turns independently of the plan.
        # Keep translation below rollout position precision so the raw yaw is published.
        overrides = {
            'controller_frequency': 40.0, 'FollowPath.time_steps': 2, 'FollowPath.model_dt': 0.4,
            'FollowPath.batch_size': 1, 'FollowPath.az_max': 0.0,
            'FollowPath.vx_min': 0.0, 'FollowPath.vx_max': 1e-9, 'FollowPath.vy_max': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True)
                adapter.wz = 0.34
                adapter.active_plan = plan

                def tail_yaw():
                    orientation = adapter.path.poses[-1].pose.orientation
                    return 2 * math.atan2(orientation.z, orientation.w)

                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == 3
                    and tail_yaw() >= 0.25))
                plan_heading = -math.pi / 2

                def follows_guide():
                    return (adapter.path and len(adapter.path.poses) == 4
                            and math.isclose(tail_yaw(), plan_heading)
                            and math.isclose(adapter.path.poses[-1].pose.position.y,
                                             0.24 * math.sin(plan_heading)))

                adapter.active_plan = adapter.make_plan(heading_offset=plan_heading)
                self.assertTrue(adapter.wait(follows_guide))
                adapter.active_plan = adapter.make_plan(heading_offset=-plan_heading)
                stamp = adapter.node.get_clock().now().to_msg()
                self.assertTrue(adapter.wait(
                    lambda: follows_guide() and adapter.path.header.stamp == stamp,
                    odom_stamp=stamp))
                self.assertFalse(adapter.wait(
                    lambda: adapter.path.header.stamp != stamp and not follows_guide(),
                    duration=0.3))

    def test_path_output_keeps_short_rollout_in_final_approach(self):
        """Extend the rollout to the nearby terminal pose during final approach."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(
                    Path(directory), output_mode='path', overrides=self.short_rollout) as adapter:
                plan = adapter.make_plan(8, heading_offset=math.pi)
                adapter.configure(1, plan=plan, planner_only=True)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(lambda: adapter.path and adapter.path.poses))
                self.assertTrue(adapter.wait(lambda: adapter.goal is not None))
                self.assertTrue(json.loads(adapter.goal.data)['final_approach'])
                self.assertGreater(len(adapter.path.poses), 4)
                end = adapter.path.poses[-1].pose.position
                self.assertAlmostEqual(end.x, -0.8)
                self.assertAlmostEqual(end.y, 0.0)

    def test_path_output_replans_on_new_odometry_or_plan(self):
        """Publish one rollout per odometry stamp unless a new plan arrives."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path') as adapter:
                rollout_stamps = []
                footprint_stamps = []

                def record_rollout(path):
                    if path.poses:
                        rollout_stamps.append(path.header.stamp)

                adapter.node.create_subscription(NavPath, '/local_path', record_rollout, 5)
                adapter.node.create_subscription(
                    PolygonStamped, '/footprint',
                    lambda footprint: footprint_stamps.append(footprint.header.stamp),
                    qos_profile_sensor_data)

                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True)
                first_stamp = adapter.node.get_clock().now().to_msg()
                adapter.plan.publish(plan)
                self.assertTrue(adapter.wait(
                    lambda: rollout_stamps and rollout_stamps[-1] == first_stamp,
                    duration=0.4, odom_stamp=first_stamp))
                self.assertTrue(adapter.wait(
                    lambda: footprint_stamps.count(first_stamp) >= 4,
                    duration=0.4, odom_stamp=first_stamp))
                # Drain any path messages sent on the same ticks as the footprints.
                self.assertFalse(adapter.wait(
                    lambda: rollout_stamps.count(first_stamp) > 1,
                    duration=0.06, odom_stamp=first_stamp),
                    'Published multiple rollouts for the same odometry stamp')

                newer_stamp = adapter.node.get_clock().now().to_msg()
                self.assertTrue(adapter.wait(
                    lambda: rollout_stamps.count(newer_stamp) == 1,
                    duration=0.4, odom_stamp=newer_stamp))

                adapter.plan.publish(adapter.make_plan(20))
                self.assertTrue(adapter.wait(
                    lambda: rollout_stamps.count(newer_stamp) == 2,
                    duration=0.4, odom_stamp=newer_stamp))
                first_rollout = rollout_stamps.index(first_stamp)
                self.assertEqual(
                    rollout_stamps[first_rollout:], [first_stamp, newer_stamp, newer_stamp])

    def test_path_output_replans_immediately_on_odometry(self):
        """Publish before the next watchdog tick and only once for the new stamp."""
        overrides = {
            'controller_frequency': 2.0, 'odom_timeout': 3.0,
            'FollowPath.model_dt': 0.5, 'FollowPath.time_steps': 6,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                rollouts = []
                footprints = []

                def record_rollout(path):
                    if path.poses:
                        rollouts.append(path.header.stamp)

                adapter.node.create_subscription(NavPath, '/local_path', record_rollout, 5)
                adapter.node.create_subscription(
                    PolygonStamped, '/footprint', lambda msg: footprints.append(msg.header.stamp),
                    qos_profile_sensor_data)
                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True)
                adapter.plan.publish(plan)
                first_stamp = adapter.next_path().header.stamp
                # Two subsequent ticks leave the odometry trigger eligible and
                # put the next message near the start of the 0.5 s timer period.
                self.assertTrue(adapter.wait(
                    lambda: footprints.count(first_stamp) >= 3,
                    duration=1.5, odom_stamp=first_stamp))

                new_stamp = adapter.node.get_clock().now().to_msg()
                self.assertTrue(adapter.wait(
                    lambda: new_stamp in rollouts, duration=0.25, odom_stamp=new_stamp))
                self.assertTrue(adapter.wait(
                    lambda: footprints.count(new_stamp) >= 3,
                    duration=1.2, odom_stamp=new_stamp))
                self.assertFalse(adapter.wait(
                    lambda: rollouts.count(new_stamp) > 1,
                    duration=0.08, odom_stamp=new_stamp))

    def test_path_output_braking_corridor(self):
        """Shorten a high-speed path only when an obstacle is within braking range."""
        # Coast straight to isolate the follower's path limiter from the optimizer.
        overrides = {
            'FollowPath.Terrain25DCritic.enabled': 'false',
            'FollowPath.ax_min': 0.0,
            'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0,
            'FollowPath.wz_max': 0.0,
            # Keep the single-cell synthetic obstacle lethal for braking-corridor testing.
            'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan(45)
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.vx = 2.0
                adapter.active_plan = plan

                def full_path():
                    return (adapter.path and arc_length(adapter.path) > 2.6
                            and adapter.path.poses[-1].pose.position.x > 2.5
                            and abs(adapter.path.poses[-1].pose.position.y) < 0.15)

                self.assertTrue(adapter.wait(full_path))
                adapter.terrain_obstacles = [
                    adapter.body_point(forward, 0.15) for forward in (2.71, 2.73)
                ]

                def limited_path():
                    return (adapter.path and len(adapter.path.poses) >= 2
                            and adapter.preview == adapter.path.poses[0].header
                            and adapter.clear_preview != adapter.preview
                            and 2.25 <= arc_length(adapter.path) <= 2.40)

                self.assertTrue(adapter.wait(limited_path))
                adapter.terrain_obstacles = []
                self.assertTrue(adapter.wait(full_path))

                adapter.terrain_obstacles = [
                    adapter.body_point(forward, 0.15) for forward in (0.66, 0.68)
                ]
                adapter.vx = 0.45
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and abs(arc_length(adapter.path) - 0.35) < 1e-6))
                adapter.vx = 0.30
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and arc_length(adapter.path) > 0.35))

    def test_path_output_braking_corridor_recovers_gradually(self):
        """Apply a new clamp immediately and release it by at most 0.45 m per tick."""
        overrides = {
            'FollowPath.time_steps': 40, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                costmap_has_obstacle = False

                def observe_costmap(message):
                    nonlocal costmap_has_obstacle
                    costmap_has_obstacle = 254 in message.data

                topic = '/gmppi_local_planner_node/costmap_raw'
                adapter.node.create_subscription(Costmap, topic, observe_costmap, 5)
                adapter.node.create_subscription(
                    CostmapUpdate, topic + '_updates', observe_costmap, 5)

                plan = adapter.make_plan(45)
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.vx = 1.0
                adapter.plan.publish(plan)
                baseline = adapter.next_path()
                full_length = arc_length(baseline)
                self.assertGreater(full_length, 1.8)

                # Wait for each map change with the previous odometry stamp held fixed.
                adapter.terrain_obstacles = [
                    adapter.body_point(forward, lateral)
                    for forward in (0.89, 0.91) for lateral in (0.13, 0.17)
                ]
                self.assertTrue(adapter.wait(
                    lambda: costmap_has_obstacle, odom_stamp=baseline.header.stamp))
                shortened = adapter.next_path()
                short_length = arc_length(shortened)
                self.assertAlmostEqual(short_length, 0.50, delta=0.051)

                adapter.terrain_obstacles = []
                self.assertTrue(adapter.wait(
                    lambda: not costmap_has_obstacle, odom_stamp=shortened.header.stamp))
                for tick in range(1, 5):
                    length = arc_length(adapter.next_path())
                    self.assertAlmostEqual(length, min(full_length, short_length + 0.45 * tick),
                                           delta=0.06)

    def test_path_output_braking_corridor_limits_curved_detour(self):
        """Shorten a curved rollout when the straight-ahead corridor is blocked."""
        overrides = {
            'FollowPath.time_steps': 20, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.az_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.active_plan = plan
                adapter.vx = 1.0
                adapter.wz = 0.9
                baseline = adapter.next_path()
                self.assertGreater(arc_length(baseline), 0.95)
                self.assertGreater(baseline.poses[-1].pose.position.y, 0.35)
                # Cover both sides of the sampled lateral offset at a costmap cell boundary.
                adapter.terrain_obstacles = [
                    adapter.body_point(0.87, lateral) for lateral in (-0.17, -0.13)
                ]
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and adapter.path.poses
                    and adapter.preview == adapter.path.poses[0].header
                    and adapter.preview != adapter.clear_preview
                    and 0.40 <= arc_length(adapter.path) <= 0.52))

    def test_path_output_adapts_blending_to_maximum_deviation(self):
        """Use the maximum rollout deviation when the entire path overlaps."""
        # Coast straight so odometry yaw sets a deterministic world-frame rollout.
        overrides = {
            'FollowPath.time_steps': 20, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.Terrain25DCritic.enabled': 'false',
        }
        cases = ((0.10, 0.45), (0.16, 0.60), (0.22, 0.75), (0.30, 0.75), (0.50, 1.0))
        for deviation, alpha in cases:
            with self.subTest(deviation=deviation), tempfile.TemporaryDirectory() as directory:
                with run_adapter(
                        Path(directory), output_mode='path', overrides=overrides) as adapter:
                    plan = adapter.make_plan()
                    adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                    adapter.vx = 1.01
                    adapter.plan.publish(plan)
                    self.assertAlmostEqual(arc_length(adapter.next_path()), 1.01, places=5)

                    length = 1.0
                    change = 2 * math.asin(deviation / (2 * length))
                    adapter.vx = 1.0
                    adapter.yaw += change
                    path = adapter.next_path()
                    for i, sample in enumerate(path.poses):
                        arc = length * i / (len(path.poses) - 1)
                        point = sample.pose.position
                        self.assertAlmostEqual(
                            point.x, arc * (alpha + (1 - alpha) * math.cos(change)), places=5)
                        self.assertAlmostEqual(
                            point.y, -(1 - alpha) * arc * math.sin(change), places=5)

    def test_path_output_blends_with_shorter_previous_path(self):
        """Blend through the tail when the previous path covers 57 percent of the rollout."""
        overrides = {
            'FollowPath.time_steps': 20, 'FollowPath.ax_min': 0.0, 'FollowPath.ax_max': 0.0,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.vx = 0.50
                adapter.plan.publish(plan)
                self.assertAlmostEqual(arc_length(adapter.next_path()), 0.50, places=5)

                adapter.vx = 0.88
                end = adapter.next_path().poses[-1].pose.position
                self.assertAlmostEqual(end.x, 0.50 + 0.75 * (0.88 - 0.50), places=5)
                self.assertAlmostEqual(end.y, 0.0, places=5)

    def test_path_output_optimizer_failure_recovers_with_turn_guide(self):
        """Guide toward an open side when the optimizer cannot clear a grazing obstacle."""
        overrides = {
            'FollowPath.time_steps': 10, 'FollowPath.vx_min': 0.44, 'FollowPath.vx_max': 0.44,
            'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.retry_attempt_limit': 0, 'local_costmap.footprint_padding': 0.02,
            # Keep the grazing cell a hard contact to exercise optimizer failure.
            'FollowPath.Terrain25DCritic.soft_footprint_padding': 0.0,
            'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan(heading_offset=math.pi / 2)
                adapter.vx = 0.44
                # Every rollout starts with the rear corner grazing the obstacle,
                # and the 0.50 s horizon is too short to confirm escape.
                adapter.terrain_obstacles = [adapter.body_point(-0.52, 0.255)]
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.plan.publish(plan)
                stamp = adapter.node.get_clock().now().to_msg()
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and adapter.path.header.stamp == stamp
                    and len(adapter.path.poses) == 4
                    and adapter.preview == adapter.path.poses[0].header
                    and adapter.state.data == 1,
                    odom_stamp=stamp))
                self.assertIn('Optimizer fail to compute path',
                              (Path(directory) / 'adapter.log').read_text())
                self.assertEqual(adapter.path.header.frame_id, 'horizon')
                self.assertAlmostEqual(arc_length(adapter.path), 0.24)
                end = adapter.path.poses[-1].pose
                self.assertAlmostEqual(end.position.x, 0.0)
                self.assertAlmostEqual(end.position.y, 0.24)
                self.assertAlmostEqual(2 * math.atan2(end.orientation.z, end.orientation.w),
                                       math.pi / 2)
                preview = adapter.preview
                self.assertFalse(adapter.wait(
                    lambda: not adapter.path.poses or adapter.preview != preview,
                    duration=0.25, odom_stamp=stamp))

    def test_path_output_optimizer_failure_fallback(self):
        """Reuse a safe prefix briefly and stop on expiry or a blocked prefix."""
        overrides = {'FollowPath.retry_attempt_limit': 0}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                paths = []
                adapter.node.create_subscription(NavPath, '/local_path', paths.append, 20)
                plan = adapter.make_plan(45)
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.vx = 2.2
                adapter.active_plan = plan

                def full_path():
                    return adapter.path and arc_length(adapter.path) > 2.6

                def place_wall(forward):
                    adapter.terrain_obstacles = [
                        adapter.body_point(forward + depth * 0.025, side * 0.025)
                        for depth in range(4) for side in range(-60, 61)
                    ]

                def empty_path():
                    return adapter.path and not adapter.path.poses

                self.assertTrue(adapter.wait(full_path))
                paths.clear()
                # The front footprint hits this wall during fresh high-speed rollouts.
                # The cached prefix still has enough clearance to reach 0.80 m.
                place_wall(1.45)

                def has_fallback():
                    return (adapter.path and 0.25 <= arc_length(adapter.path) <= 0.80
                            and adapter.preview == adapter.path.poses[0].header
                            and adapter.clear_preview != adapter.preview)

                self.assertTrue(adapter.wait(has_fallback))
                self.assertEqual(adapter.path.header.frame_id, 'horizon')
                self.assertTrue(adapter.wait(empty_path))
                self.assertTrue(adapter.wait(lambda: any(not path.poses for path in paths)))
                first_short = next(i for i, path in enumerate(paths)
                                   if 0.25 <= arc_length(path) <= 0.80)
                first_stop = next(i for i, path in enumerate(paths) if not path.poses)
                self.assertLess(first_short, first_stop)
                start = RosTime.from_msg(paths[first_short].poses[0].header.stamp)
                stop = RosTime.from_msg(paths[first_stop].header.stamp)
                # The 20 Hz controller observes expiry on its next control tick.
                self.assertAlmostEqual((stop - start).nanoseconds / 1e9, 0.175, delta=0.065)
                self.assertEqual(adapter.state.data, 1)

                adapter.terrain_obstacles = []
                self.assertTrue(adapter.wait(full_path))
                paths.clear()
                # Block the forward corridor and alternative turn headings.
                place_wall(0.12)
                adapter.terrain_obstacles.extend(
                    adapter.body_point(forward * 0.025, side)
                    for forward in range(-14, 15) for side in (-0.13, 0.13))
                self.assertTrue(adapter.wait(empty_path))
                self.assertTrue(adapter.wait(lambda: any(not path.poses for path in paths)))
                first_stop = next(i for i, path in enumerate(paths) if not path.poses)
                self.assertTrue(all(arc_length(path) > 2.6 for path in paths[:first_stop]))

    def test_path_output_optimizer_failure_fallback_from_grazing_start(self):
        """Reuse a 0.22 m prefix when only its starting pose grazes an obstacle."""
        overrides = {
            'FollowPath.time_steps': 10, 'FollowPath.vx_min': 0.44,
            'FollowPath.vx_max': 0.44, 'FollowPath.vy_max': 0.0, 'FollowPath.wz_max': 0.0,
            'FollowPath.retry_attempt_limit': 0, 'local_costmap.footprint_padding': 0.02,
            # Keep the grazing cell a hard contact to exercise optimizer failure.
            'FollowPath.Terrain25DCritic.soft_footprint_padding': 0.0,
            'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0,
        }
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='path', overrides=overrides) as adapter:
                plan = adapter.make_plan()
                adapter.configure(1, plan=plan, planner_only=True, speed_limit=0.0)
                adapter.vx = 0.44
                cached_stamp = adapter.node.get_clock().now().to_msg()
                adapter.plan.publish(plan)
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and 0.20 <= arc_length(adapter.path) <= 0.24
                    and adapter.path.header.stamp == cached_stamp
                    and adapter.clear_preview == adapter.path.poses[0].header,
                    odom_stamp=cached_stamp))
                cached = adapter.path

                # The rear corner grazes one cell. The optimizer's 0.50 s horizon
                # ends before it can confirm escape, but subsequent cached poses are clear.
                adapter.terrain_obstacles = [adapter.body_point(-0.52, 0.255)]
                # Let the costmap receive the obstacle while odometry still refers to the cache.
                self.assertFalse(adapter.wait(
                    lambda: adapter.path.poses != cached.poses,
                    duration=0.12, odom_stamp=cached_stamp))
                failure_stamp = adapter.node.get_clock().now().to_msg()
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and adapter.path.poses
                    and adapter.path.header.stamp == failure_stamp
                    and adapter.preview == adapter.path.poses[0].header
                    and adapter.clear_preview != adapter.preview, odom_stamp=failure_stamp))
                self.assertEqual(
                    [point.pose for point in adapter.path.poses],
                    [point.pose for point in cached.poses])
                # A normal rollout is published only once per odometry stamp.
                first_fallback = adapter.path.poses[0].header
                self.assertTrue(adapter.wait(
                    lambda: adapter.path.poses and adapter.path.header.stamp == failure_stamp
                    and adapter.path.poses[0].header != first_fallback, odom_stamp=failure_stamp))
                self.assertTrue(adapter.wait(
                    lambda: not adapter.path.poses, odom_stamp=failure_stamp))

    def test_path_output_contract(self):
        """Check the body-frame rollout, matched preview and stop paths."""
        # Keep the single synthetic obstacle point lethal for stop-policy testing.
        overrides = {'local_costmap.terrain_layer.isolated_lethal_neighbor_radius': 0.0}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(
                    Path(directory), output_mode='path',
                    odom_frame='world', overrides=overrides) as adapter:
                def has_preview():
                    return (adapter.path and len(adapter.path.poses) >= 2
                            and adapter.preview == adapter.path.poses[0].header)

                def empty_path():
                    return adapter.path and not adapter.path.poses

                def assert_no_velocity_publisher():
                    self.assertIsNone(adapter.cmd)
                    self.assertEqual(adapter.node.count_publishers('/cmd_vel_nav'), 0)

                self.assertTrue(adapter.wait(empty_path))
                self.assertEqual(adapter.path.header.frame_id, 'horizon')
                assert_no_velocity_publisher()
                self.assertEqual(adapter.node.count_services('/path_follower/configure'), 0)
                self.assertEqual(adapter.node.count_services('/navigation/set_speed_limit'), 0)
                self.assertTrue(adapter.atomic(
                    'set_obstacle_policy', policy='stop', command_id='path-test').successful)
                plan = adapter.make_plan(10)
                adapter.configure(1, plan=plan, planner_only=True)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(has_preview))
                self.assertIsNone(adapter.clear_preview)
                path = adapter.path
                self.assertEqual(path.header.frame_id, 'horizon')
                self.assertGreater(path.header.stamp.sec, 0)
                self.assertEqual(path.poses[0].header.frame_id, 'horizon')
                self.assertTrue(all(point.header == path.poses[0].header for point in path.poses))
                start = path.poses[0].pose
                self.assertAlmostEqual(start.position.x, 0.0)
                self.assertAlmostEqual(start.position.y, 0.0)
                second = path.poses[1].pose.position
                self.assertAlmostEqual(2 * math.atan2(start.orientation.z, start.orientation.w),
                                       math.atan2(second.y, second.x))
                self.assertTrue(all(point.pose.position.z == 0.0 for point in path.poses))
                self.assertAlmostEqual(path.poses[-1].pose.position.x, 1.0, delta=0.05)
                self.assertTrue(10 <= len(path.poses) <= 17)
                self.assertTrue(adapter.wait(lambda: adapter.goal is not None))
                goal = json.loads(adapter.goal.data)
                self.assertEqual((goal['schema_version'], goal['task_id'], goal['segment_id']),
                                 (1, 1, 1))
                self.assertTrue(goal['final_approach'])
                self.assertEqual(goal['terminal_pose']['frame_id'], 'world')
                terminal = plan.poses[-1].pose.position
                self.assertEqual(goal['terminal_pose']['position'],
                                 [terminal.x, terminal.y, terminal.z])
                self.assertEqual(adapter.state.data, 1)
                assert_no_velocity_publisher()

                adapter.guard.publish(Bool(data=True))
                self.assertTrue(adapter.wait(empty_path))
                self.assertEqual(adapter.path.header.frame_id, 'horizon')
                adapter.guard.publish(Bool(data=False))
                self.assertTrue(adapter.wait(has_preview))

                adapter.active_plan = None
                plan = adapter.make_plan()
                adapter.configure(2, plan=plan, planner_only=True)
                adapter.active_plan = plan
                stamp = adapter.next_path().header.stamp
                self.assertTrue(adapter.wait(
                    lambda: has_preview() and adapter.path.header.stamp == stamp
                    and adapter.state.data == 1, odom_stamp=stamp))
                adapter.obstacle = True
                self.assertTrue(adapter.wait(empty_path))
                self.assertEqual(adapter.state.data, 1)
                self.assertFalse(adapter.wait(has_preview, duration=0.3))
                adapter.obstacle = False
                self.assertTrue(adapter.wait(has_preview))
                self.assertIsNone(adapter.clear_preview)

                adapter.active_plan = None
                plan = adapter.make_plan(0)
                adapter.configure(3, plan=plan, planner_only=True)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(lambda: adapter.state.data == 2 and empty_path()))
                self.assertEqual(adapter.path.header.frame_id, 'horizon')
                assert_no_velocity_publisher()

                result = adapter.atomic(
                    'set_obstacle_policy', policy='avoid', command_id='path-clear-test')
                self.assertTrue(result.successful, result.reason)
                plan = adapter.make_plan()
                adapter.configure(4, plan=plan, planner_only=True)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(
                    lambda: has_preview()
                    and adapter.clear_preview == adapter.path.poses[0].header))

    def test_cmd_vel_local_path_uses_body_frame_contract(self):
        """Publish body-frame /local_path without follower-only markers in cmd_vel mode."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory), output_mode='cmd_vel') as adapter:
                adapter.x, adapter.y, adapter.yaw = 1.5, -2.0, math.pi / 2
                plan = adapter.make_plan(20)
                adapter.configure(1, plan=plan)
                adapter.active_plan = plan
                self.assertTrue(adapter.wait(adapter.has_rollout))
                path = adapter.path
                self.assertEqual(path.header.frame_id, 'horizon')
                self.assertTrue(all(point.header.frame_id == 'horizon' for point in path.poses))
                start = path.poses[0].pose
                self.assertAlmostEqual(start.position.x, 0.0)
                self.assertAlmostEqual(start.position.y, 0.0)
                self.assertAlmostEqual(start.position.z, 0.0)
                self.assertAlmostEqual(2 * math.atan2(start.orientation.z, start.orientation.w),
                                       0.0, places=5)
                self.assertGreater(path.poses[-1].pose.position.x, 0.1)
                self.assertLess(abs(path.poses[-1].pose.position.y), 0.15)

                # Verify alignHeading previews are also transformed into the body frame.
                adapter.active_plan = None
                turn_plan = adapter.make_plan(20, heading_offset=math.pi * 0.75)
                adapter.configure(2, plan=turn_plan)
                adapter.active_plan = turn_plan
                self.assertTrue(adapter.wait(
                    lambda: adapter.path and len(adapter.path.poses) == 2
                    and adapter.cmd and adapter.cmd.angular.z > 0.1))
                self.assertEqual(adapter.path.header.frame_id, 'horizon')
                self.assertTrue(
                    all(point.header.frame_id == 'horizon' for point in adapter.path.poses))
                start, end = adapter.path.poses[0].pose, adapter.path.poses[1].pose
                self.assertAlmostEqual(start.position.x, 0.0)
                self.assertAlmostEqual(start.position.y, 0.0)
                self.assertAlmostEqual(end.position.x, 0.0)
                self.assertAlmostEqual(end.position.y, 0.0)
                self.assertAlmostEqual(2 * math.atan2(start.orientation.z, start.orientation.w),
                                       0.0, places=5)
                self.assertGreater(2 * math.atan2(end.orientation.z, end.orientation.w), 0.0)

                # Verify follower-private position_only marker is never written in cmd_vel mode.
                adapter.active_plan = None
                near_plan = adapter.make_plan(3)
                goal = near_plan.poses[-1]
                goal_yaw = adapter.yaw + math.pi / 2
                goal.pose.orientation.z = math.sin(goal_yaw / 2)
                goal.pose.orientation.w = math.cos(goal_yaw / 2)
                request = LocalPlannerConfigure.Request(
                    task_id=1, segment_id=3, arrival_mode='position_only',
                    reset_task_state=False, terminal_xy_tolerance=0.2,
                    terminal_yaw_tolerance=0.3, speed_limit_mps=0.35, terminal_pose=goal)
                for srv in ('/path_follower/configure', '/local_planner/configure'):
                    response = adapter.call(LocalPlannerConfigure, srv, request)
                    self.assertTrue(response.success, response.message)
                adapter.active_plan = near_plan
                self.assertTrue(adapter.wait(adapter.has_rollout))
                self.assertEqual(adapter.path.header.frame_id, 'horizon')
                self.assertTrue(
                    all(point.header.frame_id == 'horizon' for point in adapter.path.poses))
                self.assertNotEqual(adapter.path.poses[0].pose.orientation.w, 98.0)
                self.assertAlmostEqual(adapter.path.poses[0].pose.orientation.w, 1.0, places=5)

                adapter.guard.publish(Bool(data=True))
                self.assertTrue(adapter.wait(adapter.stopped))
                self.assertEqual(adapter.path.header.frame_id, 'horizon')

    def test_event_paths_require_matching_lease(self):
        """Verify event path ownership and lease expiry."""
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            with run_adapter(Path(directory)) as adapter:
                check_event_paths_require_matching_lease(adapter)

    def test_motion_profile_switching_in_cmd_vel_and_path_modes(self):
        """Switch profiles via gait state and service in both output modes."""
        overrides = {
            'FollowPath.profile_names': '[rough]',
            'FollowPath.profiles.rough.vx_max': 0.8,
            'FollowPath.profiles.rough.vy_max': 0.2,
            'FollowPath.profiles.rough.wz_max': 0.9,
            'FollowPath.profiles.rough.lateral_forward_speed_samples': '[0.0]',
            'FollowPath.profiles.rough.lateral_speed_samples': '[0.2]',
            'FollowPath.profiles.rough.clearance_scale': 1.25,
            'gait_profile_map.rough': '[12]',
        }
        for mode in ('cmd_vel', 'path'):
            with self.subTest(output_mode=mode):
                with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
                    with run_adapter(Path(directory), output_mode=mode,
                                     overrides=overrides) as adapter:
                        self.assertTrue(adapter.wait(
                            lambda: adapter.motion_profile is not None
                            and json.loads(adapter.motion_profile.data)['profile'] == 'normal'
                            and json.loads(adapter.motion_profile.data)['source'] == 'default'))

                        # Legacy stair_gaits still maps gait 6 -> stair.
                        adapter.gait.publish(Int32(data=6))
                        self.assertTrue(adapter.wait(
                            lambda: json.loads(adapter.motion_profile.data) == {
                                'schema_version': 1, 'command_id': '',
                                'profile': 'stair', 'source': 'gait',
                            }))
                        if mode == 'cmd_vel':
                            self.assertTrue(adapter.wait(
                                lambda: adapter.speed is not None
                                and math.isclose(
                                    json.loads(adapter.speed.data)['effective_limit_mps'],
                                    1.0, abs_tol=1e-5)))

                        # Custom gait_profile_map.rough maps gait 12 -> rough.
                        adapter.gait.publish(Int32(data=12))
                        self.assertTrue(adapter.wait(
                            lambda: json.loads(adapter.motion_profile.data) == {
                                'schema_version': 1, 'command_id': '',
                                'profile': 'rough', 'source': 'gait',
                            }))
                        if mode == 'cmd_vel':
                            self.assertTrue(adapter.wait(
                                lambda: math.isclose(
                                    json.loads(adapter.speed.data)['effective_limit_mps'],
                                    math.hypot(0.8, 0.2), abs_tol=1e-5)))

                        # Unknown gait falls back to default profile.
                        adapter.gait.publish(Int32(data=33))
                        self.assertTrue(adapter.wait(
                            lambda: json.loads(adapter.motion_profile.data) == {
                                'schema_version': 1, 'command_id': '',
                                'profile': 'normal', 'source': 'gait',
                            }))

                        # Explicit service command switches profiles and rejects invalid inputs.
                        self.assertFalse(adapter.atomic(
                            'set_motion_profile', profile='unknown', command_id='bad-1',
                        ).successful)
                        self.assertFalse(adapter.atomic(
                            'set_motion_profile', profile='rough', command_id='',
                        ).successful)
                        self.assertTrue(adapter.atomic(
                            'set_motion_profile', profile='rough', command_id='mp-1',
                        ).successful)
                        self.assertTrue(adapter.wait(
                            lambda: json.loads(adapter.motion_profile.data) == {
                                'schema_version': 1, 'command_id': 'mp-1',
                                'profile': 'rough', 'source': 'command',
                            }))


if __name__ == '__main__':
    unittest.main()
