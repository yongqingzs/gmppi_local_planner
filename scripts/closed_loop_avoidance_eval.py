#!/usr/bin/python3
"""Evaluate installed local planners in closed-loop D1M obstacle courses."""

import argparse
from array import array
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import pairwise
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import time

from ament_index_python.packages import get_package_prefix
from builtin_interfaces.msg import Time
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped, Quaternion, TransformStamped, Twist
from inspection_interfaces.srv import LocalPlannerConfigure
from nav_msgs.msg import Odometry, Path as NavPath
from rcl_interfaces.srv import SetParametersAtomically
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header, Int32, String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster


STEP_NS = 50_000_000
NS_PER_SECOND = 1_000_000_000
DT = STEP_NS / NS_PER_SECOND
STUCK_STEPS = round(4.0 / DT)
HALF_LENGTH, HALF_WIDTH = 0.5, 0.235
GRID = 0.1
SENSOR_RANGE = 4.0
CONTACT_EPSILON = 1e-12
POINT = struct.Struct('<ffff')
NOISE_COLOR = '#7b3294'
PLANNER_NAMES = {'mppi': 'gmppi_local_planner', 'local_planner': 'local_planner'}
PLANNER_COLORS = {'mppi': '#0072b2', 'local_planner': '#d55e00'}
METRIC_COLUMNS = (
    ('termination', 'Termination'),
    ('elapsed_sim_s', 'Time (s)'),
    ('mean_vx', 'Mean vx (m/s)'),
    ('peak_vx', 'Peak vx (m/s)'),
    ('mean_abs_vy', 'Mean |vy| (m/s)'),
    ('mean_abs_wz', 'Mean |wz| (rad/s)'),
    ('mean_abs_dvx', 'Mean |dvx|/dt (m/s²)'),
    ('mean_abs_dwz', 'Mean |dwz|/dt (rad/s²)'),
    ('path_length_m', 'Path length (m)'),
    ('min_clearance_m', 'Min. clearance (m)'),
    ('mean_abs_lateral_err_m', 'Mean lateral error (m)'),
)


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    width: float
    height: float

    def contains(self, x, y):
        return abs(x - self.x) <= self.width / 2 and abs(y - self.y) <= self.height / 2


@dataclass(frozen=True)
class SoftCostZone(Box):
    intensity: float


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float

    def contains(self, x, y):
        return (x - self.x) ** 2 + (y - self.y) ** 2 <= self.radius ** 2


@dataclass(frozen=True)
class MovingCircle:
    x0: float
    y0: float
    vx: float
    vy: float
    radius: float

    def at(self, elapsed):
        return Circle(self.x0 + self.vx * elapsed, self.y0 + self.vy * elapsed, self.radius)


@dataclass(frozen=True)
class Scenario:
    route: tuple[tuple[float, float] | tuple[float, float, float], ...]
    boxes: tuple[Box, ...]
    max_time: int
    yaw0: float = 0.0
    terrain_grid: float = GRID
    gait_state: int = 0
    moving_circles: tuple[MovingCircle, ...] = ()
    soft_zones: tuple[SoftCostZone, ...] = ()
    noise_boxes: tuple[Box, ...] = ()

    def obstacles(self, elapsed):
        """Return the solid obstacles for sensing and collision checks."""
        return (*self.boxes, *(circle.at(elapsed) for circle in self.moving_circles))


def rear_corner_wall_scenario():
    x, y, yaw = 0.13, -0.01, math.radians(-10)
    rear_right_x = x - HALF_LENGTH * math.cos(yaw) + HALF_WIDTH * math.sin(yaw)
    wall_right = rear_right_x - 0.02
    heading = yaw + math.radians(132)
    goal = (x + 6.0 * math.cos(heading), y + 6.0 * math.sin(heading))
    # Sample at D1M costmap resolution so the grazing corner shares the occupied cell.
    wall = Box(wall_right - 0.15, -0.40, 0.3, 0.56)
    return Scenario(((x, y), goal), (wall,), 25, yaw0=yaw, terrain_grid=0.05)


CORE_SCENARIOS = {
    'center_box': Scenario(((0, 0), (10, 0)), (Box(4.5, 0.0, 0.8, 0.8),), 25),
    'slalom_two_obstacles': Scenario(
        ((0, 0), (12, 0)), (Box(3.5, 0.25, 0.7, 0.7), Box(7.5, -0.25, 0.7, 0.7)), 30),
    'narrow_corridor_offset': Scenario(
        ((0, 0), (10, 0)),
        (Box(5.0, 1.35, 12.0, 0.3), Box(5.0, -1.35, 12.0, 0.3), Box(4.5, 0.45, 0.7, 0.7)),
        25),
    'turn_with_corner_obstacle': Scenario(
        ((0, 0), (5, 0), (5, 5)), (Box(3.6, 1.4, 1.0, 1.0), Box(2.5, 0.0, 0.6, 0.6)), 30),
    'moving_person_crossing': Scenario(
        ((0, 0), (10, 0)), (), 25, moving_circles=(MovingCircle(5.0, -2.2, 0.0, 0.55, 0.3),)),
    'rear_corner_wall': rear_corner_wall_scenario(),
}

SCENARIOS = {
    **CORE_SCENARIOS,
    'narrow_doorway': Scenario(
        ((0, 0), (10, 0)), (Box(5.0, 2.025, 0.4, 3.0), Box(5.0, -2.025, 0.4, 3.0)), 25),
    'stair_corridor_gait': Scenario(
        ((0, 0), (10, 0)),
        (Box(5.0, 0.775, 12.0, 0.3), Box(5.0, -0.775, 12.0, 0.3), Box(4.5, 0.25, 0.3, 0.3)),
        30, gait_state=6),
    'sparse_noise_corridor': Scenario(
        ((0, 0), (10, 0)),
        (Box(5.0, 1.35, 12.0, 0.3), Box(5.0, -1.35, 12.0, 0.3)),
        30, terrain_grid=0.05,
        # Place each noise point on one terrain cell centre.
        noise_boxes=tuple(Box(x, y, 0.05, 0.05) for x, y in (
            (2.525, 0.325), (3.625, -0.225), (4.725, 0.025),
            (5.825, -0.375), (6.925, 0.175), (7.975, -0.125),
        ))),
    'soft_terrain_ramp': Scenario(
        ((0, 0), (10, 0)), (), 25, soft_zones=(SoftCostZone(5.0, 0.0, 3.0, 1.2, 0.45),)),
    'u_turn_corridor': Scenario(
        ((0, 0), (5.5, 0), (5.5, 2.6), (0.5, 2.6)),
        (Box(2.7, -1.05, 8.0, 0.3), Box(2.7, 3.65, 8.0, 0.3),
         Box(-1.15, 1.3, 0.3, 4.7), Box(6.55, 1.3, 0.3, 4.7),
         Box(1.6, 1.3, 5.5, 0.3)),
        35),
    's_curve_chicane': Scenario(
        ((0, 0), (14, 0)),
        (Box(3.5, 0.35, 0.7, 0.7), Box(7.0, -0.35, 0.7, 0.7), Box(10.5, 0.35, 0.7, 0.7)),
        30),
    'start_misaligned_heading': Scenario(
        ((0, 0), (8, 0)), (Box(-0.95, 0.3, 0.3, 1.4),), 30, yaw0=math.radians(150)),
    'fast_head_on_person': Scenario(
        ((0, 0), (10, 0)), (), 25, moving_circles=(MovingCircle(9.0, 0.12, -1.0, 0.0, 0.3),)),
    'stacked_floor_goal': Scenario(
        ((0, 0, 0), (4.5, 0, 1.0), (4.5, 2.5, 2.0), (0, 2.5, 2.6), (0, 0, 3.0)), (), 40),
}


def clamp(value, lower, upper):
    return min(max(value, lower), upper)


def corners(x, y, half_length, half_width, cosine=1.0, sine=0.0):
    return tuple(
        (x + cosine * u - sine * v, y + sine * u + cosine * v)
        for u, v in ((-half_length, -half_width), (half_length, -half_width),
                     (half_length, half_width), (-half_length, half_width))
    )


def segment_fraction(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    px, py = point[0] - a[0], point[1] - a[1]
    return clamp((px * dx + py * dy) / (dx * dx + dy * dy), 0.0, 1.0)


def point_segment_distance(point, a, b):
    fraction = segment_fraction(point, a, b)
    return math.hypot(point[0] - a[0] - (b[0] - a[0]) * fraction,
                      point[1] - a[1] - (b[1] - a[1]) * fraction)


def clearance(robot, obstacle):
    """Return Euclidean separation from solid obstacles, with zero for contact."""
    if isinstance(obstacle, SoftCostZone):
        return math.inf
    cosine, sine = math.cos(robot.yaw), math.sin(robot.yaw)
    dx, dy = obstacle.x - robot.x, obstacle.y - robot.y
    if isinstance(obstacle, Circle):
        u, v = cosine * dx + sine * dy, -sine * dx + cosine * dy
        gap = math.hypot(max(abs(u) - HALF_LENGTH, 0.0), max(abs(v) - HALF_WIDTH, 0.0))
        separation = gap - obstacle.radius
        return separation if separation > CONTACT_EPSILON else 0.0

    # The separating axis test detects both edge intersections and containment.
    for u, v in ((1.0, 0.0), (0.0, 1.0), (cosine, sine), (-sine, cosine)):
        robot_radius = (HALF_LENGTH * abs(u * cosine + v * sine) +
                        HALF_WIDTH * abs(-u * sine + v * cosine))
        box_radius = abs(u) * obstacle.width / 2 + abs(v) * obstacle.height / 2
        if abs(dx * u + dy * v) > robot_radius + box_radius + CONTACT_EPSILON:
            break
    else:
        return 0.0

    footprint = corners(robot.x, robot.y, HALF_LENGTH, HALF_WIDTH, cosine, sine)
    box = corners(obstacle.x, obstacle.y, obstacle.width / 2, obstacle.height / 2)
    return min(
        point_segment_distance(point, a, b)
        for vertices, polygon in ((footprint, box), (box, footprint))
        for point in vertices
        for a, b in pairwise((*polygon, polygon[0]))
    )


@dataclass
class Robot:
    x: float
    y: float
    yaw: float
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    z: float = 0.0
    route_progress: float = 0.0

    def advance(self, command, *, deadband=False):
        vx, vy, wz = command.linear.x, command.linear.y, command.angular.z
        if deadband and math.hypot(vx, vy) < 0.15 and abs(wz) < 0.15:
            vx = vy = 0.0
        # Nominal D1M profile: ax in [-6.6, 1.2], ay in [-1.2, 1.2], |az| <= 2.5.
        vy_lo, vy_hi = self.vy - 1.2 * DT, self.vy + 1.2 * DT
        wz_lo, wz_hi = self.wz - 2.5 * DT, self.wz + 2.5 * DT
        # Limit forward acceleration while lateral or yaw velocity settles.
        lowest_yaw = abs(clamp(0.0, wz_lo, wz_hi))
        speed_cap = 2.2 if lowest_yaw <= 0.5 else 2.0 * (1.5 - lowest_yaw)
        if clamp(0.0, vy_lo, vy_hi) != 0.0:
            speed_cap = min(speed_cap, 1.0)
        self.vx = clamp(vx, max(-0.5, -speed_cap, self.vx - 6.6 * DT),
                        min(speed_cap, self.vx + 1.2 * DT))
        lateral_cap = 0.5 if abs(self.vx) <= 1.0 else 0.0
        yaw_cap = max(0.5, 1.5 - 0.5 * abs(self.vx))
        self.vy = clamp(clamp(vy, vy_lo, vy_hi), -lateral_cap, lateral_cap)
        self.wz = clamp(clamp(wz, wz_lo, wz_hi), -yaw_cap, yaw_cap)

        # Integrate the constant body-frame twist over the step.
        half_turn = self.wz * DT / 2
        scale = DT * math.sin(half_turn) / half_turn if half_turn else DT
        heading = self.yaw + half_turn
        self.x += scale * (self.vx * math.cos(heading) - self.vy * math.sin(heading))
        self.y += scale * (self.vx * math.sin(heading) + self.vy * math.cos(heading))
        self.yaw = math.remainder(self.yaw + 2 * half_turn, math.tau)

    def update_elevation(self, route, distance):
        # Project onto nearby route progress so overlapping floors cannot cause a z jump.
        # Allow extra progress at corners to account for cutting across the waypoints.
        lower = max(0.0, self.route_progress - 2 * distance)
        upper = self.route_progress + 2 * distance
        nearest = math.inf
        start = 0.0
        for a, b in pairwise(route):
            length = math.dist(a[:2], b[:2])
            end = start + length
            if start > upper:
                break
            if end >= lower:
                position = (self.x, self.y)
                projected = start + length * segment_fraction(position, a, b)
                progress = clamp(projected, max(lower, start), min(upper, end))
                fraction = (progress - start) / length
                gap = math.hypot(self.x - a[0] - (b[0] - a[0]) * fraction,
                                 self.y - a[1] - (b[1] - a[1]) * fraction)
                if gap < nearest:
                    nearest = gap
                    self.route_progress = progress
                    self.z = a[2] + (b[2] - a[2]) * fraction
            start = end


@dataclass
class Result:
    scenario: str
    ros_domain_id: int
    passed: bool = False
    goal_reached: bool = False
    collision: bool = False
    stuck: bool = False
    min_clearance_m: float | None = None
    max_lateral_deviation_m: float = 0.0
    avg_vx: float = 0.0
    max_abs_wz: float = 0.0
    elapsed_sim_s: float = 0.0
    termination: str = 'timeout'
    error: str | None = None
    planner_log: str | None = None
    planner_exit_code: int | None = None
    mean_vx: float = 0.0
    peak_vx: float = 0.0
    mean_abs_vy: float = 0.0
    mean_abs_wz: float = 0.0
    mean_abs_dvx: float = 0.0
    mean_abs_dwz: float = 0.0
    path_length_m: float = 0.0
    mean_abs_lateral_err_m: float = 0.0


@dataclass(frozen=True)
class Sample:
    elapsed: float
    x: float
    y: float
    vx: float
    wz: float
    yaw: float = 0.0
    vy: float = 0.0
    z: float = 0.0


def orientation(yaw):
    return Quaternion(z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def make_plan(route):
    plan = NavPath(header=Header(frame_id='map'))
    for a, b in pairwise(route):
        rotation = orientation(math.atan2(b[1] - a[1], b[0] - a[0]))
        steps = math.ceil(math.dist(a, b) / GRID)
        for i in range(steps):
            pose = PoseStamped(header=Header(frame_id='map'))
            for axis, start, end in zip(('x', 'y', 'z'), a, b):
                setattr(pose.pose.position, axis, start + (end - start) * i / steps)
            pose.pose.orientation = rotation
            plan.poses.append(pose)
    goal = PoseStamped(header=Header(frame_id='map'))
    for axis, value in zip(('x', 'y', 'z'), route[-1]):
        setattr(goal.pose.position, axis, float(value))
    goal.pose.orientation = plan.poses[-1].pose.orientation
    plan.poses.append(goal)
    return plan


def terrain_cloud(stamp, robot, obstacles, fields, grid, soft_zones=(), *, noise_boxes=()):
    # Align samples to map cell centres, then express them in the moving horizon frame.
    cosine, sine = math.cos(robot.yaw), math.sin(robot.yaw)
    contains_occupied = tuple(shape.contains for shape in (*obstacles, *noise_boxes))
    data = array('B')
    first_x = math.floor((robot.x - SENSOR_RANGE) / grid)
    first_y = math.floor((robot.y - SENSOR_RANGE) / grid)
    cell_count = round(2 * SENSOR_RANGE / grid) + 1
    for ix in range(first_x, first_x + cell_count):
        x = (ix + 0.5) * grid
        dx = x - robot.x
        for iy in range(first_y, first_y + cell_count):
            y = (iy + 0.5) * grid
            dy = y - robot.y
            if dx * dx + dy * dy <= SENSOR_RANGE ** 2:
                intensity = 1.0
                if any(contains(x, y) for contains in contains_occupied):
                    intensity = 0.0
                elif soft_zones:
                    intensity = min((zone.intensity for zone in soft_zones if zone.contains(x, y)),
                                    default=1.0)
                data.frombytes(POINT.pack(cosine * dx + sine * dy, -sine * dx + cosine * dy,
                                          0.0, intensity))
    return PointCloud2(
        header=Header(stamp=stamp, frame_id='horizon'), height=1, width=len(data) // POINT.size,
        fields=fields, is_bigendian=False, point_step=POINT.size, row_step=len(data),
        data=data, is_dense=True,
    )


class Simulation:
    def __init__(self, node, executor, processes, scenario, guard_active, realistic):
        self.node = node
        self.executor = executor
        self.processes = processes
        self.scenario = scenario
        self.guard_active = guard_active
        self.realistic = realistic
        start = scenario.route[0]
        self.elevated_route = len(start) == 3
        self.robot = Robot(*start[:2], scenario.yaw0, z=start[2] if self.elevated_route else 0.0)
        self.plan = make_plan(scenario.route)
        self.command = Twist()
        self.delayed_command = Twist()
        self.active = False
        self.sequence = 0
        self.stamp = Time()

        sensor = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.clock_pub = node.create_publisher(Clock, '/clock', sensor)
        self.odom_pub = node.create_publisher(Odometry, '/odometry_horizon', sensor)
        self.health_pub = node.create_publisher(DiagnosticArray, '/localization_health', 1)
        self.gait_pub = node.create_publisher(Int32, '/robot_gait_state', 1)
        command_topic = '/cmd_vel' if self.guard_active else '/cmd_vel_nav'
        self.plan_pub = node.create_publisher(NavPath, '/plan', latched)
        self.terrain_pub = node.create_publisher(PointCloud2, '/terrain_map', sensor)
        self.tf = TransformBroadcaster(node)
        self.tf_static = StaticTransformBroadcaster(node)
        transforms = []
        for child in ('gravity', 'world'):
            transform = TransformStamped(header=Header(frame_id='map'), child_frame_id=child)
            transform.transform.rotation.w = 1.0
            transforms.append(transform)
        self.tf_static.sendTransform(transforms)
        node.create_subscription(Twist, command_topic, self.on_command, 1)
        node.create_subscription(String, '/navigation/obstacle_policy_state',
                                 self.on_activation, latched)
        self.fields = [
            PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate(('x', 'y', 'z', 'intensity'))
        ]

    def on_command(self, message):
        velocities = (message.linear.x, message.linear.y, message.angular.z)
        if not all(math.isfinite(v) for v in velocities):
            raise RuntimeError('Planner published a nonfinite command')
        self.command = message

    def on_activation(self, _message):
        # The planner publishes its initial obstacle policy during activation.
        self.active = True

    def publish_tick(self, elapsed, integrate=False, publish_plan=False):
        self.sequence += 1
        previous_stamp = self.stamp
        seconds, nanos = divmod(self.sequence * STEP_NS, NS_PER_SECOND)
        self.stamp = Time(sec=seconds, nanosec=nanos)
        self.clock_pub.publish(Clock(clock=self.stamp))
        obstacles = self.scenario.obstacles(elapsed)
        robot = self.robot
        if integrate:
            command = self.command
            if self.realistic:
                command, self.delayed_command = self.delayed_command, command
            previous_position = (robot.x, robot.y)
            robot.advance(command, deadband=self.realistic)
            if self.elevated_route:
                robot.update_elevation(self.scenario.route, math.dist(
                    previous_position, (robot.x, robot.y)))
        header = Header(stamp=self.stamp, frame_id='world')
        rotation = orientation(robot.yaw)
        transform = TransformStamped(header=header, child_frame_id='horizon')
        transform.transform.translation.x = float(robot.x)
        transform.transform.translation.y = float(robot.y)
        transform.transform.translation.z = float(robot.z)
        transform.transform.rotation = rotation
        self.tf.sendTransform(transform)

        health = DiagnosticStatus(name='localization/navigation_health', values=[
            KeyValue(key=key, value=value) for key, value in {
                'schema_version': '1', 'mode': '1', 'reason': 'simulation',
                'source_instance': 'closed_loop_avoidance_eval', 'sequence': str(self.sequence),
                'state_id': '1',
            }.items()
        ])
        health_header = header
        # The guard can receive health before the current /clock tick.
        if self.guard_active and self.sequence > 1:
            health_header = Header(stamp=previous_stamp, frame_id=header.frame_id)
        self.gait_pub.publish(Int32(data=self.scenario.gait_state))
        self.health_pub.publish(DiagnosticArray(header=health_header, status=[health]))

        odom = Odometry(header=header, child_frame_id='horizon')
        odom.pose.pose.position.x = float(robot.x)
        odom.pose.pose.position.y = float(robot.y)
        odom.pose.pose.position.z = float(robot.z)
        odom.pose.pose.orientation = rotation
        odom.twist.twist.linear.x = robot.vx
        odom.twist.twist.linear.y = robot.vy
        odom.twist.twist.angular.z = robot.wz
        self.odom_pub.publish(odom)
        if not self.realistic or self.sequence % 2 == 1:
            self.terrain_pub.publish(terrain_cloud(
                self.stamp, robot, obstacles, self.fields, self.scenario.terrain_grid,
                self.scenario.soft_zones, noise_boxes=self.scenario.noise_boxes))
        if publish_plan:
            self.plan.header.stamp = self.stamp
            self.plan_pub.publish(self.plan)
        return obstacles

    def check_process(self):
        for process in self.processes:
            if process.poll() is not None:
                raise RuntimeError(process_exit_message(process))

    def spin_until(self, deadline):
        while (remaining := deadline - time.monotonic()) > 0.0:
            self.executor.spin_once(timeout_sec=remaining)

    def wait_for(self, predicate, description):
        deadline = time.monotonic() + 12.0
        while not predicate():
            started = time.monotonic()
            self.check_process()
            if started >= deadline:
                raise RuntimeError(f'Timed out waiting for {description}')
            self.publish_tick(0.0)
            self.spin_until(min(deadline, started + DT))

    def call(self, service, name, request):
        client = self.node.create_client(service, name)
        try:
            self.wait_for(client.service_is_ready, name)
            future = client.call_async(request)
            self.wait_for(future.done, f'{name} response')
            return future.result()
        finally:
            self.node.destroy_client(client)

    def configure(self):
        self.wait_for(lambda: self.active, 'planner activation')
        goal = PoseStamped(header=Header(stamp=self.stamp, frame_id='map'),
                           pose=self.plan.poses[-1].pose)
        request = LocalPlannerConfigure.Request(
            task_id=1, segment_id=1, arrival_mode='position_only', reset_task_state=True,
            terminal_xy_tolerance=0.25, terminal_yaw_tolerance=0.2, terminal_pose=goal,
        )
        for name in ('/path_follower/configure', '/local_planner/configure'):
            response = self.call(LocalPlannerConfigure, name, request)
            if not response.success:
                raise RuntimeError(f'{name} rejected configuration: {response.message}')

        policy = SetParametersAtomically.Request(parameters=[
            Parameter('policy', value='avoid').to_parameter_msg(),
            Parameter('command_id', value='closed_loop_avoidance_eval').to_parameter_msg(),
        ])
        response = self.call(SetParametersAtomically, '/navigation/set_obstacle_policy', policy)
        if not response.result.successful:
            raise RuntimeError(f'Obstacle policy rejected: {response.result.reason}')

    def run(self, result, samples):
        self.configure()
        route = self.scenario.route
        goal_x, goal_y, goal_z = (*route[-1], 0.0) if len(route[-1]) == 2 else route[-1]
        robot = self.robot
        history = deque(maxlen=STUCK_STEPS + 1)
        sum_vx = 0.0
        sum_abs_vy = 0.0
        sum_abs_wz = 0.0
        sum_abs_dvx = 0.0
        sum_abs_dwz = 0.0
        sum_lateral = 0.0
        next_step = time.monotonic()

        for step in range(round(self.scenario.max_time / DT) + 1):
            self.spin_until(next_step)
            self.check_process()
            now = time.monotonic()
            if now - next_step >= DT:
                next_step = now
            next_step += DT
            elapsed = step * STEP_NS / NS_PER_SECOND
            previous_vx, previous_wz = robot.vx, robot.wz
            obstacles = self.publish_tick(elapsed, integrate=step > 0, publish_plan=True)
            position = (robot.x, robot.y)
            lateral = min(point_segment_distance(position, a, b) for a, b in pairwise(route))
            if step:
                sum_vx += robot.vx
                sum_abs_vy += abs(robot.vy)
                sum_abs_wz += abs(robot.wz)
                sum_abs_dvx += abs(robot.vx - previous_vx)
                sum_abs_dwz += abs(robot.wz - previous_wz)
                sum_lateral += lateral
                result.mean_vx = result.avg_vx = sum_vx / step
                result.peak_vx = max(result.peak_vx, robot.vx)
                result.mean_abs_vy = sum_abs_vy / step
                result.mean_abs_wz = sum_abs_wz / step
                result.mean_abs_dvx = sum_abs_dvx / (step * DT)
                result.mean_abs_dwz = sum_abs_dwz / (step * DT)
                result.mean_abs_lateral_err_m = sum_lateral / step
                result.path_length_m += math.dist(history[-1], position)
            if samples is not None:
                samples.append(Sample(elapsed, robot.x, robot.y, robot.vx, robot.wz,
                                      yaw=robot.yaw, vy=robot.vy, z=robot.z))

            history.append(position)
            nearest = min((clearance(robot, obstacle) for obstacle in obstacles), default=None)
            if nearest is not None:
                result.min_clearance_m = (nearest if result.min_clearance_m is None
                                          else min(result.min_clearance_m, nearest))
            result.elapsed_sim_s = elapsed
            result.goal_reached = (math.dist(position, (goal_x, goal_y)) <= 0.30
                                   and abs(robot.z - goal_z) <= 1.2)
            result.collision = nearest is not None and nearest <= 0.0
            result.stuck = (elapsed > 2.0 and len(history) == history.maxlen
                            and math.dist(position, history[0]) < 0.10)
            result.max_lateral_deviation_m = max(result.max_lateral_deviation_m, lateral)
            result.max_abs_wz = max(result.max_abs_wz, abs(robot.wz))
            if result.collision or result.stuck or result.goal_reached:
                result.passed = result.goal_reached and not (result.collision or result.stuck)
                result.termination = ('collision' if result.collision else
                                      'stuck' if result.stuck else 'goal_reached')
                return


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def process_exit_message(process):
    executable = Path(process.args[0]).name
    return f'{executable} exited with code {process.returncode}'


def evaluate(name, commands, domain_id, log_dir, *, guard_active, realistic, samples=None):
    result = Result(name, domain_id)
    os.environ['ROS_DOMAIN_ID'] = str(domain_id)
    context = Context()
    processes = []
    try:
        with ExitStack() as stack:
            output = subprocess.DEVNULL
            if log_dir is not None:
                path = log_dir / f'{name}.log'
                output = stack.enter_context(path.open('w'))
                result.planner_log = str(path)
            for node_command in commands:
                process = subprocess.Popen(node_command, stdout=output, stderr=subprocess.STDOUT)
                stack.callback(stop_process, process)
                processes.append(process)
            rclpy.init(args=[], context=context)
            stack.callback(context.try_shutdown)
            node = rclpy.create_node('closed_loop_avoidance_eval', context=context)
            stack.callback(node.destroy_node)
            executor = SingleThreadedExecutor(context=context)
            stack.callback(executor.shutdown)
            executor.add_node(node)
            simulation = Simulation(node, executor, processes, SCENARIOS[name],
                                    guard_active, realistic)
            simulation.run(result, samples)
    except Exception as error:
        result.error = str(error)
        result.termination = 'error'
        result.passed = False
    if processes:
        result.planner_exit_code = processes[0].returncode
        for process in processes:
            if process.returncode != 0 and result.error is None:
                result.error = process_exit_message(process)
                result.termination = 'error'
                result.passed = False
    return asdict(result)


def obstacle_outlines(scenario):
    for box in (*scenario.boxes, *scenario.soft_zones):
        polygon = corners(box.x, box.y, box.width / 2, box.height / 2)
        yield (*polygon, polygon[0]), ('#e69f00' if isinstance(box, SoftCostZone)
                                       else '#737373'), None
    for moving_circle in scenario.moving_circles:
        for elapsed in (0, 4, 8):
            circle = moving_circle.at(elapsed)
            polygon = tuple(
                (circle.x + circle.radius * math.cos(theta),
                 circle.y + circle.radius * math.sin(theta))
                for theta in (i * math.tau / 48 for i in range(49))
            )
            yield polygon, '#a33a56', f'{elapsed} s'


def write_png(path, names, planners, samples):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure = Figure(figsize=(13, 3 * len(names) + 0.5), layout='constrained')
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(len(names) + 1, 2, height_ratios=[0.13, *([1] * len(names))])
    figure.suptitle('Closed-loop planner comparison')
    legend = figure.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles = [
        Line2D([], [], linestyle='--', color='#555555', label='Global plan'),
        Patch(facecolor='#737373', alpha=0.4, label='Obstacle'),
        *(Line2D([], [], color=PLANNER_COLORS[planner], label=PLANNER_NAMES[planner])
          for planner in planners if any(samples[name, planner] for name in names)),
    ]
    if any(SCENARIOS[name].moving_circles for name in names):
        handles.append(Patch(facecolor='#a33a56', alpha=0.4, label='Moving obstacle'))
    if any(SCENARIOS[name].soft_zones for name in names):
        handles.append(Patch(facecolor='#e69f00', alpha=0.4, label='Soft-cost terrain'))
    if any(SCENARIOS[name].noise_boxes for name in names):
        handles.append(Line2D([], [], linestyle='none', marker='s', color=NOISE_COLOR,
                              label='Sensor noise'))
    legend.legend(handles=handles, loc='center', ncol=len(handles), frameon=False)
    for row, name in enumerate(names, start=1):
        map_ax = figure.add_subplot(grid[row, 0])
        speed_ax = figure.add_subplot(grid[row, 1])
        scenario = SCENARIOS[name]
        for polygon, color, label in obstacle_outlines(scenario):
            map_ax.fill(*zip(*polygon), color=color, alpha=0.4)
            if label:
                x, y = polygon[0]
                map_ax.annotate(label, (x, y), fontsize=8)
        map_ax.plot(*zip(*(point[:2] for point in scenario.route)), '--', color='#555555')
        for planner in planners:
            trace = samples[name, planner]
            if trace:
                color = PLANNER_COLORS[planner]
                map_ax.plot([p.x for p in trace], [p.y for p in trace], color=color)
                speed_ax.plot([p.elapsed for p in trace], [p.vx for p in trace], color=color)
        if scenario.noise_boxes:
            map_ax.plot([box.x for box in scenario.noise_boxes],
                        [box.y for box in scenario.noise_boxes],
                        linestyle='none', marker='s', markersize=4, color=NOISE_COLOR)
        map_ax.set(title=name.replace('_', ' '), xlabel='x (m)', ylabel='y (m)', aspect='equal')
        speed_ax.set(xlabel='Simulation time (s)', ylabel='vx (m/s)')
        speed_ax.grid(alpha=0.25)
    figure.savefig(path, dpi=140)


def comparison_table(name, results):
    from html import escape

    headings = ('Planner', *(label for _, label in METRIC_COLUMNS))
    header = ''.join(f'<th scope="col">{escape(label)}</th>' for label in headings)
    rows = []
    for result in results:
        if result['scenario'] != name:
            continue
        planner = PLANNER_NAMES[result.get('planner', 'mppi')]
        cells = [f'<th scope="row">{planner}</th>']
        for key, _ in METRIC_COLUMNS:
            value = result[key]
            display = f'{value:.6f}' if isinstance(value, float) else str(value or '—')
            cells.append(f'<td>{escape(display)}</td>')
        rows.append('<tr>' + ''.join(cells) + '</tr>')
    return (f'<table id="table-{name}" hidden><thead><tr>{header}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def write_html(path, names, planners, results, samples):
    from plotly.offline import get_plotlyjs

    options = '\n'.join(
        f'<option value="{name}">{name.replace("_", " ")}</option>' for name in names
    )
    timelines = {}
    for name in names:
        scenario = SCENARIOS[name]
        timelines[name] = {
            'boxes': [asdict(box) for box in scenario.boxes],
            'noiseBoxes': [asdict(box) for box in scenario.noise_boxes],
            'movingCircles': [asdict(circle) for circle in scenario.moving_circles],
            'softZones': [asdict(zone) for zone in scenario.soft_zones],
            'route': [point[:2] for point in scenario.route],
            'elevatedRoute': len(scenario.route[0]) == 3,
            'halfLength': HALF_LENGTH,
            'halfWidth': HALF_WIDTH,
            'planners': [
                {'name': PLANNER_NAMES[planner], 'color': PLANNER_COLORS[planner], 'samples': [
                    [p.elapsed, p.x, p.y, p.yaw, p.vx, p.wz, p.vy, p.z]
                    for p in samples[name, planner]
                ]}
                for planner in planners
            ],
        }
    data = json.dumps(timelines, separators=(',', ':'), allow_nan=False).replace('<', '\\u003c')
    tables = '\n'.join(comparison_table(name, results) for name in names)
    path.write_text("""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Closed-loop planner comparison</title>
<style>
body {font: 15px system-ui, sans-serif; margin: 2rem; color: #262626;}
button, select, input {font: inherit;}
.controls, .readouts {display: flex; flex-wrap: wrap; align-items: center; gap: .65rem 1rem;}
.timeline {display: flex; flex: 1 1 20rem; align-items: center; gap: .75rem;}
.timeline input {flex: 1; min-width: 4rem;}
.timeline output, .readouts {font-variant-numeric: tabular-nums;}
.timeline output {background: #f1f5f9; padding: .35rem .55rem; white-space: nowrap;}
.readouts {margin: .85rem 0; min-height: 2rem;}
.readouts span {background: #f1f5f9; border-inline-start: .25rem solid; padding: .35rem .55rem;}
.views {display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 1fr); gap: 1rem;}
#map {display: block; width: 100%; height: 440px; outline: 1px solid #d8dce1;}
.chart-panel {position: relative; min-width: 0;}
#chart {height: 440px;}
#cursor-track {position: absolute; pointer-events: none;}
#cursor {position: absolute; inset-block: 0; width: 1px; background: #334155;}
.metrics {overflow-x: auto;}
table {border-collapse: collapse; font-variant-numeric: tabular-nums;}
th, td {padding: .55rem .75rem; border-bottom: 1px solid #ddd; text-align: left;}
@media (max-width: 850px) {
    body {margin: 1rem;}
    .views {grid-template-columns: minmax(0, 1fr);}
    #map {height: 350px;}
}
</style>
</head>
<body>
<h1>Closed-loop planner comparison</h1>
<div class="controls">
""" f"""
    <label for="scenario">Scenario</label>
    <select id="scenario">{options}</select>
""" """
    <button id="play" type="button">Play</button>
    <button id="reset" type="button">Reset</button>
    <label for="speed">Speed</label>
    <select id="speed">
        <option value="0.5">0.5×</option>
        <option value="1" selected>1×</option>
        <option value="2">2×</option>
    </select>
    <div class="timeline">
        <input id="time" type="range" min="0" max="0" value="0" step="any"
               aria-label="Simulation time">
        <output id="clock" for="time"></output>
    </div>
</div>
<div id="readouts" class="readouts"></div>
<div class="views">
    <div>
        <canvas id="map"
                aria-label="Top-down view of robots, route, obstacles, and sensor noise"></canvas>
""" f"""
        <div id="noise-legend" hidden>
            <span aria-hidden="true" style="color: {NOISE_COLOR}">■</span> Sensor noise
        </div>
""" """
    </div>
    <div class="chart-panel">
        <div id="chart" aria-label="Forward speed and yaw rate over simulation time"></div>
        <div id="cursor-track" aria-hidden="true"><div id="cursor"></div></div>
    </div>
</div>
<h2>Comparison metrics</h2>
""" f"""
<div class="metrics">{tables}</div>
<script type="application/json" id="timelines">{data}</script>
<script>{get_plotlyjs()}</script>
""" """
<script>
'use strict';
""" f"""
const noiseColor = '{NOISE_COLOR}';
""" """
const timelines = JSON.parse(document.getElementById('timelines').textContent);
const selector = document.getElementById('scenario');
const play = document.getElementById('play');
const speed = document.getElementById('speed');
const slider = document.getElementById('time');
const clock = document.getElementById('clock');
const readouts = document.getElementById('readouts');
const canvas = document.getElementById('map');
const ctx = canvas.getContext('2d');
const cursor = document.getElementById('cursor');
const chartMargin = {l: 62, r: 20, t: 12, b: 48};
document.getElementById('cursor-track').style.inset =
    [chartMargin.t, chartMargin.r, chartMargin.b, chartMargin.l].map(n => n + 'px').join(' ');

let scenario, bounds, badges;
let duration = 0;
let t = 0;
let frame = null;
let previousFrame;

function circlesAt(time) {
    return scenario.movingCircles.map(({x0, y0, vx, vy, radius}) =>
        ({x: x0 + vx * time, y: y0 + vy * time, radius}));
}

function mapBounds() {
    const points = [...scenario.route];
    const boxes = [...scenario.boxes, ...scenario.softZones, ...scenario.noiseBoxes];
    for (const {x, y, width, height} of boxes) {
        points.push([x - width / 2, y - height / 2], [x + width / 2, y + height / 2]);
    }
    for (const {x, y, radius} of [...circlesAt(0), ...circlesAt(duration)]) {
        points.push([x - radius, y - radius], [x + radius, y + radius]);
    }
    for (const planner of scenario.planners) {
        for (const [, x, y] of planner.samples) points.push([x, y]);
    }
    const xs = points.map(([x]) => x);
    const ys = points.map(([, y]) => y);
    const padding = Math.hypot(scenario.halfLength, scenario.halfWidth) + 0.4;
    return [Math.min(...xs) - padding, Math.max(...xs) + padding,
            Math.min(...ys) - padding, Math.max(...ys) + padding];
}

function poseAt(samples, time) {
    let lo = 0;
    let hi = samples.length - 1;
    if (time <= samples[lo][0]) return {pose: samples[lo], index: lo};
    if (time >= samples[hi][0]) return {pose: samples[hi], index: hi};
    while (hi - lo > 1) {
        const mid = Math.floor((lo + hi) / 2);
        if (samples[mid][0] <= time) lo = mid;
        else hi = mid;
    }
    const a = samples[lo];
    const b = samples[hi];
    const fraction = (time - a[0]) / (b[0] - a[0]);
    const turn = b[3] - a[3];
    const pose = a.map((value, i) => value + fraction * (b[i] - value));
    pose[3] = a[3] + fraction * Math.atan2(Math.sin(turn), Math.cos(turn));
    return {pose, index: lo};
}

function rectangle(x, y, length, width, c = 1, s = 0) {
    return [[-length, -width], [length, -width], [length, width], [-length, width]]
        .map(([u, v]) => [x + c * u - s * v, y + s * u + c * v]);
}

function pointToSegment([x, y], [ax, ay], [bx, by]) {
    const dx = bx - ax;
    const dy = by - ay;
    const fraction = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) /
        (dx * dx + dy * dy)));
    return Math.hypot(x - ax - fraction * dx, y - ay - fraction * dy);
}

function minimumClearance([, x, y, yaw], circles) {
    // Match the evaluation's oriented footprint and Euclidean separation.
    const {halfLength, halfWidth, boxes} = scenario;
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const epsilon = 1e-12;
    let minimum = Infinity;
    for (const circle of circles) {
        const dx = circle.x - x;
        const dy = circle.y - y;
        const u = Math.max(Math.abs(c * dx + s * dy) - halfLength, 0);
        const v = Math.max(Math.abs(-s * dx + c * dy) - halfWidth, 0);
        const gap = Math.hypot(u, v) - circle.radius;
        minimum = Math.min(minimum, gap > epsilon ? gap : 0);
    }
    const footprint = rectangle(x, y, halfLength, halfWidth, c, s);
    for (const box of boxes) {
        const axes = [[1, 0], [0, 1], [c, s], [-s, c]];
        const separated = axes.some(([u, v]) => {
            const robotRadius = halfLength * Math.abs(u * c + v * s) +
                                halfWidth * Math.abs(-u * s + v * c);
            const boxRadius = (Math.abs(u) * box.width + Math.abs(v) * box.height) / 2;
            return Math.abs((box.x - x) * u + (box.y - y) * v) >
                robotRadius + boxRadius + epsilon;
        });
        if (!separated) return 0;

        const obstacle = rectangle(box.x, box.y, box.width / 2, box.height / 2);
        for (const [vertices, polygon] of [[footprint, obstacle], [obstacle, footprint]]) {
            for (const point of vertices) {
                polygon.forEach((a, i) => {
                    minimum = Math.min(minimum, pointToSegment(point, a, polygon[(i + 1) % 4]));
                });
            }
        }
    }
    return minimum;
}

function strokeLine(points, color, width, dash = []) {
    ctx.beginPath();
    ctx.moveTo(...points[0]);
    for (let i = 1; i < points.length; i++) ctx.lineTo(...points[i]);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.stroke();
    ctx.setLineDash([]);
}

function drawMap(states, circles) {
    const {clientWidth: width, clientHeight: height} = canvas;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    const pixelsWide = Math.round(width * ratio);
    const pixelsHigh = Math.round(height * ratio);
    if (canvas.width !== pixelsWide || canvas.height !== pixelsHigh) {
        canvas.width = pixelsWide;
        canvas.height = pixelsHigh;
    }
    const [left, right, bottom, top] = bounds;
    const scale = Math.min(width / (right - left), height / (top - bottom));
    const pixel = 1 / scale;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.translate(width / 2, height / 2);
    ctx.scale(scale, -scale);
    ctx.translate(-(left + right) / 2, -(bottom + top) / 2);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    for (let x = Math.ceil(left); x < right; x++) {
        strokeLine([[x, bottom], [x, top]], '#e9edf1', pixel);
    }
    for (let y = Math.ceil(bottom); y < top; y++) {
        strokeLine([[left, y], [right, y]], '#e9edf1', pixel);
    }
    for (const {x, y, width, height} of scenario.softZones) {
        ctx.fillStyle = 'rgba(230, 159, 0, .4)';
        ctx.fillRect(x - width / 2, y - height / 2, width, height);
    }
    for (const {x, y, width, height} of scenario.boxes) {
        ctx.fillStyle = '#848b94';
        ctx.fillRect(x - width / 2, y - height / 2, width, height);
    }
    const starts = circlesAt(0);
    const ends = circlesAt(duration);
    starts.forEach((start, i) => {
        const end = ends[i];
        strokeLine([[start.x, start.y], [end.x, end.y]], '#c78295', pixel,
                   [5 * pixel, 5 * pixel]);
    });
    strokeLine(scenario.route, '#4b5563', 2 * pixel, [6 * pixel, 5 * pixel]);

    for (const {planner, state} of states) {
        if (!state) continue;
        ctx.globalAlpha = 0.23;
        strokeLine(planner.path, planner.color, 2 * pixel);
        ctx.globalAlpha = 1;
        strokeLine([...planner.path.slice(0, state.index + 1), state.pose.slice(1, 3)],
                   planner.color, 2.5 * pixel);
    }
    for (const circle of circles) {
        ctx.beginPath();
        ctx.arc(circle.x, circle.y, circle.radius, 0, 2 * Math.PI);
        ctx.fillStyle = '#a33a56';
        ctx.fill();
    }
    states.forEach(({planner, state}, i) => {
        if (!state) return;
        const [, x, y, yaw] = state.pose;
        const {halfLength, halfWidth} = scenario;
        ctx.save();
        ctx.translate(x, y);
        ctx.rotate(yaw);
        ctx.globalAlpha = 0.18;
        ctx.fillStyle = planner.color;
        ctx.fillRect(-halfLength, -halfWidth, 2 * halfLength, 2 * halfWidth);
        ctx.globalAlpha = 1;
        ctx.strokeStyle = planner.color;
        ctx.lineWidth = 2.5 * pixel;
        if (i > 0) ctx.setLineDash([5 * pixel, 3 * pixel]);
        ctx.strokeRect(-halfLength, -halfWidth, 2 * halfLength, 2 * halfWidth);
        const tip = halfLength + 0.2;
        strokeLine([[0, 0], [tip, 0], [tip - 0.17, 0.12]], planner.color, 2.5 * pixel,
                   i > 0 ? [5 * pixel, 3 * pixel] : []);
        strokeLine([[tip, 0], [tip - 0.17, -0.12]], planner.color, 2.5 * pixel);
        ctx.restore();
    });
    for (const {x, y, width, height} of scenario.noiseBoxes) {
        const markerWidth = Math.max(width, 5 * pixel);
        const markerHeight = Math.max(height, 5 * pixel);
        ctx.fillStyle = noiseColor;
        ctx.fillRect(x - markerWidth / 2, y - markerHeight / 2, markerWidth, markerHeight);
    }
}

function drawCharts() {
    const traces = scenario.planners.filter(planner => planner.samples.length).flatMap(planner => {
        const common = {x: planner.samples.map(sample => sample[0]), type: 'scatter',
                        mode: 'lines', name: planner.name, line: {color: planner.color}};
        return [
            {...common, y: planner.samples.map(sample => sample[4])},
            {...common, y: planner.samples.map(sample => sample[5]), xaxis: 'x2', yaxis: 'y2'}
        ];
    });
    const xAxis = {range: [0, duration || 1], fixedrange: true};
    Plotly.react('chart', traces, {
        margin: chartMargin, showlegend: false,
        xaxis: {...xAxis, showticklabels: false},
        xaxis2: {...xAxis, anchor: 'y2', title: 'Simulation time (s)'},
        yaxis: {domain: [0.56, 1], title: 'vx (m/s)', fixedrange: true},
        yaxis2: {domain: [0, 0.44], title: 'wz (rad/s)', fixedrange: true}
    }, {responsive: true, displayModeBar: false});
}

function render() {
    const timeLabel = 't = ' + t.toFixed(2) + ' s / ' + duration.toFixed(2) + ' s';
    slider.value = t;
    clock.value = timeLabel;
    slider.setAttribute('aria-valuetext', timeLabel);
    cursor.style.left = (duration ? 100 * t / duration : 0) + '%';
    const circles = circlesAt(t);
    const states = scenario.planners.map(planner => ({
        planner, state: planner.samples.length ? poseAt(planner.samples, t) : null
    }));
    states.forEach(({planner, state}, i) => {
        let label = planner.name + ' · No samples';
        if (state) {
            const [elapsed, , , , vx, wz, vy, z] = state.pose;
            const gap = minimumClearance(state.pose, circles);
            const distance = Number.isFinite(gap) ? gap.toFixed(3) + ' m' : '—';
            label = planner.name + ' · vx ' + vx.toFixed(2) + ' m/s · vy ' +
                    vy.toFixed(2) + ' m/s · wz ' + wz.toFixed(2) + ' rad/s · clearance ' +
                    distance;
            if (scenario.elevatedRoute) label += ' · z ' + z.toFixed(2) + ' m';
            if (t > elapsed && state.index === planner.samples.length - 1) {
                label += ' · Final pose at ' + elapsed.toFixed(2) + ' s';
            }
        }
        if (badges[i].textContent !== label) badges[i].textContent = label;
    });
    drawMap(states, circles);
}

function pause() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    play.textContent = 'Play';
}

function advance(now) {
    t = Math.min(duration, t + Math.max(0, now - previousFrame) * Number(speed.value) / 1000);
    previousFrame = now;
    render();
    if (t < duration) frame = requestAnimationFrame(advance);
    else pause();
}

function showScenario() {
    pause();
    scenario = timelines[selector.value];
    document.getElementById('noise-legend').hidden = !scenario.noiseBoxes.length;
    t = 0;
    duration = Math.max(0, ...scenario.planners.map(planner => planner.samples.at(-1)?.[0] ?? 0));
    slider.max = duration;
    slider.disabled = play.disabled = duration === 0;
    for (const planner of scenario.planners) {
        planner.path = planner.samples.map(sample => sample.slice(1, 3));
    }
    bounds = mapBounds();
    badges = scenario.planners.map(planner => {
        const badge = document.createElement('span');
        badge.style.borderColor = planner.color;
        return badge;
    });
    readouts.replaceChildren(...badges);
    document.querySelectorAll('.metrics table').forEach(table => {
        table.hidden = table.id !== 'table-' + selector.value;
    });
    drawCharts();
    render();
}

selector.addEventListener('change', showScenario);
play.addEventListener('click', () => {
    if (frame !== null) {
        pause();
        return;
    }
    if (t >= duration) t = 0;
    play.textContent = 'Pause';
    previousFrame = performance.now();
    frame = requestAnimationFrame(advance);
});
document.getElementById('reset').addEventListener('click', () => {
    pause();
    t = 0;
    render();
});
slider.addEventListener('input', () => {
    t = Number(slider.value);
    previousFrame = performance.now();
    render();
});
speed.addEventListener('change', () => { previousFrame = performance.now(); });
showScenario();
new ResizeObserver(render).observe(canvas);
</script>
</body>
</html>
""", encoding='utf-8')


def write_plots(directory, names, planners, results, samples):
    directory.mkdir(parents=True, exist_ok=True)
    write_png(directory / 'closed_loop_comparison.png', names, planners, samples)
    write_html(directory / 'closed_loop_comparison.html', names, planners, results, samples)


def planner_command(planner, args):
    commands = []
    sim_time = ['-p', 'use_sim_time:=true']
    mppi_params = []
    if planner == 'mppi':
        package = PLANNER_NAMES[planner]
        prefix = Path(get_package_prefix(package))
        config = args.config or prefix / 'share' / package / 'config' / 'd1m_mppi.yaml'
        if not config.is_file():
            raise FileNotFoundError(f'Parameter file missing: {config}')
        mppi_params = ['--params-file', str(config)]
        commands.append([
            str(prefix / 'lib' / package / 'gmppi_local_planner_node'), '--ros-args', *mppi_params,
            '-p', f'output_mode:={args.mppi_output_mode}', *sim_time,
            '-p', 'local_costmap.always_send_full_costmap:=true',
        ])
        if args.mppi_output_mode == 'cmd_vel':
            return commands

    prefix = Path(get_package_prefix('local_planner'))
    lib = prefix / 'lib' / 'local_planner'
    share = prefix / 'share' / 'local_planner'
    config = share / 'config' / args.local_planner_config
    guard_prefix = Path(get_package_prefix('cmd_vel_guard'))
    guard_bin = guard_prefix / 'lib' / 'cmd_vel_guard' / 'cmd_vel_guard'
    safety = guard_prefix / 'share' / 'cmd_vel_guard' / 'config' / 'cmd_vel_guard.yaml'
    for path in (config, safety):
        if not path.is_file():
            raise FileNotFoundError(f'Parameter file missing: {path}')
    params = ['--params-file', str(config)]
    if planner == 'local_planner':
        commands.append([
            str(lib / 'localPlanner'), '--ros-args', *params, *sim_time,
            '-p', f'pathFolder:={share / "paths"}',
        ])
    commands.extend([
        [str(lib / 'pathFollower'), '--ros-args', *params, *sim_time],
        [str(guard_bin), '--ros-args', '--params-file', str(safety),
         *mppi_params, *params, *sim_time],
    ])
    return commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--planner', choices=(*PLANNER_NAMES, 'both'), default='mppi')
    parser.add_argument('--mppi-output-mode', choices=('path', 'cmd_vel'), default='path',
                        help='MPPI output pipeline (default: path through follower and guard)')
    parser.add_argument('--realistic', action='store_true',
                        help='apply D1M command delay and deadband, and publish terrain at 10 Hz')
    parser.add_argument('--config', type=Path, help='override the installed D1M parameter file')
    parser.add_argument('--local-planner-config', type=Path, default=Path('d1m.yaml'),
                        help='local_planner parameter filename in the installed config directory')
    parser.add_argument('--plot-dir', type=Path, help='write PNG and interactive HTML reports')
    parser.add_argument('--scenarios', nargs='+', default=['all'], help=(
        'all, core (original six), or space- or comma-separated names: ' + ', '.join(SCENARIOS)))
    parser.add_argument('--log-dir', type=Path,
                        help='write planner stdout and stderr per scenario')
    args = parser.parse_args()
    names = tuple(dict.fromkeys(name for item in args.scenarios for name in item.split(',')))
    if names == ('all',):
        names = tuple(SCENARIOS)
    elif names == ('core',):
        names = tuple(CORE_SCENARIOS)
    elif unknown := [name for name in names if name not in SCENARIOS]:
        parser.error('unknown scenario(s): ' + ', '.join(unknown))

    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.environ.pop('ROS_STATIC_PEERS', None)
    planners = tuple(PLANNER_NAMES) if args.planner == 'both' else (args.planner,)
    results = []
    samples = {}
    summary = {'total': len(names) * len(planners), 'passed': 0, 'scenarios': results}
    summary['realistic'] = args.realistic
    if 'mppi' in planners:
        summary['mppi_output_mode'] = args.mppi_output_mode
    try:
        commands = {planner: planner_command(planner, args) for planner in planners}
        domains = iter(random.SystemRandom().sample(range(100, 230), summary['total']))
        for planner, command in commands.items():
            guard_active = planner == 'local_planner' or args.mppi_output_mode == 'path'
            log_dir = args.log_dir.resolve() if args.log_dir else None
            if log_dir is not None:
                if args.planner == 'both':
                    log_dir /= planner
                log_dir.mkdir(parents=True, exist_ok=True)
            for name in names:
                trace = samples.setdefault((name, planner), []) if args.plot_dir else None
                result = evaluate(name, command, next(domains), log_dir, guard_active=guard_active,
                                  realistic=args.realistic, samples=trace)
                if args.planner != 'mppi':
                    result['planner'] = planner
                results.append(result)
        if args.plot_dir:
            write_plots(args.plot_dir, names, planners, results, samples)
    except (ImportError, LookupError, OSError) as error:
        summary['error'] = str(error)
    summary['passed'] = sum(result['passed'] for result in results)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if 'error' not in summary and summary['passed'] == summary['total'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
