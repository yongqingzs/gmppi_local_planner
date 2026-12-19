#!/usr/bin/python3
"""Evaluate installed local planners in a closed-loop 2D obstacle course."""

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
PLANNER_NAMES = {'mppi': 'mppi_local_planner', 'local_planner': 'local_planner'}
PLANNER_COLORS = {'mppi': '#0072b2', 'local_planner': '#d55e00'}
METRIC_COLUMNS = (
    ('termination', 'Termination'),
    ('elapsed_sim_s', 'Time (s)'),
    ('mean_vx', 'Mean vx (m/s)'),
    ('peak_vx', 'Peak vx (m/s)'),
    ('mean_abs_wz', 'Mean |wz| (rad/s)'),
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
class Circle:
    x: float
    y: float
    radius: float

    def contains(self, x, y):
        return (x - self.x) ** 2 + (y - self.y) ** 2 <= self.radius ** 2


@dataclass(frozen=True)
class Scenario:
    route: tuple[tuple[float, float], ...]
    boxes: tuple[Box, ...]
    max_time: int
    yaw0: float = 0.0
    crossing: bool = False
    terrain_grid: float = GRID

    def obstacles(self, elapsed):
        if self.crossing:
            return (*self.boxes, Circle(5.0, -2.2 + 0.55 * elapsed, 0.3))
        return self.boxes


def rear_corner_wall_scenario():
    x, y, yaw = 0.13, -0.01, math.radians(-10)
    rear_right_x = x - HALF_LENGTH * math.cos(yaw) + HALF_WIDTH * math.sin(yaw)
    wall_right = rear_right_x - 0.02
    heading = yaw + math.radians(132)
    goal = (x + 6.0 * math.cos(heading), y + 6.0 * math.sin(heading))
    # Sample at D1M costmap resolution so the grazing corner shares the occupied cell.
    wall = Box(wall_right - 0.15, -0.40, 0.3, 0.56)
    return Scenario(((x, y), goal), (wall,), 25, yaw0=yaw, terrain_grid=0.05)


SCENARIOS = {
    'center_box': Scenario(((0, 0), (10, 0)), (Box(4.5, 0.0, 0.8, 0.8),), 25),
    'slalom_two_obstacles': Scenario(
        ((0, 0), (12, 0)), (Box(3.5, 0.25, 0.7, 0.7), Box(7.5, -0.25, 0.7, 0.7)), 30),
    'narrow_corridor_offset': Scenario(
        ((0, 0), (10, 0)),
        (Box(5.0, 1.35, 12.0, 0.3), Box(5.0, -1.35, 12.0, 0.3), Box(4.5, 0.45, 0.7, 0.7)),
        25),
    'turn_with_corner_obstacle': Scenario(
        ((0, 0), (5, 0), (5, 5)), (Box(3.6, 1.4, 1.0, 1.0), Box(2.5, 0.0, 0.6, 0.6)), 30),
    'moving_person_crossing': Scenario(((0, 0), (10, 0)), (), 25, crossing=True),
    'rear_corner_wall': rear_corner_wall_scenario(),
}


def clamp(value, lower, upper):
    return min(max(value, lower), upper)


def corners(x, y, half_length, half_width, cosine=1.0, sine=0.0):
    return tuple(
        (x + cosine * u - sine * v, y + sine * u + cosine * v)
        for u, v in ((-half_length, -half_width), (half_length, -half_width),
                     (half_length, half_width), (-half_length, half_width))
    )


def point_segment_distance(point, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    px, py = point[0] - a[0], point[1] - a[1]
    t = clamp((px * dx + py * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return math.hypot(px - t * dx, py - t * dy)


def clearance(robot, obstacle):
    """Return Euclidean shape separation, with zero for contact or overlap."""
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

    def advance(self, command):
        # Nominal D1M profile: ax in [-6.6, 1.2], ay in [-1.2, 1.2], |az| <= 2.5.
        vy_lo, vy_hi = self.vy - 1.2 * DT, self.vy + 1.2 * DT
        wz_lo, wz_hi = self.wz - 2.5 * DT, self.wz + 2.5 * DT
        # Limit forward acceleration while lateral or yaw velocity settles.
        lowest_yaw = abs(clamp(0.0, wz_lo, wz_hi))
        speed_cap = 2.2 if lowest_yaw <= 0.5 else 2.0 * (1.5 - lowest_yaw)
        if clamp(0.0, vy_lo, vy_hi) != 0.0:
            speed_cap = min(speed_cap, 1.0)
        self.vx = clamp(command.linear.x, max(-0.5, -speed_cap, self.vx - 6.6 * DT),
                        min(speed_cap, self.vx + 1.2 * DT))
        lateral_cap = 0.5 if abs(self.vx) <= 1.0 else 0.0
        yaw_cap = max(0.5, 1.5 - 0.5 * abs(self.vx))
        self.vy = clamp(clamp(command.linear.y, vy_lo, vy_hi), -lateral_cap, lateral_cap)
        self.wz = clamp(clamp(command.angular.z, wz_lo, wz_hi), -yaw_cap, yaw_cap)

        # Integrate the constant body-frame twist over the step.
        half_turn = self.wz * DT / 2
        scale = DT * math.sin(half_turn) / half_turn if half_turn else DT
        heading = self.yaw + half_turn
        self.x += scale * (self.vx * math.cos(heading) - self.vy * math.sin(heading))
        self.y += scale * (self.vx * math.sin(heading) + self.vy * math.cos(heading))
        self.yaw = math.remainder(self.yaw + 2 * half_turn, math.tau)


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
    mean_abs_wz: float = 0.0
    path_length_m: float = 0.0
    mean_abs_lateral_err_m: float = 0.0


@dataclass(frozen=True)
class Sample:
    elapsed: float
    x: float
    y: float
    vx: float
    wz: float


def orientation(yaw):
    return Quaternion(z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def make_plan(route):
    plan = NavPath(header=Header(frame_id='map'))
    for a, b in pairwise(route):
        rotation = orientation(math.atan2(b[1] - a[1], b[0] - a[0]))
        steps = math.ceil(math.dist(a, b) / GRID)
        for i in range(steps):
            pose = PoseStamped(header=Header(frame_id='map'))
            pose.pose.position.x = a[0] + (b[0] - a[0]) * i / steps
            pose.pose.position.y = a[1] + (b[1] - a[1]) * i / steps
            pose.pose.orientation = rotation
            plan.poses.append(pose)
    goal = PoseStamped(header=Header(frame_id='map'))
    goal.pose.position.x, goal.pose.position.y = map(float, route[-1])
    goal.pose.orientation = plan.poses[-1].pose.orientation
    plan.poses.append(goal)
    return plan


def terrain_cloud(stamp, robot, obstacles, fields, grid):
    # Align samples to map cell centres, then express them in the moving horizon frame.
    cosine, sine = math.cos(robot.yaw), math.sin(robot.yaw)
    contains_obstacle = tuple(obstacle.contains for obstacle in obstacles)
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
                intensity = 0.0 if any(contains(x, y) for contains in contains_obstacle) else 1.0
                data.frombytes(POINT.pack(cosine * dx + sine * dy, -sine * dx + cosine * dy,
                                          0.0, intensity))
    return PointCloud2(
        header=Header(stamp=stamp, frame_id='horizon'), height=1, width=len(data) // POINT.size,
        fields=fields, is_bigendian=False, point_step=POINT.size, row_step=len(data),
        data=data, is_dense=True,
    )


class Simulation:
    def __init__(self, node, executor, processes, scenario, planner):
        self.node = node
        self.executor = executor
        self.processes = processes
        self.planner = planner
        self.scenario = scenario
        self.robot = Robot(*scenario.route[0], scenario.yaw0)
        self.plan = make_plan(scenario.route)
        self.command = Twist()
        self.active = False
        self.sequence = 0
        self.stamp = Time()

        sensor = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.clock_pub = node.create_publisher(Clock, '/clock', sensor)
        self.odom_pub = node.create_publisher(Odometry, '/odometry_horizon', sensor)
        self.health_pub = node.create_publisher(DiagnosticArray, '/localization_health', 1)
        self.gait_pub = None
        command_topic = '/cmd_vel_nav'
        if planner == 'local_planner':
            self.gait_pub = node.create_publisher(Int32, '/robot_gait_state', 1)
            command_topic = '/cmd_vel'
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
            robot.advance(self.command)
        header = Header(stamp=self.stamp, frame_id='world')
        rotation = orientation(robot.yaw)
        transform = TransformStamped(header=header, child_frame_id='horizon')
        transform.transform.translation.x = float(robot.x)
        transform.transform.translation.y = float(robot.y)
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
        if self.gait_pub is not None:
            # The guard can receive health before the current /clock tick.
            if self.sequence > 1:
                health_header = Header(stamp=previous_stamp, frame_id=header.frame_id)
            self.gait_pub.publish(Int32(data=0))
        self.health_pub.publish(DiagnosticArray(header=health_header, status=[health]))

        odom = Odometry(header=header, child_frame_id='horizon')
        odom.pose.pose.position.x = float(robot.x)
        odom.pose.pose.position.y = float(robot.y)
        odom.pose.pose.orientation = rotation
        odom.twist.twist.linear.x = robot.vx
        odom.twist.twist.linear.y = robot.vy
        odom.twist.twist.angular.z = robot.wz
        self.odom_pub.publish(odom)
        self.terrain_pub.publish(terrain_cloud(
            self.stamp, robot, obstacles, self.fields, self.scenario.terrain_grid))
        if publish_plan:
            self.plan.header.stamp = self.stamp
            self.plan_pub.publish(self.plan)
        return obstacles

    def check_process(self):
        for process in self.processes:
            if process.poll() is not None:
                raise RuntimeError(process_exit_message(process, self.planner))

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
        robot = self.robot
        history = deque(maxlen=STUCK_STEPS + 1)
        sum_vx = 0.0
        sum_abs_wz = 0.0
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
            obstacles = self.publish_tick(elapsed, integrate=step > 0, publish_plan=True)
            position = (robot.x, robot.y)
            lateral = min(point_segment_distance(position, a, b) for a, b in pairwise(route))
            if step:
                sum_vx += robot.vx
                sum_abs_wz += abs(robot.wz)
                sum_lateral += lateral
                result.mean_vx = result.avg_vx = sum_vx / step
                result.peak_vx = max(result.peak_vx, robot.vx)
                result.mean_abs_wz = sum_abs_wz / step
                result.mean_abs_lateral_err_m = sum_lateral / step
                result.path_length_m += math.dist(history[-1], position)
            if samples is not None:
                samples.append(Sample(elapsed, robot.x, robot.y, robot.vx, robot.wz))

            history.append(position)
            nearest = min(clearance(robot, obstacle) for obstacle in obstacles)
            result.min_clearance_m = (nearest if result.min_clearance_m is None
                                      else min(result.min_clearance_m, nearest))
            result.elapsed_sim_s = elapsed
            result.goal_reached = math.dist(position, route[-1]) <= 0.30
            result.collision = nearest <= 0.0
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


def process_exit_message(process, planner):
    executable = 'Planner' if planner == 'mppi' else Path(process.args[0]).name
    return f'{executable} exited with code {process.returncode}'


def evaluate(name, command, domain_id, log_dir, planner='mppi', samples=None):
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
            commands = (command,) if planner == 'mppi' else command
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
            simulation = Simulation(node, executor, processes, SCENARIOS[name], planner)
            simulation.run(result, samples)
    except Exception as error:
        result.error = str(error)
        result.termination = 'error'
        result.passed = False
    if processes:
        result.planner_exit_code = processes[0].returncode
        for process in processes:
            if process.returncode != 0 and result.error is None:
                result.error = process_exit_message(process, planner)
                result.termination = 'error'
                result.passed = False
    return asdict(result)


def obstacle_outlines(scenario):
    for box in scenario.boxes:
        polygon = corners(box.x, box.y, box.width / 2, box.height / 2)
        yield (*polygon, polygon[0]), 'Static obstacle'
    if scenario.crossing:
        for elapsed in (0, 4, 8):
            circle, = scenario.obstacles(elapsed)
            polygon = tuple(
                (circle.x + circle.radius * math.cos(theta),
                 circle.y + circle.radius * math.sin(theta))
                for theta in (i * math.tau / 48 for i in range(49))
            )
            yield polygon, f'Crossing obstacle at {elapsed} s'


def write_png(path, names, planners, samples):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    figure = Figure(figsize=(13, 3 * len(names) + 0.5), layout='constrained')
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(len(names) + 1, 2, height_ratios=[0.13, *([1] * len(names))])
    figure.suptitle('Closed-loop planner comparison\nCrossing obstacle shown at 0, 4 and 8 s')
    legend = figure.add_subplot(grid[0, :])
    legend.set_axis_off()
    handles = [
        Line2D([], [], linestyle='--', color='#555555', label='Global plan'),
        Patch(facecolor='#737373', alpha=0.4, label='Obstacle'),
        *(Line2D([], [], color=PLANNER_COLORS[planner], label=PLANNER_NAMES[planner])
          for planner in planners if any(samples[name, planner] for name in names)),
    ]
    legend.legend(handles=handles, loc='center', ncol=len(handles), frameon=False)
    for row, name in enumerate(names, start=1):
        map_ax = figure.add_subplot(grid[row, 0])
        speed_ax = figure.add_subplot(grid[row, 1])
        scenario = SCENARIOS[name]
        for polygon, label in obstacle_outlines(scenario):
            map_ax.fill(*zip(*polygon), color='#737373', alpha=0.4)
            if scenario.crossing:
                x, y = polygon[0]
                map_ax.annotate(label.rsplit(' at ', 1)[-1], (x, y), fontsize=8)
        map_ax.plot(*zip(*scenario.route), '--', color='#555555')
        for planner in planners:
            trace = samples[name, planner]
            if trace:
                color = PLANNER_COLORS[planner]
                map_ax.plot([p.x for p in trace], [p.y for p in trace], color=color)
                speed_ax.plot([p.elapsed for p in trace], [p.vx for p in trace], color=color)
        map_ax.set(title=name.replace('_', ' '), xlabel='x (m)', ylabel='y (m)', aspect='equal')
        speed_ax.set(xlabel='Simulation time (s)', ylabel='vx (m/s)')
        speed_ax.grid(alpha=0.25)
    figure.savefig(path, dpi=140)


def scenario_figure(name, planners, samples):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(
        rows=2, cols=2, specs=[[{'rowspan': 2}, {}], [None, {}]],
        column_widths=[0.55, 0.45], shared_xaxes=True,
    )
    scenario = SCENARIOS[name]
    for polygon, label in obstacle_outlines(scenario):
        x, y = zip(*polygon)
        figure.add_trace(go.Scatter(x=x, y=y, mode='lines', fill='toself', name=label,
                                    line={'color': '#999999'}, showlegend=False), row=1, col=1)
        if scenario.crossing:
            figure.add_annotation(x=x[0], y=y[0], text=label.rsplit(' at ', 1)[-1],
                                  showarrow=False, xanchor='left', row=1, col=1)
    x, y = zip(*scenario.route)
    figure.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Global plan',
                                line={'color': '#555555', 'dash': 'dash'}), row=1, col=1)
    for planner in planners:
        trace = samples[name, planner]
        if trace:
            style = {'mode': 'lines', 'name': PLANNER_NAMES[planner], 'legendgroup': planner,
                     'line': {'color': PLANNER_COLORS[planner]}}
            elapsed = [p.elapsed for p in trace]
            hover = 'x %{x:.2f} m, y %{y:.2f} m, t %{customdata:.2f} s'
            figure.add_trace(go.Scatter(x=[p.x for p in trace], y=[p.y for p in trace],
                                        customdata=elapsed, hovertemplate=hover,
                                        **style), row=1, col=1)
            figure.add_trace(go.Scatter(x=elapsed, y=[p.vx for p in trace],
                                        showlegend=False, **style), row=1, col=2)
            figure.add_trace(go.Scatter(x=elapsed, y=[p.wz for p in trace],
                                        showlegend=False, **style), row=2, col=2)
    figure.update_xaxes(title_text='x (m)', constrain='domain', row=1, col=1)
    figure.update_yaxes(title_text='y (m)', scaleanchor='x', row=1, col=1)
    figure.update_yaxes(title_text='vx (m/s)', row=1, col=2)
    figure.update_yaxes(title_text='wz (rad/s)', row=2, col=2)
    figure.update_xaxes(title_text='Simulation time (s)', row=2, col=2)
    figure.update_layout(template='plotly_white', height=540,
                         legend={'orientation': 'h', 'y': 1.08}, margin={'t': 45})
    return figure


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
    figures = '\n'.join(
        f'<script type="application/json" id="figure-{name}">'
        f'{scenario_figure(name, planners, samples).to_json()}</script>' for name in names
    )
    tables = '\n'.join(comparison_table(name, results) for name in names)
    path.write_text(f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Closed-loop planner comparison</title>
<style>
body {{font: 15px system-ui, sans-serif; margin: 2rem; color: #262626;}}
select {{font: inherit; margin-left: .5rem;}}
.metrics {{overflow-x: auto;}}
table {{border-collapse: collapse; font-variant-numeric: tabular-nums;}}
th, td {{padding: .55rem .75rem; border-bottom: 1px solid #ddd; text-align: left;}}
</style>
<h1>Closed-loop planner comparison</h1>
<label for="scenario">Scenario</label><select id="scenario">{options}</select>
<div id="chart" aria-label="Driven trajectories, forward speed, and yaw rate"></div>
<div class="metrics">{tables}</div>
{figures}
<script>{get_plotlyjs()}</script>
<script>
const selector = document.getElementById('scenario');
function showScenario() {{
    const name = selector.value;
    const figure = JSON.parse(document.getElementById('figure-' + name).textContent);
    Plotly.react('chart', figure.data, figure.layout, {{responsive: true}});
    document.querySelectorAll('.metrics table').forEach(table => {{
        table.hidden = table.id !== 'table-' + name;
    }});
}}
selector.addEventListener('change', showScenario);
showScenario();
</script>
</html>
""", encoding='utf-8')


def write_plots(directory, names, planners, results, samples):
    directory.mkdir(parents=True, exist_ok=True)
    write_png(directory / 'closed_loop_comparison.png', names, planners, samples)
    write_html(directory / 'closed_loop_comparison.html', names, planners, results, samples)


def planner_command(planner, args):
    package = PLANNER_NAMES[planner]
    prefix = Path(get_package_prefix(package))
    lib = prefix / 'lib' / package
    share = prefix / 'share' / package
    if planner == 'mppi':
        config = args.config or share / 'config' / 'd1m_mppi.yaml'
        if not config.is_file():
            raise FileNotFoundError(f'Parameter file missing: {config}')
        return [
            str(lib / 'mppi_local_planner_node'), '--ros-args', '--params-file', str(config),
            '-p', 'output_mode:=cmd_vel', '-p', 'use_sim_time:=true',
            '-p', 'local_costmap.always_send_full_costmap:=true',
        ]

    config = share / 'config' / args.local_planner_config
    safety = share / 'config' / 'navigation_safety.yaml'
    for path in (config, safety):
        if not path.is_file():
            raise FileNotFoundError(f'Parameter file missing: {path}')
    params = ['--params-file', str(config), '-p', 'use_sim_time:=true']
    return [
        [str(lib / 'localPlanner'), '--ros-args', *params, '-p', f'pathFolder:={share / "paths"}'],
        [str(lib / 'pathFollower'), '--ros-args', *params],
        [str(lib / 'cmd_vel_guard'), '--ros-args', '--params-file', str(safety), *params],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--planner', choices=(*PLANNER_NAMES, 'both'), default='mppi')
    parser.add_argument('--config', type=Path, help='override the installed D1M parameter file')
    parser.add_argument('--local-planner-config', type=Path, default=Path('d1m.yaml'),
                        help='local_planner parameter filename in the installed config directory')
    parser.add_argument('--plot-dir', type=Path, help='write PNG and interactive HTML reports')
    parser.add_argument('--scenarios', nargs='+', default=['all'],
                        help='all, or space- or comma-separated names: ' + ', '.join(SCENARIOS))
    parser.add_argument('--log-dir', type=Path,
                        help='write planner stdout and stderr per scenario')
    args = parser.parse_args()
    names = tuple(dict.fromkeys(name for item in args.scenarios for name in item.split(',')))
    if names == ('all',):
        names = tuple(SCENARIOS)
    elif unknown := [name for name in names if name not in SCENARIOS]:
        parser.error('unknown scenario(s): ' + ', '.join(unknown))

    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.environ.pop('ROS_STATIC_PEERS', None)
    planners = tuple(PLANNER_NAMES) if args.planner == 'both' else (args.planner,)
    results = []
    samples = {}
    summary = {'total': len(names) * len(planners), 'passed': 0, 'scenarios': results}
    try:
        commands = {planner: planner_command(planner, args) for planner in planners}
        domains = iter(random.SystemRandom().sample(range(100, 230), summary['total']))
        for planner, command in commands.items():
            log_dir = args.log_dir.resolve() if args.log_dir else None
            if log_dir is not None:
                if args.planner == 'both':
                    log_dir /= planner
                log_dir.mkdir(parents=True, exist_ok=True)
            for name in names:
                trace = samples.setdefault((name, planner), []) if args.plot_dir else None
                result = evaluate(name, command, next(domains), log_dir, planner, trace)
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
