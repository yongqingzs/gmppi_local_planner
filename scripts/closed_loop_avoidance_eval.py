#!/usr/bin/python3
"""Evaluate the installed MPPI planner in a closed-loop 2D obstacle course."""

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
from std_msgs.msg import Header, String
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
    def __init__(self, node, executor, process, scenario):
        self.node = node
        self.executor = executor
        self.process = process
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
        node.create_subscription(Twist, '/cmd_vel_nav', self.on_command, 1)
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
        self.health_pub.publish(DiagnosticArray(header=header, status=[health]))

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
        if self.process.poll() is not None:
            raise RuntimeError(f'Planner exited with code {self.process.returncode}')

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

    def run(self, result):
        self.configure()
        route = self.scenario.route
        robot = self.robot
        history = deque(maxlen=STUCK_STEPS + 1)
        sum_vx = 0.0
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
            if step:
                sum_vx += robot.vx
                result.avg_vx = sum_vx / step

            position = (robot.x, robot.y)
            history.append(position)
            nearest = min(clearance(robot, obstacle) for obstacle in obstacles)
            result.min_clearance_m = (nearest if result.min_clearance_m is None
                                      else min(result.min_clearance_m, nearest))
            result.elapsed_sim_s = elapsed
            result.goal_reached = math.dist(position, route[-1]) <= 0.30
            result.collision = nearest <= 0.0
            result.stuck = (elapsed > 2.0 and len(history) == history.maxlen
                            and math.dist(position, history[0]) < 0.10)
            lateral = min(point_segment_distance(position, a, b) for a, b in pairwise(route))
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


def evaluate(name, command, domain_id, log_dir):
    result = Result(name, domain_id)
    os.environ['ROS_DOMAIN_ID'] = str(domain_id)
    context = Context()
    process = None
    try:
        with ExitStack() as stack:
            output = subprocess.DEVNULL
            if log_dir is not None:
                path = log_dir / f'{name}.log'
                output = stack.enter_context(path.open('w'))
                result.planner_log = str(path)
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            stack.callback(stop_process, process)
            rclpy.init(args=[], context=context)
            stack.callback(context.try_shutdown)
            node = rclpy.create_node('closed_loop_avoidance_eval', context=context)
            stack.callback(node.destroy_node)
            executor = SingleThreadedExecutor(context=context)
            stack.callback(executor.shutdown)
            executor.add_node(node)
            Simulation(node, executor, process, SCENARIOS[name]).run(result)
    except Exception as error:
        result.error = str(error)
        result.termination = 'error'
        result.passed = False
    if process is not None:
        result.planner_exit_code = process.returncode
        if process.returncode != 0 and result.error is None:
            result.error = f'Planner exited with code {process.returncode}'
            result.termination = 'error'
            result.passed = False
    return asdict(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='override the installed D1M parameter file')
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
    results = []
    summary = {'total': len(names), 'passed': 0, 'scenarios': results}
    try:
        package = 'mppi_local_planner'
        prefix = Path(get_package_prefix(package))
        executable = prefix / 'lib' / package / 'mppi_local_planner_node'
        config = args.config or prefix / 'share' / package / 'config' / 'd1m_mppi.yaml'
        if not config.is_file():
            raise FileNotFoundError(f'Parameter file missing: {config}')
        log_dir = args.log_dir.resolve() if args.log_dir else None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(executable), '--ros-args', '--params-file', str(config),
            '-p', 'output_mode:=cmd_vel', '-p', 'use_sim_time:=true',
            '-p', 'local_costmap.always_send_full_costmap:=true',
        ]
        domains = random.SystemRandom().sample(range(100, 230), len(names))
        for name, domain in zip(names, domains):
            results.append(evaluate(name, command, domain, log_dir))
    except (LookupError, OSError) as error:
        summary['error'] = str(error)
    summary['passed'] = sum(result['passed'] for result in results)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0 if summary['passed'] == summary['total'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
