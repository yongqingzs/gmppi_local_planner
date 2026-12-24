#!/usr/bin/python3
# Copyright 2026 gmppi_local_planner contributors
# SPDX-License-Identifier: MIT

"""Replay a D1M rosbag in a local ROS domain and report planner verification metrics."""

import argparse
from collections import Counter, defaultdict
from itertools import pairwise
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from builtin_interfaces.msg import Time
from geometry_msgs.msg import PolygonStamped, PoseStamped, Twist
from inspection_interfaces.srv import LocalPlannerConfigure
from nav2_msgs.msg import Costmap
from nav_msgs.msg import OccupancyGrid, Path as NavPath
import numpy as np
from rcl_interfaces.srv import SetParametersAtomically
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, qos_profile_sensor_data, QoSProfile
from rclpy.serialization import deserialize_message
from rclpy.time import Time as RosTime
import rosbag2_py
from rosgraph_msgs.msg import Clock
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import UInt8
from tf2_geometry_msgs import do_transform_pose
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformException
import yaml

NS = 10**9
SYNC_TOLERANCE_NS = NS // 4
COSTMAP = '/gmppi_local_planner_node/costmap'
RECORDED_CMD_TOPICS = ('/cmd_vel_nav', '/cmd_vel')
REQUIRED = {'/terrain_map', '/odometry_horizon'}
INPUTS = REQUIRED | {
    '/tf', '/tf_static', '/plan', '/localization_health', '/localization_reset',
    '/robot_gait_state', '/intent_safety_guard/stop_request',
}


def stamp(ns):
    """Convert a bag timestamp to a ROS time message."""
    sec, nanosec = divmod(ns, NS)
    return Time(sec=sec, nanosec=nanosec)


def stamp_ns(header):
    """Convert a ROS header timestamp to integer nanoseconds."""
    return header.stamp.sec * NS + header.stamp.nanosec


def bag_messages(bag, storage, topics):
    """Yield selected CDR records in recording order."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage),
                rosbag2_py.ConverterOptions())
    reader.set_filter(rosbag2_py.StorageFilter(topics=sorted(topics)))
    while reader.has_next():
        yield reader.read_next()


def bag_metadata(bag):
    """Read the metadata and verify that the named storage files exist."""
    info = yaml.safe_load((bag / 'metadata.yaml').read_text())['rosbag2_bagfile_information']
    for name in info['relative_file_paths']:
        if not (bag / name).is_file():
            raise ValueError(f'Bag storage missing from {bag}: {name}')
    return info


def topic_frames(topic, message):
    """Describe the parent and child frames carried by a selected message."""
    if topic in {'/tf', '/tf_static'}:
        return [f'{tf.header.frame_id} -> {tf.child_frame_id}' for tf in message.transforms]
    if topic == '/odometry_horizon':
        return [f'{message.header.frame_id} -> {message.child_frame_id}']
    if hasattr(message, 'header') and message.header.frame_id:
        return [message.header.frame_id]
    return []


def inspect_bag(bag, info, types):
    """Report bag-wide counts, rates, and the frame IDs of replay inputs."""
    frames = defaultdict(set)
    for topic, data, _ in bag_messages(bag, info['storage_identifier'], types):
        frames[topic].update(topic_frames(topic, deserialize_message(data, types[topic])))
    duration = info['duration']['nanoseconds'] / NS
    topics = {}
    for entry in info['topics_with_message_count']:
        topic = entry['topic_metadata']
        count = entry['message_count']
        topics[topic['name']] = {
            'type': topic['type'], 'count': count, 'hz': count / duration if duration else 0,
            'frames': sorted(frames[topic['name']]),
        }
    return {'bag': str(bag), 'duration_s': duration, 'topics': topics}


def yaw_limit(vx, speeds, rates):
    """Interpolate the configured yaw limit at the absolute forward speed."""
    speed = abs(vx)
    if speed <= speeds[0]:
        return rates[0]
    for i in range(1, len(speeds)):
        if speed <= speeds[i]:
            fraction = (speed - speeds[i - 1]) / (speeds[i] - speeds[i - 1])
            return rates[i - 1] + fraction * (rates[i] - rates[i - 1])
    return rates[-1]


def xy(position):
    """Return the planar coordinates of a point."""
    return position.x, position.y


def yaw(orientation):
    """Return the planar yaw of a pose quaternion."""
    x, y, z, w = orientation.x, orientation.y, orientation.z, orientation.w
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def synchronized(first, second):
    """Check whether two message headers are within the replay tolerance."""
    return abs(stamp_ns(first) - stamp_ns(second)) <= SYNC_TOLERANCE_NS


def footprint_samples(corners):
    """Sample the configured rectangle every 0.1 m, including its edges."""
    edges = []
    for edge in (corners[1] - corners[0], corners[-1] - corners[0]):
        length = np.linalg.norm(edge)
        midpoint = length / 2
        steps = np.arange(-int(midpoint / 0.1), int(midpoint / 0.1) + 1)
        offsets = np.unique(np.r_[0, midpoint + 0.1 * steps, length])
        edges.append(offsets[:, None] * (edge / length))
    return (corners[0] + edges[0][:, None] + edges[1]).reshape(-1, 2)


def nearest_squared(points, reference):
    """Return the squared distance from each query to the closest reference point."""
    distances = np.square(points[:, None, 0] - reference[:, 0])
    distances += np.square(points[:, None, 1] - reference[:, 1])
    return distances.min(axis=1)


class RawCostmap:
    """Index a raw grid and cache the coordinates of its lethal cell centers."""

    def __init__(self, msg):
        self.header = msg.header
        self.origin = np.asarray(xy(msg.metadata.origin.position))
        self.resolution = msg.metadata.resolution
        angle = yaw(msg.metadata.origin.orientation)
        cosine, sine = math.cos(angle), math.sin(angle)
        self.rotation = np.array([[cosine, -sine], [sine, cosine]])
        self.cells = np.asarray(msg.data, dtype=np.uint8).reshape(
            msg.metadata.size_y, msg.metadata.size_x)
        rows, columns = np.nonzero(self.cells == 254)
        centers = (np.column_stack((columns, rows)) + 0.5) * self.resolution
        self.lethal = centers @ self.rotation.T + self.origin

    def costs_at(self, points):
        """Return costs for the query points covered by the grid."""
        indices = np.floor((points - self.origin) @ self.rotation / self.resolution)
        height, width = self.cells.shape
        valid = ((indices >= 0) & (indices < (width, height))).all(axis=1)
        columns, rows = indices[valid].astype(np.intp).T
        return self.cells[rows, columns]


def trajectory_path(samples):
    """Build a forward path with waypoint spacing of at least 0.1 metres."""
    path = NavPath(header=samples[0].header)
    for odom in samples:
        if odom.header.frame_id != path.header.frame_id:
            raise ValueError('Odometry frame changes within the synthetic plan window')
        pose = odom.pose.pose
        if not path.poses or math.dist(xy(path.poses[-1].pose.position), xy(pose.position)) >= 0.1:
            path.poses.append(PoseStamped(header=odom.header, pose=pose))
    if len(path.poses) < 2:
        raise ValueError('Synthetic plan needs at least 0.1 m of recorded odometry motion')
    return path


def route_distance(robot, points, obstacle, radius, detection_range):
    """Return the first sampled distance where a lethal cell intersects the route."""
    robot = np.asarray(robot)
    points = np.asarray(points)
    obstacle = np.asarray(obstacle, dtype=float).reshape(-1, 2)
    nearby = np.abs(obstacle - robot).max(axis=1) <= detection_range + radius
    obstacle = obstacle[nearby]
    if not len(obstacle):
        return None
    nearest = int(np.argmin(np.square(points - robot).sum(axis=1)))
    # Search the segments adjoining the nearest waypoint for the route projection.
    projection, next_index = points[nearest], nearest + 1
    for i in range(max(0, nearest - 1), min(len(points) - 1, nearest + 1)):
        a, b = points[i:i + 2]
        dx, dy = b[0] - a[0], b[1] - a[1]
        length_squared = dx * dx + dy * dy
        if length_squared:
            t = ((robot[0] - a[0]) * dx + (robot[1] - a[1]) * dy) / length_squared
            t = max(0.0, min(1.0, t))
            candidate = a[0] + t * dx, a[1] + t * dy
            if math.dist(robot, candidate) < math.dist(robot, projection):
                projection, next_index = candidate, i + 1

    along = 0.0
    for a, b in pairwise(np.vstack((robot, projection, points[next_index:]))):
        length = math.dist(a, b)
        limit = min(length, detection_range - along)
        steps = max(1, math.ceil(limit / 0.05))
        offsets = np.linspace(0, limit, steps + 1)
        samples = a + offsets[:, None] * ((b - a) / length if length else 0.0)
        collisions = np.flatnonzero(nearest_squared(samples, obstacle) <= radius ** 2)
        if len(collisions):
            return along + float(offsets[collisions[0]])
        along += length
        if along >= detection_range:
            break
    return None


def compare_commands(recorded, replayed):
    """Compare each recorded command to the nearest replayed command within 0.25 s."""
    result = {
        'recorded_cmd_count': len(recorded),
        'mean_abs_vx_diff': None,
        'mean_abs_wz_diff': None,
        'wz_sign_agreement_rate': None,
    }
    if not recorded or not replayed:
        return result
    recorded_times = np.array([ns for ns, _ in recorded], dtype=np.int64)
    replayed_times = np.array([ns for ns, _ in replayed], dtype=np.int64)
    successors = np.searchsorted(replayed_times, recorded_times)
    before = (successors - 1).clip(0, len(replayed) - 1)
    after = successors.clip(0, len(replayed) - 1)
    closest = np.where(np.abs(recorded_times - replayed_times[before]) <=
                       np.abs(replayed_times[after] - recorded_times), before, after)
    original = np.asarray([values for _, values in recorded])
    simulated = np.asarray([(values[0], values[5]) for _, values in replayed])[closest]
    valid = ((np.abs(recorded_times - replayed_times[closest]) <= SYNC_TOLERANCE_NS) &
             np.isfinite(original).all(axis=1) & np.isfinite(simulated).all(axis=1))
    if valid.any():
        vx_diff, wz_diff = np.abs(original[valid] - simulated[valid]).mean(axis=0)
        result.update(mean_abs_vx_diff=float(vx_diff), mean_abs_wz_diff=float(wz_diff))
    original_yaw, simulated_yaw = original[:, 1], simulated[:, 1]
    turning = valid & (np.abs(original_yaw) > 0.1) & (np.abs(simulated_yaw) > 0.1)
    if turning.any():
        result['wz_sign_agreement_rate'] = float(
            ((original_yaw[turning] > 0) == (simulated_yaw[turning] > 0)).mean())
    return result


class Evaluation:
    """Own the replay node, schedule bag input, and measure output callbacks."""

    def __init__(self, args, info, types, process, params):
        """Create isolated publishers and subscriptions before playing the bag."""
        self.args = args
        self.info = info
        self.types = types
        self.process = process
        self.params = params
        self.node = rclpy.create_node('offline_dataset_eval')
        self.qos_latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publishers = {}
        for topic, message_type in {**types, '/plan': NavPath}.items():
            qos = self.qos_latched if topic in {'/tf_static', '/localization_reset'} else 10
            self.publishers[topic] = self.node.create_publisher(message_type, topic, qos)
        self.clock = self.node.create_publisher(Clock, '/clock', qos_profile_sensor_data)
        self.commands = []
        recorded_types = self.recorded_cmd_types(info)
        self.recorded_cmd_topic = next((topic for topic in RECORDED_CMD_TOPICS
                                        if topic in recorded_types), None)
        self.recorded_cmd_type = (get_message(recorded_types[self.recorded_cmd_topic])
                                  if self.recorded_cmd_topic else None)
        self.recorded_commands = []
        self.path_count = 0
        self.grid_count = 0
        self.lethal_peak = 0
        self.inflated_peak = 0
        self.costmap_frame = ''
        self.footprint = None
        self.plan = None
        self.plan_points = None
        self.tf = Buffer()
        self.raw_grid = None
        local_costmap = params.get('local_costmap', {})
        corners = local_costmap.get(
            'footprint', '[[0.5, 0.235], [0.5, -0.235], [-0.5, -0.235], [-0.5, 0.235]]')
        corners = np.asarray(yaml.safe_load(corners) if isinstance(corners, str) else corners,
                             dtype=float)
        self.footprint_samples = footprint_samples(corners)
        self.footprint_radius = float(np.linalg.norm(corners, axis=1).max())
        self.robot_frame = local_costmap.get('robot_base_frame', 'horizon')
        self.avoidance_counts = Counter()
        self.path_clearances = []
        self.blocked_plan_offsets = []
        self.blocked = []
        self.sent = Counter()
        self.record = False
        self.active = False
        self.sim_now = 0
        self.node.create_subscription(Twist, '/cmd_vel_nav', self.on_cmd, 50)
        self.node.create_subscription(NavPath, '/local_path', self.on_path, 50)
        self.node.create_subscription(
            OccupancyGrid, args.costmap_topic, self.on_grid, self.qos_latched)
        self.node.create_subscription(
            Costmap, args.costmap_topic + '_raw', self.on_raw_grid, self.qos_latched)
        self.node.create_subscription(
            PolygonStamped, '/footprint', self.on_footprint, qos_profile_sensor_data)
        self.node.create_subscription(
            UInt8, '/local_planner/navigation_state', self.on_state, self.qos_latched)

    @staticmethod
    def recorded_cmd_types(info):
        """Read supported command topic types from the bag metadata."""
        return {
            topic['name']: topic['type']
            for entry in info['topics_with_message_count'] if entry['message_count']
            for topic in [entry['topic_metadata']]
            if topic['name'] in RECORDED_CMD_TOPICS and topic['type'] in {
                'geometry_msgs/msg/Twist', 'geometry_msgs/msg/TwistStamped'}
        }

    def on_state(self, _msg):
        """Mark activation after the lifecycle publisher sends its initial state."""
        self.active = True

    def on_cmd(self, msg):
        """Save commands with the current bag clock and all six velocity components."""
        if self.record:
            self.commands.append((self.sim_now,
                                  (msg.linear.x, msg.linear.y, msg.linear.z,
                                   msg.angular.x, msg.angular.y, msg.angular.z)))

    def on_path(self, msg):
        """Count and evaluate non-empty planner rollouts during the measured interval."""
        if self.record and msg.poses:
            self.path_count += 1
            if self.raw_grid is not None and synchronized(msg.header, self.raw_grid.header):
                self.observe_path(msg, self.raw_grid)

    def on_grid(self, msg):
        """Count full occupancy grids received from the planner's costmap."""
        if self.record:
            self.grid_count += 1
            self.costmap_frame = msg.header.frame_id

    def on_raw_grid(self, msg):
        """Read exact lethal counts and Nav2's inscribed inflation band."""
        grid = self.raw_grid = RawCostmap(msg)
        if self.record:
            self.lethal_peak = max(self.lethal_peak, len(grid.lethal))
            self.inflated_peak = max(self.inflated_peak, int(np.count_nonzero(grid.cells == 253)))
            self.observe_stop(grid)

    def on_footprint(self, msg):
        """Track robot pose in the costmap frame while planner inputs are valid."""
        self.footprint = msg

    def poses_in_frame(self, path, frame, at):
        """Express path poses in the grid frame using the TF at the evaluation time."""
        if path.header.frame_id == frame:
            return [pose.pose for pose in path.poses]
        try:
            transform = self.tf.lookup_transform(frame, path.header.frame_id, RosTime.from_msg(at))
        except TransformException:
            return None
        return [do_transform_pose(pose.pose, transform) for pose in path.poses]

    def robot_position(self, header, frame):
        """Get the robot position and its timestamp in the grid frame."""
        footprint = self.footprint
        if (footprint and footprint.header.frame_id == frame and
                synchronized(footprint.header, header) and footprint.polygon.points):
            center = np.mean([xy(point) for point in footprint.polygon.points], axis=0)
            return center, footprint.header.stamp
        try:
            transform = self.tf.lookup_transform(
                frame, self.robot_frame, RosTime.from_msg(header.stamp))
        except TransformException:
            return None
        return np.asarray(xy(transform.transform.translation)), header.stamp

    def observe_path(self, path, grid):
        """Measure rollout collisions, clearance and detours around a blocked plan."""
        frame = grid.header.frame_id
        poses = self.poses_in_frame(path, frame, path.header.stamp)
        if poses is None:
            return
        positions = np.asarray([xy(pose.position) for pose in poses])
        angles = np.asarray([yaw(pose.orientation) for pose in poses])[:, None]
        cosine, sine = np.cos(angles), np.sin(angles)
        x, y = self.footprint_samples.T
        covered = positions[:, None, :] + np.stack(
            (cosine * x - sine * y, sine * x + cosine * y), axis=-1)
        costs = grid.costs_at(positions)
        footprint_lethal = (grid.costs_at(covered.reshape(-1, 2)) == 254).any()
        counts = self.avoidance_counts
        counts['checked_path_frames'] += 1
        counts['point_lethal_collision_frames'] += int((costs == 254).any())
        counts['point_inscribed_collision_frames'] += int((costs >= 253).any())
        counts['footprint_lethal_collision_frames'] += int(footprint_lethal)

        if not len(grid.lethal):
            return
        robot_pose = self.robot_position(path.header, frame)
        if robot_pose is None:
            return
        robot, robot_stamp = robot_pose
        along = np.linalg.norm(np.diff(np.vstack((robot, positions)), axis=0), axis=1).cumsum()
        ahead = positions[along <= 3.0]
        if len(ahead):
            self.path_clearances.append(math.sqrt(nearest_squared(ahead, grid.lethal).min()))

        if self.plan is None:
            return
        route = self.route_in_frame(frame, robot_stamp)
        if route is None:
            return
        distance = route_distance(robot, route, grid.lethal, self.footprint_radius,
                                  self.params['obstacle_stop_detection_range'])
        if distance is not None:
            counts['blocked_plan_frames'] += 1
            counts['blocked_plan_avoidance_collision_free_frames'] += int(not footprint_lethal)
            self.blocked_plan_offsets.append(
                math.sqrt(nearest_squared(positions, route).max()))

    def route_in_frame(self, frame, at):
        """Return the current plan waypoints in the requested frame."""
        if self.plan.header.frame_id == frame:
            return self.plan_points[:, :2]
        try:
            transform = self.tf.lookup_transform(
                frame, self.plan.header.frame_id, RosTime.from_msg(at)).transform
        except TransformException:
            return None
        rotation = transform.rotation
        axis = np.array((rotation.x, rotation.y, rotation.z))
        points = self.plan_points
        # Apply the quaternion to all waypoints in one operation.
        rotated = points + 2 * np.cross(axis, np.cross(axis, points) + rotation.w * points)
        return rotated[:, :2] + xy(transform.translation)

    def observe_stop(self, grid):
        """Independently check for a lethal cell in the commanded route corridor."""
        if self.args.policy != 'stop' or not self.plan or not self.footprint:
            return
        if (self.footprint.header.frame_id != grid.header.frame_id or
                not synchronized(grid.header, self.footprint.header)):
            return
        route = self.route_in_frame(grid.header.frame_id, self.footprint.header.stamp)
        points = self.footprint.polygon.points
        if route is None or not points:
            return
        robot = (sum(p.x for p in points) / len(points), sum(p.y for p in points) / len(points))
        radius = max(math.dist(robot, xy(point)) for point in points)
        radius += self.params['obstacle_stop_clearance']
        distance = route_distance(robot, route, grid.lethal, radius,
                                  self.params['obstacle_stop_detection_range'])
        if distance is not None:
            self.blocked.append((self.sim_now, distance))

    def spin_until(self, condition, timeout):
        """Drain callbacks until a condition succeeds or the planner exits."""
        deadline = time.monotonic() + timeout
        while True:
            if self.process.poll() is not None:
                raise RuntimeError(f'Planner exited with status {self.process.returncode}')
            if condition():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            rclpy.spin_once(self.node, timeout_sec=min(remaining, 0.01))

    def call(self, service, name, request):
        """Call a planner service with a bounded wait."""
        client = self.node.create_client(service, name)
        try:
            if not self.spin_until(client.service_is_ready, 10):
                raise RuntimeError(f'Service unavailable: {name}')
            future = client.call_async(request)
            if not self.spin_until(future.done, 5):
                raise RuntimeError(f'Service timed out: {name}')
            return future.result()
        finally:
            self.node.destroy_client(client)

    def configure(self):
        """Configure both segment interfaces and set the requested obstacle policy."""
        request = LocalPlannerConfigure.Request(
            task_id=1, segment_id=1, arrival_mode='position_only', reset_task_state=True,
            terminal_xy_tolerance=self.params['terminal_xy_tolerance'],
            terminal_yaw_tolerance=self.params['terminal_yaw_tolerance'],
        )
        # An empty terminal frame leaves the recorded plan endpoint in control.
        request.terminal_pose.pose.orientation.w = 1.0
        for name in ('/path_follower/configure', '/local_planner/configure'):
            response = self.call(LocalPlannerConfigure, name, request)
            if not response.success:
                raise RuntimeError(f'{name}: {response.message}')
        command = SetParametersAtomically.Request(parameters=[
            Parameter(key, value=value).to_parameter_msg() for key, value in
            {'policy': self.args.policy, 'command_id': 'offline-dataset-eval'}.items()
        ])
        response = self.call(SetParametersAtomically, '/navigation/set_obstacle_policy', command)
        if not response.result.successful:
            raise RuntimeError(response.result.reason)

    def publish_clock(self, ns):
        """Advance ROS time on the original bag epoch."""
        self.sim_now = ns
        self.clock.publish(Clock(clock=stamp(ns)))

    def publish(self, topic, msg):
        """Publish one replay input and track the current plan and TF."""
        self.publishers[topic].publish(msg)
        if self.record:
            self.sent[topic] += 1
        if topic == '/plan' and msg.poses and msg is not self.plan:
            self.plan = msg
            self.plan_points = np.asarray([
                (position.x, position.y, position.z)
                for position in (pose.pose.position for pose in msg.poses)])
        if topic in {'/tf', '/tf_static'}:
            insert = (
                self.tf.set_transform_static if topic == '/tf_static' else self.tf.set_transform)
            for transform in msg.transforms:
                insert(transform, 'bag replay')

    def prepare(self, start, end):
        """Read static TF, find startup TF and derive a route when plans are absent."""
        static = {}
        initial_tf = {}
        odometry = []
        prior_plan = None
        warmup = start - NS
        storage = self.info['storage_identifier']
        if '/tf_static' in self.types:
            for _, data, _ in bag_messages(self.args.bag, storage, {'/tf_static'}):
                for tf in deserialize_message(data, TFMessage).transforms:
                    static[tf.child_frame_id] = tf
        plan_topic = '/plan' if '/plan' in self.types else '/odometry_horizon'
        for topic, data, ns in bag_messages(self.args.bag, storage, {'/tf', plan_topic}):
            if ns > max(start + NS, end if plan_topic == '/odometry_horizon' else start):
                break
            if topic == '/tf' and warmup <= ns <= start + NS:
                # Seed one sample per frame so the lifecycle node can activate.
                for tf in deserialize_message(data, TFMessage).transforms:
                    initial_tf.setdefault(tf.child_frame_id, tf)
            elif topic == '/plan' and start - 3 * NS <= ns < start:
                msg = deserialize_message(data, NavPath)
                if msg.poses:
                    prior_plan = msg
            elif topic == '/odometry_horizon' and '/plan' not in self.types:
                if start - NS // 4 <= ns <= end:
                    odometry.append(deserialize_message(data, self.types[topic]))

        if not initial_tf:
            raise ValueError('No dynamic TF near the replay start. Choose a bag with recorded TF.')
        if '/plan' not in self.types:
            if not odometry:
                raise ValueError('No odometry available to build a plan in the replay interval')
            prior_plan = trajectory_path(odometry)
        return TFMessage(transforms=list(static.values())), TFMessage(
            transforms=list(initial_tf.values())), prior_plan

    def activate(self, clock_start, static, dynamic):
        """Seed the TF tree, then wait for the node and its costmap to activate."""
        if not self.spin_until(lambda: all(
                self.publishers[topic].get_subscription_count()
                for topic in REQUIRED | {'/tf', '/tf_static', '/plan'}
        ) and self.clock.get_subscription_count() >= 2, 12):
            raise RuntimeError('Planner inputs failed discovery')
        self.publish_clock(clock_start)
        if '/tf_static' in self.types:
            self.publish('/tf_static', static)
        for _ in range(3):
            self.publish('/tf', dynamic)
            self.spin_until(lambda: False, 0.1)
        if not self.spin_until(lambda: self.active, 8):
            raise RuntimeError('Planner never activated. Check the costmap frame TF chain.')

    def replay(self):
        """Play selected topics in real time and return metrics for the requested window."""
        origin = self.info['starting_time']['nanoseconds_since_epoch']
        start = origin + round(self.args.start * NS)
        end = origin + self.info['duration']['nanoseconds']
        if self.args.duration is not None:
            end = min(end, start + round(self.args.duration * NS))
        if start >= end:
            raise ValueError('Replay window does not overlap the bag')
        static, dynamic, prior_plan = self.prepare(start, end)
        warmup = max(origin, start - NS)
        self.activate(warmup, static, dynamic)
        self.configure()

        storage = self.info['storage_identifier']
        topics = self.types.keys() - {'/tf_static'}
        if self.recorded_cmd_topic:
            topics.add(self.recorded_cmd_topic)
        wall_start = time.monotonic()
        refresh_at = start
        for topic, data, ns in bag_messages(self.args.bag, storage, topics):
            if ns < warmup:
                continue
            if ns >= end:
                break
            if topic == self.recorded_cmd_topic:
                if ns >= start:
                    msg = deserialize_message(data, self.recorded_cmd_type)
                    command = msg if isinstance(msg, Twist) else msg.twist
                    self.recorded_commands.append((ns, (command.linear.x, command.angular.z)))
                continue
            self.advance_clock(ns, warmup, wall_start)
            if not self.record and ns >= start:
                self.record = True
                if prior_plan is not None and '/plan' in self.types:
                    self.publish('/plan', prior_plan)
            if '/plan' not in self.types and ns >= refresh_at:
                prior_plan.header.stamp = stamp(ns)
                self.publish('/plan', prior_plan)
                refresh_at = ns + NS
            if topic != '/plan' or ns >= start:
                self.publish(topic, deserialize_message(data, self.types[topic]))
        self.advance_clock(end, warmup, wall_start)
        self.record = False
        return self.report((end - start) / NS)

    def advance_clock(self, target_ns, warmup, wall_start):
        """Pace delivery and keep the simulated clock advancing between records."""
        while self.sim_now < target_ns:
            next_ns = min(self.sim_now + NS // 100, target_ns)
            wall_target = wall_start + (next_ns - warmup) / NS
            self.spin_until(lambda: False, wall_target - time.monotonic())
            self.publish_clock(next_ns)

    def avoidance_report(self):
        """Summarize rollout metrics over synchronized frames."""
        counts = self.avoidance_counts
        checked = counts['checked_path_frames']
        blocked = counts['blocked_plan_frames']
        collision_free = counts['blocked_plan_avoidance_collision_free_frames']
        clearance = self.path_clearances
        offsets = self.blocked_plan_offsets
        result = {
            'checked_path_frames': checked,
            'min_path_clearance_m': min(clearance, default=None),
            'p10_path_clearance_m': float(np.percentile(clearance, 10)) if clearance else None,
            'median_path_clearance_m': float(np.median(clearance)) if clearance else None,
            'blocked_plan_frames': blocked,
            'blocked_plan_avoidance_collision_free_frames': collision_free,
            'blocked_plan_avoidance_collision_free_rate': (
                collision_free / blocked if blocked else None),
            'blocked_plan_median_max_lateral_offset_m': (
                float(np.median(offsets)) if offsets else None),
            'blocked_plan_max_lateral_offset_m': max(offsets, default=None),
            'recorded_cmd_comparison': (compare_commands(self.recorded_commands, self.commands)
                                        if self.recorded_cmd_topic else None),
        }
        for metric in ('point_lethal', 'point_inscribed', 'footprint_lethal'):
            collisions = counts[f'{metric}_collision_frames']
            result[f'{metric}_collision_frames'] = collisions
            result[f'{metric}_collision_rate'] = collisions / checked if checked else None
        return result

    def report(self, duration):
        """Summarize commands, rollouts, terrain and the stop-policy assertion."""
        limits = self.params['FollowPath']['OmniEnvelope']
        speeds = limits['yaw_forward_speed_samples']
        yaw_rates = limits['yaw_rate_samples']
        compliant = nonfinite = moving = 0
        for _, values in self.commands:
            vx, vy, _, _, _, wz = values
            if not all(map(math.isfinite, values)):
                nonfinite += 1
                continue
            moving += any(values)
            compliant += (abs(vx) <= 2.25 and abs(vy) <= 0.52 and
                          (abs(vx) <= 1.02 or abs(vy) <= 1e-2) and
                          abs(wz) <= yaw_limit(vx, speeds, yaw_rates) + 0.05)
        count = len(self.commands)
        result = {
            'bag': str(self.args.bag), 'start_s': self.args.start, 'duration_s': duration,
            'policy': self.args.policy,
            'plan': 'recorded' if '/plan' in self.types else 'odometry',
            'health_required': '/localization_health' in self.types,
            'inputs_published': dict(self.sent), 'cmd_count': count, 'cmd_hz': count / duration,
            'moving_cmd_count': moving, 'nonfinite_cmd_count': nonfinite,
            'envelope_count': compliant, 'envelope_fraction': compliant / count if count else None,
            'nonempty_path_count': self.path_count, 'nonempty_path_hz': self.path_count / duration,
            'costmap_frame': self.costmap_frame, 'costmap_count': self.grid_count,
            'peak_lethal_cells': self.lethal_peak,
            'peak_inscribed_inflation_cells': self.inflated_peak,
            'avoidance_metrics': self.avoidance_report(),
        }
        passed = bool(count and compliant == count and self.grid_count and self.lethal_peak
                      and self.inflated_peak)
        if self.args.policy == 'stop':
            # Match commands immediately after an observed blocked grid, allowing one control tick.
            blocked_cmds = []
            for ns, values in self.commands:
                if any(0.05 * NS <= ns - grid_ns <= 0.15 * NS for grid_ns, _ in self.blocked):
                    blocked_cmds.append(values)
            zero = sum(not any(values) for values in blocked_cmds)
            first_blocked = self.blocked[0] if self.blocked else (0, None)
            result.update(
                blocked_costmap_samples=len(self.blocked), blocked_cmd_count=len(blocked_cmds),
                blocked_zero_cmd_count=zero,
                first_blocked_route_distance_m=first_blocked[1],
                nearest_blocked_route_distance_m=min((d for _, d in self.blocked), default=None),
                moving_cmds_before_block=sum(
                    ns < first_blocked[0] and any(values) for ns, values in self.commands),
            )
            passed = passed and bool(blocked_cmds) and zero == len(blocked_cmds)
        else:
            passed = passed and bool(moving and self.path_count)
        result['passed'] = passed
        return result


def parse_args():
    """Read replay and inspection arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag', type=Path, help='rosbag2 directory containing metadata.yaml')
    parser.add_argument('--inspect', action='store_true', help='report input metadata and frames')
    parser.add_argument('--config', type=Path, help='override the installed D1M YAML')
    parser.add_argument('--start', type=float, default=0.0, help='seconds from bag start')
    parser.add_argument('--duration', type=float, help='replay duration in seconds')
    parser.add_argument('--policy', choices=['avoid', 'stop'], default='avoid')
    parser.add_argument('--domain-id', type=int, help='local ROS domain (default is randomized)')
    parser.add_argument('--costmap-topic', default=COSTMAP, help='full Nav2 occupancy grid topic')
    parser.add_argument('--log', type=Path, default=Path('/tmp/offline_dataset_eval.log'),
                        help='planner stdout/stderr file')
    args = parser.parse_args()
    args.bag = args.bag.resolve()
    bad_duration = args.duration is not None and (
        not math.isfinite(args.duration) or args.duration <= 0)
    if not math.isfinite(args.start) or args.start < 0 or bad_duration:
        parser.error('start must be nonnegative and duration must be positive')
    return args


def evaluate(args, info, types):
    """Run one subprocess and shut it down even after failed checks."""
    pkg = 'gmppi_local_planner'
    config = args.config or Path(get_package_share_directory(pkg)) / 'config/d1m_mppi.yaml'
    params = yaml.safe_load(config.read_text())['gmppi_local_planner_node']['ros__parameters']
    executable = Path(get_package_prefix(pkg)) / 'lib' / pkg / 'gmppi_local_planner_node'
    command = [str(executable), '--ros-args', '--params-file', str(config),
               '-p', 'output_mode:=cmd_vel', '-p', 'use_sim_time:=true',
               '-p', 'local_costmap.always_send_full_costmap:=true']
    if '/localization_health' not in types:
        command += ['-p', 'localization_health_required:=false']
    os.environ['ROS_DOMAIN_ID'] = str(
        args.domain_id if args.domain_id is not None else random.SystemRandom().randint(100, 229))
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    os.environ.pop('ROS_STATIC_PEERS', None)
    with args.log.open('w') as log:
        rclpy.init(args=[])
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            evaluation = Evaluation(args, info, types, process, params)
            try:
                result = evaluation.replay()
            finally:
                evaluation.node.destroy_node()
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            rclpy.try_shutdown()
    result['planner_log'] = str(args.log.resolve())
    result['planner_exit_code'] = process.returncode
    if process.returncode != 0:
        result['passed'] = False
    return result


def main():
    """Print a JSON report and return a nonzero status for failed verification."""
    args = parse_args()
    try:
        info = bag_metadata(args.bag)
        types = {topic['name']: get_message(topic['type'])
                 for entry in info['topics_with_message_count'] if entry['message_count']
                 for topic in [entry['topic_metadata']] if topic['name'] in INPUTS}
        if args.inspect:
            print(json.dumps(inspect_bag(args.bag, info, types), indent=2))
            return 0
        if missing := REQUIRED - types.keys():
            raise ValueError(f'Missing required inputs: {sorted(missing)}')
        result = evaluate(args, info, types)
        print(json.dumps(result, indent=2))
        return 0 if result['passed'] else 1
    except (OSError, RuntimeError, ValueError) as error:
        print(f'{error} (planner log: {args.log})', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
