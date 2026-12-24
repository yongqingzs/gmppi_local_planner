// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <mutex>
#include <set>
#include <utility>

#include "adapter_node.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"

namespace gmppi_local_planner::adapter
{

void AdapterNode::field(Status & status, const std::string & key, const std::string & value)
{
  status.values.emplace_back().set__key(key).set__value(value);
}

AdapterNode::RouteObservation AdapterNode::observeRoute(const Pose & pose, const Path & plan)
{
  const auto & robot = pose.pose.position;
  auto closest = plan.poses.front().pose.position;
  std::size_t next = 0;
  for (std::size_t i = 1; i < plan.poses.size(); ++i) {
    const auto & a = plan.poses[i - 1].pose.position;
    const auto & b = plan.poses[i].pose.position;
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double squared_length = dx * dx + dy * dy;
    if (squared_length <= 1e-12) {
      continue;
    }
    const double t = std::clamp(
      ((robot.x - a.x) * dx + (robot.y - a.y) * dy) / squared_length, 0.0, 1.0);
    auto projected = a;
    projected.x += t * dx;
    projected.y += t * dy;
    if (distance(projected, robot) < distance(closest, robot)) {
      closest = projected;
      next = i;
    }
  }
  RouteObservation result;
  result.deviation = distance(robot, closest);
  if (policy_ != "stop" && !snapshots_ && !(event_ && event_->blockage_confirm > 0.0)) {
    return result;
  }

  auto * map = costmap_->getCostmap();
  std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
  const double resolution = map->getResolution();
  const double radius = footprint_radius_ + (policy_ == "stop" ? stop_clearance_ : 0.0);
  const int cells = static_cast<int>(std::ceil(radius / resolution));
  std::set<std::pair<int, int>> marked;
  const auto inspect = [&](double x, double y, double along, double yaw) {
      unsigned int mx, my;
      if (!map->worldToMap(x, y, mx, my)) {
        return;
      }
      const int map_x = static_cast<int>(mx), map_y = static_cast<int>(my);
      for (int row = std::max(0, map_y - cells);
        row <= std::min(static_cast<int>(map->getSizeInCellsY()) - 1, map_y + cells); ++row)
      {
        for (int col = std::max(0, map_x - cells);
          col <= std::min(static_cast<int>(map->getSizeInCellsX()) - 1, map_x + cells); ++col)
        {
          if (map->getCost(col, row) != nav2_costmap_2d::LETHAL_OBSTACLE) {
            continue;
          }
          geometry_msgs::msg::Point point;
          map->mapToWorld(col, row, point.x, point.y);
          if (std::hypot(x - point.x, y - point.y) > radius ||
            !marked.emplace(col, row).second)
          {
            continue;
          }
          if (result.obstacles.empty()) {
            result.path_distance = along;
            result.yaw = yaw;
          }
          point.z = robot.z;
          result.obstacles.push_back(point);
        }
      }
    };

  auto previous = robot;
  double along = 0.0;
  // Include the connector from the robot to the nearest point on the route.
  for (auto i = next; i <= plan.poses.size() && along <= stop_range_; ++i) {
    const auto & end = i == next ? closest : plan.poses[i - 1].pose.position;
    const double length = distance(previous, end);
    const double heading = length > 1e-6 ?
      std::atan2(end.y - previous.y, end.x - previous.x) : tf2::getYaw(pose.pose.orientation);
    const double limit = std::min(length, stop_range_ - along);
    const int steps = std::max(1, static_cast<int>(std::ceil(limit / (0.5 * resolution))));
    for (int step = 0; step <= steps; ++step) {
      const double offset = limit * step / steps;
      const double t = length > 0.0 ? offset / length : 0.0;
      inspect(previous.x + t * (end.x - previous.x),
        previous.y + t * (end.y - previous.y), along + offset, heading);
    }
    along += length;
    previous = end;
  }
  return result;
}

void AdapterNode::trackObstacle(const RouteObservation & observation, const std::string & state)
{
  if (!snapshots_) {
    return;
  }
  if (state == "started") {
    if (snapshot_obstacle_ || observation.obstacles.empty()) {
      return;
    }
    Pose obstacle;
    obstacle.header.frame_id = frame_;
    obstacle.header.stamp = now();
    obstacle.pose.position = observation.obstacles.front();
    snapshot_obstacle_ = obstacle;
    snapshot_distance_ = observation.path_distance;
    snapshot_id_ = std::to_string(task_id_) + "-" + std::to_string(segment_id_) +
      "-" + std::to_string(stampNs(obstacle.header.stamp));
  }
  if (!snapshot_obstacle_) {
    return;
  }
  publishObstacleSnapshot(state);
  if (state != "started") {
    snapshot_obstacle_.reset();
  }
}

void AdapterNode::publishObstacleSnapshot(const std::string & state)
{
  diagnostic_msgs::msg::DiagnosticArray message;
  message.header = snapshot_obstacle_->header;
  auto & status = message.status.emplace_back();
  status.name = "local_planner/obstacle_event";
  status.message = state == "started" ? "开始避障" :
    (state == "cleared" ? "前方路径恢复畅通" : "避障中断");
  field(status, "event_id", snapshot_id_);
  field(status, "navigation_task_id", std::to_string(task_id_));
  field(status, "segment_id", std::to_string(segment_id_));
  field(status, "state", state);
  const auto & point = snapshot_obstacle_->pose.position;
  field(status, "obstacle_x", std::to_string(point.x));
  field(status, "obstacle_y", std::to_string(point.y));
  field(status, "obstacle_z", std::to_string(point.z));
  field(status, "path_distance", std::to_string(snapshot_distance_));
  obstacle_event_->publish(message);
}

int64_t AdapterNode::publishBlockage(const RouteObservation & observation, const Pose & pose)
{
  Cloud cloud;
  cloud.header = pose.header;
  cloud.header.stamp = rclcpp::Time(projected_stamp_);
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2Fields(5,
    "x", 1, sensor_msgs::msg::PointField::FLOAT32,
    "y", 1, sensor_msgs::msg::PointField::FLOAT32,
    "z", 1, sensor_msgs::msg::PointField::FLOAT32,
    "intensity", 1, sensor_msgs::msg::PointField::FLOAT32,
    "blockage_path_yaw", 1, sensor_msgs::msg::PointField::FLOAT32);
  modifier.resize(observation.obstacles.size());
  cloud.is_dense = true;
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  sensor_msgs::PointCloud2Iterator<float> intensity(cloud, "intensity"),
  yaw(cloud, "blockage_path_yaw");
  for (const auto & point : observation.obstacles) {
    *x = point.x;
    *y = point.y;
    *z = point.z;
    *intensity = 0.0F;
    *yaw = observation.yaw;
    ++x;
    ++y;
    ++z;
    ++intensity;
    ++yaw;
  }
  blockage_->publish(cloud);
  return projected_stamp_;
}

void AdapterNode::monitorMotion(
  const Pose & pose, const RouteObservation & route, bool has_control, Clock::time_point time)
{
  if (event_ && recovery_start_ && distance(*recovery_start_, pose.pose.position) >= 0.25) {
    publishReplan("progress");
    recovery_start_.reset();
  }

  if (route.obstacles.empty()) {
    blockage_episode_ = {};
  }
  if (event_ && event_->blockage_max_wait > 0.0 &&
    blockage_episode_ != Clock::time_point{} &&
    elapsed(time, blockage_episode_) >= event_->blockage_max_wait)
  {
    finishMotion();
    abortNavigation();
    return;
  }

  const char * reason = monitor_.update(time, pose.pose, has_control);
  if (!reason) {
    blockage_since_ = {};
    return;
  }
  if (event_ && event_->blockage_confirm > 0.0 && !route.obstacles.empty()) {
    if (blockage_since_ == Clock::time_point{}) {
      blockage_since_ = time;
    }
    if (blockage_episode_ == Clock::time_point{}) {
      blockage_episode_ = time;
    }
    if (elapsed(time, blockage_since_) < event_->blockage_confirm) {
      return;
    }
  }
  if (elapsed(time, motion_report_) < 1.0) {
    return;
  }
  motion_report_ = time;
  Status status;
  status.name = "local_planner/motion_block_state";
  status.level = Status::WARN;
  status.message = event_ ? "replanning" : "low_motion";
  field(status, "task_id", std::to_string(task_id_));
  field(status, "segment_id", std::to_string(segment_id_));
  field(status, "reason", reason);
  motion_block_->publish(status);
  if (!event_) {
    publishReplan("blocked");
    if (!path_output_) {
      RCLCPP_WARN(get_logger(), "Direct command motion blocked (%s)", reason);
    }
    finishMotion(path_output_ ? "motion_finished" : "motion_blocked");
    return;
  }

  recovery_start_ = pose.pose.position;
  if (event_->blockage_confirm > 0.0 && !route.obstacles.empty()) {
    waitForReplan("blocked", publishBlockage(route, pose));
  } else {
    // The event tree requires a matching terrain observation for "blocked"
    // when global blockage integration is enabled.
    waitForReplan(event_->blockage_confirm > 0.0 ? "deviation" : "blocked");
  }
}

}  // namespace gmppi_local_planner::adapter
