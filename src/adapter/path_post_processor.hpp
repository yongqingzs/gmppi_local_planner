// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "adapter_state.hpp"
#include "costmap_geometry.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav_msgs/msg/path.hpp"
#include "tf2/LinearMath/Quaternion.hpp"
#include "tf2/utils.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace gmppi_local_planner::adapter
{

class PathPostProcessor
{
  using Costmap2D = nav2_costmap_2d::Costmap2D;
  using Path = nav_msgs::msg::Path;
  using Point = geometry_msgs::msg::Point;
  using Pose = geometry_msgs::msg::PoseStamped;

public:
  void reset()
  {
    last_valid_world_path_ = Path{};
    last_valid_was_turn_guide_ = false;
    resetClamp();
    fallback_since_.reset();
  }

  void resetClamp()
  {
    last_clamped_length_ = std::numeric_limits<double>::infinity();
  }

  void recordValid(Path world_path, bool was_turn_guide)
  {
    fallback_since_.reset();
    last_valid_world_path_ = std::move(world_path);
    last_valid_was_turn_guide_ = was_turn_guide;
  }

  void prepare(
    Path & path, const Costmap2D & map, const Pose & robot, const Pose & goal,
    double current_vx, bool final_approach)
  {
    if (path.poses.empty()) {
      return;
    }

    double max_length = std::numeric_limits<double>::infinity();
    if (final_approach) {
      resetClamp();
      appendGoalIfClear(path, map, goal);
    } else {
      max_length = computeBrakingLimit(map, robot, current_vx);
    }

    const auto arc_lengths = cumulativeLengths(path.poses.begin(), path.poses.end());
    if (arc_lengths.at(arc_lengths.size() - 1) == 0.0) {
      resetClamp();
      return;
    }

    auto resampled = resamplePath(path.poses, arc_lengths);
    smoothPath(resampled, map);
    resampled.front().pose.position = robot.pose.position;
    const double resampled_length = clampPath(resampled, max_length);
    if (!final_approach) {
      blendWithPrevious(resampled, map, robot.pose.position, resampled_length);
    }
    computeOrientations(resampled);
    path.poses = std::move(resampled);
  }

  bool buildFallbackPrefix(
    Path & prefix, const Costmap2D & map, const std::vector<Point> & footprint,
    const Pose & robot, Clock::time_point time)
  {
    const auto & poses = last_valid_world_path_.poses;
    if (poses.empty()) {
      return false;
    }
    if (!fallback_since_) {
      fallback_since_ = time;
    }
    if (elapsed(time, *fallback_since_) > 0.15) {
      return false;
    }

    const auto closest = closestPose(poses, robot.pose.position);
    // The closest pose anchors the prefix. Check clearance for subsequent poses.
    auto end = std::next(closest);
    double length = 0.0;
    {
      const std::lock_guard<Costmap2D::mutex_t> lock(*const_cast<Costmap2D &>(map).getMutex());
      for (; end != poses.end(); ++end) {
        const auto & position = end->pose.position;
        const double segment = distance((end - 1)->pose.position, position);
        if (length + segment > 0.80 ||
          !CostmapGeometry::isPointHardClear(map, position.x, position.y))
        {
          break;
        }
        const double yaw = tf2::getYaw(end->pose.orientation);
        if (!CostmapGeometry::isFootprintClear(map, footprint, position.x, position.y, yaw)) {
          break;
        }
        length += segment;
      }
    }
    if (end == std::next(closest) || length < 0.16) {
      return false;
    }
    prefix.header = last_valid_world_path_.header;
    prefix.poses.assign(closest, end);
    return true;
  }

private:
  static constexpr double collision_step = 0.05;
  static constexpr double braking_deceleration = 1.2;

  double computeBrakingLimit(const Costmap2D & map, const Pose & robot, double current_vx) const
  {
    double max_length = std::numeric_limits<double>::infinity();
    if (current_vx > 0.35) {
      const auto & origin = robot.pose.position;
      const double yaw = tf2::getYaw(robot.pose.orientation);
      const double braking_distance =
        current_vx * current_vx / (2.0 * braking_deceleration) + 0.25 * current_vx;
      constexpr double corridor_start = 0.50;
      constexpr int corridor_steps = 64;  // 0.05 m steps through 3.70 m
      constexpr double corridor_half_width = 0.30;
      std::optional<double> clear_distance;
      {
        // Nav2 exposes the mutex through a non-const accessor. All map queries are read-only.
        const std::lock_guard<Costmap2D::mutex_t> lock(*const_cast<Costmap2D &>(map).getMutex());
        clear_distance = CostmapGeometry::forwardBrakingClearance(
          map, origin.x, origin.y, yaw, corridor_half_width, corridor_start, collision_step,
          corridor_steps);
      }
      if (clear_distance && *clear_distance < braking_distance + 0.45) {
        max_length = std::max(0.35, *clear_distance + 0.10);
      }
    }
    if (std::isfinite(last_clamped_length_) && max_length > last_clamped_length_) {
      constexpr double max_length_growth_per_tick = 0.45;
      max_length = std::min(max_length, last_clamped_length_ + max_length_growth_per_tick);
    }
    return max_length;
  }

  static void appendGoalIfClear(Path & path, const Costmap2D & map, const Pose & goal)
  {
    const auto & tail = path.poses.at(path.poses.size() - 1).pose.position;
    const auto & target = goal.pose.position;
    const double gap = distance(tail, target);
    if (!(gap > collision_step)) {
      return;
    }

    const auto steps = static_cast<std::size_t>(std::ceil(gap / collision_step));
    {
      const std::lock_guard<Costmap2D::mutex_t> lock(*const_cast<Costmap2D &>(map).getMutex());
      for (std::size_t i = 0; i < steps; ++i) {
        const auto point = interpolate(tail, target, static_cast<double>(i) / steps);
        if (!CostmapGeometry::isPointClear(map, point.x, point.y)) {
          return;
        }
      }
      if (!CostmapGeometry::isPointClear(map, target.x, target.y)) {
        return;
      }
    }
    path.poses.push_back(goal);
  }

  static std::vector<Pose> resamplePath(
    const std::vector<Pose> & poses, const std::vector<double> & arc_lengths)
  {
    constexpr double sample_spacing = 0.08;
    const double length = arc_lengths.at(arc_lengths.size() - 1);
    const auto segments = std::max<std::size_t>(1, std::lround(length / sample_spacing));
    std::vector<Pose> resampled;
    resampled.reserve(segments + 1);
    resampled.push_back(poses.front());
    std::size_t end = 1;
    for (std::size_t i = 1; i < segments; ++i) {
      const double arc = length * i / segments;
      while (arc_lengths[end] < arc) {
        ++end;
      }
      const double fraction = (arc - arc_lengths[end - 1]) /
        (arc_lengths[end] - arc_lengths[end - 1]);
      auto sample = poses[end - 1];
      sample.pose.position = interpolate(sample.pose.position, poses[end].pose.position, fraction);
      resampled.push_back(sample);
    }
    resampled.push_back(poses.at(poses.size() - 1));
    return resampled;
  }

  static void smoothPath(std::vector<Pose> & poses, const Costmap2D & map)
  {
    if (poses.size() <= 2) {
      return;
    }
    auto smoothed = poses;
    const std::lock_guard<Costmap2D::mutex_t> lock(*const_cast<Costmap2D &>(map).getMutex());
    for (int pass = 0; pass < 4; ++pass) {
      for (std::size_t i = 1; i + 1 < poses.size(); ++i) {
        const auto midpoint = interpolate(poses[i - 1].pose.position, poses[i + 1].pose.position,
            0.5);
        const auto point = interpolate(poses[i].pose.position, midpoint, 0.25);
        smoothed[i].pose.position =
          CostmapGeometry::isPointClear(map, point.x, point.y) ? point : poses[i].pose.position;
      }
      poses.swap(smoothed);
    }
  }

  double clampPath(std::vector<Pose> & poses, double max_length)
  {
    const auto lengths = cumulativeLengths(poses.begin(), poses.end());
    const double raw_length = lengths.at(lengths.size() - 1);
    if (std::isfinite(max_length) && max_length < raw_length) {
      const auto cutoff = std::lower_bound(lengths.begin(), lengths.end(), max_length);
      const auto i = static_cast<std::size_t>(cutoff - lengths.begin());
      const double fraction = (max_length - lengths[i - 1]) / (lengths[i] - lengths[i - 1]);
      auto & end_point = poses[i].pose.position;
      end_point = interpolate(poses[i - 1].pose.position, end_point, fraction);
      poses.resize(i + 1);
      last_clamped_length_ = max_length;
      return max_length;
    }
    resetClamp();
    return raw_length;
  }

  void blendWithPrevious(
    std::vector<Pose> & poses, const Costmap2D & map, const Point & origin, double length) const
  {
    const auto & previous = last_valid_world_path_.poses;
    if (last_valid_was_turn_guide_ || previous.size() < 4 || poses.size() < 4) {
      return;
    }
    const auto closest = closestPose(previous, origin);
    const auto previous_lengths = cumulativeLengths(closest, previous.end());
    const double previous_length = previous_lengths.at(previous_lengths.size() - 1);
    if (!(previous_length >= 0.55 * length)) {
      return;
    }

    std::vector<Point> prior(poses.size());
    double arc = 0.0;
    double max_dev = 0.0;
    std::size_t next = 1;
    for (std::size_t i = 1; i < poses.size(); ++i) {
      const auto & current = poses[i].pose.position;
      arc += distance(poses[i - 1].pose.position, current);
      while (next < previous_lengths.size() && previous_lengths[next] <= arc) {
        ++next;
      }
      // Compare against the previous endpoint once its remaining arc length runs out.
      prior[i] = closest[next - 1].pose.position;
      if (next < previous_lengths.size()) {
        const double fraction = (arc - previous_lengths[next - 1]) /
          (previous_lengths[next] - previous_lengths[next - 1]);
        prior[i] = interpolate(prior[i], closest[next].pose.position, fraction);
      }
      max_dev = std::max(max_dev, distance(current, prior[i]));
    }
    constexpr double max_deviation = 0.40;
    if (!(max_dev < max_deviation)) {
      return;
    }

    const double fraction = std::clamp((max_dev - 0.10) / (0.22 - 0.10), 0.0, 1.0);
    const double alpha = 0.45 + fraction * (0.75 - 0.45);
    const std::lock_guard<Costmap2D::mutex_t> lock(*const_cast<Costmap2D &>(map).getMutex());
    for (std::size_t i = 1; i < poses.size(); ++i) {
      auto & current = poses[i].pose.position;
      const auto point = interpolate(prior[i], current, alpha);
      if (CostmapGeometry::isPointClear(map, point.x, point.y)) {
        current = point;
      }
    }
  }

  static void computeOrientations(std::vector<Pose> & poses)
  {
    for (std::size_t i = 0; i < poses.size(); ++i) {
      const std::size_t start = std::min(i, poses.size() - 2);
      const auto & from = poses[start].pose.position;
      const auto & to = poses[start + 1].pose.position;
      if (from.x != to.x || from.y != to.y) {
        tf2::Quaternion heading;
        heading.setRPY(0, 0, std::atan2(to.y - from.y, to.x - from.x));
        poses[i].pose.orientation = tf2::toMsg(heading);
      }
    }
  }

  static std::vector<Pose>::const_iterator closestPose(
    const std::vector<Pose> & poses, const Point & origin)
  {
    return std::min_element(
      poses.begin(), poses.end(), [&origin](const Pose & a, const Pose & b) {
        return distance(a.pose.position, origin) < distance(b.pose.position, origin);
      });
  }

  static std::vector<double> cumulativeLengths(
    std::vector<Pose>::const_iterator first, std::vector<Pose>::const_iterator last)
  {
    std::vector<double> lengths(std::distance(first, last), 0.0);
    for (std::size_t i = 1; i < lengths.size(); ++i) {
      lengths[i] = lengths[i - 1] + distance(first[i - 1].pose.position, first[i].pose.position);
    }
    return lengths;
  }

  static Point interpolate(const Point & start, const Point & end, double fraction)
  {
    auto point = start;
    point.x += fraction * (end.x - start.x);
    point.y += fraction * (end.y - start.y);
    point.z += fraction * (end.z - start.z);
    return point;
  }

  Path last_valid_world_path_;
  bool last_valid_was_turn_guide_{false};
  double last_clamped_length_{std::numeric_limits<double>::infinity()};
  std::optional<Clock::time_point> fallback_since_;
};

}  // namespace gmppi_local_planner::adapter
