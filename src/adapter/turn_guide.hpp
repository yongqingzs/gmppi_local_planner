// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <mutex>
#include <optional>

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

class SideCommitment
{
public:
  static constexpr double keep_clearance = 0.75;
  static constexpr double flip_margin = 0.35;

  void reset()
  {
    side_ = 0.0;
    recorded_at_ = {};
  }

  double preferredTurn() const
  {
    return side_ != 0.0 && elapsed(Clock::now(), recorded_at_) <= 8.0 ? side_ : 0.0;
  }

  void record(double guide_heading, double desired_heading)
  {
    const double error = yawError(guide_heading, desired_heading);
    if (std::abs(error) > 0.25) {
      side_ = std::copysign(1.0, error);
      recorded_at_ = Clock::now();
    }
  }

private:
  double side_{0.0};
  Clock::time_point recorded_at_{};
};

class TurnGuide
{
  using Costmap2D = nav2_costmap_2d::Costmap2D;
  using Path = nav_msgs::msg::Path;
  using Point = geometry_msgs::msg::Point;
  using Pose = geometry_msgs::msg::PoseStamped;

public:
  void reset()
  {
    resetActive();
    heading_ = 0.0;
    side_commitment_.reset();
  }

  void resetActive()
  {
    active_ = false;
    extend_latched_ = false;
    resetExitCount();
  }

  void resetExitCount()
  {
    exit_count_ = 0;
  }

  bool isActive() const
  {
    return active_;
  }

  bool update(
    Path & path, const Costmap2D & map, const Pose & robot, const Path & plan,
    double current_vx, double current_wz, bool before_rollout)
  {
    if (before_rollout && !isActive()) {
      return false;
    }

    const auto & origin = robot.pose.position;
    const double robot_yaw = tf2::getYaw(robot.pose.orientation);
    const auto & tail = path.poses.empty() ? robot : path.poses[path.poses.size() - 1];
    const auto & end = tail.pose.position;
    const double body_end_x = std::cos(robot_yaw) * (end.x - origin.x) +
      std::sin(robot_yaw) * (end.y - origin.y);
    const double rollout_length = rolloutLength(path);
    const bool short_retreat = body_end_x < 0.05 && rollout_length < 0.50;
    const auto target_heading = targetHeading(plan, origin);
    if (before_rollout && !target_heading) {
      return false;
    }
    const double desired_heading = target_heading ? *target_heading :
      tf2::getYaw(tail.pose.orientation);
    const double desired_yaw_error = yawError(desired_heading, robot_yaw);
    const bool can_exit = active_ && !before_rollout;
    const double rollout_init_yaw_error = can_exit ?
      rolloutInitialYawError(path, origin, end, robot_yaw) : 0.0;

    double front_clearance;
    double guide_heading;
    double clearance;
    double aligned_clearance;
    {
      // Nav2 exposes the mutex through a non-const accessor. All map queries are read-only.
      const std::lock_guard<Costmap2D::mutex_t> lock(*const_cast<Costmap2D &>(map).getMutex());
      front_clearance = CostmapGeometry::corridorClearLength(
        map, origin.x, origin.y, robot_yaw, front_half_width, ray_range);
      const bool front_clear = front_clearance >= 0.80;
      // Let MPPI produce a rollout for the exit check when the corridor clears.
      if (before_rollout && front_clear) {
        return false;
      }
      const bool needs_guide = rollout_length < 0.35 || short_retreat ||
        (front_clearance < 0.70 && rollout_length < 0.50 && std::abs(current_vx) < 0.25);
      if (!active_ && !needs_guide) {
        return false;
      }

      const bool desired_blocked = turnClearance(map, origin, desired_heading) < 0.80;
      if (can_exit) {
        if (checkExit(
            front_clear, desired_blocked, desired_yaw_error, yawError(heading_, robot_yaw),
            rollout_length, short_retreat, rollout_init_yaw_error))
        {
          return false;
        }
      } else if (front_clear && !desired_blocked && std::abs(desired_yaw_error) < 0.35) {
        // Keep the normal rollout when the robot already has a clear, aligned route.
        return false;
      }

      guide_heading = selectHeading(
        map, origin, robot_yaw, desired_heading, desired_yaw_error, front_clear, desired_blocked,
        current_wz);
      clearance = turnClearance(map, origin, guide_heading);
      aligned_clearance = extensionClearance(
        map, origin, robot_yaw, guide_heading, front_clear, current_vx);
    }

    extend_latched_ = aligned_clearance >= 0.80;
    if (clearance <= min_length) {
      if (!before_rollout) {
        resetActive();
      }
      return false;
    }

    buildGuidePath(path, robot, guide_heading, front_clearance, clearance, aligned_clearance);
    if (before_rollout) {
      resetExitCount();
    }
    active_ = true;
    heading_ = guide_heading;
    side_commitment_.record(guide_heading, desired_heading);
    return true;
  }

private:
  static constexpr double ray_range = 0.85;
  static constexpr double front_half_width = 0.26;
  static constexpr double aligned_yaw_error = 0.20;
  static constexpr double min_length = 0.16;

  static double rolloutLength(const Path & path)
  {
    double length = 0.0;
    for (std::size_t i = 1; i < path.poses.size(); ++i) {
      length += distance(path.poses[i - 1].pose.position, path.poses[i].pose.position);
    }
    return length;
  }

  static std::optional<double> targetHeading(const Path & plan, const Point & origin)
  {
    constexpr double lookahead = 1.0;
    auto target = origin;
    double remaining = lookahead;
    for (const auto & point : plan.poses) {
      const auto & next = point.pose.position;
      const double segment = distance(target, next);
      if (segment >= remaining) {
        target.x += remaining / segment * (next.x - target.x);
        target.y += remaining / segment * (next.y - target.y);
        break;
      }
      remaining -= segment;
      target = next;
    }

    if (distance(origin, target) >= 1e-6) {
      return std::atan2(target.y - origin.y, target.x - origin.x);
    }
    return std::nullopt;
  }

  static double rolloutInitialYawError(
    const Path & path, const Point & origin, const Point & end, double robot_yaw)
  {
    const auto first_moving_pose = std::find_if(
      path.poses.begin(), path.poses.end(),
      [&origin](const auto & point) {return distance(origin, point.pose.position) >= 0.15;});
    const auto & initial = first_moving_pose != path.poses.end() ?
      first_moving_pose->pose.position : end;
    const double heading = std::atan2(initial.y - origin.y, initial.x - origin.x);
    return std::abs(yawError(heading, robot_yaw));
  }

  bool checkExit(
    bool front_clear, bool desired_blocked, double desired_yaw_error, double latched_yaw_error,
    double rollout_length, bool short_retreat, double rollout_init_yaw_error)
  {
    const double guide_yaw_error = std::abs(latched_yaw_error);
    const bool aligned = front_clear && !desired_blocked &&
      std::abs(desired_yaw_error) < aligned_yaw_error;
    const bool recovered_rollout = rollout_length >= 0.70 && !short_retreat &&
      front_clear && (guide_yaw_error < 0.44 || rollout_init_yaw_error < 0.44);
    const bool escaped_aligned = front_clear && guide_yaw_error < aligned_yaw_error &&
      rollout_length >= 0.35 && !short_retreat;
    exit_count_ = recovered_rollout ? exit_count_ + 1 : 0;
    if (aligned || escaped_aligned || exit_count_ >= 2) {
      resetActive();
      return true;
    }
    return false;
  }

  static double turnClearance(const Costmap2D & map, const Point & origin, double heading)
  {
    constexpr double turn_half_width = 0.22;
    constexpr int turn_lateral_intervals = 2;
    return CostmapGeometry::corridorClearLength(
      map, origin.x, origin.y, heading, turn_half_width, ray_range, turn_lateral_intervals);
  }

  double selectHeading(
    const Costmap2D & map, const Point & origin, double robot_yaw, double desired_heading,
    double desired_yaw_error, bool front_clear, bool desired_blocked, double current_wz) const
  {
    if (active_ && front_clear && !desired_blocked &&
      std::abs(yawError(heading_, robot_yaw)) < aligned_yaw_error &&
      std::abs(yawError(heading_, desired_heading)) > M_PI_2)
    {
      return desired_heading;
    }
    if (active_ && turnClearance(map, origin, heading_) >= 0.75) {
      const double latched_yaw_error = yawError(heading_, robot_yaw);
      if (!desired_blocked && desired_yaw_error * latched_yaw_error > 0.0 &&
        std::abs(desired_yaw_error) < std::abs(latched_yaw_error))
      {
        constexpr double max_heading_step = 0.15;
        return heading_ + std::clamp(
          yawError(desired_heading, heading_), -max_heading_step, max_heading_step);
      }
      return heading_;
    }

    const bool turning = std::abs(current_wz) > 0.35;
    double guide_heading = desired_heading;
    if (active_ || desired_blocked) {
      double preferred_turn = active_ ? yawError(heading_, desired_heading) :
        side_commitment_.preferredTurn();
      if (preferred_turn == 0.0 && turning) {
        preferred_turn = current_wz;
      }
      guide_heading = selectDetourHeading(map, origin, desired_heading, preferred_turn);
    }

    if (!active_ && turning && std::abs(desired_yaw_error) > 1.2 &&
      desired_yaw_error * current_wz < 0.0)
    {
      const double continuing_heading = robot_yaw + std::copysign(0.8, current_wz);
      if (turnClearance(map, origin, continuing_heading) >= ray_range) {
        return continuing_heading;
      }
    }
    return guide_heading;
  }

  static double selectDetourHeading(
    const Costmap2D & map, const Point & origin, double desired_heading, double preferred_turn)
  {
    constexpr double offsets[] = {
      M_PI / 6.0, M_PI / 4.0, M_PI / 3.0, 5.0 * M_PI / 12.0, M_PI / 2.0
    };
    double guide_heading = desired_heading;
    double best_clearance = 0.35;
    const bool prefer_left = preferred_turn >= 0.0;
    for (const double offset : offsets) {
      const double left = desired_heading + offset;
      const double right = desired_heading - offset;
      const double headings[] = {prefer_left ? left : right, prefer_left ? right : left};
      for (std::size_t i = 0; i < 2; ++i) {
        const bool opposite_side = i == 1 && preferred_turn != 0.0;
        if (opposite_side && best_clearance >= SideCommitment::keep_clearance) {
          continue;
        }
        const double clearance = turnClearance(map, origin, headings[i]);
        const double margin = opposite_side ? SideCommitment::flip_margin : 0.0;
        if (clearance > best_clearance + margin) {
          guide_heading = headings[i];
          best_clearance = clearance;
        }
      }
      if (best_clearance >= ray_range) {
        break;
      }
    }
    return guide_heading;
  }

  double extensionClearance(
    const Costmap2D & map, const Point & origin, double robot_yaw,
    double guide_heading, bool front_clear, double current_vx) const
  {
    const bool aligned_with_guide = active_ && front_clear &&
      std::abs(yawError(guide_heading, robot_yaw)) < aligned_yaw_error;
    const bool can_extend = aligned_with_guide && (extend_latched_ || std::abs(current_vx) < 0.35);
    if (!can_extend) {
      return 0.0;
    }
    return CostmapGeometry::corridorClearLength(
      map, origin.x, origin.y, guide_heading, front_half_width, 1.20);
  }

  void buildGuidePath(
    Path & path, const Pose & robot, double guide_heading, double front_clearance,
    double clearance, double aligned_clearance) const
  {
    constexpr double max_length = 0.24;
    constexpr std::size_t guide_points = 4;
    double length = front_clearance < 0.75 ? min_length :
      std::clamp(clearance - 0.001, min_length, max_length);
    std::size_t point_count = guide_points;
    if (extend_latched_) {
      length = std::clamp(aligned_clearance - 0.15, max_length, 0.75);
      const auto intervals = static_cast<std::size_t>(std::lround(length / 0.08));
      point_count = std::max(guide_points, intervals + 1);
    }

    const auto & origin = robot.pose.position;
    const double dx = std::cos(guide_heading);
    const double dy = std::sin(guide_heading);
    tf2::Quaternion heading;
    heading.setRPY(0, 0, guide_heading);
    auto sample = robot;
    sample.pose.orientation = tf2::toMsg(heading);
    path.header = robot.header;
    path.poses.clear();
    for (std::size_t i = 0; i < point_count; ++i) {
      const double arc = length * i / (point_count - 1);
      sample.pose.position.x = origin.x + arc * dx;
      sample.pose.position.y = origin.y + arc * dy;
      path.poses.push_back(sample);
    }
  }

  bool active_{false};
  bool extend_latched_{false};
  double heading_{0.0};
  int exit_count_{0};
  SideCommitment side_commitment_;
};

}  // namespace gmppi_local_planner::adapter
