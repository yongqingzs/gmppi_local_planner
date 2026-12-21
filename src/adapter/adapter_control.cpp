// Copyright 2026 mppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "adapter_node.hpp"
#include "mppi_local_planner/terrain_local_costmap_layer.hpp"
#include "nav2_costmap_2d/cost_values.hpp"

namespace mppi_local_planner::adapter
{

namespace
{
constexpr auto body_frame = "horizon";
constexpr double no_final_yaw_path_marker = 98.0;  // pathFollower position-only marker
constexpr double turn_guide_ray_range = 0.85;

bool isHardObstacle(unsigned char cost)
{
  return cost == nav2_costmap_2d::LETHAL_OBSTACLE ||
         cost == nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
}
}  // namespace

void AdapterNode::tick()
{
  const auto time = Clock::now();
  if (!path_output_) {
    pollGait(time);
  }
  completeHandoffs(time);
  if (abort_pending_) {
    abortNavigation();
  }
  if (blockedByInputGuard(time)) {
    suspend("event_or_input_guard");
    return;
  }

  Pose pose;
  pose.header.stamp = odom_->header.stamp;
  pose.header.frame_id = frame_;
  pose.pose = odom_->pose.pose;

  auto * map = costmap_->getCostmap();
  costmap_->syncAndPublish();

  bool clear_preview;
  {
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
    projected_stamp_ = terrain_layer_->projectedStamp();
    if (!costmap_->isCurrent() || projected_stamp_ <= reset_stamp_ ||
      !freshStamp(projected_stamp_, terrain_timeout_))
    {
      lock.unlock();
      suspend("terrain_costmap_stale");
      return;
    }
    clear_preview = terrain_layer_->isObservationClear();
  }
  geometry_msgs::msg::PolygonStamped footprint;
  footprint.header = pose.header;
  nav2_costmap_2d::transformFootprint(
    pose.pose.position.x, pose.pose.position.y, tf2::getYaw(pose.pose.orientation),
    costmap_->getRobotFootprint(), footprint);
  footprint_->publish(footprint);

  Path plan;
  if (!transformPlan(pose, plan)) {
    suspend("plan_transform");
    return;
  }
  trimPlan(pose, plan);
  Pose goal = plan.poses.back();
  const auto & policy = follower_policy_ ? follower_policy_ : planner_policy_;
  const bool has_terminal_pose = policy && !policy->terminal_pose.header.frame_id.empty();
  if (has_terminal_pose) {
    goal = policy->terminal_pose;
    goal.header.stamp = pose.header.stamp;
    if (!transformPose(goal, frame_)) {
      suspend("terminal_pose_transform");
      return;
    }
  }
  const double goal_distance = distance(pose.pose.position, goal.pose.position);
  const double vertical_distance = std::abs(goal.pose.position.z - pose.pose.position.z);
  const double max_vertical_distance =
    get_parameter("FollowPath.max_vertical_distance").as_double();
  goal_checker_.max_vertical_distance = max_vertical_distance;
  const bool within_vertical_distance = vertical_distance <= max_vertical_distance;
  Pose follower_goal = goal;
  if (path_output_) {
    if (!within_vertical_distance) {
      const auto same_level = std::find_if(
        plan.poses.rbegin(), plan.poses.rend(), [&](const Pose & point) {
          return std::abs(point.pose.position.z - pose.pose.position.z) <= max_vertical_distance;
        });
      follower_goal = same_level != plan.poses.rend() ? *same_level : plan.poses.back();
    }
    follower_goal.header.frame_id = odom_->header.frame_id;
  }
  if (has_terminal_pose) {
    if (distance(goal.pose.position, plan.poses.back().pose.position) <= 0.05) {
      plan.poses.back() = goal;
    } else {
      plan.poses.push_back(goal);
    }
  }
  const double final_approach_distance = path_output_ ?
    std::max(final_enter_, goal_checker_.xy) : final_enter_;
  const bool final_approach = within_vertical_distance && goal_distance <= final_approach_distance;
  publishGoal(follower_goal, final_approach);
  if (goal_checker_.isGoalReached(pose.pose, goal.pose, odom_->twist.twist)) {
    finishMotion();
    return;
  }
  if (!path_output_ && gaitHold(goal_distance)) {
    suspend("gait_hold");
    return;
  }

  const auto route = observeRoute(pose, plan);
  if (policy_ == "stop") {
    if (!route.obstacles.empty()) {
      if (stop_since_ == Clock::time_point{}) {
        stop_since_ = time;
      }
      clear_since_ = {};
    } else if (stop_since_ != Clock::time_point{} && clear_since_ == Clock::time_point{}) {
      clear_since_ = time;
    }
    if (stop_since_ != Clock::time_point{}) {
      if (clear_since_ != Clock::time_point{} && elapsed(time, clear_since_) >= stop_clear_time_) {
        stop_since_ = clear_since_ = {};
      } else {
        suspend("obstacle_stop");
        if (elapsed(time, stop_since_) >= stop_abort_timeout_) {
          finishMotion();
          abortNavigation();
        }
        return;
      }
    }
  } else if (snapshots_) {
    trackObstacle(route, route.obstacles.empty() ? "cleared" : "started");
  }

  if (event_ && route.deviation > event_->deviation_distance) {
    if (deviation_since_ == Clock::time_point{}) {
      deviation_since_ = time;
    }
    if (elapsed(time, deviation_since_) >= event_->deviation_time) {
      recovery_start_ = pose.pose.position;
      waitForReplan("deviation");
      suspend("path_deviation");
      return;
    }
  } else {
    deviation_since_ = {};
  }

  if (path_output_ && !suspended_ && !force_replan_tick_ &&
    last_planned_odom_stamp_ns_ == stampNs(pose.header.stamp))
  {
    monitorMotion(pose, route, true, time);
    if (state_ != RUNNING || (event_ && event_->waiting)) {
      suspend("motion_monitor");
    }
    return;
  }

  if (goal_checker_.position_only && within_vertical_distance && goal_distance <= final_enter_) {
    plan.poses.back().pose.orientation = pose.pose.orientation;
  }
  runControl(pose, plan, goal, route, time, goal_distance, final_approach, clear_preview);
}

void AdapterNode::runControl(
  const Pose & pose, const Path & plan, const Pose & goal, const RouteObservation & route,
  Clock::time_point time, double goal_distance, bool final_approach, bool clear_preview)
{
  if (final_approach) {
    turn_guide_active_ = false;
    turn_guide_extend_latched_ = false;
    turn_guide_exit_count_ = 0;
    last_clamped_length_ = std::numeric_limits<double>::infinity();
  }
  controller_.setPlan(plan);
  suspended_ = false;
  Twist twist;
  Path optimal;
  Path world_path;
  bool turn_guide = false;
  try {
    turn_guide = path_output_ && !final_approach && replaceWithTurnGuide(optimal, pose, plan, true);
    if (!turn_guide) {
      twist = controller_.computeVelocityCommands(pose, odom_->twist.twist, &goal_checker_).twist;
      if (!path_output_ && !validTwist(twist)) {
        throw std::runtime_error("nonfinite MPPI command");
      }
      const auto & rollout = controller_.getLastOptimalTrajectory();
      if (path_output_ && rollout.shape()[0] == 0) {
        throw std::runtime_error("empty MPPI trajectory");
      }
      optimal.header = pose.header;
      optimal.poses.reserve(rollout.shape()[0] + 1);
      optimal.poses.push_back(pose);
      for (std::size_t i = 0; i < rollout.shape()[0]; ++i) {
        auto point = pose;
        point.pose.position.x = rollout(i, 0);
        point.pose.position.y = rollout(i, 1);
        tf2::Quaternion heading;
        heading.setRPY(0, 0, rollout(i, 2));
        point.pose.orientation = tf2::toMsg(heading);
        if (!validPose(point.pose)) {
          throw std::runtime_error("nonfinite MPPI trajectory");
        }
        optimal.poses.push_back(point);
      }
      turn_guide = path_output_ && !final_approach && replaceWithTurnGuide(optimal, pose, plan);
    }
    if (path_output_) {
      if (!turn_guide) {
        prepareFollowerPath(optimal, pose, goal, odom_->twist.twist.linear.x, final_approach);
      }
      world_path = optimal;
      transformRolloutToBody(optimal, pose, goal, turn_guide);
    }
  } catch (const std::exception & error) {
    turn_guide_exit_count_ = 0;
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
    if (path_output_ && !final_approach) {
      optimal.header = pose.header;
      optimal.poses = {pose};
      turn_guide = replaceWithTurnGuide(optimal, pose, plan);
    }
    if (!turn_guide) {
      const bool used_fallback = path_output_ && !final_approach &&
        publishFallbackPath(pose, goal, time);
      monitorMotion(pose, route, false, time);
      if (!used_fallback) {
        stop();
      }
      return;
    }
    world_path = optimal;
    transformRolloutToBody(optimal, pose, goal, true);
  }
  if (turn_guide) {
    last_clamped_length_ = std::numeric_limits<double>::infinity();
  }
  monitorMotion(pose, route, true, time);
  if (state_ != RUNNING || (event_ && event_->waiting)) {
    suspend("motion_monitor");
    return;
  }
  fallback_since_.reset();
  publishLocalPath(optimal, clear_preview);
  if (path_output_) {
    last_valid_world_path_ = std::move(world_path);
    last_valid_was_turn_guide_ = turn_guide;
    last_planned_odom_stamp_ns_ = stampNs(pose.header.stamp);
    force_replan_tick_ = false;
  }
  if (cmd_) {
    publishCommand(twist, goal_distance);
  }
}

void AdapterNode::publishLocalPath(Path & path, bool clear_preview)
{
  auto stamp = now();
  if (path_output_) {
    // The follower uses the first pose stamp as the preview token.
    last_path_stamp_ = std::max(stamp.nanoseconds(), last_path_stamp_ + 1);
    stamp = rclcpp::Time(last_path_stamp_, stamp.get_clock_type());
  }
  path.header.stamp = path_output_ ? odom_->header.stamp :
    static_cast<builtin_interfaces::msg::Time>(stamp);
  for (auto & point : path.poses) {
    point.header.frame_id = path.header.frame_id;
    point.header.stamp = stamp;
  }
  if (turn_preview_) {
    turn_preview_->publish(path.poses.front().header);
  }
  if (clear_preview_ && policy_ != "stop" && clear_preview) {
    clear_preview_->publish(path.poses.front().header);
  }
  local_path_->publish(path);
}

bool AdapterNode::replaceWithTurnGuide(
  Path & path, const Pose & robot, const Path & plan, bool before_rollout)
{
  if (before_rollout && !turn_guide_active_) {
    return false;
  }
  const auto & origin = robot.pose.position;
  const double robot_yaw = tf2::getYaw(robot.pose.orientation);
  const auto & tail = path.poses.empty() ? robot : path.poses[path.poses.size() - 1];
  const auto & end = tail.pose.position;
  const double body_end_x = std::cos(robot_yaw) * (end.x - origin.x) +
    std::sin(robot_yaw) * (end.y - origin.y);
  double rollout_length = 0.0;
  for (std::size_t i = 1; i < path.poses.size(); ++i) {
    rollout_length += distance(path.poses[i - 1].pose.position, path.poses[i].pose.position);
  }
  const bool short_retreat = body_end_x < 0.05 && rollout_length < 0.50;
  auto * map = costmap_->getCostmap();
  std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
  const auto rayClearLength = [map](
    double start_x, double start_y, double dx, double dy, double max_range) {
      unsigned int mx, my;
      if (!map->worldToMap(start_x, start_y, mx, my)) {
        return 0.0;
      }
      int x = static_cast<int>(mx);
      int y = static_cast<int>(my);
      const double resolution = map->getResolution();
      const auto cell_exit = [resolution](int cell, double grid_origin, double start, double dir) {
          if (std::abs(dir) < 1e-12) {
            return std::numeric_limits<double>::infinity();
          }
          const double edge = grid_origin + (cell + (dir > 0.0)) * resolution;
          return (edge - start) / dir;
        };
      // Visit each cell along the ray, including short crossings near grid corners.
      double entry = 0.0;
      while (entry < max_range) {
        if (x < 0 || y < 0 || static_cast<unsigned int>(x) >= map->getSizeInCellsX() ||
          static_cast<unsigned int>(y) >= map->getSizeInCellsY() ||
          isHardObstacle(map->getCost(x, y)))
        {
          return std::max(0.0, entry);
        }
        const double exit_x = cell_exit(x, map->getOriginX(), start_x, dx);
        const double exit_y = cell_exit(y, map->getOriginY(), start_y, dy);
        entry = std::min(exit_x, exit_y);
        if (exit_x <= exit_y) {
          x += dx > 0.0 ? 1 : -1;
        }
        if (exit_y <= exit_x) {
          y += dy > 0.0 ? 1 : -1;
        }
      }
      return max_range;
    };

  constexpr double front_offsets[] = {-0.26, -0.13, 0.0, 0.13, 0.26};
  constexpr double turn_offsets[] = {-0.22, 0.0, 0.22};
  const auto corridorClearLength = [&](
    double heading, const auto & offsets, double max_range = turn_guide_ray_range) {
      const double dx = std::cos(heading);
      const double dy = std::sin(heading);
      double clearance = max_range;
      const auto cast = [&](double lateral) {
          clearance = rayClearLength(
            origin.x - lateral * dy, origin.y + lateral * dx, dx, dy, clearance);
        };
      cast(offsets[0]);
      for (std::size_t i = 1; i < std::size(offsets); ++i) {
        // Fill gaps between the fixed offsets so a single occupied cell can be detected.
        const double width = offsets[i] - offsets[i - 1];
        const int steps = std::ceil(width / map->getResolution());
        for (int step = 1; step <= steps; ++step) {
          cast(offsets[i - 1] + width * step / steps);
        }
      }
      return clearance;
    };
  const double front_clearance = corridorClearLength(robot_yaw, front_offsets);
  const bool front_clear = front_clearance >= 0.80;
  // A clear corridor can allow an active guide to exit based on the MPPI rollout.
  if (before_rollout && front_clear) {
    return false;
  }
  const double current_vx = odom_ ? odom_->twist.twist.linear.x : 0.0;
  const bool needs_guide = rollout_length < 0.35 || short_retreat ||
    (front_clearance < 0.70 && rollout_length < 0.50 && std::abs(current_vx) < 0.25);
  if (!turn_guide_active_ && !needs_guide) {
    return false;
  }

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

  const bool has_target_heading = distance(origin, target) >= 1e-6;
  if (before_rollout && !has_target_heading) {
    return false;
  }
  const double desired_heading = has_target_heading ?
    std::atan2(target.y - origin.y, target.x - origin.x) :
    tf2::getYaw(tail.pose.orientation);
  constexpr double aligned_yaw_error = 0.20;
  const double desired_yaw_error = yawError(desired_heading, robot_yaw);
  const bool desired_blocked = corridorClearLength(desired_heading, turn_offsets) < 0.80;
  const double latched_yaw_error = yawError(turn_guide_heading_, robot_yaw);
  if (turn_guide_active_ && !before_rollout) {
    const auto first_moving_pose = std::find_if(
      path.poses.begin(), path.poses.end(),
      [&origin](const auto & point) {return distance(origin, point.pose.position) >= 0.15;});
    const auto & initial = first_moving_pose != path.poses.end() ?
      first_moving_pose->pose.position : end;
    const double rollout_init_heading = std::atan2(initial.y - origin.y, initial.x - origin.x);
    const double rollout_init_yaw_err = std::abs(yawError(rollout_init_heading, robot_yaw));
    const double guide_yaw_err = std::abs(latched_yaw_error);
    const bool aligned = front_clear && !desired_blocked &&
      std::abs(desired_yaw_error) < aligned_yaw_error;
    const bool recovered_rollout = rollout_length >= 0.70 && !short_retreat &&
      front_clear && (guide_yaw_err < 0.44 || rollout_init_yaw_err < 0.44);
    const bool escaped_aligned = front_clear && guide_yaw_err < aligned_yaw_error &&
      rollout_length >= 0.35 && !short_retreat;
    turn_guide_exit_count_ = recovered_rollout ? turn_guide_exit_count_ + 1 : 0;
    if (aligned || escaped_aligned || turn_guide_exit_count_ >= 2) {
      turn_guide_active_ = false;
      turn_guide_extend_latched_ = false;
      turn_guide_exit_count_ = 0;
      return false;
    }
  } else if (front_clear && !desired_blocked && std::abs(desired_yaw_error) < 0.35) {
    // Keep the normal rollout when the robot already has a clear, aligned route.
    return false;
  }

  const double wz = odom_ ? odom_->twist.twist.angular.z : 0.0;
  const bool turning = std::abs(wz) > 0.35;
  const bool retain_heading = turn_guide_active_ &&
    corridorClearLength(turn_guide_heading_, turn_offsets) >= 0.75;
  double guide_heading = desired_heading;
  if (retain_heading) {
    guide_heading = turn_guide_heading_;
    if (!desired_blocked && desired_yaw_error * latched_yaw_error > 0.0 &&
      std::abs(desired_yaw_error) < std::abs(latched_yaw_error))
    {
      constexpr double max_heading_step = 0.15;
      guide_heading += std::clamp(
        yawError(desired_heading, guide_heading), -max_heading_step, max_heading_step);
    }
  } else if (turn_guide_active_ || desired_blocked) {
    const auto time = Clock::now();
    double preferred_turn = 0.0;
    if (turn_guide_active_) {
      preferred_turn = yawError(turn_guide_heading_, desired_heading);
    } else if (last_turn_guide_side_ != 0.0 && elapsed(time, last_turn_guide_time_) <= 8.0) {
      preferred_turn = last_turn_guide_side_;
    }
    if (preferred_turn == 0.0 && turning) {
      preferred_turn = wz;
    }
    constexpr double offsets[] = {
      M_PI / 6.0, M_PI / 4.0, M_PI / 3.0, 5.0 * M_PI / 12.0, M_PI / 2.0
    };
    double best_clearance = 0.35;
    for (const double offset : offsets) {
      const double left = desired_heading + offset;
      const double right = desired_heading - offset;
      const bool prefer_left = preferred_turn >= 0.0;
      const double headings[] = {prefer_left ? left : right, prefer_left ? right : left};
      for (std::size_t i = 0; i < 2; ++i) {
        const bool opposite_side = i == 1 && preferred_turn != 0.0;
        if (opposite_side && best_clearance >= 0.75) {
          continue;
        }
        const double clearance = corridorClearLength(headings[i], turn_offsets);
        const double margin = opposite_side ? 0.35 : 0.0;
        if (clearance > best_clearance + margin) {
          guide_heading = headings[i];
          best_clearance = clearance;
        }
      }
      if (best_clearance >= turn_guide_ray_range) {
        break;
      }
    }
  }

  if (!turn_guide_active_ && turning && std::abs(desired_yaw_error) > 1.2 &&
    desired_yaw_error * wz < 0.0)
  {
    const double continuing_heading = robot_yaw + std::copysign(0.8, wz);
    if (corridorClearLength(continuing_heading, turn_offsets) >= turn_guide_ray_range) {
      guide_heading = continuing_heading;
    }
  }

  constexpr double min_length = 0.16;
  constexpr double max_length = 0.24;
  constexpr std::size_t guide_points = 4;
  const double dx = std::cos(guide_heading);
  const double dy = std::sin(guide_heading);
  const double clearance = corridorClearLength(guide_heading, turn_offsets);
  const bool aligned_with_guide = turn_guide_active_ && front_clear &&
    std::abs(yawError(guide_heading, robot_yaw)) < aligned_yaw_error;
  const bool can_extend = aligned_with_guide &&
    (turn_guide_extend_latched_ || std::abs(current_vx) < 0.35);
  const double aligned_clearance = can_extend ?
    corridorClearLength(guide_heading, front_offsets, 1.20) : 0.0;
  turn_guide_extend_latched_ = aligned_clearance >= 0.80;
  lock.unlock();
  if (clearance <= min_length) {
    if (!before_rollout) {
      turn_guide_active_ = false;
      turn_guide_extend_latched_ = false;
      turn_guide_exit_count_ = 0;
    }
    return false;
  }
  double length = front_clearance < 0.75 ? min_length :
    std::clamp(clearance - 0.001, min_length, max_length);
  std::size_t point_count = guide_points;
  if (turn_guide_extend_latched_) {
    length = std::clamp(aligned_clearance - 0.15, max_length, 0.75);
    point_count = std::max(guide_points, static_cast<std::size_t>(std::lround(length / 0.08)) + 1);
  }

  tf2::Quaternion heading;
  heading.setRPY(0, 0, guide_heading);
  auto sample = robot;
  sample.pose.orientation = tf2::toMsg(heading);
  path.header = robot.header;
  if (before_rollout) {
    turn_guide_exit_count_ = 0;
  }
  path.poses.clear();
  for (std::size_t i = 0; i < point_count; ++i) {
    const double arc = length * i / (point_count - 1);
    sample.pose.position.x = origin.x + arc * dx;
    sample.pose.position.y = origin.y + arc * dy;
    path.poses.push_back(sample);
  }
  turn_guide_active_ = true;
  turn_guide_heading_ = guide_heading;
  const double detour_yaw_error = yawError(guide_heading, desired_heading);
  if (std::abs(detour_yaw_error) > 0.25) {
    last_turn_guide_side_ = std::copysign(1.0, detour_yaw_error);
    last_turn_guide_time_ = Clock::now();
  }
  return true;
}

void AdapterNode::prepareFollowerPath(
  Path & path, const Pose & robot, const Pose & goal, double current_vx, bool final_approach)
{
  if (path.poses.empty()) {
    return;
  }

  constexpr double collision_step = 0.05;
  constexpr double sample_spacing = 0.08;
  const auto interpolate = [](const auto & start, const auto & end, double fraction) {
      auto point = start;
      point.x += fraction * (end.x - start.x);
      point.y += fraction * (end.y - start.y);
      point.z += fraction * (end.z - start.z);
      return point;
    };
  auto * map = costmap_->getCostmap();
  std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
  const auto is_clear = [map](const auto & point) {
      unsigned int x, y;
      return map->worldToMap(point.x, point.y, x, y) &&
             map->getCost(x, y) < nav2_costmap_2d::LETHAL_OBSTACLE;
    };
  double max_length = std::numeric_limits<double>::infinity();
  if (!final_approach && current_vx > 0.35) {
    const auto & origin = robot.pose.position;
    const double yaw = tf2::getYaw(robot.pose.orientation);
    const double cosine = std::cos(yaw);
    const double sine = std::sin(yaw);
    const double braking_distance = current_vx * current_vx / (2.0 * 1.2) + 0.25 * current_vx;
    constexpr double corridor_start = 0.50;
    constexpr int corridor_steps = 64;  // 0.05 m steps through 3.70 m
    constexpr double offsets[] = {-0.30, -0.15, 0.0, 0.15, 0.30};
    for (int i = 0; i <= corridor_steps; ++i) {
      const double forward = corridor_start + i * collision_step;
      const auto blocked = [&](double lateral) {
          unsigned int x, y;
          return map->worldToMap(
            origin.x + forward * cosine - lateral * sine,
            origin.y + forward * sine + lateral * cosine, x, y) &&
                 isHardObstacle(map->getCost(x, y));
        };
      if (std::any_of(std::begin(offsets), std::end(offsets), blocked)) {
        const double clear_distance = std::max(0.0, forward - corridor_start);
        if (clear_distance < braking_distance + 0.45) {
          max_length = std::max(0.35, clear_distance + 0.10);
        }
        break;
      }
    }
  }
  if (final_approach) {
    last_clamped_length_ = std::numeric_limits<double>::infinity();
  } else if (std::isfinite(last_clamped_length_) && max_length > last_clamped_length_) {
    constexpr double max_length_growth_per_tick = 0.45;
    max_length = std::min(max_length, last_clamped_length_ + max_length_growth_per_tick);
  }
  const auto & tail = path.poses.back().pose.position;
  const auto & target = goal.pose.position;
  const double gap = distance(tail, target);
  if (final_approach && gap > collision_step) {
    const auto steps = static_cast<std::size_t>(std::ceil(gap / collision_step));
    std::size_t i = 0;
    for (; i < steps; ++i) {
      if (!is_clear(interpolate(tail, target, static_cast<double>(i) / steps))) {
        break;
      }
    }
    if (i == steps && is_clear(target)) {
      path.poses.push_back(goal);
    }
  }

  const auto cumulativeLengths = [](auto first, auto last) {
      std::vector<double> lengths(std::distance(first, last), 0.0);
      for (std::size_t i = 1; i < lengths.size(); ++i) {
        lengths[i] = lengths[i - 1] +
          distance(first[i - 1].pose.position, first[i].pose.position);
      }
      return lengths;
    };
  const auto arc_lengths = cumulativeLengths(path.poses.begin(), path.poses.end());
  const double length = arc_lengths.at(arc_lengths.size() - 1);
  if (length == 0.0) {
    last_clamped_length_ = std::numeric_limits<double>::infinity();
    return;
  }

  const auto segments = std::max<std::size_t>(1, std::lround(length / sample_spacing));
  std::vector<Pose> resampled;
  resampled.reserve(segments + 1);
  resampled.push_back(path.poses.front());
  std::size_t end = 1;
  for (std::size_t i = 1; i < segments; ++i) {
    const double arc = length * i / segments;
    while (arc_lengths[end] < arc) {
      ++end;
    }
    const double fraction = (arc - arc_lengths[end - 1]) /
      (arc_lengths[end] - arc_lengths[end - 1]);
    auto sample = path.poses[end - 1];
    sample.pose.position = interpolate(sample.pose.position, path.poses[end].pose.position,
        fraction);
    resampled.push_back(sample);
  }
  resampled.push_back(path.poses.back());

  auto smoothed = resampled;
  for (int pass = 0; pass < 4; ++pass) {
    for (std::size_t i = 1; i + 1 < resampled.size(); ++i) {
      const auto midpoint = interpolate(
        resampled[i - 1].pose.position, resampled[i + 1].pose.position, 0.5);
      const auto point = interpolate(resampled[i].pose.position, midpoint, 0.25);
      smoothed[i].pose.position = is_clear(point) ? point : resampled[i].pose.position;
    }
    resampled.swap(smoothed);
  }
  resampled.front().pose.position = robot.pose.position;
  auto resampled_lengths = cumulativeLengths(resampled.begin(), resampled.end());
  const double raw_length = resampled_lengths.at(resampled_lengths.size() - 1);
  if (std::isfinite(max_length) && max_length < raw_length) {
    const auto cutoff = std::lower_bound(
      resampled_lengths.begin(), resampled_lengths.end(), max_length);
    const auto i = static_cast<std::size_t>(cutoff - resampled_lengths.begin());
    const double fraction = (max_length - resampled_lengths[i - 1]) /
      (resampled_lengths[i] - resampled_lengths[i - 1]);
    auto & end_point = resampled[i].pose.position;
    end_point = interpolate(resampled[i - 1].pose.position, end_point, fraction);
    resampled.resize(i + 1);
    resampled_lengths.resize(i + 1);
    resampled_lengths.at(resampled_lengths.size() - 1) = max_length;
    last_clamped_length_ = max_length;
  } else {
    last_clamped_length_ = std::numeric_limits<double>::infinity();
  }

  const auto & previous = last_valid_world_path_.poses;
  if (!final_approach && !last_valid_was_turn_guide_ && previous.size() >= 4 &&
    resampled.size() >= 4)
  {
    const auto & origin = robot.pose.position;
    const auto closest = std::min_element(
      previous.begin(), previous.end(), [&](const Pose & a, const Pose & b) {
        return distance(a.pose.position, origin) < distance(b.pose.position, origin);
      });
    const auto previous_lengths = cumulativeLengths(closest, previous.end());
    const double previous_length = previous_lengths.at(previous_lengths.size() - 1);
    const double resampled_length = resampled_lengths.at(resampled_lengths.size() - 1);
    if (previous_length >= 0.55 * resampled_length) {
      constexpr double max_deviation = 0.40;
      std::vector<geometry_msgs::msg::Point> prior(resampled.size());
      double arc = 0.0;
      double max_dev = 0.0;
      std::size_t next = 1;
      for (std::size_t i = 1; i < resampled.size(); ++i) {
        const auto & current = resampled[i].pose.position;
        arc += distance(resampled[i - 1].pose.position, current);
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
      const bool continuous = max_dev < max_deviation;
      if (continuous) {
        const double fraction = std::clamp((max_dev - 0.10) / (0.22 - 0.10), 0.0, 1.0);
        const double alpha = 0.45 + fraction * (0.75 - 0.45);
        for (std::size_t i = 1; i < resampled.size(); ++i) {
          auto & current = resampled[i].pose.position;
          const auto point = interpolate(prior[i], current, alpha);
          if (is_clear(point)) {
            current = point;
          }
        }
      }
    }
  }
  lock.unlock();

  for (std::size_t i = 0; i < resampled.size(); ++i) {
    const std::size_t start = std::min(i, resampled.size() - 2);
    const auto & from = resampled[start].pose.position;
    const auto & to = resampled[start + 1].pose.position;
    if (from.x != to.x || from.y != to.y) {
      tf2::Quaternion heading;
      heading.setRPY(0, 0, std::atan2(to.y - from.y, to.x - from.x));
      resampled[i].pose.orientation = tf2::toMsg(heading);
    }
  }
  path.poses = std::move(resampled);
}

bool AdapterNode::publishFallbackPath(
  const Pose & robot, const Pose & goal, Clock::time_point time)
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

  const auto & origin = robot.pose.position;
  const auto closest = std::min_element(poses.begin(), poses.end(), [&](const Pose & a,
      const Pose & b) {
        return distance(a.pose.position, origin) < distance(b.pose.position, origin);
    });
  Path prefix;
  prefix.header = last_valid_world_path_.header;
  double length = 0.0;
  {
    auto * map = costmap_->getCostmap();
    std::lock_guard<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
    const auto & footprint = costmap_->getRobotFootprint();
    const auto is_clear = [map](double wx, double wy) {
        unsigned int x, y;
        return map->worldToMap(wx, wy, x, y) && !isHardObstacle(map->getCost(x, y));
      };
    prefix.poses.push_back(*closest);
    for (auto point = std::next(closest); point != poses.end(); ++point) {
      const auto & position = point->pose.position;
      const double segment = distance((point - 1)->pose.position, position);
      if (length + segment > 0.80 || !is_clear(position.x, position.y)) {
        break;
      }
      const double yaw = tf2::getYaw(point->pose.orientation);
      const double cosine = std::cos(yaw);
      const double sine = std::sin(yaw);
      if (std::any_of(footprint.begin(), footprint.end(), [&](const auto & corner) {
          return !is_clear(
            position.x + corner.x * cosine - corner.y * sine,
            position.y + corner.x * sine + corner.y * cosine);
        }))
      {
        break;
      }
      length += segment;
      prefix.poses.push_back(*point);
    }
  }
  if (prefix.poses.size() < 2 || length < 0.16) {
    return false;
  }
  transformRolloutToBody(prefix, robot, goal, false);
  publishLocalPath(prefix, false);
  return true;
}

void AdapterNode::transformRolloutToBody(
  Path & path, const Pose & robot, const Pose & goal, bool turn_guide)
{
  const double yaw = tf2::getYaw(robot.pose.orientation);
  const double cos_yaw = std::cos(yaw);
  const double sin_yaw = std::sin(yaw);
  const bool align_to_goal = !turn_guide && !goal_checker_.position_only &&
    std::abs(robot.pose.position.z - goal.pose.position.z) <= goal_checker_.max_vertical_distance &&
    distance(robot.pose.position, goal.pose.position) <= 0.5;
  const double goal_yaw = tf2::getYaw(goal.pose.orientation);
  path.header.frame_id = body_frame;
  for (auto & point : path.poses) {
    auto & position = point.pose.position;
    const double dx = position.x - robot.pose.position.x;
    const double dy = position.y - robot.pose.position.y;
    position.x = cos_yaw * dx + sin_yaw * dy;
    position.y = -sin_yaw * dx + cos_yaw * dy;
    position.z = 0.0;
    const double heading = align_to_goal ? goal_yaw : tf2::getYaw(point.pose.orientation);
    tf2::Quaternion orientation;
    orientation.setRPY(0, 0, yawError(heading, yaw));
    point.pose.orientation = tf2::toMsg(orientation);
    if (!validPose(point.pose)) {
      throw std::runtime_error("nonfinite body-frame MPPI trajectory");
    }
  }
  if (!turn_guide && goal_checker_.position_only) {
    path.poses.front().pose.orientation.w = no_final_yaw_path_marker;
  }
}

void AdapterNode::publishCommand(Twist twist, double goal_distance)
{
  if (has_smoothed_cmd_) {
    const double previous_weight = 1.0 - cmd_smoothing_alpha_;
    twist.linear.x = cmd_smoothing_alpha_ * twist.linear.x +
      previous_weight * smoothed_cmd_.linear.x;
    twist.linear.y = cmd_smoothing_alpha_ * twist.linear.y +
      previous_weight * smoothed_cmd_.linear.y;
    twist.angular.z = cmd_smoothing_alpha_ * twist.angular.z +
      previous_weight * smoothed_cmd_.angular.z;
  }
  smoothed_cmd_ = twist;
  has_smoothed_cmd_ = true;
  const double speed = std::hypot(twist.linear.x, twist.linear.y);
  const double cap = speedCap();
  if (speed > cap) {
    twist.linear.x *= cap / speed;
    twist.linear.y *= cap / speed;
  }
  if (std::abs(twist.linear.x) < deadzone_x_) {
    twist.linear.x = 0.0;
  }
  if (std::abs(twist.linear.y) < deadzone_y_) {
    twist.linear.y = 0.0;
  }
  if (cmd_min_effective_speed_ > 0.0 && cmd_min_effective_speed_ <= cap &&
    goal_distance > goal_checker_.xy && std::abs(twist.angular.z) < 0.25 &&
    std::abs(twist.linear.x) >= deadzone_x_)
  {
    const double v_norm = std::hypot(twist.linear.x, twist.linear.y);
    if (v_norm > 1e-4 && v_norm < cmd_min_effective_speed_) {
      const double scale = cmd_min_effective_speed_ / v_norm;
      twist.linear.x *= scale;
      twist.linear.y *= scale;
    }
  }
  cmd_->publish(twist);
}

void AdapterNode::stop()
{
  turn_guide_active_ = false;
  turn_guide_extend_latched_ = false;
  turn_guide_exit_count_ = 0;
  last_turn_guide_side_ = 0.0;
  last_turn_guide_time_ = {};
  last_valid_world_path_ = Path{};
  last_valid_was_turn_guide_ = false;
  last_clamped_length_ = std::numeric_limits<double>::infinity();
  fallback_since_.reset();
  last_planned_odom_stamp_ns_.reset();
  force_replan_tick_ = true;
  if (cmd_) {
    has_smoothed_cmd_ = false;
    cmd_->publish(Twist{});
  }
  Path path;
  path.header.frame_id = path_output_ ? body_frame : frame_;
  path.header.stamp = now();
  local_path_->publish(path);
}

void AdapterNode::suspend(const char * reason)
{
  if (!suspended_) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 1000,
      "Suspending MPPI controller (%s)", reason ? reason : "unspecified");
    controller_.reset();
    suspended_ = true;
  }
  monitor_ = {};
  deviation_since_ = blockage_since_ = {};
  trackObstacle({}, "interrupted");
  stop();
}

}  // namespace mppi_local_planner::adapter
