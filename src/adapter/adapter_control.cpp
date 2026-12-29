// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "adapter_node.hpp"
#include "gmppi_local_planner/terrain_local_costmap_layer.hpp"
#include "gmppi_local_planner/tools/utils.hpp"
#include "nav2_core/controller_exceptions.hpp"
#include "nav2_costmap_2d/footprint_collision_checker.hpp"

namespace gmppi_local_planner::adapter
{

namespace
{
constexpr auto body_frame = "horizon";
constexpr double no_final_yaw_path_marker = 98.0;  // pathFollower position-only marker

// Project onto the segments adjacent to the closest waypoint retained by trimPlan.
double pathHeadingError(
  const nav_msgs::msg::Path & plan, std::size_t closest,
  const geometry_msgs::msg::Point & robot, double yaw)
{
  constexpr double lookahead = 1.0;
  auto start = plan.poses[closest].pose.position;
  auto next = closest + 1;
  double nearest = distance(robot, start);
  for (auto i = std::max(closest, std::size_t{1}); i <= closest + 1 && i < plan.poses.size(); ++i) {
    const auto & a = plan.poses[i - 1].pose.position;
    const auto & b = plan.poses[i].pose.position;
    const double length = distance(a, b);
    if (length <= 1e-6) {
      continue;
    }
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double t = std::clamp(
      ((robot.x - a.x) * dx + (robot.y - a.y) * dy) / (length * length), 0.0, 1.0);
    auto point = a;
    point.x += t * dx;
    point.y += t * dy;
    const double gap = distance(robot, point);
    if (gap < nearest) {
      nearest = gap;
      start = point;
      next = i;
    }
  }

  // Use the route direction so an obstacle detour off the centreline does not
  // pull the robot back toward the projection point.
  const auto anchor = start;
  double remaining = lookahead;
  for (; next < plan.poses.size(); ++next) {
    const auto & point = plan.poses[next].pose.position;
    const double length = distance(start, point);
    if (length >= remaining) {
      start.x += (point.x - start.x) * remaining / length;
      start.y += (point.y - start.y) * remaining / length;
      break;
    }
    remaining -= length;
    start = point;
  }
  // Past the end of the route, use the bearing back to the endpoint.
  const auto & origin = distance(anchor, start) > 1e-6 ? anchor : robot;
  return distance(origin, start) > 1e-6 ?
         yawError(std::atan2(start.y - origin.y, start.x - origin.x), yaw) : 0.0;
}

}  // namespace

void AdapterNode::tick(bool from_odom)
{
  const auto time = Clock::now();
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
  const auto closest = trimPlan(pose, plan);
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
  const double max_vertical_distance =
    get_parameter("FollowPath.max_vertical_distance").as_double();
  goal_checker_.max_vertical_distance = max_vertical_distance;
  const bool within_vertical_distance = !utils::exceedsVerticalGoalTolerance(
    goal.pose.position.z - pose.pose.position.z, max_vertical_distance);
  Pose follower_goal = goal;
  if (path_output_) {
    if (!within_vertical_distance) {
      const auto same_level = std::find_if(
        plan.poses.rbegin(), plan.poses.rend(), [&](const Pose & point) {
          return !utils::exceedsVerticalGoalTolerance(
            point.pose.position.z - pose.pose.position.z, max_vertical_distance);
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
    std::max(final_approach_distance_, goal_checker_.xy) : final_approach_distance_;
  const bool final_approach = within_vertical_distance && goal_distance <= final_approach_distance;
  publishGoal(follower_goal, final_approach);
  if (goal_checker_.isGoalReached(pose.pose, goal.pose, odom_->twist.twist)) {
    finishMotion();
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

  const auto odom_stamp = stampNs(pose.header.stamp);
  constexpr int64_t plan_period_ns = 80'000'000;
  const bool cmd_housekeeping = !path_output_ &&
    (!from_odom || last_planned_odom_stamp_ns_ == odom_stamp ||
    (last_cmd_attempt_odom_stamp_ns_ && odom_stamp >= *last_cmd_attempt_odom_stamp_ns_ &&
    odom_stamp - *last_cmd_attempt_odom_stamp_ns_ < plan_period_ns));
  if (cmd_housekeeping || (path_output_ && !suspended_ && !force_replan_tick_ &&
    last_planned_odom_stamp_ns_ == odom_stamp))
  {
    if (path_output_) {
      monitorMotion(pose, route, true, time);
    }
    if (state_ != RUNNING || (event_ && event_->waiting)) {
      suspend("motion_monitor");
    }
    return;
  }

  if (goal_checker_.position_only && within_vertical_distance &&
    goal_distance <= final_approach_distance_)
  {
    plan.poses.back().pose.orientation = pose.pose.orientation;
  }
  if (!path_output_) {
    last_cmd_attempt_odom_stamp_ns_ = odom_stamp;
  }
  const bool position_reached = within_vertical_distance && goal_distance <= goal_checker_.xy;
  runControl(
    pose, plan, goal, route, time, closest, position_reached, final_approach, clear_preview);
}

void AdapterNode::runControl(
  const Pose & pose, const Path & plan, const Pose & goal, const RouteObservation & route,
  Clock::time_point time, std::size_t closest, bool position_reached, bool final_approach,
  bool clear_preview)
{
  if (path_output_ && final_approach) {
    turn_guide_.resetActive();
    path_post_processor_.resetClamp();
  }
  controller_.setPlan(plan);
  const bool was_suspended = std::exchange(suspended_, false);
  const auto odom_stamp = stampNs(pose.header.stamp);
  const bool continuous_odom = !was_suspended && last_planned_odom_stamp_ns_ &&
    odom_stamp > *last_planned_odom_stamp_ns_ &&
    odom_stamp - *last_planned_odom_stamp_ns_ <= odom_timeout_ * 1e9;
  if (!path_output_ && !continuous_odom) {
    executive_.reset();
  }
  Path optimal;
  Path world_path;
  bool turn_guide = false;
  const auto update_turn_guide = [&](bool before_rollout) {
      const double current_vx = odom_ ? odom_->twist.twist.linear.x : 0.0;
      const double current_wz = odom_ ? odom_->twist.twist.angular.z : 0.0;
      return turn_guide_.update(
        optimal, *costmap_->getCostmap(), pose, plan, current_vx, current_wz, before_rollout);
    };
  try {
    turn_guide = path_output_ && !final_approach && update_turn_guide(true);
    const bool aligning = !path_output_ &&
      alignHeading(optimal, pose, plan, goal, closest, position_reached);
    if (!turn_guide && !aligning) {
      auto speed = odom_->twist.twist;
      if (!path_output_ && continuous_odom) {
        speed = executive_.planningSpeed(speed);
      }
      const auto twist = controller_.computeVelocityCommands(pose, speed, &goal_checker_).twist;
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
      turn_guide = path_output_ && !final_approach && update_turn_guide(false);
    }
    if (path_output_) {
      if (!turn_guide) {
        path_post_processor_.prepare(
          optimal, *costmap_->getCostmap(), pose, goal, odom_->twist.twist.linear.x,
          final_approach);
      }
      world_path = optimal;
      transformRolloutToBody(optimal, pose, goal, turn_guide);
    } else {
      transformRolloutToBody(optimal, pose, goal, false);
      if (!aligning) {
        updateExecutiveLimits();
        executive_.accept(
          controller_.getLastOptimalControlSequence(), controller_.getModelDt(), !position_reached);
      }
      last_planned_odom_stamp_ns_ = odom_stamp;
    }
  } catch (const nav2_core::InvalidPath & error) {
    turn_guide_.reset();
    if (cmd_) {
      stop();
    }
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
    monitorMotion(pose, route, false, time);
    if (path_output_) {
      stop();
    }
    return;
  } catch (const std::exception & error) {
    if (cmd_) {
      executive_.fail();
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
      monitorMotion(pose, route, false, time);
      if (state_ != RUNNING || (event_ && event_->waiting)) {
        suspend("motion_monitor");
      }
      return;
    }
    turn_guide_.resetExitCount();
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
    if (path_output_ && !final_approach) {
      optimal.header = pose.header;
      optimal.poses = {pose};
      turn_guide = update_turn_guide(false);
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
    path_post_processor_.resetClamp();
  }
  monitorMotion(pose, route, true, time);
  if (state_ != RUNNING || (event_ && event_->waiting)) {
    suspend("motion_monitor");
    return;
  }
  publishLocalPath(optimal, clear_preview);
  if (path_output_) {
    path_post_processor_.recordValid(std::move(world_path), turn_guide);
    last_planned_odom_stamp_ns_ = stampNs(pose.header.stamp);
    force_replan_tick_ = false;
  }
}

bool AdapterNode::alignHeading(
  Path & preview, const Pose & pose, const Path & plan, const Pose & goal, std::size_t closest,
  bool position_reached)
{
  constexpr double enter_angle = M_PI / 2.0;
  constexpr double exit_angle = 0.70;
  constexpr double yaw_gain = 2.0;
  constexpr double preview_duration = 0.4;
  const double yaw = tf2::getYaw(pose.pose.orientation);
  const double error = position_reached ? yawError(tf2::getYaw(goal.pose.orientation), yaw) :
    pathHeadingError(plan, closest, pose.pose.position, yaw);
  const double threshold = heading_alignment_ == HeadingAlignment::Path ? exit_angle : enter_angle;
  auto alignment = HeadingAlignment::None;
  const double planar_speed = std::hypot(
    odom_ ? odom_->twist.twist.linear.x : 0.0,
    odom_ ? odom_->twist.twist.linear.y : 0.0);
  const double settling_speed = controller_.getEffectiveSpeedLimits().linear > 0.0f ?
    controller_.getEffectiveSpeedLimits().linear : 0.15;
  if (planar_speed <= settling_speed) {
    if (position_reached && !goal_checker_.position_only) {
      alignment = HeadingAlignment::Goal;
    } else if (!position_reached && std::abs(error) > threshold) {
      alignment = HeadingAlignment::Path;
    }
  }
  if (alignment != HeadingAlignment::None && !rotationClear(pose, yaw, error)) {
    if (alignment == HeadingAlignment::Goal) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000,
        "terminal heading alignment obstructed; falling back to MPPI adjustment");
    }
    alignment = HeadingAlignment::None;
  }
  if (alignment != heading_alignment_) {
    controller_.reset();
    heading_alignment_ = alignment;
  }
  if (alignment == HeadingAlignment::None) {
    return false;
  }

  const double yaw_limit = controller_.getActiveConstraints().wz;
  const auto envelope = controller_.getOmniEnvelopeModel();
  const auto rate = static_cast<float>(std::clamp(yaw_gain * error, -yaw_limit, yaw_limit));
  models::Control target{0.0f, 0.0f, rate};
  if (envelope) {
    target = envelope->clampCommand(target);
  }
  models::ControlSequence turn;
  turn.reset(1);
  turn.wz(0) = target.wz;
  updateExecutiveLimits();
  executive_.accept(turn, controller_.getModelDt(), false);

  preview.header = pose.header;
  preview.poses = {pose, pose};
  tf2::Quaternion heading;
  heading.setRPY(0, 0, yaw + std::copysign(
      std::min(std::abs(error), std::abs(target.wz) * preview_duration), error));
  preview.poses.back().pose.orientation = tf2::toMsg(heading);
  return true;
}

bool AdapterNode::rotationClear(const Pose & pose, double yaw, double error)
{
  auto * map = costmap_->getCostmap();
  const std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
  nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> checker(map);
  const auto & position = pose.pose.position;
  const auto & footprint = costmap_->getRobotFootprint();
  // Sample the sweep at most half a cell apart at the footprint's outer edge.
  const double sweep_cells = std::abs(error) * footprint_radius_ / map->getResolution();
  const int steps = std::max(1, static_cast<int>(std::ceil(2.0 * sweep_cells)));
  for (int i = 0; i <= steps; ++i) {
    const double cost = checker.footprintCostAtPose(
      position.x, position.y, yaw + error * i / steps, footprint);
    if (cost == nav2_costmap_2d::LETHAL_OBSTACLE ||
      (cost == nav2_costmap_2d::NO_INFORMATION &&
      !costmap_->getLayeredCostmap()->isTrackingUnknown()))
    {
      return false;
    }
  }
  return true;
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

bool AdapterNode::publishFallbackPath(
  const Pose & robot, const Pose & goal, Clock::time_point time)
{
  Path prefix;
  if (!path_post_processor_.buildFallbackPrefix(
      prefix, *costmap_->getCostmap(), costmap_->getRobotFootprint(), robot, time))
  {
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
  const bool align_to_goal = path_output_ && !turn_guide && !goal_checker_.position_only &&
    !utils::exceedsVerticalGoalTolerance(
      robot.pose.position.z - goal.pose.position.z, goal_checker_.max_vertical_distance) &&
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
  if (path_output_ && !turn_guide && goal_checker_.position_only) {
    path.poses.front().pose.orientation.w = no_final_yaw_path_marker;
  }
}

void AdapterNode::updateExecutiveLimits()
{
  executive_.updateLimits({controller_.getActiveConstraints(), controller_.getOmniEnvelopeModel(),
      speedCap(), deadzone_x_, deadzone_y_, cmd_min_effective_speed_,
      controller_.getEffectiveSpeedLimits(),
      {static_cast<float>(cmd_jx_max_), static_cast<float>(cmd_jy_max_),
        static_cast<float>(cmd_jz_max_)}});
}

void AdapterNode::stop()
{
  turn_guide_.reset();
  if (path_output_) {
    path_post_processor_.reset();
  }
  last_planned_odom_stamp_ns_.reset();
  force_replan_tick_ = true;
  if (cmd_) {
    heading_alignment_ = HeadingAlignment::None;
    executive_.stop([this](const Twist & twist) {cmd_->publish(twist);});
  }
  Path path;
  path.header.frame_id = body_frame;
  path.header.stamp = now();
  local_path_->publish(path);
}

void AdapterNode::suspend(const char * reason)
{
  if (cmd_ && suspended_) {
    return;  // The executive was cleared by the first suspension.
  }
  if (cmd_) {
    stop();
  }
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
  if (path_output_) {
    stop();
  }
}

}  // namespace gmppi_local_planner::adapter
