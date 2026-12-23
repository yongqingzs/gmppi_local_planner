// Copyright (c) 2022 Samsung Research America, @artofnothingness Alexey Budyakov
// Copyright (c) 2023 Open Navigation LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "mppi_local_planner/critics/route_progress_critic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "Eigen/Core"
#include "mppi_local_planner/tools/utils.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace mppi_local_planner::critics
{

namespace
{
using Point = Eigen::Vector2f;

struct RouteBlockage
{
  Point first;
  Point last;
  Point direction;
};

bool hardCost(unsigned char cost, bool track_unknown)
{
  return cost == nav2_costmap_2d::LETHAL_OBSTACLE ||
         cost == nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE ||
         (cost == nav2_costmap_2d::NO_INFORMATION && !track_unknown);
}

std::optional<RouteBlockage> firstRouteBlockage(
  const models::Path & path, const Point & robot, const nav2_costmap_2d::Costmap2D & map,
  float near_distance, float lookahead, bool track_unknown)
{
  std::optional<RouteBlockage> blockage;
  const float spacing = static_cast<float>(map.getResolution()) * 0.5f;
  float traversed = 0.0f;
  for (size_t i = 1; i < path.x.size() && traversed < lookahead; ++i) {
    Point start{path.x(i - 1), path.y(i - 1)};
    const Point delta = Point(path.x(i), path.y(i)) - start;
    const float length = delta.norm();
    if (length <= 1e-6f) {
      continue;
    }
    const Point direction = delta / length;
    // Pruning starts at the closest waypoint. Discard the part of its outgoing
    // segment already behind the robot's projection.
    const float passed = i == 1 ? std::clamp((robot - start).dot(direction), 0.0f, length) : 0.0f;
    start += passed * direction;
    const float extent = std::min(lookahead - traversed, length - passed);
    if (extent <= 0.0f) {
      continue;
    }
    const int samples = static_cast<int>(std::ceil(extent / spacing));
    for (int j = 0; j <= samples; ++j) {
      float offset = extent * j / samples;
      const bool at_near_limit = traversed + offset >= near_distance;
      if (!blockage && at_near_limit) {
        offset = near_distance - traversed;
      }
      const Point point = start + offset * direction;
      unsigned int x, y;
      if (!map.worldToMap(point.x(), point.y(), x, y)) {
        return std::nullopt;
      }
      if (hardCost(map.getCost(x, y), track_unknown)) {
        if (!blockage) {
          blockage = RouteBlockage{point, point, direction};
        }
        blockage->last = point;
      } else if (blockage) {
        return blockage;
      } else if (at_near_limit) {
        return std::nullopt;
      }
    }
    traversed += extent;
  }
  return std::nullopt;
}

bool corridorClear(
  const nav2_costmap_2d::Costmap2D & map, const Point & start, const Point & end,
  float radius, bool track_unknown)
{
  const auto resolution = static_cast<float>(map.getResolution());
  const int reach = static_cast<int>(std::ceil(radius / resolution));
  const int width = static_cast<int>(map.getSizeInCellsX());
  const int height = static_cast<int>(map.getSizeInCellsY());
  const auto * cells = map.getCharMap();
  const Point delta = end - start;
  const int steps = std::max(1, static_cast<int>(std::ceil(delta.norm() / resolution)));
  const float radius_in_cells = radius / resolution + 0.5f;
  const float radius_sq = radius_in_cells * radius_in_cells;
  for (int step = 0; step <= steps; ++step) {
    const Point sample = start + (static_cast<float>(step) / steps) * delta;
    unsigned int mx, my;
    if (!map.worldToMap(sample.x(), sample.y(), mx, my)) {
      return false;
    }
    const int x = static_cast<int>(mx);
    const int y = static_cast<int>(my);
    if (x < reach || y < reach || x + reach >= width || y + reach >= height) {
      return false;
    }
    for (int dy = -reach; dy <= reach; ++dy) {
      const auto * row = cells + (y + dy) * width + x;
      for (int dx = -reach; dx <= reach; ++dx) {
        if (dx * dx + dy * dy <= radius_sq && hardCost(row[dx], track_unknown)) {
          return false;
        }
      }
    }
  }
  return true;
}

std::optional<std::array<Point, 2>> detourReference(
  const models::Path & path, const Point & robot,
  nav2_costmap_2d::Costmap2DROS & costmap_ros, float near_distance, float lookahead)
{
  auto * layered = costmap_ros.getLayeredCostmap();
  if (!layered || near_distance <= 0.0f || lookahead <= 0.0f) {
    return std::nullopt;
  }
  const auto & map = *layered->getCostmap();
  const float resolution = static_cast<float>(map.getResolution());
  if (resolution <= 0.0f) {
    return std::nullopt;
  }
  const bool track_unknown = layered->isTrackingUnknown();
  // The leading edge must be nearby. Find the trailing edge within the
  // original search horizon so partially visible obstacles do not become exits.
  const auto blockage = firstRouteBlockage(
    path, robot, map, near_distance, std::max(near_distance, lookahead), track_unknown);
  if (!blockage) {
    return std::nullopt;
  }

  const auto & direction = blockage->direction;
  const Point normal{-direction.y(), direction.x()};
  const float radius = static_cast<float>(layered->getInscribedRadius()) + resolution;
  const float lead = static_cast<float>(layered->getCircumscribedRadius()) + resolution;
  const float spacing = std::max(resolution, radius * 0.25f);
  const float search_width = std::min(lookahead, 2.0f * lead + radius);
  const Point entry_center = blockage->first +
    std::max(-lead, (robot - blockage->first).dot(direction)) * direction;
  const Point exit_center = blockage->last + lead * direction;
  if ((exit_center - entry_center).dot(direction) <= resolution) {
    return std::nullopt;
  }

  std::optional<std::array<Point, 2>> best;
  float best_length = std::numeric_limits<float>::infinity();
  for (const float side : {-1.0f, 1.0f}) {
    for (float offset = spacing; offset <= search_width; offset += spacing) {
      const Point entry = entry_center + (side * offset) * normal;
      const Point exit = exit_center + (side * offset) * normal;
      // Test across the obstacle before testing the approach connector.
      if (!corridorClear(map, entry, exit, radius, track_unknown) ||
        !corridorClear(map, robot, entry, radius, track_unknown))
      {
        continue;
      }
      const float length = (entry - robot).norm() + (exit - entry).norm();
      if (length < best_length) {
        best_length = length;
        best = {{entry, exit}};
      }
      break;
    }
  }
  return best;
}

struct Segment
{
  float x, y, dx, dy, inverse_length_sq;
};

template<bool RunningProgress = false>
xt::xtensor<float, 1> scoreReference(
  const CriticData & data, const std::vector<Segment> & segments,
  float target_x, float target_y, float progress_scale, int trajectory_point_step,
  float backward_penalty, float vx_max, float path_align_weight)
{
  const auto & traj = data.trajectories;
  const size_t last_step = traj.x.shape(1) - 1;
  const size_t step = std::max(trajectory_point_step, 1);
  const size_t sample_count = last_step / step + 1;
  xt::xtensor<float, 1> cost = xt::mean(xt::maximum(-data.state.vx, 0.0f), {1});
  cost *= backward_penalty / std::max(vx_max, 0.5f);
  const auto count = traj.x.shape(0);
  for (size_t i = 0; i < count; ++i) {
    float progress = 0.0f;
    if constexpr (!RunningProgress) {
      progress = std::hypot(
        traj.x(i, last_step) - target_x,
        traj.y(i, last_step) - target_y) / progress_scale;
    }

    float alignment = 0.0f;
    for (size_t j = 0; j <= last_step; j += step) {
      const float x = traj.x(i, j);
      const float y = traj.y(i, j);
      if constexpr (RunningProgress) {
        const float dx = x - target_x;
        const float dy = y - target_y;
        progress += std::sqrt(dx * dx + dy * dy);
      }
      float min_distance_sq = std::numeric_limits<float>::max();
      for (const auto & segment : segments) {
        const float dx = x - segment.x;
        const float dy = y - segment.y;
        const float fraction = std::clamp(
          (dx * segment.dx + dy * segment.dy) * segment.inverse_length_sq, 0.0f, 1.0f);
        const float ex = dx - fraction * segment.dx;
        const float ey = dy - fraction * segment.dy;
        min_distance_sq = std::min(min_distance_sq, ex * ex + ey * ey);
      }
      alignment += std::sqrt(min_distance_sq);
    }
    if constexpr (RunningProgress) {
      // Charge for distance to the short detour target throughout the rollout.
      // Delaying motion carries a cost even when two trajectories end together.
      progress /= progress_scale * sample_count;
    }
    cost(i) += progress + path_align_weight * alignment / sample_count;
  }
  return cost;
}

}  // namespace

void RouteProgressCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);
  getParam(weight_, "cost_weight", 10.0f);
  float lookahead_distance;
  getParam(lookahead_distance, "lookahead_distance", 5.5f, ParameterType::Static);
  getParam(path_align_weight_, "path_align_weight", 0.35f);
  getParam(route_heading_weight_, "route_heading_weight", 0.0f);
  getParam(route_heading_deadband_, "route_heading_deadband", 0.78539816f);
  getParam(goal_approach_distance_, "goal_approach_distance", 1.4f);
  getParam(goal_angle_weight_, "goal_angle_weight", 0.25f);
  getParam(backward_penalty_, "backward_penalty", 1.5f);
  getParam(trajectory_point_step_, "trajectory_point_step", 4);
  getParam(power_, "cost_power", 1);
  getParam(enter_speed_, "enter_speed", 0.35, ParameterType::Static);
  getParam(exit_speed_, "exit_speed", 0.65, ParameterType::Static);
  getParam(blockage_distance_, "blockage_distance", 2.2, ParameterType::Static);
  getParam(gate_reset_distance_, "gate_reset_distance", 0.5, ParameterType::Static);
  getParam(gate_reset_angle_, "gate_reset_angle", 0.75, ParameterType::Static);

  auto getParentParam = parameters_handler_->getParamGetter(parent_name_);
  getParentParam(vx_max_, "vx_max", 2.2f);
  getParentParam(max_vertical_distance_, "max_vertical_distance", 1.2,
      ParameterType::DynamicShared);
  int time_steps;
  float model_dt;
  getParentParam(time_steps, "time_steps", 50, ParameterType::Static);
  getParentParam(model_dt, "model_dt", 0.05f, ParameterType::Static);
  double controller_frequency;
  getParentParam(controller_frequency, "controller_frequency", 0.0, ParameterType::Static);
  getParam(
    gate_reset_time_, "gate_reset_time",
    controller_frequency > 0.0 ? 2.0 / controller_frequency : 2.0 * model_dt,
    ParameterType::Static);
  if (!std::isfinite(enter_speed_) || !std::isfinite(exit_speed_) ||
    !std::isfinite(blockage_distance_) || !std::isfinite(gate_reset_distance_) ||
    !std::isfinite(gate_reset_angle_) || !std::isfinite(gate_reset_time_) ||
    enter_speed_ < 0.0 || exit_speed_ <= enter_speed_ || blockage_distance_ <= 0.0 ||
    gate_reset_distance_ <= 0.0 || gate_reset_angle_ <= 0.0 || gate_reset_time_ <= 0.0)
  {
    throw std::invalid_argument("Invalid RouteProgressCritic detour gate thresholds");
  }
  gate_frame_.reset();
  const float horizon_distance = vx_max_ * time_steps * model_dt;
  lookahead_distance_ = lookahead_distance <= 0.0f ? horizon_distance : lookahead_distance;
  parameters_handler_->addDynamicParamCallback(
    name_ + ".lookahead_distance",
    [this, horizon_distance](const rclcpp::Parameter & param) {
      const float distance = param.as_double();
      lookahead_distance_ = distance <= 0.0f ? horizon_distance : distance;
    });
}

void RouteProgressCritic::score(CriticData & data)
{
  if (!enabled_ || data.path.x.shape(0) < 2 || data.fail_flag) {
    return;
  }

  const auto & pose = data.state.pose.pose;
  const bool near_goal = utils::withinPositionGoalTolerance(
    goal_approach_distance_, pose, data.goal, max_vertical_distance_);
  if (near_goal && data.iteration == 0) {
    gate_frame_.reset();
  }
  auto cost = near_goal ? scoreGoal(data) :
    (updateDetour(data) ? scoreDetour(data) : scoreRoute(data));
  cost *= weight_;
  if (power_ > 1u) {
    data.costs += xt::pow(cost, power_);
  } else {
    data.costs += cost;
  }
}

bool RouteProgressCritic::updateDetour(CriticData & data)
{
  const auto & pose = data.state.pose;
  const auto & cached = gate_frame_;
  const bool same_input = cached && cached->input == &data && cached->path == &data.path;
  if (same_input && cached->sequence == data.solve_sequence && cached->pose == pose) {
    return cached->detour.has_value();
  }
  if (data.iteration != 0) {
    return false;
  }

  bool was_active = false;
  if (same_input && cached->detour && data.solve_sequence - cached->sequence == 1 &&
    pose.header.frame_id == cached->pose.header.frame_id)
  {
    const auto & previous = cached->pose;
    const auto elapsed = rclcpp::Time(pose.header.stamp) - rclcpp::Time(previous.header.stamp);
    const double gap = elapsed.seconds();
    const auto & a = previous.pose.position;
    const auto & b = pose.pose.position;
    const double yaw_delta = tf2::getYaw(pose.pose.orientation) -
      tf2::getYaw(previous.pose.orientation);
    was_active = gap >= 0.0 && gap <= gate_reset_time_ &&
      std::hypot(b.x - a.x, b.y - a.y, b.z - a.z) <= gate_reset_distance_ &&
      std::abs(std::remainder(yaw_delta, 2.0 * M_PI)) <= gate_reset_angle_;
  }

  gate_frame_ = GateFrame{&data, &data.path, data.solve_sequence, pose, std::nullopt};
  const auto & velocity = data.state.speed.linear;
  const double speed = data.measured_planar_speed ?
    *data.measured_planar_speed : std::hypot(velocity.x, velocity.y);
  if (std::isfinite(speed) && (was_active ? speed < exit_speed_ : speed <= enter_speed_)) {
    const auto & position = pose.pose.position;
    const Point robot{static_cast<float>(position.x), static_cast<float>(position.y)};
    gate_frame_->detour = detourReference(
      data.path, robot, *costmap_ros_, static_cast<float>(blockage_distance_), lookahead_distance_);
  }
  return gate_frame_->detour.has_value();
}

xt::xtensor<float, 1> RouteProgressCritic::scoreRoute(CriticData & data) const
{
  utils::setPathFurthestPointIfNotSet(data);
  utils::setPathCostsIfNotSet(data, costmap_ros_);

  const auto & path = data.path;
  const size_t last_idx = path.x.shape(0) - 1;
  const size_t furthest_idx = *data.furthest_reached_path_point;
  size_t target_idx = furthest_idx;
  float arc_length = 0.0f;
  while (target_idx < last_idx && arc_length < lookahead_distance_) {
    arc_length += std::hypot(
      path.x(target_idx + 1) - path.x(target_idx), path.y(target_idx + 1) - path.y(target_idx));
    ++target_idx;
  }
  // The path validity cache excludes the final pose.
  while (target_idx < last_idx && !(*data.path_pts_valid)[target_idx]) {
    ++target_idx;
  }

  std::vector<Segment> segments;
  segments.reserve(std::max<size_t>(target_idx - furthest_idx, 1));
  for (size_t i = furthest_idx; i < target_idx; ++i) {
    const float dx = path.x(i + 1) - path.x(i);
    const float dy = path.y(i + 1) - path.y(i);
    const float length_sq = dx * dx + dy * dy;
    segments.push_back({path.x(i), path.y(i), dx, dy, length_sq > 0.0f ? 1.0f / length_sq : 0.0f});
  }
  if (segments.empty()) {
    segments.push_back({path.x(target_idx), path.y(target_idx), 0.0f, 0.0f, 0.0f});
  }

  const float target_x = path.x(target_idx);
  const float target_y = path.y(target_idx);
  auto cost = scoreReference(
    data, segments, target_x, target_y,
    std::max(lookahead_distance_, 0.5f), trajectory_point_step_,
    backward_penalty_, vx_max_, path_align_weight_);
  if (route_heading_weight_ > 0.0f) {
    const auto & traj = data.trajectories;
    const auto dx = target_x - xt::view(traj.x, xt::all(), -1);
    const auto dy = target_y - xt::view(traj.y, xt::all(), -1);
    const auto terminal_yaw = xt::view(traj.yaws, xt::all(), -1);
    const auto target_yaw = xt::atan2(dy, dx);
    const auto heading_error = xt::abs(utils::shortest_angular_distance(terminal_yaw, target_yaw));
    const float deadband = std::clamp(route_heading_deadband_, 0.0f, M_PIF - 0.1f);
    const auto excess = xt::maximum(heading_error - deadband, 0.0f);
    cost += xt::where(
      xt::hypot(dx, dy) > 0.1f, excess * (route_heading_weight_ / (M_PIF - deadband)), 0.0f);
  }
  return cost;
}

xt::xtensor<float, 1> RouteProgressCritic::scoreDetour(CriticData & data) const
{
  utils::setPathFurthestPointIfNotSet(data);
  utils::setPathCostsIfNotSet(data, costmap_ros_);

  const auto & [entry, exit] = *gate_frame_->detour;
  const auto & position = gate_frame_->pose.pose.position;
  const Point robot{static_cast<float>(position.x), static_cast<float>(position.y)};
  std::vector<Segment> segments;
  segments.reserve(2);
  const auto add_segment = [&segments](const Point & start, const Point & end) {
      const Point delta = end - start;
      const float length_sq = delta.squaredNorm();
      segments.push_back({start.x(), start.y(), delta.x(), delta.y(),
          length_sq > 0.0f ? 1.0f / length_sq : 0.0f});
    };

  // Keep the S2 short target and align along the checked approach and bypass.
  const float lead = static_cast<float>(
    costmap_ros_->getLayeredCostmap()->getCircumscribedRadius());
  const float distance_to_entry = (entry - robot).norm();
  const float local_lookahead = std::min(lookahead_distance_, std::max(2.0f * lead, 0.5f));
  Point target;
  if (distance_to_entry >= local_lookahead) {
    target = robot + (local_lookahead / distance_to_entry) * (entry - robot);
    add_segment(robot, target);
  } else {
    const Point after_entry = exit - entry;
    const float fraction = std::min(
      1.0f, (local_lookahead - distance_to_entry) / after_entry.norm());
    target = entry + fraction * after_entry;
    add_segment(robot, entry);
    add_segment(entry, target);
  }
  return scoreReference<true>(
    data, segments, target.x(), target.y(), local_lookahead, trajectory_point_step_,
    backward_penalty_, vx_max_, path_align_weight_);
}

xt::xtensor<float, 1> RouteProgressCritic::scoreGoal(const CriticData & data) const
{
  const auto & traj = data.trajectories;
  const float goal_x = data.goal.position.x;
  const float goal_y = data.goal.position.y;
  xt::xtensor<float, 1> cost = xt::mean(xt::hypot(traj.x - goal_x, traj.y - goal_y), {1});
  cost /= std::max(goal_approach_distance_, 0.5f);

  // The position-only arrival checker advertises a full half-turn yaw tolerance.
  geometry_msgs::msg::Pose pose_tolerance;
  geometry_msgs::msg::Twist velocity_tolerance;
  if (data.goal_checker && data.goal_checker->getTolerances(pose_tolerance, velocity_tolerance) &&
    std::abs(tf2::getYaw(pose_tolerance.orientation)) >= M_PI)
  {
    return cost;
  }

  const float goal_yaw = tf2::getYaw(data.goal.orientation);
  const auto terminal_yaw = xt::view(traj.yaws, xt::all(), -1);
  cost += xt::abs(utils::shortest_angular_distance(terminal_yaw, goal_yaw)) *
    (goal_angle_weight_ / static_cast<float>(M_PI));
  return cost;
}

}  // namespace mppi_local_planner::critics

PLUGINLIB_EXPORT_CLASS(
  mppi_local_planner::critics::RouteProgressCritic,
  mppi_local_planner::CriticFunction)
