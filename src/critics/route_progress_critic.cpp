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
#include <cmath>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "mppi_local_planner/tools/utils.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace mppi_local_planner::critics
{

void RouteProgressCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);
  getParam(weight_, "cost_weight", 10.0f);
  float lookahead_distance;
  getParam(lookahead_distance, "lookahead_distance", 5.5f, ParameterType::Static);
  getParam(path_align_weight_, "path_align_weight", 0.35f);
  getParam(goal_approach_distance_, "goal_approach_distance", 1.4f);
  getParam(goal_angle_weight_, "goal_angle_weight", 0.25f);
  getParam(backward_penalty_, "backward_penalty", 1.5f);
  getParam(trajectory_point_step_, "trajectory_point_step", 4);
  getParam(power_, "cost_power", 1);

  auto getParentParam = parameters_handler_->getParamGetter(parent_name_);
  getParentParam(vx_max_, "vx_max", 2.2f);
  getParentParam(max_vertical_distance_, "max_vertical_distance", 1.2,
      ParameterType::DynamicShared);
  int time_steps;
  float model_dt;
  getParentParam(time_steps, "time_steps", 50, ParameterType::Static);
  getParentParam(model_dt, "model_dt", 0.05f, ParameterType::Static);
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
  auto cost = near_goal ? scoreGoal(data) : scoreRoute(data);
  cost *= weight_;
  if (power_ > 1u) {
    data.costs += xt::pow(cost, power_);
  } else {
    data.costs += cost;
  }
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

  const auto & traj = data.trajectories;
  const size_t last_step = traj.x.shape(1) - 1;
  const size_t step = std::max(trajectory_point_step_, 1);
  const size_t sample_count = last_step / step + 1;
  const float progress_scale = std::max(lookahead_distance_, 0.5f);
  constexpr float alignment_scale = 1.0f;

  struct Segment
  {
    float x, y, dx, dy, inverse_length_sq;
  };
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

  xt::xtensor<float, 1> cost = xt::mean(xt::maximum(-data.state.vx, 0.0f), {1});
  cost *= backward_penalty_ / std::max(vx_max_, 0.5f);
  const auto count = traj.x.shape(0);
#ifdef _OPENMP
  const int threads = std::min(2, omp_get_max_threads());
#pragma omp parallel for schedule(static) num_threads(threads) if(count >= 256)
#endif
  for (size_t i = 0; i < count; ++i) {
    const float progress = std::hypot(
      traj.x(i, last_step) - path.x(target_idx),
      traj.y(i, last_step) - path.y(target_idx)) / progress_scale;

    float alignment = 0.0f;
    for (size_t j = 0; j <= last_step; j += step) {
      const float x = traj.x(i, j);
      const float y = traj.y(i, j);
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
    cost(i) += progress + path_align_weight_ * alignment / (sample_count * alignment_scale);
  }
  return cost;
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
