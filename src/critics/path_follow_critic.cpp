// Copyright (c) 2022 Samsung Research America, @artofnothingness Alexey Budyakov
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

#include "gmppi_local_planner/critics/path_follow_critic.hpp"

#include <algorithm>
#include <cmath>
#include <xtensor/xmath.hpp>

namespace gmppi_local_planner::critics
{

void PathFollowCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);

  getParam(
    threshold_to_consider_,
    "threshold_to_consider", 1.4f);
  getParam(offset_from_furthest_, "offset_from_furthest", 6);
  getParam(lookahead_distance_, "lookahead_distance", 0.0f);
  getParam(power_, "cost_power", 1);
  getParam(weight_, "cost_weight", 5.0f);
}

void PathFollowCritic::score(CriticData & data)
{
  if (!enabled_ || data.path.x.shape(0) < 2 ||
    utils::withinPositionGoalTolerance(threshold_to_consider_, data.state.pose.pose, data.goal))
  {
    return;
  }

  utils::setPathFurthestPointIfNotSet(data);
  utils::setPathCostsIfNotSet(data, costmap_ros_);
  const size_t last_idx = data.path.x.shape(0) - 1;
  const size_t furthest_idx = *data.furthest_reached_path_point;

  size_t target_idx;
  size_t validity_end;
  if (lookahead_distance_ > 0.0f) {
    target_idx = furthest_idx;
    float distance = 0.0f;
    while (target_idx < last_idx && distance < lookahead_distance_) {
      distance += std::hypot(
        data.path.x(target_idx + 1) - data.path.x(target_idx),
        data.path.y(target_idx + 1) - data.path.y(target_idx));
      ++target_idx;
    }
    validity_end = last_idx;
  } else {
    target_idx = std::min(furthest_idx + offset_from_furthest_, last_idx);
    // The index-based mode stops checking at the penultimate pose.
    validity_end = last_idx - 1;
  }

  // Pass blocked points. The final pose has no entry in the path validity cache.
  while (target_idx < validity_end && !(*data.path_pts_valid)[target_idx]) {
    ++target_idx;
  }

  const auto path_x = data.path.x(target_idx);
  const auto path_y = data.path.y(target_idx);

  const auto last_x = xt::view(data.trajectories.x, xt::all(), -1);
  const auto last_y = xt::view(data.trajectories.y, xt::all(), -1);

  if (power_ > 1u) {
    data.costs += xt::pow(weight_ * (xt::hypot(last_x - path_x, last_y - path_y)), power_);
  } else {
    data.costs += weight_ * (xt::hypot(last_x - path_x, last_y - path_y));
  }
}

}  // namespace gmppi_local_planner::critics

#include <pluginlib/class_list_macros.hpp>

PLUGINLIB_EXPORT_CLASS(
  gmppi_local_planner::critics::PathFollowCritic,
  gmppi_local_planner::CriticFunction)
