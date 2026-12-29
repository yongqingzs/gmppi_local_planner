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

#include <cmath>

#include "gmppi_local_planner/critics/twirling_critic.hpp"

namespace gmppi_local_planner::critics
{

void TwirlingCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);

  getParam(power_, "cost_power", 1);
  getParam(weight_, "cost_weight", 10.0f);

  RCLCPP_INFO(
    logger_, "TwirlingCritic instantiated with %d power and %f weight.", power_, weight_);
}

void TwirlingCritic::score(CriticData & data)
{
  if (!enabled_ ||
    utils::withinPositionGoalTolerance(data.goal_checker, data.state.pose.pose, data.goal))
  {
    return;
  }

  const size_t total_count = data.state.wz.shape(0);
  const size_t steps = data.state.wz.shape(1);
  if (total_count == 0 || steps == 0) {
    return;
  }

  const size_t active_count =
    (data.active_batch_size > 0 && data.active_batch_size < total_count) ?
    data.active_batch_size : total_count;
  const float inv_steps = 1.0f / static_cast<float>(steps);
  const float * __restrict__ wz = data.state.wz.data();
  float * __restrict__ costs = data.costs.data();

  for (size_t i = 0; i < active_count; ++i) {
    const float * row = wz + i * steps;
    float sum = 0.0f;
    for (size_t j = 0; j < steps; ++j) {
      sum += std::fabs(row[j]);
    }
    const float val = sum * inv_steps * weight_;
    costs[i] += power_ > 1u ? std::pow(val, static_cast<float>(power_)) : val;
  }
}

}  // namespace gmppi_local_planner::critics

#include <pluginlib/class_list_macros.hpp>

PLUGINLIB_EXPORT_CLASS(
  gmppi_local_planner::critics::TwirlingCritic,
  gmppi_local_planner::CriticFunction)
