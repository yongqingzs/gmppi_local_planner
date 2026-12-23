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

#ifndef MPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_
#define MPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_

#include <array>
#include <optional>

#include "Eigen/Core"
#include "mppi_local_planner/critic_function.hpp"

namespace mppi_local_planner::critics
{

class RouteProgressCritic : public CriticFunction
{
public:
  void initialize() override;
  void score(CriticData & data) override;

private:
  struct GateFrame
  {
    const CriticData * input;
    const models::Path * path;
    size_t sequence;
    geometry_msgs::msg::PoseStamped pose;
    std::optional<std::array<Eigen::Vector2f, 2>> detour;
  };

  bool updateDetour(CriticData & data);
  xt::xtensor<float, 1> scoreRoute(CriticData & data) const;
  xt::xtensor<float, 1> scoreDetour(CriticData & data) const;
  xt::xtensor<float, 1> scoreGoal(const CriticData & data) const;

  std::optional<GateFrame> gate_frame_;
  double enter_speed_, exit_speed_, blockage_distance_;
  double gate_reset_time_, gate_reset_distance_, gate_reset_angle_;
  float weight_, lookahead_distance_, path_align_weight_, goal_approach_distance_;
  float route_heading_weight_, route_heading_deadband_;
  float goal_angle_weight_, backward_penalty_, vx_max_;
  double max_vertical_distance_;
  int trajectory_point_step_;
  unsigned int power_;
};

}  // namespace mppi_local_planner::critics

#endif  // MPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_
