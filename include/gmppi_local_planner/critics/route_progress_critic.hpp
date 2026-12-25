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

#ifndef GMPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_
#define GMPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_

#include <optional>
#include <vector>

#include "Eigen/Core"
#include "gmppi_local_planner/critic_function.hpp"

namespace gmppi_local_planner::critics
{

class RouteProgressCritic : public CriticFunction
{
public:
  void initialize() override;
  void score(CriticData & data) override;

private:
  bool updateGuide(CriticData & data);
  xt::xtensor<float, 1> scoreRoute(CriticData & data) const;
  xt::xtensor<float, 1> scoreGuide(const CriticData & data) const;
  xt::xtensor<float, 1> scoreGoal(const CriticData & data) const;

  const CriticData * guide_input_{nullptr};
  size_t guide_sequence_{0};
  std::vector<Eigen::Vector2f> guide_;
  Eigen::Vector2f blockage_, guide_side_, obstacle_window_;
  std::optional<Eigen::Vector2f> obstacle_center_;
  float lateral_motion_{0.0f};
  geometry_msgs::msg::PoseStamped guide_pose_;
  double blockage_distance_;
  float weight_, lookahead_distance_, path_align_weight_, goal_approach_distance_;
  float route_mean_progress_weight_;
  float route_heading_weight_, route_heading_deadband_;
  float goal_angle_weight_, backward_penalty_, vx_max_;
  float terminal_stop_weight_, terminal_stop_braking_, terminal_stop_lag_;
  float model_dt_;
  double max_vertical_distance_;
  int trajectory_point_step_;
  unsigned int power_;
};

}  // namespace gmppi_local_planner::critics

#endif  // GMPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_
