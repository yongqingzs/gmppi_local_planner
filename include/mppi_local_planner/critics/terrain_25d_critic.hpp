// Copyright (c) 2023 Robocc Brice Renaudeau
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

#ifndef MPPI_LOCAL_PLANNER__CRITICS__TERRAIN_25D_CRITIC_HPP_
#define MPPI_LOCAL_PLANNER__CRITICS__TERRAIN_25D_CRITIC_HPP_

#include <cstddef>
#include <vector>

#include "mppi_local_planner/critic_function.hpp"

namespace mppi_local_planner::critics
{

/// Scores hard obstacles, continuous terrain costs, and speed-dependent clearance.
class Terrain25DCritic : public CriticFunction
{
public:
  void initialize() override;
  void score(CriticData & data) override;

private:
  void computeClearance(
    const nav2_costmap_2d::Costmap2D & costmap, float limit, bool track_unknown);

  std::vector<float> lethal_distances_;
  std::vector<size_t> hard_obstacle_counts_;
  size_t cached_width_{0};
  size_t cached_height_{0};
  float cached_limit_{0.0f};
  bool cached_track_unknown_{false};
  bool has_soft_terrain_{false};
  float weight_;
  float collision_cost_;
  float critical_cost_;
  float terrain_cost_weight_;
  float clearance_margin_;
  float clearance_weight_;
  float stair_clearance_scale_;
  float near_goal_distance_;
  double max_vertical_distance_;
  bool consider_footprint_;
  int trajectory_point_step_;
  int power_;
};

}  // namespace mppi_local_planner::critics

#endif  // MPPI_LOCAL_PLANNER__CRITICS__TERRAIN_25D_CRITIC_HPP_
