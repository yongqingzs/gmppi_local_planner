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

#ifndef GMPPI_LOCAL_PLANNER__CRITICS__TERRAIN_25D_CRITIC_HPP_
#define GMPPI_LOCAL_PLANNER__CRITICS__TERRAIN_25D_CRITIC_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gmppi_local_planner/critic_function.hpp"

namespace gmppi_local_planner::critics
{

/// Scores hard obstacles, continuous terrain costs, and speed-dependent clearance.
class Terrain25DCritic : public CriticFunction
{
public:
  void initialize() override;
  void score(CriticData & data) override;

private:
  friend struct Terrain25DBenchmark;
  friend struct Terrain25DTestAccess;

  static constexpr size_t yaw_bins_ = 72;
  struct FootprintMask
  {
    int x{0};
    int y{0};
    int rows{0};
    int words_per_row{0};
    std::vector<uint64_t> words;
  };

  template<bool Exact, typename Evaluate>
  size_t scoreBatch(
    const CriticData & data, const Evaluate & evaluate_pose, float clearance_weight, float margin,
    float escape_window, bool check_exact = false);
  size_t scoreExact(
    const CriticData & data, float clearance_weight, float margin, float footprint_reach,
    float clearance_reach, float escape_window);

  void updateBroadFootprint(const std::vector<geometry_msgs::msg::Point> & footprint);
  void updateFootprint(
    const std::vector<geometry_msgs::msg::Point> & footprint, double resolution);
  void packObstacles(const nav2_costmap_2d::Costmap2D & costmap, bool track_unknown);
  void computeClearance(
    const nav2_costmap_2d::Costmap2D & costmap, float limit, bool track_unknown);

  std::array<FootprintMask, yaw_bins_> footprint_masks_;
  std::vector<geometry_msgs::msg::Point> broad_cached_footprint_;
  std::vector<std::array<float, 2>> broad_offsets_;
  std::array<std::array<float, 2>, 3> broad_circles_{};
  float broad_circle_radius_{0.0f};
  float broad_footprint_radius_{0.0f};
  float broad_circumradius_{0.0f};
  float footprint_length_{1.0f};
  bool broad_cached_consider_footprint_{false};
  bool broad_initialized_{false};
  std::vector<geometry_msgs::msg::Point> cached_footprint_;
  std::vector<geometry_msgs::msg::Point> inner_footprint_;
  std::vector<std::array<float, 2>> inner_offsets_;
  double footprint_resolution_{0.0};
  float cached_padding_{0.0f};
  double inner_radius_{0.0};
  bool footprint_contains_origin_{false};

  std::vector<uint64_t> obstacle_words_;
  size_t obstacle_stride_{0};
  bool obstacles_packed_{false};
  bool used_exact_fallback_{false};
  std::vector<float> batch_costs_;
  std::vector<uint8_t> feasible_flags_;
  std::vector<size_t> collided_rollouts_;
  std::vector<float> lethal_distances_;
  size_t cached_solve_sequence_{0};
  double cached_resolution_{0.0};
  double cached_origin_x_{0.0};
  double cached_origin_y_{0.0};
  size_t cached_width_{0};
  size_t cached_height_{0};
  float cached_limit_{0.0f};
  bool cached_track_unknown_{false};
  bool has_hard_obstacles_{false};
  bool has_soft_terrain_{false};
  float weight_;
  float collision_cost_;
  float critical_cost_;
  float terrain_cost_weight_;
  float clearance_margin_;
  float clearance_weight_;
  float near_goal_distance_;
  float lazy_exact_fallback_ratio_;
  float soft_footprint_padding_;
  float soft_padding_cost_;
  double max_vertical_distance_;
  bool consider_footprint_;
  int trajectory_point_step_;
  int power_;
};

}  // namespace gmppi_local_planner::critics

#endif  // GMPPI_LOCAL_PLANNER__CRITICS__TERRAIN_25D_CRITIC_HPP_
