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

#ifndef GMPPI_LOCAL_PLANNER__CRITIC_DATA_HPP_
#define GMPPI_LOCAL_PLANNER__CRITIC_DATA_HPP_

#include <cstddef>
#include <memory>
#include <vector>

// xtensor creates warnings that needs to be ignored as we are building with -Werror
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
#include <xtensor/xtensor.hpp>
#pragma GCC diagnostic pop

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_core/goal_checker.hpp"
#include "gmppi_local_planner/models/motion_profile.hpp"
#include "gmppi_local_planner/models/state.hpp"
#include "gmppi_local_planner/models/trajectories.hpp"
#include "gmppi_local_planner/models/path.hpp"
#include "gmppi_local_planner/motion_models.hpp"


namespace gmppi_local_planner
{

/**
 * @struct gmppi_local_planner::CriticData
 * @brief Data to pass to critics for scoring, including state, trajectories,
 * pruned path, global goal, costs, and important parameters to share
 */
struct CriticData
{
  const models::State & state;
  const models::Trajectories & trajectories;
  const models::Path & path;
  const geometry_msgs::msg::Pose & goal;

  xt::xtensor<float, 1> & costs;
  float & model_dt;

  bool fail_flag;
  nav2_core::GoalChecker * goal_checker;
  std::shared_ptr<MotionModel> motion_model;
  std::optional<std::vector<bool>> path_pts_valid;
  std::optional<size_t> furthest_reached_path_point;
  size_t iteration{0};
  // Advanced once per control request, including requests in which a critic is skipped.
  size_t solve_sequence{0};
  std::optional<double> measured_planar_speed{std::nullopt};
  std::shared_ptr<const models::MotionProfile> motion_profile{};
  size_t active_batch_size{0};
  size_t deterministic_start_row{0};
  size_t deterministic_feasible_count{0};
};

}  // namespace gmppi_local_planner

#endif  // GMPPI_LOCAL_PLANNER__CRITIC_DATA_HPP_
