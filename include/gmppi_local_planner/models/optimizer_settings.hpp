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

#ifndef GMPPI_LOCAL_PLANNER__MODELS__OPTIMIZER_SETTINGS_HPP_
#define GMPPI_LOCAL_PLANNER__MODELS__OPTIMIZER_SETTINGS_HPP_

#include <cstddef>
#include "gmppi_local_planner/models/constraints.hpp"
#include "gmppi_local_planner/models/effective_speed.hpp"

namespace gmppi_local_planner::models
{

/**
 * @struct gmppi_local_planner::models::OptimizerSettings
 * @brief Settings for the optimizer to use
 */
struct OptimizerSettings
{
  models::ControlConstraints base_constraints{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  models::ControlConstraints constraints{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  EffectiveSpeedLimits effective_speed;
  models::SamplingStd sampling_std{0.0f, 0.0f, 0.0f};
  float model_dt{0.0f};
  float temperature{0.0f};
  float ess_target{0.0f};
  float ess_temp_min{0.03f};
  float ess_temp_max{0.25f};
  float gamma{0.0f};
  unsigned int batch_size{0u};
  int frenet_samples{0};
  float frenet_offset{0.30f};
  float frenet_lateral_acceleration{1.5f};
  int deterministic_straight_samples{0};
  int deterministic_turn_samples{0};
  unsigned int time_steps{0u};
  unsigned int iteration_count{0u};
  bool shift_control_sequence{false};
  size_t retry_attempt_limit{0};
  bool open_loop{false};
};

}  // namespace gmppi_local_planner::models

#endif  // GMPPI_LOCAL_PLANNER__MODELS__OPTIMIZER_SETTINGS_HPP_
