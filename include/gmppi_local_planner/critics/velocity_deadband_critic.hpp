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

#ifndef GMPPI_LOCAL_PLANNER__CRITICS__VELOCITY_DEADBAND_CRITIC_HPP_
#define GMPPI_LOCAL_PLANNER__CRITICS__VELOCITY_DEADBAND_CRITIC_HPP_

#include <vector>

#include "gmppi_local_planner/critic_function.hpp"
#include "gmppi_local_planner/models/state.hpp"
#include "gmppi_local_planner/tools/utils.hpp"

namespace gmppi_local_planner::critics
{

/**
 * @class gmppi_local_planner::critics::VelocityDeadbandCritic
 * @brief Critic objective function for enforcing feasible constraints
 */
class VelocityDeadbandCritic : public CriticFunction
{
public:
  /**
   * @brief Initialize critic
   */
  void initialize() override;

  /**
   * @brief Evaluate cost related to goal following
   *
   * @param costs [out] add reference cost values to this tensor
   */
  void score(CriticData & data) override;

protected:
  unsigned int power_{0};
  float weight_{0};
  std::vector<float> deadband_velocities_{0.0f, 0.0f, 0.0f};
};

}  // namespace gmppi_local_planner::critics

#endif  // GMPPI_LOCAL_PLANNER__CRITICS__VELOCITY_DEADBAND_CRITIC_HPP_
