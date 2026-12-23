// Copyright 2026 mppi_local_planner contributors
// SPDX-License-Identifier: MIT

#ifndef MPPI_LOCAL_PLANNER__MODELS__EFFECTIVE_SPEED_HPP_
#define MPPI_LOCAL_PLANNER__MODELS__EFFECTIVE_SPEED_HPP_

#include <cmath>

namespace mppi_local_planner::models
{

struct EffectiveSpeedLimits
{
  float linear{0.0f};  // m/s
  float angular{0.0f};  // rad/s

  bool enabled() const noexcept {return linear > 0.0f || angular > 0.0f;}
};

// Apply only to kinematic output. Keep the underlying control continuous.
inline void applyEffectiveSpeedDeadzone(
  float & vx, float & vy, float & wz, const EffectiveSpeedLimits & limits) noexcept
{
  if (limits.linear > 0.0f && std::abs(vx) < limits.linear &&
    std::abs(vy) < limits.linear && std::hypot(vx, vy) < limits.linear)
  {
    vx = 0.0f;
    vy = 0.0f;
  }
  if (limits.angular > 0.0f && std::abs(wz) < limits.angular) {
    wz = 0.0f;
  }
}

}  // namespace mppi_local_planner::models

#endif  // MPPI_LOCAL_PLANNER__MODELS__EFFECTIVE_SPEED_HPP_
