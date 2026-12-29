// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#ifndef GMPPI_LOCAL_PLANNER__MODELS__EFFECTIVE_SPEED_HPP_
#define GMPPI_LOCAL_PLANNER__MODELS__EFFECTIVE_SPEED_HPP_

#include <cmath>

namespace gmppi_local_planner::models
{

struct EffectiveSpeedLimits
{
  float linear{0.0f};  // m/s
  float angular{0.0f};  // rad/s

  bool enabled() const noexcept {return linear > 0.0f || angular > 0.0f;}
};

// Apply startup deadzone only to kinematic output; keep the underlying control continuous.
// Once planar linear speed is active, small angular corrections pass through unclipped.
inline void applyEffectiveSpeedDeadzone(
  float & vx, float & vy, float & wz, const EffectiveSpeedLimits & limits) noexcept
{
  const bool linear_in_deadzone = limits.linear > 0.0f ?
    (std::abs(vx) < limits.linear && std::abs(vy) < limits.linear &&
    std::hypot(vx, vy) < limits.linear) :
    (vx == 0.0f && vy == 0.0f);
  if (linear_in_deadzone) {
    vx = 0.0f;
    vy = 0.0f;
    if (limits.angular > 0.0f && std::abs(wz) < limits.angular) {
      wz = 0.0f;
    }
  }
}

}  // namespace gmppi_local_planner::models

#endif  // GMPPI_LOCAL_PLANNER__MODELS__EFFECTIVE_SPEED_HPP_
