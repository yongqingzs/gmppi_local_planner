// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#ifndef GMPPI_LOCAL_PLANNER__MODELS__MOTION_PROFILE_HPP_
#define GMPPI_LOCAL_PLANNER__MODELS__MOTION_PROFILE_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "gmppi_local_planner/models/constraints.hpp"
#include "gmppi_local_planner/models/effective_speed.hpp"

namespace gmppi_local_planner::models
{

namespace detail
{

inline bool isFiniteFloat(float value) noexcept
{
  static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & 0x7f800000U) != 0x7f800000U;
}

inline bool isFiniteDouble(double value) noexcept
{
  static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
}

}  // namespace detail

/**
 * @struct gmppi_local_planner::models::MotionProfile
 * @brief Immutable snapshot of motion limits, envelope, sampling noise, and clearance scaling.
 */
struct MotionProfile
{
  std::string name{"normal"};
  ControlConstraints constraints{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  EffectiveSpeedLimits effective_speed{};
  SamplingStd sampling_std{0.0f, 0.0f, 0.0f};
  // <= 0.0f disables the forward-speed cutoff on lateral speed.
  float lateral_zero_above_speed{1.0f};
  std::vector<double> yaw_forward_speed_samples{0.0, 1.0, 2.0};
  std::vector<double> yaw_rate_samples{1.5, 1.0, 0.5};
  float clearance_scale{1.0f};

  void validate() const
  {
    const auto nonneg_float = [](float value) noexcept {
        return detail::isFiniteFloat(value) && value >= 0.0f;
      };
    const auto nonneg_double = [](double value) noexcept {
        return detail::isFiniteDouble(value) && value >= 0.0;
      };

    if (name.empty()) {
      throw std::invalid_argument("MotionProfile name must be nonempty");
    }
    if (!detail::isFiniteFloat(constraints.vx_max) ||
      !detail::isFiniteFloat(constraints.vx_min) ||
      constraints.vx_min > constraints.vx_max ||
      !nonneg_float(constraints.vy) ||
      !nonneg_float(constraints.wz) ||
      !nonneg_float(constraints.ax_max) ||
      !detail::isFiniteFloat(constraints.ax_min) || constraints.ax_min > 0.0f ||
      !nonneg_float(constraints.ay_max) ||
      !detail::isFiniteFloat(constraints.ay_min) || constraints.ay_min > 0.0f ||
      !nonneg_float(constraints.az_max))
    {
      throw std::invalid_argument(
              "MotionProfile '" + name + "' has invalid control constraints");
    }
    if (!nonneg_float(effective_speed.linear) || !nonneg_float(effective_speed.angular)) {
      throw std::invalid_argument(
              "MotionProfile '" + name + "' has invalid effective speed limits");
    }
    if (!nonneg_float(sampling_std.vx) || !nonneg_float(sampling_std.vy) ||
      !nonneg_float(sampling_std.wz))
    {
      throw std::invalid_argument(
              "MotionProfile '" + name + "' has invalid sampling_std values");
    }
    if (!nonneg_float(lateral_zero_above_speed)) {
      throw std::invalid_argument(
              "MotionProfile '" + name + "' lateral_zero_above_speed must be finite and >= 0");
    }
    if (yaw_forward_speed_samples.empty() ||
      yaw_forward_speed_samples.size() != yaw_rate_samples.size())
    {
      throw std::invalid_argument(
              "MotionProfile '" + name + "' requires matching nonempty yaw sample arrays");
    }
    if (!std::all_of(
        yaw_forward_speed_samples.begin(), yaw_forward_speed_samples.end(), nonneg_double) ||
      !std::all_of(yaw_rate_samples.begin(), yaw_rate_samples.end(), nonneg_double) ||
      std::adjacent_find(
        yaw_forward_speed_samples.begin(), yaw_forward_speed_samples.end(),
        [](double first, double second) {return first >= second;}) !=
      yaw_forward_speed_samples.end())
    {
      throw std::invalid_argument(
              "MotionProfile '" + name +
              "' yaw samples must be finite, nonnegative, and strictly increasing in speed");
    }
    if (!detail::isFiniteFloat(clearance_scale) || clearance_scale <= 0.0f) {
      throw std::invalid_argument(
              "MotionProfile '" + name + "' clearance_scale must be finite and > 0");
    }
  }

  double maxPlanarSpeed() const noexcept
  {
    const double vx = std::max(0.0, static_cast<double>(constraints.vx_max));
    if (lateral_zero_above_speed > 0.0f) {
      return vx;
    }
    const double vy = std::max(0.0, static_cast<double>(constraints.vy));
    return std::hypot(vx, vy);
  }
};

}  // namespace gmppi_local_planner::models

#endif  // GMPPI_LOCAL_PLANNER__MODELS__MOTION_PROFILE_HPP_
