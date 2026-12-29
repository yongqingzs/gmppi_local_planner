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

inline double interpolateEnvelope(
  double speed,
  const std::vector<double> & speed_samples,
  const std::vector<double> & value_samples) noexcept
{
  if (speed <= speed_samples.front()) {
    return value_samples.front();
  }
  for (std::size_t i = 1; i < speed_samples.size(); ++i) {
    if (speed <= speed_samples[i]) {
      const double fraction =
        (speed - speed_samples[i - 1]) / (speed_samples[i] - speed_samples[i - 1]);
      return value_samples[i - 1] + fraction * (value_samples[i] - value_samples[i - 1]);
    }
  }
  return value_samples.back();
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
  std::vector<double> lateral_forward_speed_samples{0.0, 0.8, 1.0};
  std::vector<double> lateral_speed_samples{0.5, 0.5, 0.0};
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
    if (lateral_forward_speed_samples.empty() ||
      lateral_forward_speed_samples.size() != lateral_speed_samples.size())
    {
      throw std::invalid_argument(
              "MotionProfile '" + name + "' requires matching nonempty lateral sample arrays");
    }
    if (!std::all_of(
        lateral_forward_speed_samples.begin(), lateral_forward_speed_samples.end(),
        nonneg_double) ||
      !std::all_of(
        lateral_speed_samples.begin(), lateral_speed_samples.end(), nonneg_double) ||
      std::adjacent_find(
        lateral_forward_speed_samples.begin(), lateral_forward_speed_samples.end(),
        [](double first, double second) {return first >= second;}) !=
      lateral_forward_speed_samples.end() ||
      std::adjacent_find(
        lateral_speed_samples.begin(), lateral_speed_samples.end(),
        [](double first, double second) {return first < second;}) !=
      lateral_speed_samples.end())
    {
      throw std::invalid_argument(
              "MotionProfile '" + name +
              "' lateral samples must be finite, nonnegative, strictly increasing in speed, "
              "and nonincreasing in limit");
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
      yaw_forward_speed_samples.end() ||
      std::adjacent_find(
        yaw_rate_samples.begin(), yaw_rate_samples.end(),
        [](double first, double second) {return first < second;}) !=
      yaw_rate_samples.end())
    {
      throw std::invalid_argument(
              "MotionProfile '" + name +
              "' yaw samples must be finite, nonnegative, strictly increasing in speed, "
              "and nonincreasing in limit");
    }
    if (!detail::isFiniteFloat(clearance_scale) || clearance_scale <= 0.0f) {
      throw std::invalid_argument(
              "MotionProfile '" + name + "' clearance_scale must be finite and > 0");
    }
  }

  double maxPlanarSpeed() const noexcept
  {
    const double vx_cap = std::max(0.0, static_cast<double>(constraints.vx_max));
    const double vy_cap = std::max(0.0, static_cast<double>(constraints.vy));
    const auto eval = [&](double vx) noexcept {
        const double vy = std::min(
          detail::interpolateEnvelope(vx, lateral_forward_speed_samples, lateral_speed_samples),
          vy_cap);
        return std::hypot(vx, vy);
      };
    // On each linear segment vy(vx) = a*vx + b, vx^2 + vy(vx)^2 is convex, so the global maximum
    // over [0, vx_cap] is attained at an endpoint or an interior sample knot.
    double best = std::max(eval(0.0), eval(vx_cap));
    for (const double sample : lateral_forward_speed_samples) {
      if (sample > 0.0 && sample < vx_cap) {
        best = std::max(best, eval(sample));
      }
    }
    return best;
  }
};

}  // namespace gmppi_local_planner::models

#endif  // GMPPI_LOCAL_PLANNER__MODELS__MOTION_PROFILE_HPP_
