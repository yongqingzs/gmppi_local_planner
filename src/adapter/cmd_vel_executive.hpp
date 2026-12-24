// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#ifndef ADAPTER__CMD_VEL_EXECUTIVE_HPP_
#define ADAPTER__CMD_VEL_EXECUTIVE_HPP_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "geometry_msgs/msg/twist.hpp"
#include "gmppi_local_planner/models/effective_speed.hpp"
#include "gmppi_local_planner/omni_envelope_motion_model.hpp"

namespace gmppi_local_planner::adapter
{

class CmdVelExecutive
{
public:
  using Clock = std::chrono::steady_clock;
  static constexpr auto period = std::chrono::milliseconds(20);

  struct Limits
  {
    models::ControlConstraints constraints;
    std::shared_ptr<const OmniEnvelopeMotionModel> model;
    double speed_cap;
    double deadzone_x;
    double deadzone_y;
    double min_effective_speed;
    models::EffectiveSpeedLimits effective_speed;
  };

  void updateLimits(Limits limits)
  {
    const std::scoped_lock lock(mutex_);
    limits_ = std::move(limits);
  }

  void accept(
    const models::ControlSequence & sequence, double model_dt, bool outside_goal,
    Clock::time_point now = Clock::now())
  {
    const auto finite = [](const auto & axis) {
        return std::all_of(axis.begin(), axis.end(), [](float v) {return finiteFloat(v);});
      };
    const auto steps = sequence.vx.size();
    if (steps == 0 || sequence.vy.size() != steps || sequence.wz.size() != steps ||
      !finiteDouble(model_dt) || model_dt <= 0.0 ||
      !finite(sequence.vx) || !finite(sequence.vy) || !finite(sequence.wz))
    {
      throw std::runtime_error("invalid MPPI control sequence");
    }

    const std::scoped_lock lock(mutex_);
    if (limits_.effective_speed.enabled()) {
      expirePlan(now);
    }
    sequence_ = sequence;
    model_dt_ = model_dt;
    outside_goal_ = outside_goal;
    planned_at_ = now;
    failed_ = false;
  }

  void fail()
  {
    const std::scoped_lock lock(mutex_);
    sequence_.reset(0);
    planned_at_ = {};
    // Keep the legacy failure ramp when the unified model is disabled.
    failed_ = !limits_.effective_speed.enabled();
    if (!failed_) {
      last_ = {};
    }
  }

  void reset()
  {
    const std::scoped_lock lock(mutex_);
    if (limits_.effective_speed.enabled()) {
      clearPlan();
    }
  }

  geometry_msgs::msg::Twist planningSpeed(
    geometry_msgs::msg::Twist odom, Clock::time_point now = Clock::now())
  {
    const std::scoped_lock lock(mutex_);
    if (!enabled_ || failed_) {
      return odom;
    }
    expirePlan(now);
    if (planned_at_ == Clock::time_point{} || !limits_.effective_speed.enabled()) {
      return odom;
    }
    const float tau = std::chrono::duration<float>(plan_timeout).count();
    const auto & c = limits_.constraints;
    if (c.ax_max > 0.0f && c.ax_min < 0.0f) {
      const auto odom_vx = static_cast<float>(odom.linear.x);
      const float lo = odom_vx + tau * (odom_vx > 0.0f ? c.ax_min : -c.ax_max);
      const float hi = odom_vx + tau * (odom_vx < 0.0f ? -c.ax_min : c.ax_max);
      odom.linear.x = std::clamp(last_.vx, lo, hi);
    }
    if (c.ay_max > 0.0f && c.ay_min < 0.0f) {
      const auto odom_vy = static_cast<float>(odom.linear.y);
      const float lo = odom_vy + tau * (odom_vy > 0.0f ? c.ay_min : -c.ay_max);
      const float hi = odom_vy + tau * (odom_vy < 0.0f ? -c.ay_min : c.ay_max);
      odom.linear.y = std::clamp(last_.vy, lo, hi);
    }
    if (c.az_max > 0.0f) {
      const auto odom_wz = static_cast<float>(odom.angular.z);
      odom.angular.z = std::clamp(last_.wz, odom_wz - tau * c.az_max, odom_wz + tau * c.az_max);
    }
    return odom;
  }

  template<typename Publish>
  void stop(Publish publish, bool deactivate = false)
  {
    const std::scoped_lock lock(mutex_);
    clearPlan();
    enabled_ = !deactivate;
    publish(geometry_msgs::msg::Twist{});
  }

  template<typename Publish>
  void tick(Publish publish, Clock::time_point now = Clock::now())
  {
    const std::scoped_lock lock(mutex_);
    if (!enabled_) {
      return;
    }
    last_ = next(now);
    auto output = last_;
    if (limits_.effective_speed.enabled()) {
      models::applyEffectiveSpeedDeadzone(output.vx, output.vy, output.wz, limits_.effective_speed);
    }
    geometry_msgs::msg::Twist command;
    command.linear.x = output.vx;
    command.linear.y = output.vy;
    command.angular.z = output.wz;
    publish(command);
  }

private:
  static bool finiteFloat(float value)
  {
    static_assert(sizeof(float) == sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000U) != 0x7f800000U;
  }

  static bool finiteDouble(double value)
  {
    static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
  }

  static constexpr float dt = std::chrono::duration<float>(period).count();
  static constexpr auto plan_timeout = std::chrono::milliseconds(300);

  void clearPlan()
  {
    planned_at_ = {};
    sequence_.reset(0);
    last_ = {};
    failed_ = false;
  }

  void expirePlan(Clock::time_point now)
  {
    if (planned_at_ != Clock::time_point{} && now - planned_at_ >= plan_timeout) {
      clearPlan();
    }
  }

  static float slew(float target, float previous, float braking, float accelerating)
  {
    return std::clamp(target, previous + dt * (previous > 0.0f ? braking : -accelerating),
      previous + dt * (previous < 0.0f ? -braking : accelerating));
  }

  models::Control bound(models::Control command) const
  {
    const auto & c = limits_.constraints;
    command.vx = std::clamp(command.vx, c.vx_min, c.vx_max);
    command.vy = std::clamp(command.vy, -c.vy, c.vy);
    command.wz = std::clamp(command.wz, -c.wz, c.wz);
    const double speed = std::hypot(command.vx, command.vy);
    if (speed > limits_.speed_cap) {
      command.vx *= limits_.speed_cap / speed;
      command.vy *= limits_.speed_cap / speed;
    }
    return limits_.model ? limits_.model->clampCommand(command) : command;
  }

  models::Control next(Clock::time_point now)
  {
    const auto & c = limits_.constraints;
    if (failed_) {
      return bound({slew(0.0f, last_.vx, c.ax_min, c.ax_max),
                 slew(0.0f, last_.vy, c.ay_min, c.ay_max),
                 slew(0.0f, last_.wz, -c.az_max, c.az_max)});
    }
    expirePlan(now);
    if (planned_at_ == Clock::time_point{}) {
      return {};
    }
    const double age = std::chrono::duration<double>(
      std::max(now, planned_at_) - planned_at_).count();
    const double position = std::min(age / model_dt_, static_cast<double>(sequence_.vx.size() - 1));
    const auto first = static_cast<std::size_t>(position);
    const auto second = std::min(first + 1, sequence_.vx.size() - 1);
    const float fraction = position - first;
    const auto sample = [&](const auto & axis) {
        return axis(first) + fraction * (axis(second) - axis(first));
      };
    auto target = bound({sample(sequence_.vx), sample(sequence_.vy), sample(sequence_.wz)});
    const bool legacy = !limits_.effective_speed.enabled();
    if (legacy) {
      if (std::abs(target.vx) < limits_.deadzone_x) {
        target.vx = 0.0f;
      }
      if (std::abs(target.vy) < limits_.deadzone_y) {
        target.vy = 0.0f;
      }
    }

    if (age >= 0.15) {
      const auto remaining_speed = std::max(0.0f, std::abs(last_.vx) + dt * c.ax_min);
      target.vx = last_.vx >= 0.0f ? std::clamp(target.vx, 0.0f, remaining_speed) :
        std::clamp(target.vx, -remaining_speed, 0.0f);
      const auto fade = static_cast<float>(std::clamp((0.30 - age) / 0.20, 0.0, 1.0));
      target.vy *= fade;
      target.wz *= fade;
    } else {
      if (legacy && limits_.min_effective_speed > 0.0 &&
        limits_.min_effective_speed <= limits_.speed_cap && outside_goal_ &&
        std::abs(target.wz) < 0.25 && std::abs(target.vx) >= limits_.deadzone_x)
      {
        const double speed = std::hypot(target.vx, target.vy);
        if (speed > 1e-4 && speed < limits_.min_effective_speed) {
          const auto scale = limits_.min_effective_speed / speed;
          target = bound({static_cast<float>(target.vx * scale),
                static_cast<float>(target.vy * scale), target.wz});
        }
      }
    }

    // Slew through the deadzone on ramps. Enforce the hard limits again if they changed.
    if (limits_.model) {
      return bound(limits_.model->projectCommand(target, last_, c, dt));
    }
    return bound({slew(target.vx, last_.vx, c.ax_min, c.ax_max),
               slew(target.vy, last_.vy, c.ay_min, c.ay_max),
               slew(target.wz, last_.wz, -c.az_max, c.az_max)});
  }

  std::mutex mutex_;
  Limits limits_{};
  models::ControlSequence sequence_;
  models::Control last_{};
  Clock::time_point planned_at_{};
  double model_dt_{};
  bool outside_goal_{false};
  bool enabled_{false};
  bool failed_{false};
};

}  // namespace gmppi_local_planner::adapter

#endif  // ADAPTER__CMD_VEL_EXECUTIVE_HPP_
