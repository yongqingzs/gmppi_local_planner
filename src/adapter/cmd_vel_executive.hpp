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

  struct JerkLimits
  {
    float vx{0.0f};  // m/s^3 (<= 0 disables jerk limiting)
    float vy{0.0f};  // m/s^3
    float wz{0.0f};  // rad/s^3
  };

  struct Limits
  {
    models::ControlConstraints constraints;
    std::shared_ptr<const OmniEnvelopeMotionModel> model;
    double speed_cap;
    double deadzone_x;
    double deadzone_y;
    double min_effective_speed;
    models::EffectiveSpeedLimits effective_speed;
    JerkLimits jerk_limits{};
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
      last_accel_ = {};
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
    const float step_dt = (last_tick_at_ != Clock::time_point{} && now > last_tick_at_) ?
      std::clamp(std::chrono::duration<float>(now - last_tick_at_).count(), 0.005f, 0.05f) : dt;
    const auto next_cmd = next(now, step_dt);
    last_tick_at_ = now;
    last_accel_ = {
      (next_cmd.vx - last_.vx) / step_dt,
      (next_cmd.vy - last_.vy) / step_dt,
      (next_cmd.wz - last_.wz) / step_dt};
    last_ = next_cmd;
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
    last_tick_at_ = {};
    sequence_.reset(0);
    last_ = {};
    last_accel_ = {};
    failed_ = false;
  }

  void expirePlan(Clock::time_point now)
  {
    if (planned_at_ != Clock::time_point{} && now - planned_at_ >= plan_timeout) {
      clearPlan();
    }
  }

  static float slew(
    float target, float previous, float braking, float accelerating, float step_dt)
  {
    return std::clamp(target, previous + step_dt * (previous > 0.0f ? braking : -accelerating),
      previous + step_dt * (previous < 0.0f ? -braking : accelerating));
  }

  static float limitJerk(
    float target, float previous, float prev_accel, float max_jerk, float step_dt)
  {
    if (max_jerk <= 0.0f) {
      return target;
    }
    const double dt_d = static_cast<double>(step_dt);
    const double da_max = static_cast<double>(max_jerk) * dt_d;
    const double error = static_cast<double>(target) - static_cast<double>(previous);
    const double abs_error = std::abs(error);
    const double step_v = da_max * dt_d;
    // Exact discrete braking bound: for a = (n + f) * da_max with integer n >= 0 and f in [0, 1),
    // the minimum velocity change to decelerate to a = 0 at max_jerk is
    // S(a) = (n + 1) * (a - 0.5 * n * da_max) * step_dt, which is continuous and piecewise linear.
    // Solving S(a_brake) = |error| yields zero overshoot and exact convergence.
    const double n = std::floor(0.5 * (-1.0 + std::sqrt(1.0 + 8.0 * abs_error / step_v)));
    const double a_brake = abs_error / ((n + 1.0) * dt_d) + 0.5 * n * da_max;
    const double a_mag = std::min(abs_error / dt_d, a_brake);
    const double desired_accel = std::copysign(a_mag, error);
    const double limited_accel = std::clamp(
      desired_accel,
      static_cast<double>(prev_accel) - da_max,
      static_cast<double>(prev_accel) + da_max);
    return previous + static_cast<float>(limited_accel * dt_d);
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

  models::Control next(Clock::time_point now, float step_dt)
  {
    const auto & c = limits_.constraints;
    if (failed_) {
      return bound({slew(0.0f, last_.vx, c.ax_min, c.ax_max, step_dt),
                 slew(0.0f, last_.vy, c.ay_min, c.ay_max, step_dt),
                 slew(0.0f, last_.wz, -c.az_max, c.az_max, step_dt)});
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
    const float fraction = static_cast<float>(position - static_cast<double>(first));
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
      const auto remaining_speed = std::max(0.0f, std::abs(last_.vx) + step_dt * c.ax_min);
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

    const auto & j = limits_.jerk_limits;
    target.vx = limitJerk(target.vx, last_.vx, last_accel_.vx, j.vx, step_dt);
    target.vy = limitJerk(target.vy, last_.vy, last_accel_.vy, j.vy, step_dt);
    target.wz = limitJerk(target.wz, last_.wz, last_accel_.wz, j.wz, step_dt);

    // Slew through the deadzone on ramps. Enforce the hard limits again if they changed.
    if (limits_.model) {
      return bound(limits_.model->projectCommand(target, last_, c, step_dt));
    }
    return bound({slew(target.vx, last_.vx, c.ax_min, c.ax_max, step_dt),
               slew(target.vy, last_.vy, c.ay_min, c.ay_max, step_dt),
               slew(target.wz, last_.wz, -c.az_max, c.az_max, step_dt)});
  }

  std::mutex mutex_;
  Limits limits_{};
  models::ControlSequence sequence_;
  models::Control last_{};
  models::Control last_accel_{};
  Clock::time_point planned_at_{};
  Clock::time_point last_tick_at_{};
  double model_dt_{};
  bool outside_goal_{false};
  bool enabled_{false};
  bool failed_{false};
};

}  // namespace gmppi_local_planner::adapter

#endif  // ADAPTER__CMD_VEL_EXECUTIVE_HPP_
