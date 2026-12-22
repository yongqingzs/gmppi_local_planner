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


#ifndef MPPI_LOCAL_PLANNER__D1M_TURN_FEASIBLE_MOTION_MODEL_HPP_
#define MPPI_LOCAL_PLANNER__D1M_TURN_FEASIBLE_MOTION_MODEL_HPP_

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "mppi_local_planner/motion_models.hpp"

namespace mppi_local_planner
{

class D1MTurnFeasibleMotionModel : public MotionModel
{
public:
  explicit D1MTurnFeasibleMotionModel(ParametersHandler * param_handler, const std::string & name)
  {
    auto getParam = param_handler->getParamGetter(name + ".D1MTurnFeasible");
    constexpr auto fixed = ParameterType::Static;
    getParam(lateral_zero_above_speed_, "lateral_zero_above_speed", 1.0, fixed);
    getParam(max_lateral_speed_, "max_lateral_speed", 0.5, fixed);
    getParam(
      yaw_forward_speed_samples_, "yaw_forward_speed_samples",
      std::vector<double>{0.0, 1.0, 2.0}, fixed);
    getParam(yaw_rate_samples_, "yaw_rate_samples", std::vector<double>{1.5, 1.0, 0.5}, fixed);
    getParam(stair_max_forward_speed_, "stair_max_forward_speed", 1.0, fixed);
    getParam(stair_max_lateral_speed_, "stair_max_lateral_speed", 0.5, fixed);
    getParam(stair_max_yaw_rate_, "stair_max_yaw_rate", 1.0, fixed);
    bool stair_mode = false;
    getParam(stair_mode, "stair_mode_enabled", false, fixed);
    setStairMode(stair_mode);

    if (yaw_forward_speed_samples_.empty() ||
      yaw_forward_speed_samples_.size() != yaw_rate_samples_.size())
    {
      throw std::invalid_argument("D1MTurnFeasible requires matching nonempty yaw sample arrays");
    }

    const auto valid_limit = [](double value) {return std::isfinite(value) && value >= 0.0;};
    if (!valid_limit(lateral_zero_above_speed_) || !valid_limit(max_lateral_speed_) ||
      !valid_limit(stair_max_forward_speed_) || !valid_limit(stair_max_lateral_speed_) ||
      !valid_limit(stair_max_yaw_rate_) ||
      !std::all_of(yaw_forward_speed_samples_.begin(), yaw_forward_speed_samples_.end(),
      valid_limit) ||
      !std::all_of(yaw_rate_samples_.begin(), yaw_rate_samples_.end(), valid_limit) ||
      std::adjacent_find(
        yaw_forward_speed_samples_.begin(), yaw_forward_speed_samples_.end(),
        [](double first, double second) {return first >= second;}) !=
      yaw_forward_speed_samples_.end())
    {
      throw std::invalid_argument(
              "D1MTurnFeasible limits must be finite and nonnegative, with strictly increasing "
              "yaw forward speed samples");
    }
  }

  bool isHolonomic() override {return true;}

  void setStairMode(bool enabled) noexcept {stair_mode_.store(enabled, std::memory_order_relaxed);}
  bool isStairMode() const noexcept {return stair_mode_.load(std::memory_order_relaxed);}

  void applyConstraints(models::ControlSequence & control_sequence) override
  {
    const bool stair_mode = isStairMode();
    for (std::size_t i = 0; i < control_sequence.vx.size(); ++i) {
      float & vx = control_sequence.vx(i);
      if (stair_mode) {
        vx = clampMagnitude(vx, stair_max_forward_speed_);
      }
      control_sequence.vy(i) = clampMagnitude(
        control_sequence.vy(i), lateralLimit(vx, stair_mode));
      control_sequence.wz(i) = clampMagnitude(
        control_sequence.wz(i), stair_mode ? stair_max_yaw_rate_ : yawLimit(vx));
    }
  }

  // Apply the same D1M envelope to a controller step anchored at its last command.
  models::Control projectCommand(
    models::Control target, models::Control previous, const models::ControlConstraints & limits,
    float dt) const
  {
    const auto forward = accelerationRange(previous.vx, dt * limits.ax_min, dt * limits.ax_max);
    const auto lateral = accelerationRange(previous.vy, dt * limits.ay_min, dt * limits.ay_max);
    const float yaw_delta = dt * limits.az_max;
    return projectStep(target, previous.vx, forward, lateral,
      {previous.wz - yaw_delta, previous.wz + yaw_delta}, isStairMode());
  }

  models::Control clampCommand(models::Control command) const
  {
    const bool stairs = isStairMode();
    if (stairs) {
      command.vx = clampMagnitude(command.vx, stair_max_forward_speed_);
    }
    command.vy = clampMagnitude(command.vy, lateralLimit(command.vx, stairs));
    command.wz = clampMagnitude(command.wz, stairs ? stair_max_yaw_rate_ : yawLimit(command.vx));
    return command;
  }

  void predict(models::State & state) override
  {
    const auto steps = state.vx.shape(1);
    if (steps == 0) {
      return;
    }

    const bool stair_mode = isStairMode();
    const float max_delta_vx = model_dt_ * control_constraints_.ax_max;
    const float min_delta_vx = model_dt_ * control_constraints_.ax_min;
    const float max_delta_vy = model_dt_ * control_constraints_.ay_max;
    const float min_delta_vy = model_dt_ * control_constraints_.ay_min;
    const float max_delta_wz = model_dt_ * control_constraints_.az_max;

    for (std::size_t i = 0; i < state.vx.shape(0); ++i) {
      float vx = state.vx(i, 0);
      float vy = state.vy(i, 0);
      float wz = state.wz(i, 0);
      for (std::size_t j = 0; j < steps; ++j) {
        const auto forward = accelerationRange(vx, min_delta_vx, max_delta_vx);
        const auto lateral = accelerationRange(vy, min_delta_vy, max_delta_vy);
        const VelocityRange yaw{wz - max_delta_wz, wz + max_delta_wz};

        const auto result = projectStep(
          {state.cvx(i, j), state.cvy(i, j), state.cwz(i, j)}, vx,
          forward, lateral, yaw, stair_mode);
        vx = result.vx;
        vy = result.vy;
        wz = result.wz;

        state.cvx(i, j) = vx;
        state.cvy(i, j) = vy;
        state.cwz(i, j) = wz;
        if (j + 1 < steps) {
          state.vx(i, j + 1) = vx;
          state.vy(i, j + 1) = vy;
          state.wz(i, j + 1) = wz;
        }
      }
    }
  }

private:
  struct VelocityRange
  {
    float min;
    float max;

    float clamp(float value) const {return std::clamp(value, min, max);}
  };

  static VelocityRange accelerationRange(float previous, float min_delta, float max_delta)
  {
    return {
      previous + (previous > 0.0f ? min_delta : -max_delta),
      previous + (previous < 0.0f ? -min_delta : max_delta)
    };
  }

  static float clampMagnitude(float value, float limit)
  {
    return std::clamp(value, -limit, limit);
  }

  models::Control projectStep(
    models::Control target, float previous_vx, VelocityRange forward, VelocityRange lateral,
    VelocityRange yaw, bool stair_mode) const
  {
    float vx = forward.clamp(target.vx);
    if (stair_mode) {
      vx = clampMagnitude(vx, stair_max_forward_speed_);
    }
    const float target_lateral_limit = lateralLimit(vx, stair_mode);
    const float target_yaw_limit = stair_mode ? stair_max_yaw_rate_ : yawLimit(vx);
    float lateral_limit = target_lateral_limit;
    float yaw_limit = target_yaw_limit;

    if (!stair_mode &&
      (std::abs(lateral.clamp(0.0f)) > lateral_limit || std::abs(yaw.clamp(0.0f)) > yaw_limit))
    {
      // Choose a reachable forward speed when the requested speed would tighten the envelope
      // faster than the lateral or yaw velocity can change.
      auto feasible_forward = forward;
      if (lateral.clamp(0.0f) != 0.0f &&
        forward.min <= lateral_zero_above_speed_ && forward.max >= -lateral_zero_above_speed_)
      {
        feasible_forward.min = std::max(forward.min, -lateral_zero_above_speed_);
        feasible_forward.max = std::min(forward.max, lateral_zero_above_speed_);
      }
      vx = feasible_forward.clamp(vx);
      yaw_limit = yawLimit(vx);
      if (std::abs(yaw.clamp(0.0f)) > yaw_limit) {
        vx = findForwardSpeedForYaw(feasible_forward, previous_vx, std::abs(yaw.clamp(0.0f)));
        yaw_limit = yawLimit(vx);
      }
      lateral_limit = lateralLimit(vx, false);
    }

    // Move toward the requested speed's envelope while respecting the actual speed's envelope.
    // If measured velocity or a mode change makes the bands disjoint, the hard envelope wins.
    const float vy = clampMagnitude(
      lateral.clamp(clampMagnitude(target.vy, target_lateral_limit)), lateral_limit);
    const float wz = clampMagnitude(
      yaw.clamp(clampMagnitude(target.wz, target_yaw_limit)), yaw_limit);

    return {vx, vy, wz};
  }

  float lateralLimit(float vx, bool stair_mode) const
  {
    if (stair_mode) {
      return stair_max_lateral_speed_;
    }
    return std::abs(vx) > lateral_zero_above_speed_ ? 0.0f : max_lateral_speed_;
  }

  float yawLimit(float vx) const
  {
    const double speed = std::abs(vx);
    const auto & speeds = yaw_forward_speed_samples_;
    if (speed <= speeds.front()) {
      return yaw_rate_samples_.front();
    }
    for (std::size_t i = 1; i < speeds.size(); ++i) {
      if (speed <= speeds[i]) {
        const double fraction = (speed - speeds[i - 1]) / (speeds[i] - speeds[i - 1]);
        return yaw_rate_samples_[i - 1] + fraction * (yaw_rate_samples_[i] -
               yaw_rate_samples_[i - 1]);
      }
    }
    return yaw_rate_samples_.back();
  }

  float findForwardSpeedForYaw(VelocityRange forward, float previous, float required_yaw) const
  {
    float best_speed = forward.clamp(previous);
    float best_limit = yawLimit(best_speed);
    if (best_limit >= required_yaw) {
      return best_speed;
    }

    const auto consider = [&](float speed) {
        const float limit = yawLimit(speed);
        if (limit > best_limit) {
          best_speed = speed;
          best_limit = limit;
        }
      };

    // The maximum of a piecewise-linear envelope is at an endpoint or a sample.
    consider(forward.min);
    consider(forward.max);
    consider(forward.clamp(0.0f));
    for (const double sample : yaw_forward_speed_samples_) {
      if (best_limit >= required_yaw) {
        break;
      }
      const auto speed = static_cast<float>(sample);
      if (speed > forward.min && speed < forward.max) {
        consider(speed);
      }
      if (-speed > forward.min && -speed < forward.max) {
        consider(-speed);
      }
    }
    return best_speed;
  }

  float lateral_zero_above_speed_;
  float max_lateral_speed_;
  std::vector<double> yaw_forward_speed_samples_;
  std::vector<double> yaw_rate_samples_;
  std::atomic<bool> stair_mode_{false};
  float stair_max_forward_speed_;
  float stair_max_lateral_speed_;
  float stair_max_yaw_rate_;
};

}  // namespace mppi_local_planner

#endif  // MPPI_LOCAL_PLANNER__D1M_TURN_FEASIBLE_MOTION_MODEL_HPP_
