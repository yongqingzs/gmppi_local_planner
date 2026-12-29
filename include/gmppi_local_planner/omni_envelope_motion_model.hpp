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


#ifndef GMPPI_LOCAL_PLANNER__OMNI_ENVELOPE_MOTION_MODEL_HPP_
#define GMPPI_LOCAL_PLANNER__OMNI_ENVELOPE_MOTION_MODEL_HPP_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gmppi_local_planner/models/motion_profile.hpp"
#include "gmppi_local_planner/motion_models.hpp"

namespace gmppi_local_planner
{

class OmniEnvelopeMotionModel : public MotionModel
{
public:
  explicit OmniEnvelopeMotionModel(ParametersHandler * param_handler, const std::string & name)
  {
    auto getParam = param_handler->getParamGetter(name + ".OmniEnvelope");
    constexpr auto fixed = ParameterType::Static;
    double max_lateral_speed = 0.5;
    std::vector<double> lateral_forward_speed_samples{0.0, 0.8, 1.0};
    std::vector<double> lateral_speed_samples{0.5, 0.5, 0.0};
    std::vector<double> yaw_forward_speed_samples{0.0, 1.0, 2.0};
    std::vector<double> yaw_rate_samples{1.5, 1.0, 0.5};
    double stair_max_forward_speed = 1.0;
    double stair_max_lateral_speed = 0.5;
    double stair_max_yaw_rate = 1.0;
    bool stair_mode = false;
    getParam(max_lateral_speed, "max_lateral_speed", 0.5, fixed);
    getParam(
      lateral_forward_speed_samples, "lateral_forward_speed_samples",
      std::vector<double>{0.0, 0.8, 1.0}, fixed);
    getParam(
      lateral_speed_samples, "lateral_speed_samples",
      std::vector<double>{0.5, 0.5, 0.0}, fixed);
    getParam(
      yaw_forward_speed_samples, "yaw_forward_speed_samples",
      std::vector<double>{0.0, 1.0, 2.0}, fixed);
    getParam(yaw_rate_samples, "yaw_rate_samples", std::vector<double>{1.5, 1.0, 0.5}, fixed);
    getParam(stair_max_forward_speed, "stair_max_forward_speed", 1.0, fixed);
    getParam(stair_max_lateral_speed, "stair_max_lateral_speed", 0.5, fixed);
    getParam(stair_max_yaw_rate, "stair_max_yaw_rate", 1.0, fixed);
    getParam(stair_mode, "stair_mode_enabled", false, fixed);

    const auto valid_limit = [](double value) {
        return models::detail::isFiniteDouble(value) && value >= 0.0;
      };
    if (lateral_forward_speed_samples.empty() ||
      lateral_forward_speed_samples.size() != lateral_speed_samples.size())
    {
      throw std::invalid_argument("OmniEnvelope requires matching nonempty lateral sample arrays");
    }
    if (yaw_forward_speed_samples.empty() ||
      yaw_forward_speed_samples.size() != yaw_rate_samples.size())
    {
      throw std::invalid_argument("OmniEnvelope requires matching nonempty yaw sample arrays");
    }
    if (!valid_limit(max_lateral_speed) ||
      !valid_limit(stair_max_forward_speed) || !valid_limit(stair_max_lateral_speed) ||
      !valid_limit(stair_max_yaw_rate) ||
      !std::all_of(
        lateral_forward_speed_samples.begin(), lateral_forward_speed_samples.end(), valid_limit) ||
      !std::all_of(
        lateral_speed_samples.begin(), lateral_speed_samples.end(), valid_limit) ||
      std::adjacent_find(
        lateral_forward_speed_samples.begin(), lateral_forward_speed_samples.end(),
        [](double first, double second) {return first >= second;}) !=
      lateral_forward_speed_samples.end() ||
      std::adjacent_find(
        lateral_speed_samples.begin(), lateral_speed_samples.end(),
        [](double first, double second) {return first < second;}) !=
      lateral_speed_samples.end() ||
      !std::all_of(
        yaw_forward_speed_samples.begin(), yaw_forward_speed_samples.end(), valid_limit) ||
      !std::all_of(yaw_rate_samples.begin(), yaw_rate_samples.end(), valid_limit) ||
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
              "OmniEnvelope limits must be finite and nonnegative, with strictly increasing "
              "forward speed samples and nonincreasing envelope limits");
    }

    constexpr float kUnbounded = 1e9f;
    auto default_profile = std::make_shared<models::MotionProfile>();
    default_profile->name = "normal";
    default_profile->constraints = {
      kUnbounded, -kUnbounded, static_cast<float>(max_lateral_speed), kUnbounded,
      0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    default_profile->lateral_forward_speed_samples = std::move(lateral_forward_speed_samples);
    default_profile->lateral_speed_samples = std::move(lateral_speed_samples);
    default_profile->yaw_forward_speed_samples = std::move(yaw_forward_speed_samples);
    default_profile->yaw_rate_samples = std::move(yaw_rate_samples);
    default_profile->clearance_scale = 1.0f;
    default_profile->validate();

    auto stair_profile = std::make_shared<models::MotionProfile>();
    stair_profile->name = "stair";
    const float stair_vx = static_cast<float>(stair_max_forward_speed);
    const float stair_vy = static_cast<float>(stair_max_lateral_speed);
    const float stair_wz = static_cast<float>(stair_max_yaw_rate);
    stair_profile->constraints = {
      stair_vx, -stair_vx, stair_vy, stair_wz,
      0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    stair_profile->lateral_forward_speed_samples = {0.0};
    stair_profile->lateral_speed_samples = {stair_max_lateral_speed};
    stair_profile->yaw_forward_speed_samples = {0.0};
    stair_profile->yaw_rate_samples = {stair_max_yaw_rate};
    stair_profile->clearance_scale = 0.25f;
    stair_profile->validate();

    initial_stair_mode_ = stair_mode;
    default_profile_ = std::move(default_profile);
    legacy_stair_profile_ = std::move(stair_profile);
    active_profile_ = initial_stair_mode_ ? legacy_stair_profile_ : default_profile_;
  }

  bool isHolonomic() override {return true;}

  void setProfile(std::shared_ptr<const models::MotionProfile> profile)
  {
    if (!profile) {
      throw std::invalid_argument("OmniEnvelopeMotionModel requires a non-null MotionProfile");
    }
    profile->validate();
    std::lock_guard<std::mutex> lock(profile_mutex_);
    active_profile_ = std::move(profile);
  }

  std::shared_ptr<const models::MotionProfile> getProfile() const
  {
    std::lock_guard<std::mutex> lock(profile_mutex_);
    return active_profile_;
  }

  std::shared_ptr<const models::MotionProfile> getDefaultProfile() const
  {
    return default_profile_;
  }

  std::shared_ptr<const models::MotionProfile> getLegacyStairProfile() const
  {
    return legacy_stair_profile_;
  }

  bool initialStairMode() const noexcept {return initial_stair_mode_;}

  // Backward-compatibility wrappers for standalone unit tests and legacy callers.
  void setStairMode(bool enabled)
  {
    setProfile(enabled ? legacy_stair_profile_ : default_profile_);
  }

  bool isStairMode() const
  {
    const auto profile = getProfile();
    return profile && profile->name == "stair";
  }

  void applyConstraints(models::ControlSequence & control_sequence) override
  {
    const auto profile = getProfile();
    const auto & p = *profile;
    for (std::size_t i = 0; i < control_sequence.vx.size(); ++i) {
      float & vx = control_sequence.vx(i);
      vx = std::clamp(vx, p.constraints.vx_min, p.constraints.vx_max);
      control_sequence.vy(i) = clampMagnitude(control_sequence.vy(i), lateralLimit(vx, p));
      control_sequence.wz(i) = clampMagnitude(control_sequence.wz(i), yawLimit(vx, p));
    }
  }

  // Apply the same envelope to a controller step anchored at its last command.
  models::Control projectCommand(
    models::Control target, models::Control previous, const models::ControlConstraints & limits,
    float dt) const
  {
    const auto profile = getProfile();
    return projectCommand(target, previous, limits, dt, *profile);
  }

  models::Control projectCommand(
    models::Control target, models::Control previous, const models::ControlConstraints & limits,
    float dt, const models::MotionProfile & profile) const
  {
    const auto forward = accelerationRange(previous.vx, dt * limits.ax_min, dt * limits.ax_max);
    const auto lateral = accelerationRange(previous.vy, dt * limits.ay_min, dt * limits.ay_max);
    const float yaw_delta = dt * limits.az_max;
    return projectStep(
      target, previous.vx, forward, lateral,
      {previous.wz - yaw_delta, previous.wz + yaw_delta}, profile);
  }

  models::Control clampCommand(models::Control command) const
  {
    const auto profile = getProfile();
    return clampCommand(command, *profile);
  }

  models::Control clampCommand(
    models::Control command, const models::MotionProfile & profile) const
  {
    command.vx = std::clamp(command.vx, profile.constraints.vx_min, profile.constraints.vx_max);
    command.vy = clampMagnitude(command.vy, lateralLimit(command.vx, profile));
    command.wz = clampMagnitude(command.wz, yawLimit(command.vx, profile));
    return command;
  }

  void predict(models::State & state) override
  {
    predictRows(state, state.vx.shape(0));
  }

  void predictRows(models::State & state, std::size_t row_count)
  {
    const auto steps = state.vx.shape(1);
    const auto rows = std::min(row_count, state.vx.shape(0));
    if (steps == 0 || rows == 0) {
      return;
    }

    const auto profile = getProfile();
    const auto & p = *profile;
    const float max_delta_vx = model_dt_ * control_constraints_.ax_max;
    const float min_delta_vx = model_dt_ * control_constraints_.ax_min;
    const float max_delta_vy = model_dt_ * control_constraints_.ay_max;
    const float min_delta_vy = model_dt_ * control_constraints_.ay_min;
    const float max_delta_wz = model_dt_ * control_constraints_.az_max;

    for (std::size_t i = 0; i < rows; ++i) {
      float vx = state.vx(i, 0);
      float vy = state.vy(i, 0);
      float wz = state.wz(i, 0);
      for (std::size_t j = 0; j < steps; ++j) {
        const auto forward = accelerationRange(vx, min_delta_vx, max_delta_vx);
        const auto lateral = accelerationRange(vy, min_delta_vy, max_delta_vy);
        const VelocityRange yaw{wz - max_delta_wz, wz + max_delta_wz};

        const auto result = projectStep(
          {state.cvx(i, j), state.cvy(i, j), state.cwz(i, j)}, vx,
          forward, lateral, yaw, p);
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

  static models::Control projectStep(
    models::Control target, float previous_vx, VelocityRange forward, VelocityRange lateral,
    VelocityRange yaw, const models::MotionProfile & p)
  {
    float vx = std::clamp(forward.clamp(target.vx), p.constraints.vx_min, p.constraints.vx_max);
    const float target_lateral_limit = lateralLimit(vx, p);
    const float target_yaw_limit = yawLimit(vx, p);
    float lateral_limit = target_lateral_limit;
    float yaw_limit = target_yaw_limit;

    const bool speed_coupled =
      p.lateral_speed_samples.size() > 1 || p.yaw_rate_samples.size() > 1;
    if (speed_coupled &&
      (std::abs(lateral.clamp(0.0f)) > lateral_limit || std::abs(yaw.clamp(0.0f)) > yaw_limit))
    {
      // Choose a reachable forward speed when the requested speed would tighten the envelope
      // faster than the lateral or yaw velocity can change.
      auto feasible_forward = VelocityRange{
        std::max(forward.min, p.constraints.vx_min),
        std::min(forward.max, p.constraints.vx_max)};
      if (feasible_forward.min <= feasible_forward.max) {
        if (std::abs(lateral.clamp(0.0f)) > lateral_limit) {
          vx = findForwardSpeedForEnvelope(
            feasible_forward, previous_vx, std::abs(lateral.clamp(0.0f)),
            p.lateral_forward_speed_samples, [&](float speed) {return lateralLimit(speed, p);});
        }
        vx = feasible_forward.clamp(vx);
        yaw_limit = yawLimit(vx, p);
        if (std::abs(yaw.clamp(0.0f)) > yaw_limit) {
          vx = findForwardSpeedForEnvelope(
            feasible_forward, previous_vx, std::abs(yaw.clamp(0.0f)),
            p.yaw_forward_speed_samples, [&](float speed) {return yawLimit(speed, p);});
          yaw_limit = yawLimit(vx, p);
        }
        lateral_limit = lateralLimit(vx, p);
      }
    }

    // Move toward the requested speed's envelope while respecting the actual speed's envelope.
    // If measured velocity or a profile change makes the bands disjoint, the hard envelope wins.
    const float vy = clampMagnitude(
      lateral.clamp(clampMagnitude(target.vy, target_lateral_limit)), lateral_limit);
    const float wz = clampMagnitude(
      yaw.clamp(clampMagnitude(target.wz, target_yaw_limit)), yaw_limit);

    return {vx, vy, wz};
  }

  static float lateralLimit(float vx, const models::MotionProfile & p)
  {
    const auto result = static_cast<float>(models::detail::interpolateEnvelope(
        std::abs(vx), p.lateral_forward_speed_samples, p.lateral_speed_samples));
    return p.constraints.vy >= 0.0f ? std::min(result, p.constraints.vy) : result;
  }

  static float yawLimit(float vx, const models::MotionProfile & p)
  {
    const auto result = static_cast<float>(models::detail::interpolateEnvelope(
        std::abs(vx), p.yaw_forward_speed_samples, p.yaw_rate_samples));
    return p.constraints.wz > 0.0f ? std::min(result, p.constraints.wz) : result;
  }

  template<typename LimitFn>
  static float findForwardSpeedForEnvelope(
    VelocityRange forward, float previous, float required_limit,
    const std::vector<double> & speed_samples, LimitFn limit_fn)
  {
    float best_speed = forward.clamp(previous);
    float best_limit = limit_fn(best_speed);
    if (best_limit >= required_limit) {
      return best_speed;
    }

    const auto consider = [&](float speed) {
        const float limit = limit_fn(speed);
        if (limit > best_limit) {
          best_speed = speed;
          best_limit = limit;
        }
      };

    // The maximum of a piecewise-linear envelope is at an endpoint or a sample.
    consider(forward.min);
    consider(forward.max);
    consider(forward.clamp(0.0f));
    for (const double sample : speed_samples) {
      if (best_limit >= required_limit) {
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

  mutable std::mutex profile_mutex_;
  std::shared_ptr<const models::MotionProfile> default_profile_;
  std::shared_ptr<const models::MotionProfile> legacy_stair_profile_;
  std::shared_ptr<const models::MotionProfile> active_profile_;
  bool initial_stair_mode_{false};
};

}  // namespace gmppi_local_planner

#endif  // GMPPI_LOCAL_PLANNER__OMNI_ENVELOPE_MOTION_MODEL_HPP_
