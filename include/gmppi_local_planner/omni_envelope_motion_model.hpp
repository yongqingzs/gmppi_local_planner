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
#include <array>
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
    const float vx_min = p.constraints.vx_min;
    const float vx_max = p.constraints.vx_max;

    FloatEnvelope lat_env;
    lat_env.init(
      p.lateral_forward_speed_samples, p.lateral_speed_samples,
      p.constraints.vy, p.constraints.vy >= 0.0f);
    FloatEnvelope yaw_env;
    yaw_env.init(
      p.yaw_forward_speed_samples, p.yaw_rate_samples,
      p.constraints.wz, p.constraints.wz > 0.0f);
    const bool speed_coupled = lat_env.size > 1 || yaw_env.size > 1;

    float * __restrict__ cvx_ptr = state.cvx.data();
    float * __restrict__ cvy_ptr = state.cvy.data();
    float * __restrict__ cwz_ptr = state.cwz.data();
    float * __restrict__ vx_ptr = state.vx.data();
    float * __restrict__ vy_ptr = state.vy.data();
    float * __restrict__ wz_ptr = state.wz.data();

    for (std::size_t i = 0; i < rows; ++i) {
      const std::size_t offset = i * steps;
      float * __restrict__ cvx_row = cvx_ptr + offset;
      float * __restrict__ cvy_row = cvy_ptr + offset;
      float * __restrict__ cwz_row = cwz_ptr + offset;
      float * __restrict__ vx_row = vx_ptr + offset;
      float * __restrict__ vy_row = vy_ptr + offset;
      float * __restrict__ wz_row = wz_ptr + offset;

      float vx = vx_row[0];
      float vy = vy_row[0];
      float wz = wz_row[0];
      for (std::size_t j = 0; j < steps; ++j) {
        const auto forward = accelerationRange(vx, min_delta_vx, max_delta_vx);
        const auto lateral = accelerationRange(vy, min_delta_vy, max_delta_vy);
        const VelocityRange yaw{wz - max_delta_wz, wz + max_delta_wz};

        float next_vx = std::clamp(forward.clamp(cvx_row[j]), vx_min, vx_max);
        const float target_lateral_limit = lat_env.eval(next_vx);
        const float target_yaw_limit = yaw_env.eval(next_vx);
        float lateral_limit = target_lateral_limit;
        float yaw_limit = target_yaw_limit;

        if (speed_coupled) {
          const float abs_lat_zero = std::abs(lateral.clamp(0.0f));
          const float abs_yaw_zero = std::abs(yaw.clamp(0.0f));
          if (abs_lat_zero > lateral_limit || abs_yaw_zero > yaw_limit) {
            const VelocityRange feasible_forward{
              std::max(forward.min, vx_min),
              std::min(forward.max, vx_max)};
            if (feasible_forward.min <= feasible_forward.max) {
              if (abs_lat_zero > lateral_limit) {
                next_vx = findForwardSpeedForEnvelopeFast(
                  feasible_forward, vx, abs_lat_zero, lat_env);
              }
              next_vx = feasible_forward.clamp(next_vx);
              yaw_limit = yaw_env.eval(next_vx);
              if (abs_yaw_zero > yaw_limit) {
                next_vx = findForwardSpeedForEnvelopeFast(
                  feasible_forward, vx, abs_yaw_zero, yaw_env);
                yaw_limit = yaw_env.eval(next_vx);
              }
              lateral_limit = lat_env.eval(next_vx);
            }
          }
        }

        const float next_vy = clampMagnitude(
          lateral.clamp(clampMagnitude(cvy_row[j], target_lateral_limit)), lateral_limit);
        const float next_wz = clampMagnitude(
          yaw.clamp(clampMagnitude(cwz_row[j], target_yaw_limit)), yaw_limit);

        vx = next_vx;
        vy = next_vy;
        wz = next_wz;
        cvx_row[j] = vx;
        cvy_row[j] = vy;
        cwz_row[j] = wz;
        if (j + 1 < steps) {
          vx_row[j + 1] = vx;
          vy_row[j + 1] = vy;
          wz_row[j + 1] = wz;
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

  struct FloatEnvelope
  {
    static constexpr std::size_t kStackCap = 16;
    std::size_t size{0};
    std::array<float, kStackCap> x_stack{};
    std::array<float, kStackCap> y_stack{};
    std::array<float, kStackCap> slope_stack{};
    std::vector<float> x_heap;
    std::vector<float> y_heap;
    std::vector<float> slope_heap;
    const float * x{nullptr};
    const float * y{nullptr};
    const float * slope{nullptr};
    float limit_cap{0.0f};
    bool has_cap{false};

    void init(
      const std::vector<double> & xs, const std::vector<double> & ys,
      float cap, bool cap_enabled)
    {
      size = xs.size();
      limit_cap = cap;
      has_cap = cap_enabled;
      float * xd = x_stack.data();
      float * yd = y_stack.data();
      float * sd = slope_stack.data();
      if (size > kStackCap) {
        x_heap.resize(size);
        y_heap.resize(size);
        slope_heap.resize(size > 1 ? size - 1 : 0);
        xd = x_heap.data();
        yd = y_heap.data();
        sd = slope_heap.data();
      }
      for (std::size_t i = 0; i < size; ++i) {
        xd[i] = static_cast<float>(xs[i]);
        yd[i] = static_cast<float>(ys[i]);
      }
      for (std::size_t i = 0; i + 1 < size; ++i) {
        const double span = xs[i + 1] - xs[i];
        sd[i] = span > 0.0 ? static_cast<float>((ys[i + 1] - ys[i]) / span) : 0.0f;
      }
      x = xd;
      y = yd;
      slope = sd;
    }

    float eval(float speed) const noexcept
    {
      const float s = std::abs(speed);
      float val;
      if (size <= 1 || s <= x[0]) {
        val = y[0];
      } else if (s >= x[size - 1]) {
        val = y[size - 1];
      } else {
        std::size_t i = 0;
        while (i + 2 < size && s > x[i + 1]) {
          ++i;
        }
        val = y[i] + (s - x[i]) * slope[i];
      }
      return has_cap ? std::min(val, limit_cap) : val;
    }
  };

  static float findForwardSpeedForEnvelopeFast(
    VelocityRange forward, float previous, float required_limit,
    const FloatEnvelope & env) noexcept
  {
    float best_speed = forward.clamp(previous);
    float best_limit = env.eval(best_speed);
    if (best_limit >= required_limit) {
      return best_speed;
    }

    const auto consider = [&](float speed) {
        const float limit = env.eval(speed);
        if (limit > best_limit) {
          best_speed = speed;
          best_limit = limit;
        }
      };

    consider(forward.min);
    consider(forward.max);
    consider(forward.clamp(0.0f));
    for (std::size_t k = 0; k < env.size; ++k) {
      if (best_limit >= required_limit) {
        break;
      }
      const float speed = env.x[k];
      if (speed > forward.min && speed < forward.max) {
        consider(speed);
      }
      if (-speed > forward.min && -speed < forward.max) {
        consider(-speed);
      }
    }
    return best_speed;
  }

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
