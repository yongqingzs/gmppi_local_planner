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

#include "gmppi_local_planner/optimizer.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <cmath>
#include <xtensor/xmath.hpp>
#include <xtensor/xrandom.hpp>
#include <xtensor/xnoalias.hpp>

#include "xsimd/xsimd.hpp"

#include "nav2_core/controller_exceptions.hpp"
#include "nav2_costmap_2d/costmap_filters/filter_values.hpp"

namespace gmppi_local_planner
{

using namespace xt::placeholders;  // NOLINT
using xt::evaluation_strategy::immediate;

namespace
{

models::SamplingStd resolveSamplingStd(
  const models::SamplingStd & raw, const models::ControlConstraints & limits, bool is_holonomic)
{
  models::SamplingStd resolved = raw;
  if (resolved.vx < 0.0f) {
    resolved.vx = 0.28f * std::max(limits.vx_max - limits.vx_min, 0.5f);
  }
  if (resolved.vy < 0.0f) {
    resolved.vy = is_holonomic ? 0.5f * std::max(limits.vy, 0.0f) : 0.0f;
  }
  if (resolved.wz < 0.0f) {
    resolved.wz = 0.7f * std::max(limits.wz, 0.5f);
  }
  return resolved;
}

template<typename T>
bool declareOrGetProfileParam(
  const rclcpp_lifecycle::LifecycleNode::SharedPtr & node,
  const std::string & param_name, const T & default_value, T & out,
  const std::map<std::string, rclcpp::ParameterValue> & overrides)
{
  rcl_interfaces::msg::ParameterDescriptor descriptor;
  descriptor.read_only = true;
  if (node->has_parameter(param_name)) {
    out = node->get_parameter(param_name).get_value<T>();
  } else {
    out = node->declare_parameter<T>(param_name, default_value, descriptor);
  }
  return overrides.count(param_name) > 0;
}

}  // namespace

void Optimizer::initialize(
  rclcpp_lifecycle::LifecycleNode::WeakPtr parent, const std::string & name,
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros,
  ParametersHandler * param_handler)
{
  parent_ = parent;
  name_ = name;
  costmap_ros_ = costmap_ros;
  costmap_ = costmap_ros_->getCostmap();
  parameters_handler_ = param_handler;

  auto node = parent_.lock();
  logger_ = node->get_logger();

  getParams();

  critic_manager_.on_configure(parent_, name_, costmap_ros_, parameters_handler_);
  noise_generator_.initialize(settings_, isHolonomic(), name_, parameters_handler_);

  reset();
}

void Optimizer::shutdown()
{
  noise_generator_.shutdown();
}

void Optimizer::getParams()
{
  std::string motion_model_name;

  auto & s = settings_;
  auto getParam = parameters_handler_->getParamGetter(name_);
  auto getParentParam = parameters_handler_->getParamGetter("");
  getParam(s.model_dt, "model_dt", 0.05f);
  getParam(s.time_steps, "time_steps", 56);
  getParam(s.batch_size, "batch_size", 1000);
  getParam(s.frenet_samples, "frenet_samples", 0);
  getParam(collect_frenet_diagnostics_, "frenet_diagnostics", false);
  getParam(s.frenet_offset, "frenet_offset", 0.30f);
  getParam(s.frenet_lateral_acceleration, "frenet_lateral_acceleration", 1.5f);
  getParam(s.deterministic_straight_samples, "deterministic_straight_samples", 0);
  getParam(s.deterministic_turn_samples, "deterministic_turn_samples", 0);
  getParam(s.iteration_count, "iteration_count", 1);
  getParam(s.temperature, "temperature", 0.3f);
  getParam(s.gamma, "gamma", 0.015f);
  getParam(s.base_constraints.vx_max, "vx_max", 0.5f);
  getParam(s.base_constraints.vx_min, "vx_min", -0.35f);
  getParam(s.base_constraints.vy, "vy_max", 0.5f);
  getParam(s.base_constraints.wz, "wz_max", 1.9f);
  getParam(s.base_constraints.ax_max, "ax_max", 3.0f);
  getParam(s.base_constraints.ax_min, "ax_min", -3.0f);
  getParam(s.base_constraints.ay_max, "ay_max", 3.0f);
  getParam(s.base_constraints.ay_min, "ay_min", -3.0f);
  getParam(s.base_constraints.az_max, "az_max", 3.5f);
  getParam(configured_sampling_std_.vx, "vx_std", 0.2f);
  getParam(configured_sampling_std_.vy, "vy_std", 0.2f);
  getParam(configured_sampling_std_.wz, "wz_std", 0.4f);
  getParam(s.retry_attempt_limit, "retry_attempt_limit", 1);
  getParam(s.open_loop, "open_loop", false);
  getParam(s.ess_target, "ess_target", 0.0f);
  getParam(s.ess_temp_min, "ess_temp_min", 0.03f);
  getParam(s.ess_temp_max, "ess_temp_max", 0.25f);

  const auto effective_speed_limit = [this](const std::string & suffix) {
      const auto node = parent_.lock();
      const auto parameter = name_ + "." + suffix;
      rcl_interfaces::msg::ParameterDescriptor descriptor;
      descriptor.read_only = true;
      const double value = node->has_parameter(parameter) ?
        node->get_parameter(parameter).as_double() :
        node->declare_parameter(parameter, 0.0, descriptor);
      // Check the representation as this translation unit uses finite-math optimizations.
      uint64_t bits;
      static_assert(sizeof(bits) == sizeof(value) && std::numeric_limits<double>::is_iec559);
      std::memcpy(&bits, &value, sizeof(bits));
      if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL ||
        value < 0.0 || value > std::numeric_limits<float>::max())
      {
        throw std::invalid_argument("invalid parameter " + parameter);
      }
      return static_cast<float>(value);
    };
  s.effective_speed = {
    effective_speed_limit("min_effective_linear_speed"),
    effective_speed_limit("min_effective_angular_speed")};

  s.base_constraints.ax_max = std::abs(s.base_constraints.ax_max);
  if (s.base_constraints.ax_min > 0.0) {
    s.base_constraints.ax_min = -1.0 * s.base_constraints.ax_min;
    RCLCPP_WARN(
      logger_,
      "Sign of the parameter ax_min is incorrect, consider setting it negative.");
  }

  if (s.base_constraints.ay_min > 0.0) {
    s.base_constraints.ay_min = -1.0 * s.base_constraints.ay_min;
    RCLCPP_WARN(
      logger_,
      "Sign of the parameter ay_min is incorrect, consider setting it negative.");
  }

  getParam(motion_model_name, "motion_model", std::string("DiffDrive"));

  s.constraints = s.base_constraints;
  setMotionModel(motion_model_name);

  buildMotionProfiles();

  parameters_handler_->addPostCallback([this]() {
      if (active_profile_name_ == default_profile_name_ && active_profile_) {
        auto updated = std::make_shared<models::MotionProfile>(*active_profile_);
        updated->constraints = settings_.base_constraints;
        updated->sampling_std = resolveSamplingStd(
          configured_sampling_std_, updated->constraints, isHolonomic());
        settings_.sampling_std = updated->sampling_std;
        profiles_[default_profile_name_] = updated;
        active_profile_ = std::move(updated);
      } else if (active_profile_) {
        settings_.sampling_std = active_profile_->sampling_std;
      }
      reset();
    });

  double controller_frequency;
  getParentParam(controller_frequency, "controller_frequency", 0.0, ParameterType::Static);
  setOffset(controller_frequency);
}

void Optimizer::buildMotionProfiles()
{
  auto node = parent_.lock();
  const auto overrides = node->get_node_parameters_interface()->get_parameter_overrides();
  auto getParam = parameters_handler_->getParamGetter(name_);

  getParam(default_profile_name_, "default_profile", std::string("normal"), ParameterType::Static);
  if (default_profile_name_.empty()) {
    throw std::invalid_argument("FollowPath.default_profile must be nonempty");
  }

  std::vector<std::string> profile_names;
  getParam(
    profile_names, "profile_names", std::vector<std::string>{}, ParameterType::Static);

  const auto * envelope_model = dynamic_cast<const OmniEnvelopeMotionModel *>(motion_model_.get());
  const bool holonomic = isHolonomic();

  const auto loadProfileOverrides = [&](
    const std::string & profile_name, models::MotionProfile & profile) {
      const std::string prefix = name_ + ".profiles." + profile_name + ".";
      auto getFloat = [&](const std::string & key, float & field) {
          double value = static_cast<double>(field);
          const bool overridden = declareOrGetProfileParam(
            node, prefix + key, static_cast<double>(field), value, overrides);
          if (!models::detail::isFiniteDouble(value) ||
            std::abs(value) > std::numeric_limits<float>::max())
          {
            throw std::invalid_argument("invalid parameter " + prefix + key);
          }
          field = static_cast<float>(value);
          return overridden;
        };

      getFloat("vx_max", profile.constraints.vx_max);
      getFloat("vx_min", profile.constraints.vx_min);
      getFloat("vy_max", profile.constraints.vy);
      getFloat("wz_max", profile.constraints.wz);
      getFloat("ax_max", profile.constraints.ax_max);
      getFloat("ax_min", profile.constraints.ax_min);
      getFloat("ay_max", profile.constraints.ay_max);
      getFloat("ay_min", profile.constraints.ay_min);
      getFloat("az_max", profile.constraints.az_max);
      getFloat("min_effective_linear_speed", profile.effective_speed.linear);
      getFloat("min_effective_angular_speed", profile.effective_speed.angular);
      declareOrGetProfileParam(
        node, prefix + "lateral_forward_speed_samples",
        profile.lateral_forward_speed_samples, profile.lateral_forward_speed_samples, overrides);
      declareOrGetProfileParam(
        node, prefix + "lateral_speed_samples",
        profile.lateral_speed_samples, profile.lateral_speed_samples, overrides);
      declareOrGetProfileParam(
        node, prefix + "yaw_forward_speed_samples",
        profile.yaw_forward_speed_samples, profile.yaw_forward_speed_samples, overrides);
      declareOrGetProfileParam(
        node, prefix + "yaw_rate_samples",
        profile.yaw_rate_samples, profile.yaw_rate_samples, overrides);
      getFloat("clearance_scale", profile.clearance_scale);

      models::SamplingStd raw_std = configured_sampling_std_;
      const bool vx_std_set = getFloat("vx_std", raw_std.vx);
      const bool vy_std_set = getFloat("vy_std", raw_std.vy);
      const bool wz_std_set = getFloat("wz_std", raw_std.wz);
      profile.sampling_std = resolveSamplingStd(raw_std, profile.constraints, holonomic);
      if (!vy_std_set && profile.constraints.vy <= 0.0f) {
        profile.sampling_std.vy = 0.0f;
      }
      (void)vx_std_set;
      (void)wz_std_set;
    };

  models::MotionProfile default_profile;
  default_profile.name = default_profile_name_;
  default_profile.constraints = settings_.base_constraints;
  default_profile.effective_speed = settings_.effective_speed;
  default_profile.clearance_scale = 1.0f;
  if (envelope_model) {
    const auto & env = *envelope_model->getDefaultProfile();
    default_profile.lateral_forward_speed_samples = env.lateral_forward_speed_samples;
    default_profile.lateral_speed_samples = env.lateral_speed_samples;
    default_profile.constraints.vy = std::min(default_profile.constraints.vy, env.constraints.vy);
    default_profile.yaw_forward_speed_samples = env.yaw_forward_speed_samples;
    default_profile.yaw_rate_samples = env.yaw_rate_samples;
  } else {
    default_profile.lateral_forward_speed_samples = {0.0};
    default_profile.lateral_speed_samples = {static_cast<double>(default_profile.constraints.vy)};
    default_profile.yaw_forward_speed_samples = {0.0};
    default_profile.yaw_rate_samples = {static_cast<double>(default_profile.constraints.wz)};
  }
  default_profile.sampling_std = resolveSamplingStd(
    configured_sampling_std_, default_profile.constraints, holonomic);
  if (std::find(profile_names.begin(), profile_names.end(), default_profile_name_) !=
    profile_names.end())
  {
    loadProfileOverrides(default_profile_name_, default_profile);
  }
  default_profile.validate();

  profiles_.clear();
  auto default_ptr = std::make_shared<const models::MotionProfile>(default_profile);
  profiles_.emplace(default_profile_name_, default_ptr);

  for (const auto & profile_name : profile_names) {
    if (profile_name.empty()) {
      throw std::invalid_argument("FollowPath.profile_names entries must be nonempty");
    }
    if (profile_name == default_profile_name_) {
      continue;
    }
    models::MotionProfile profile = *default_ptr;
    profile.name = profile_name;
    loadProfileOverrides(profile_name, profile);
    profile.validate();
    profiles_[profile_name] = std::make_shared<const models::MotionProfile>(std::move(profile));
  }

  // Backward compatibility: synthesize legacy "stair" profile when not explicitly listed.
  if (profiles_.count("stair") == 0) {
    models::MotionProfile stair = *default_ptr;
    stair.name = "stair";
    if (envelope_model) {
      const auto & legacy = *envelope_model->getLegacyStairProfile();
      stair.constraints.vx_max = std::min(stair.constraints.vx_max, legacy.constraints.vx_max);
      stair.constraints.vx_min = std::max(stair.constraints.vx_min, legacy.constraints.vx_min);
      stair.constraints.vy = std::min(stair.constraints.vy, legacy.constraints.vy);
      stair.constraints.wz = std::min(stair.constraints.wz, legacy.constraints.wz);
      stair.lateral_forward_speed_samples = {0.0};
      stair.lateral_speed_samples = {static_cast<double>(stair.constraints.vy)};
      stair.yaw_forward_speed_samples = {0.0};
      stair.yaw_rate_samples = {static_cast<double>(stair.constraints.wz)};
    }
    const std::string stair_clearance_param = name_ + ".Terrain25DCritic.stair_clearance_scale";
    const double stair_clearance = node->has_parameter(stair_clearance_param) ?
      node->get_parameter(stair_clearance_param).as_double() :
      node->declare_parameter(stair_clearance_param, 0.25);
    if (!models::detail::isFiniteDouble(stair_clearance) || stair_clearance <= 0.0 ||
      stair_clearance > std::numeric_limits<float>::max())
    {
      throw std::invalid_argument("invalid parameter " + stair_clearance_param);
    }
    stair.clearance_scale = static_cast<float>(stair_clearance);
    stair.sampling_std = resolveSamplingStd(
      configured_sampling_std_, stair.constraints, holonomic);
    if (stair.constraints.vy <= 0.0f) {
      stair.sampling_std.vy = 0.0f;
    }
    stair.validate();
    profiles_.emplace("stair", std::make_shared<const models::MotionProfile>(std::move(stair)));
  }

  speed_limit_ = nav2_costmap_2d::NO_SPEED_LIMIT;
  speed_limit_percentage_ = false;
  const std::string initial_profile =
    (envelope_model && envelope_model->initialStairMode()) ? "stair" : default_profile_name_;
  active_profile_name_ = initial_profile;
  active_profile_ = profiles_.at(initial_profile);
  settings_.base_constraints = active_profile_->constraints;
  settings_.constraints = active_profile_->constraints;
  settings_.effective_speed = active_profile_->effective_speed;
  settings_.sampling_std = active_profile_->sampling_std;
  syncMotionModelProfile();
}

void Optimizer::setOffset(double controller_frequency)
{
  const double controller_period = 1.0 / controller_frequency;
  constexpr double eps = 1e-6;

  if ((controller_period + eps) < settings_.model_dt) {
    RCLCPP_WARN(
      logger_,
      "Controller period is less then model dt, consider setting it equal");
  } else if (abs(controller_period - settings_.model_dt) < eps) {
    RCLCPP_INFO(
      logger_,
      "Controller period is equal to model dt. Control sequence "
      "shifting is ON");
    settings_.shift_control_sequence = true;
  } else {
    throw nav2_core::ControllerException(
            "Controller period more then model dt, set it equal to model dt");
  }
}

void Optimizer::reset(bool reset_dynamic_speed_limits)
{
  state_.reset(settings_.batch_size, settings_.time_steps);
  control_sequence_.reset(settings_.time_steps);
  last_trajectory_.resize({0u, 3u});
  last_controls_.reset(0);
  control_history_[0] = {0.0f, 0.0f, 0.0f};
  control_history_[1] = {0.0f, 0.0f, 0.0f};
  control_history_[2] = {0.0f, 0.0f, 0.0f};
  control_history_[3] = {0.0f, 0.0f, 0.0f};

  if (settings_.open_loop) {
    last_command_vel_ = geometry_msgs::msg::Twist();
  }

  if (reset_dynamic_speed_limits) {
    speed_limit_ = nav2_costmap_2d::NO_SPEED_LIMIT;
    speed_limit_percentage_ = false;
    settings_.constraints = settings_.base_constraints;
    syncMotionModelProfile();
  }

  costs_ = xt::zeros<float>({settings_.batch_size});
  softmax_weights_.assign(settings_.batch_size, 0.0f);
  generated_trajectories_.reset(settings_.batch_size, settings_.time_steps);
  noisy_row_count_ = 0;
  cached_deterministic_costs_.clear();
  has_cached_deterministic_ = false;

  noise_generator_.reset(settings_, isHolonomic());
  motion_model_->initialize(settings_.constraints, settings_.model_dt);

  RCLCPP_DEBUG(logger_, "Optimizer reset");
}

std::shared_ptr<const OmniEnvelopeMotionModel> Optimizer::getOmniEnvelopeModel() const
{
  return std::dynamic_pointer_cast<const OmniEnvelopeMotionModel>(motion_model_);
}

std::vector<std::string> Optimizer::getAvailableMotionProfiles() const
{
  std::vector<std::string> names;
  names.reserve(profiles_.size());
  for (const auto & [name, profile] : profiles_) {
    (void)profile;
    names.push_back(name);
  }
  std::sort(names.begin(), names.end());
  return names;
}

bool Optimizer::setMotionProfile(const std::string & profile_name)
{
  const auto it = profiles_.find(profile_name);
  if (it == profiles_.end()) {
    RCLCPP_WARN(logger_, "Unknown motion profile '%s'", profile_name.c_str());
    return false;
  }
  active_profile_name_ = it->first;
  active_profile_ = it->second;
  settings_.base_constraints = active_profile_->constraints;
  settings_.effective_speed = active_profile_->effective_speed;
  settings_.sampling_std = active_profile_->sampling_std;
  applyActiveSpeedLimit(true);
  noise_generator_.updateSamplingStd(settings_.sampling_std);
  if (control_sequence_.vx.size() > 0) {
    applyControlSequenceConstraints();
  }
  return true;
}

bool Optimizer::isHolonomic() const
{
  return motion_model_->isHolonomic();
}

geometry_msgs::msg::TwistStamped Optimizer::evalControl(
  const geometry_msgs::msg::PoseStamped & robot_pose,
  const geometry_msgs::msg::Twist & robot_speed,
  const nav_msgs::msg::Path & plan,
  const geometry_msgs::msg::Pose & goal,
  nav2_core::GoalChecker * goal_checker)
{
  prepare(robot_pose, robot_speed, plan, goal, goal_checker);

  do {
    optimize();
  } while (fallback(critics_data_.fail_flag));

  utils::savitskyGolayFilter(control_sequence_, control_history_, settings_);
  if (auto * envelope_model = dynamic_cast<OmniEnvelopeMotionModel *>(motion_model_.get())) {
    envelope_model->applyConstraints(control_sequence_);
  }
  auto control = getControlFromSequenceAsTwist(plan.header.stamp);

  last_command_vel_ = control.twist;
  last_trajectory_ = getOptimizedTrajectory();
  last_controls_ = control_sequence_;

  if (settings_.shift_control_sequence) {
    shiftControlSequence();
  }

  return control;
}

void Optimizer::optimize()
{
  for (size_t i = 0; i < settings_.iteration_count; ++i) {
    critics_data_.iteration = i;
    if (i == 0) {
      has_cached_deterministic_ = false;
    }
    generateNoisedTrajectories();
    const bool use_cache = (i > 0) && has_cached_deterministic_ &&
      noisy_row_count_ < settings_.batch_size &&
      cached_deterministic_costs_.size() == (settings_.batch_size - noisy_row_count_);
    if (use_cache) {
      critics_data_.active_batch_size = noisy_row_count_;
    } else {
      critics_data_.active_batch_size = settings_.batch_size;
      critics_data_.deterministic_start_row = noisy_row_count_;
      critics_data_.deterministic_feasible_count = 0;
    }
    // Each batch needs fresh costs and collision status for its own trajectories.
    costs_.fill(0.0f);
    critics_data_.fail_flag = false;
    critic_manager_.evalTrajectoriesScores(critics_data_);
    if (critics_data_.fail_flag) {
      continue;
    }
    if (use_cache) {
      std::copy(
        cached_deterministic_costs_.begin(),
        cached_deterministic_costs_.end(),
        costs_.data() + noisy_row_count_);
    } else if (noisy_row_count_ < settings_.batch_size) {
      cached_deterministic_costs_.assign(
        costs_.data() + noisy_row_count_,
        costs_.data() + settings_.batch_size);
      has_cached_deterministic_ = true;
    }
    updateControlSequence();
  }
}

bool Optimizer::fallback(bool fail)
{
  // Keep retry history scoped to this optimizer instance.
  if (!fail) {
    fallback_count_ = 0;
    return false;
  }

  reset(false /*Don't reset zone-based speed limits after fallback*/);

  if (++fallback_count_ > settings_.retry_attempt_limit) {
    fallback_count_ = 0;
    throw nav2_core::NoValidControl("Optimizer fail to compute path");
  }

  return true;
}

void Optimizer::prepare(
  const geometry_msgs::msg::PoseStamped & robot_pose,
  const geometry_msgs::msg::Twist & robot_speed,
  const nav_msgs::msg::Path & plan,
  const geometry_msgs::msg::Pose & goal,
  nav2_core::GoalChecker * goal_checker)
{
  state_.pose = robot_pose;
  state_.speed = settings_.open_loop ? last_command_vel_ : robot_speed;
  ++critics_data_.solve_sequence;
  critics_data_.measured_planar_speed = std::hypot(robot_speed.linear.x, robot_speed.linear.y);
  path_ = utils::toTensor(plan);
  costs_.fill(0.0f);
  goal_ = goal;
  if (collect_frenet_diagnostics_) {
    frenet_diagnostics_ = {};
    const auto start = std::chrono::steady_clock::now();
    prepareFrenetReference();
    frenet_diagnostics_.reference_us = std::chrono::duration<float, std::micro>(
      std::chrono::steady_clock::now() - start).count();
  } else {
    prepareFrenetReference();
  }

  critics_data_.fail_flag = false;
  critics_data_.goal_checker = goal_checker;
  critics_data_.motion_model = motion_model_;
  critics_data_.motion_profile = active_profile_;
  critics_data_.furthest_reached_path_point.reset();
  critics_data_.path_pts_valid.reset();
  critics_data_.active_batch_size = settings_.batch_size;
  critics_data_.deterministic_start_row = 0;
  critics_data_.deterministic_feasible_count = 0;
  has_cached_deterministic_ = false;
}

void Optimizer::shiftControlSequence()
{
  const std::size_t size = control_sequence_.vx.size();
  if (size < 2) {
    return;
  }

  auto shift = [size](xt::xtensor<float, 1> & seq) {
      float * data = seq.data();
      std::memmove(data, data + 1, (size - 1) * sizeof(float));
      data[size - 1] = data[size - 2];
    };

  shift(control_sequence_.vx);
  shift(control_sequence_.wz);
  if (isHolonomic()) {
    shift(control_sequence_.vy);
  }
}

void Optimizer::prepareFrenetReference()
{
  frenet_size_ = 0;
  if (settings_.frenet_samples <= 0 || path_.x.size() < 2 ||
    settings_.constraints.vx_max <= 0.0f)
  {
    return;
  }

  auto & ref = frenet_reference_;
  ref[0] = {path_.x(0), path_.y(0), 0.0f, 0.0f, 0.0f};
  frenet_size_ = 1;
  float length = 0.0f;
  for (size_t i = 1; i < path_.x.size() && frenet_size_ < ref.size(); ++i) {
    const float x = path_.x(i - 1);
    const float y = path_.y(i - 1);
    const float dx = path_.x(i) - x;
    const float dy = path_.y(i) - y;
    const float segment = std::hypot(dx, dy);
    const float end = length + segment;
    while (segment > 0.0f && frenet_size_ < ref.size() &&
      frenet_size_ * frenet_spacing_ <= end)
    {
      const float fraction = (frenet_size_ * frenet_spacing_ - length) / segment;
      ref[frenet_size_++] = {x + fraction * dx, y + fraction * dy, 0.0f, 0.0f, 0.0f};
    }
    length = end;
  }
  if (frenet_size_ < 2) {
    return;
  }

  const auto raw = ref;
  const unsigned int last = frenet_size_ - 1;
  for (unsigned int i = 1; i < last; ++i) {
    const auto & prev = raw[i - 1];
    const auto & next = raw[i + 1];
    ref[i].x = 0.25f * (prev.x + 2.0f * raw[i].x + next.x);
    ref[i].y = 0.25f * (prev.y + 2.0f * raw[i].y + next.y);
  }

  const auto at = [&](int index) -> FrenetPoint & {
      return ref[std::clamp(index, 0, static_cast<int>(last))];
    };
  for (int i = 0; i <= static_cast<int>(last); ++i) {
    constexpr int radius = 3;
    ref[i].yaw = std::atan2(at(i + radius).y - at(i - radius).y,
        at(i + radius).x - at(i - radius).x);
  }

  const auto & limits = settings_.constraints;
  const auto * envelope = dynamic_cast<const OmniEnvelopeMotionModel *>(motion_model_.get());
  const auto profile = envelope != nullptr ? envelope->getProfile() : nullptr;
  const float lateral_accel = std::max(0.1f, settings_.frenet_lateral_acceleration);
  for (int i = last; i >= 0; --i) {
    constexpr int radius = 2;
    const float span = (std::min(i + radius, static_cast<int>(last)) -
      std::max(i - radius, 0)) * frenet_spacing_;
    const float curvature = std::remainder(at(i + radius).yaw - at(i - radius).yaw,
        2.0f * static_cast<float>(M_PI)) / span;
    ref[i].curvature = curvature;
    const float k = std::abs(curvature) + 1e-4f;
    float speed = std::min({limits.vx_max, limits.wz / k, std::sqrt(lateral_accel / k)});
    if (envelope != nullptr &&
      envelope->clampCommand({speed, 0.0f, speed * k}, *profile).wz < speed * k)
    {
      float low = 0.0f;
      for (int step = 0; step < 7; ++step) {
        const float mid = (low + speed) * 0.5f;
        const auto projected = envelope->clampCommand({mid, 0.0f, mid * k}, *profile);
        if (projected.wz < mid * k || projected.vx < mid) {
          speed = mid;
        } else {
          low = mid;
        }
      }
      speed = low;
    }
    if (i < static_cast<int>(last)) {
      speed = std::min(speed, std::sqrt(
          ref[i + 1].speed_limit * ref[i + 1].speed_limit -
          2.0f * limits.ax_min * frenet_spacing_));
    }
    ref[i].speed_limit = speed;
  }
}

void Optimizer::sampleFrenet(unsigned int first_row, unsigned int count)
{
  const auto & settings = settings_;
  const auto & limits = settings.constraints;
  const auto & ref = frenet_reference_;
  const auto * envelope = dynamic_cast<const OmniEnvelopeMotionModel *>(motion_model_.get());
  const auto envelope_profile = envelope != nullptr ? envelope->getProfile() : nullptr;
  const bool holonomic = isHolonomic();
  const float dt = settings.model_dt;
  const float ax_min = dt * limits.ax_min;
  const float ax_max = dt * limits.ax_max;
  const float ay_min = dt * limits.ay_min;
  const float ay_max = dt * limits.ay_max;
  const float az = dt * limits.az_max;
  const auto & pose = state_.pose.pose;
  const float initial_yaw = tf2::getYaw(pose.orientation);
  const models::Control initial{
    static_cast<float>(state_.speed.linear.x),
    holonomic ? static_cast<float>(state_.speed.linear.y) : 0.0f,
    static_cast<float>(state_.speed.angular.z)};
  const float min_speed = std::min(0.25f, limits.vx_max);
  const float max_offset = std::max(0.0f, settings.frenet_offset);
  const float lateral_accel = std::max(0.1f, settings.frenet_lateral_acceleration);
  const unsigned int last = frenet_size_ - 1;
  const bool goal_in_reference = std::hypot(
    ref[last].x - goal_.position.x, ref[last].y - goal_.position.y) < frenet_spacing_ * 1.5f;
  const auto distance_squared = [&](unsigned int index, float x, float y) {
      const float dx = ref[index].x - x;
      const float dy = ref[index].y - y;
      return dx * dx + dy * dy;
    };
  unsigned int start = 0;
  while (start < last && distance_squared(start + 1, pose.position.x, pose.position.y) <
    distance_squared(start, pose.position.x, pose.position.y))
  {
    ++start;
  }

  // Stratify the Cartesian product and include the centerline and maximum speed.
  constexpr unsigned int speed_bins = 8;
  constexpr std::array<float, speed_bins> speed_fractions{
    0.0f, 0.073f, 0.133f, 0.215f, 0.308f, 0.46f, 0.72f, 1.0f};
  constexpr std::array<float, 4> lookaheads{0.64f, 0.50f, 0.36f, 0.24f};
  constexpr std::array<float, 4> heading_gains{0.0f, 0.0f, 0.55f, 1.1f};
  constexpr std::array<float, 4> lateral_gains{0.40f, 0.40f, 0.30f, 0.0f};
  constexpr std::array<float, 8> offset_fractions{
    0.0f, -0.15f, 0.15f, -0.50f, 0.50f, -1.0f, 1.0f, 0.0f};
  std::array<float, 101> ref_cosines;
  std::array<float, 101> ref_sines;
  for (unsigned int i = 0; i < frenet_size_; ++i) {
    ref_cosines[i] = std::cos(ref[i].yaw);
    ref_sines[i] = std::sin(ref[i].yaw);
  }
  for (unsigned int sample = 0; sample < count; ++sample) {
    const unsigned int profile = (sample / speed_bins) % lookaheads.size();
    const unsigned int speed_index = sample % speed_bins;
    const float fraction = count < speed_bins && count > 1 ?
      static_cast<float>(sample) / (count - 1) : speed_fractions[speed_index];
    const float target_speed = count == 1 ? limits.vx_max :
      min_speed + (limits.vx_max - min_speed) * fraction;
    const unsigned int offset_group = sample / (speed_bins * lookaheads.size());
    const unsigned int offset_index = (offset_group + (profile % 2)) % offset_fractions.size();
    const float offset = max_offset * offset_fractions[offset_index];
    unsigned int index = start;
    float x = pose.position.x;
    float y = pose.position.y;
    float yaw = initial_yaw;
    float cosine = std::cos(initial_yaw);
    float sine = std::sin(initial_yaw);
    auto velocity = initial;
    const auto row = first_row + sample;
    float * cvx = &state_.cvx(row, 0);
    float * cvy = &state_.cvy(row, 0);
    float * cwz = &state_.cwz(row, 0);
    for (unsigned int step = 0; step < settings.time_steps; ++step) {
      auto effective = velocity;
      models::applyEffectiveSpeedDeadzone(
        effective.vx, effective.vy, effective.wz, settings.effective_speed);
      x += dt * (effective.vx * cosine - effective.vy * sine);
      y += dt * (effective.vx * sine + effective.vy * cosine);
      yaw += dt * effective.wz;
      cosine = std::cos(yaw);
      sine = std::sin(yaw);
      while (index < last && distance_squared(index + 1, x, y) < distance_squared(index, x, y)) {
        ++index;
      }

      const auto preview = std::min(last, index + 2u);
      const auto & point = ref[preview];
      const float lookahead = lookaheads[profile] + 0.22f * std::max(0.0f, velocity.vx);
      const auto advance = static_cast<unsigned int>(lookahead / frenet_spacing_ + 0.5f);
      const auto aim_index = std::min(last, index + advance);
      const auto & aim = ref[aim_index];
      const float remaining = (last - index) * frenet_spacing_;
      const float d = goal_in_reference ? offset * std::min(1.0f, remaining / 0.6f) : offset;
      const float extension = (index + advance - aim_index) * frenet_spacing_;
      const float tx = aim.x - d * ref_sines[aim_index] + extension * ref_cosines[aim_index] - x;
      const float ty = aim.y + d * ref_cosines[aim_index] + extension * ref_sines[aim_index] - y;
      const float lateral = ty * cosine - tx * sine;
      const float steering_curvature = 2.0f * lateral / std::max(0.04f, tx * tx + ty * ty);
      const float path_curvature = point.curvature /
        std::max(0.35f, 1.0f - d * point.curvature);
      const float k = std::max(std::abs(steering_curvature), std::abs(path_curvature)) + 1e-4f;
      const float vx = std::min({target_speed, point.speed_limit, limits.wz / k,
            std::sqrt(lateral_accel / k)});
      const float yaw_delta = aim.yaw - yaw;
      constexpr float pi = static_cast<float>(M_PI);
      const float error = std::abs(yaw_delta) <= pi ? yaw_delta :
        std::remainder(yaw_delta, 2.0f * pi);
      const float vy = holonomic ? std::clamp(
        lateral_gains[profile] * lateral, -limits.vy, limits.vy) : 0.0f;
      models::Control target{
        std::clamp(vx, limits.vx_min, limits.vx_max), vy,
        std::clamp(vx * steering_curvature + heading_gains[profile] * error, -limits.wz,
            limits.wz)};
      if (envelope != nullptr) {
        velocity = envelope->projectCommand(target, velocity, limits, dt, *envelope_profile);
      } else {
        const auto clamp_axis = [](float value, float prev, float lower, float upper) {
            return std::clamp(value, prev + (prev > 0.0f ? lower : -upper),
                prev + (prev < 0.0f ? -lower : upper));
          };
        velocity = {clamp_axis(target.vx, velocity.vx, ax_min, ax_max),
          clamp_axis(target.vy, velocity.vy, ay_min, ay_max),
          std::clamp(target.wz, velocity.wz - az, velocity.wz + az)};
      }
      cvx[step] = velocity.vx;
      cvy[step] = velocity.vy;
      cwz[step] = velocity.wz;
    }
  }
}

unsigned int Optimizer::sampleEscapePrimitives(unsigned int first_row, unsigned int max_count)
{
  if (max_count == 0) {
    return 0;
  }

  const auto & s = settings_;
  const auto & limits = s.constraints;
  const bool holonomic = isHolonomic();
  std::array<models::Control, 24> targets{};
  unsigned int target_count = 0;

  const auto push = [&](float vx, float vy, float wz) {
      if (target_count < targets.size()) {
        targets[target_count++] = {
          std::clamp(vx, limits.vx_min, limits.vx_max),
          holonomic ? std::clamp(vy, -limits.vy, limits.vy) : 0.0f,
          std::clamp(wz, -limits.wz, limits.wz)};
      }
    };

  const float brake_vx = std::clamp(0.0f, limits.vx_min, limits.vx_max);
  // 1. Pure full braking.
  push(brake_vx, 0.0f, 0.0f);

  // 2. Full braking + multi-level left/right turns.
  for (const float frac : {0.35f, 0.70f, 1.0f}) {
    push(brake_vx, 0.0f, frac * limits.wz);
    push(brake_vx, 0.0f, -frac * limits.wz);
  }

  // 3. Low-speed arc avoidance.
  const float arc_vx = std::clamp(std::min(0.35f, limits.vx_max), limits.vx_min, limits.vx_max);
  for (const float frac : {0.5f, 1.0f}) {
    push(arc_vx, 0.0f, frac * limits.wz);
    push(arc_vx, 0.0f, -frac * limits.wz);
  }

  // 4. Holonomic braking + lateral strafing and strafe+turn combinations.
  if (holonomic && limits.vy > 0.0f) {
    for (const float frac : {0.5f, 1.0f}) {
      push(brake_vx, frac * limits.vy, 0.0f);
      push(brake_vx, -frac * limits.vy, 0.0f);
    }
    for (const float vy_sign : {1.0f, -1.0f}) {
      for (const float wz_sign : {1.0f, -1.0f}) {
        push(brake_vx, vy_sign * 0.8f * limits.vy, wz_sign * 0.6f * limits.wz);
      }
    }
  }

  // 5. Slow reverse and reverse+turn combinations when reversing is allowed.
  if (limits.vx_min < -1e-3f) {
    push(limits.vx_min, 0.0f, 0.0f);
    push(limits.vx_min, 0.0f, 0.6f * limits.wz);
    push(limits.vx_min, 0.0f, -0.6f * limits.wz);
    push(0.5f * limits.vx_min, 0.0f, limits.wz);
    push(0.5f * limits.vx_min, 0.0f, -limits.wz);
  }

  const unsigned int count = std::min(target_count, max_count);
  const auto * envelope = dynamic_cast<const OmniEnvelopeMotionModel *>(motion_model_.get());
  const float dt = s.model_dt;
  const float ax_min = dt * limits.ax_min;
  const float ax_max = dt * limits.ax_max;
  const float ay_min = dt * limits.ay_min;
  const float ay_max = dt * limits.ay_max;
  const float az = dt * limits.az_max;
  const models::Control initial{
    std::clamp(static_cast<float>(state_.speed.linear.x), limits.vx_min, limits.vx_max),
    holonomic ? std::clamp(static_cast<float>(state_.speed.linear.y), -limits.vy, limits.vy) : 0.0f,
    std::clamp(static_cast<float>(state_.speed.angular.z), -limits.wz, limits.wz)};

  const auto clamp_axis = [](float value, float prev, float lower, float upper) {
      return std::clamp(
        value,
        prev + (prev > 0.0f ? lower : -upper),
        prev + (prev < 0.0f ? -lower : upper));
    };

  for (unsigned int i = 0; i < count; ++i) {
    const auto & target = targets[i];
    auto velocity = initial;
    const auto row = first_row + i;
    float * cvx = &state_.cvx(row, 0);
    float * cvy = &state_.cvy(row, 0);
    float * cwz = &state_.cwz(row, 0);
    for (unsigned int step = 0; step < s.time_steps; ++step) {
      if (envelope != nullptr) {
        velocity = envelope->projectCommand(target, velocity, limits, dt);
      } else {
        velocity = {
          std::clamp(clamp_axis(target.vx, velocity.vx, ax_min, ax_max),
            limits.vx_min, limits.vx_max),
          holonomic ? std::clamp(clamp_axis(target.vy, velocity.vy, ay_min, ay_max),
            -limits.vy, limits.vy) : 0.0f,
          std::clamp(std::clamp(target.wz, velocity.wz - az, velocity.wz + az),
            -limits.wz, limits.wz)};
      }
      cvx[step] = velocity.vx;
      cvy[step] = velocity.vy;
      cwz[step] = velocity.wz;
    }
  }
  return count;
}

void Optimizer::generateNoisedTrajectories()
{
  const auto & s = settings_;
  // Leave at least one noisy row and give the tail deterministic candidates priority.
  const auto available_rows = s.batch_size > 0 ? s.batch_size - 1 : 0;
  unsigned int straight_count = 0;
  unsigned int tail_count = 0;
  unsigned int first_tail = s.batch_size;

  if (fallback_count_ == 0) {
    straight_count = std::min(
      static_cast<unsigned int>(std::max(0, s.deterministic_straight_samples)), available_rows);
    tail_count = straight_count;
  } else {
    const auto desired_frenet = frenet_size_ > 1 ?
      static_cast<unsigned int>(std::max(0, s.frenet_samples)) : 0u;
    const auto reserved_frenet = std::min(available_rows / 2, desired_frenet);
    const auto escape_budget = std::min(24u, available_rows - reserved_frenet);
    if (escape_budget > 0) {
      unsigned int expected_escape = 11u;
      if (isHolonomic() && s.constraints.vy > 0.0f) {
        expected_escape += 8u;
      }
      if (s.constraints.vx_min < -1e-3f) {
        expected_escape += 5u;
      }
      tail_count = std::min(escape_budget, expected_escape);
    }
  }
  first_tail = s.batch_size - tail_count;

  const auto turn_pairs = std::min(
    static_cast<unsigned int>(std::max(0, s.deterministic_turn_samples)),
    available_rows - tail_count) / 2;
  frenet_row_count_ = frenet_size_ > 1 ? std::min(
    static_cast<unsigned int>(std::max(0, s.frenet_samples)),
    available_rows - tail_count - 2 * turn_pairs) : 0;
  frenet_first_row_ = first_tail - 2 * turn_pairs - frenet_row_count_;
  const std::size_t noisy_row_count =
    s.batch_size - tail_count - 2 * turn_pairs - frenet_row_count_;
  noisy_row_count_ = noisy_row_count;
  const bool reuse_deterministic =
    (critics_data_.iteration > 0) && (noisy_row_count < s.batch_size);

  noise_generator_.setNoisedControls(
    state_, control_sequence_, reuse_deterministic ? noisy_row_count : s.batch_size);
  noise_generator_.generateNextNoises();

  if (!reuse_deterministic) {
    if (turn_pairs > 0) {
      const auto first_turn = first_tail - 2 * turn_pairs;
      const auto in_place_pairs = (turn_pairs + 1) / 2;
      const auto & limits = s.constraints;
      const float in_place_vx = std::clamp(0.0f, limits.vx_min, limits.vx_max);
      const float arc_vx = std::clamp(
        std::clamp(0.25f * limits.vx_max, 0.0f, 0.45f), limits.vx_min, limits.vx_max);
      for (unsigned int pair = 0; pair < turn_pairs; ++pair) {
        const bool in_place = pair < in_place_pairs;
        const float vx = in_place ? in_place_vx : arc_vx;
        float wz = limits.wz;
        if (in_place && in_place_pairs > 1) {
          const float fraction = static_cast<float>(pair) / (in_place_pairs - 1);
          wz = std::clamp((0.4f + 0.6f * fraction) * limits.wz, -limits.wz, limits.wz);
        }
        const auto left_row = first_turn + 2 * pair;
        const auto right_row = left_row + 1;
        xt::view(state_.cvx, left_row, xt::all()) = vx;
        xt::view(state_.cvx, right_row, xt::all()) = vx;
        xt::view(state_.cvy, left_row, xt::all()) = 0.0f;
        xt::view(state_.cvy, right_row, xt::all()) = 0.0f;
        xt::view(state_.cwz, left_row, xt::all()) = wz;
        xt::view(state_.cwz, right_row, xt::all()) = -wz;
      }
    }

    // Give straight-line progress a range of speeds to compete with noisy turns on normal cycles,
    // or inject structured braking/escape primitives on fallback cycles.
    if (fallback_count_ == 0 && straight_count > 0) {
      const float high_speed = s.constraints.vx_max;
      const float low_speed = std::clamp(0.4f * high_speed, s.constraints.vx_min, high_speed);
      for (unsigned int i = 0; i < straight_count; ++i) {
        const float fraction = straight_count == 1 ? 1.0f :
          static_cast<float>(i) / (straight_count - 1);
        const float speed = high_speed - (1.0f - fraction) * (high_speed - low_speed);
        const auto row = first_tail + i;
        xt::view(state_.cvx, row, xt::all()) = speed;
        xt::view(state_.cvy, row, xt::all()) = 0.0f;
        xt::view(state_.cwz, row, xt::all()) = 0.0f;
      }
    } else if (fallback_count_ > 0 && tail_count > 0) {
      sampleEscapePrimitives(first_tail, tail_count);
    }

    if (frenet_row_count_ > 0) {
      if (collect_frenet_diagnostics_) {
        const auto start = std::chrono::steady_clock::now();
        sampleFrenet(frenet_first_row_, frenet_row_count_);
        frenet_diagnostics_.sampling_us += std::chrono::duration<float, std::micro>(
          std::chrono::steady_clock::now() - start).count();
      } else {
        sampleFrenet(frenet_first_row_, frenet_row_count_);
      }
    }

    updateStateVelocities(state_);
    integrateStateVelocities(generated_trajectories_, state_);
  } else {
    updateInitialStateVelocities(state_);
    if (auto * envelope = dynamic_cast<OmniEnvelopeMotionModel *>(motion_model_.get())) {
      envelope->predictRows(state_, noisy_row_count);
    } else {
      motion_model_->predict(state_);
    }
    integrateStateVelocities(generated_trajectories_, state_, noisy_row_count);
  }
}

void Optimizer::applyControlSequenceConstraints()
{
  auto & s = settings_;

  if (isHolonomic()) {
    control_sequence_.vy = xt::clip(control_sequence_.vy, -s.constraints.vy, s.constraints.vy);
  }

  control_sequence_.vx = xt::clip(control_sequence_.vx, s.constraints.vx_min, s.constraints.vx_max);
  control_sequence_.wz = xt::clip(control_sequence_.wz, -s.constraints.wz, s.constraints.wz);

  float max_delta_vx = s.model_dt * s.constraints.ax_max;
  float min_delta_vx = s.model_dt * s.constraints.ax_min;
  float max_delta_vy = s.model_dt * s.constraints.ay_max;
  float min_delta_vy = s.model_dt * s.constraints.ay_min;
  float max_delta_wz = s.model_dt * s.constraints.az_max;
  float vx_last = control_sequence_.vx(0);
  float vy_last = control_sequence_.vy(0);
  float wz_last = control_sequence_.wz(0);
  for (unsigned int i = 1; i != control_sequence_.vx.shape(0); i++) {
    float & vx_curr = control_sequence_.vx(i);
    if (vx_last > 0) {
      vx_curr = std::clamp(vx_curr, vx_last + min_delta_vx, vx_last + max_delta_vx);
    } else {
      vx_curr = std::clamp(vx_curr, vx_last - max_delta_vx, vx_last - min_delta_vx);
    }
    vx_last = vx_curr;

    float & wz_curr = control_sequence_.wz(i);
    wz_curr = std::clamp(wz_curr, wz_last - max_delta_wz, wz_last + max_delta_wz);
    wz_last = wz_curr;

    if (isHolonomic()) {
      float & vy_curr = control_sequence_.vy(i);
      if (vy_last > 0) {
        vy_curr = std::clamp(vy_curr, vy_last + min_delta_vy, vy_last + max_delta_vy);
      } else {
        vy_curr = std::clamp(vy_curr, vy_last - max_delta_vy, vy_last - min_delta_vy);
      }
      vy_last = vy_curr;
    }
  }

  motion_model_->applyConstraints(control_sequence_);
}

void Optimizer::updateStateVelocities(
  models::State & state) const
{
  updateInitialStateVelocities(state);
  propagateStateVelocitiesFromInitials(state);
}

void Optimizer::updateInitialStateVelocities(
  models::State & state) const
{
  xt::noalias(xt::view(state.vx, xt::all(), 0)) = static_cast<float>(state.speed.linear.x);
  xt::noalias(xt::view(state.wz, xt::all(), 0)) = static_cast<float>(state.speed.angular.z);

  if (isHolonomic()) {
    xt::noalias(xt::view(state.vy, xt::all(), 0)) = static_cast<float>(state.speed.linear.y);
  }
}

void Optimizer::propagateStateVelocitiesFromInitials(
  models::State & state) const
{
  motion_model_->predict(state);
}

void Optimizer::integrateStateVelocities(
  xt::xtensor<float, 2> & trajectory,
  const xt::xtensor<float, 2> & sequence) const
{
  float initial_yaw = static_cast<float>(tf2::getYaw(state_.pose.pose.orientation));

  const bool holonomic = isHolonomic();
  const auto & limits = settings_.effective_speed;
  const auto * velocities = &sequence;
  xt::xtensor<float, 2> effective_sequence;
  if (limits.enabled()) {
    effective_sequence = sequence;
    for (size_t step = 0; step < sequence.shape()[0]; ++step) {
      auto & vx = effective_sequence(step, 0);
      auto & wz = effective_sequence(step, 1);
      float vy = holonomic ? sequence(step, 2) : 0.0f;
      models::applyEffectiveSpeedDeadzone(vx, vy, wz, limits);
      if (holonomic) {
        effective_sequence(step, 2) = vy;
      }
    }
    velocities = &effective_sequence;
  }

  const auto vx = xt::view(*velocities, xt::all(), 0);
  const auto wz = xt::view(*velocities, xt::all(), 1);

  auto traj_x = xt::view(trajectory, xt::all(), 0);
  auto traj_y = xt::view(trajectory, xt::all(), 1);
  auto traj_yaws = xt::view(trajectory, xt::all(), 2);

  xt::noalias(traj_yaws) = cumsum_1d(wz * settings_.model_dt) + initial_yaw;

  auto yaw_cos = xt::roll(xt::eval(xt::cos(traj_yaws)), 1);
  auto yaw_sin = xt::roll(xt::eval(xt::sin(traj_yaws)), 1);
  xt::view(yaw_cos, 0) = cosf(initial_yaw);
  xt::view(yaw_sin, 0) = sinf(initial_yaw);

  auto && dx = xt::eval(vx * yaw_cos);
  auto && dy = xt::eval(vx * yaw_sin);

  if (holonomic) {
    const auto vy = xt::view(*velocities, xt::all(), 2);
    dx = dx - vy * yaw_sin;
    dy = dy + vy * yaw_cos;
  }

  xt::noalias(traj_x) = state_.pose.pose.position.x + cumsum_1d(dx * settings_.model_dt);
  xt::noalias(traj_y) = state_.pose.pose.position.y + cumsum_1d(dy * settings_.model_dt);
}

void Optimizer::integrateStateVelocities(
  models::Trajectories & trajectories,
  const models::State & state) const
{
  integrateStateVelocities(trajectories, state, state.vx.shape(0));
}

void Optimizer::integrateStateVelocities(
  models::Trajectories & trajectories,
  const models::State & state,
  std::size_t row_count) const
{
  const float initial_yaw = static_cast<float>(tf2::getYaw(state.pose.pose.orientation));
  const double initial_x = state.pose.pose.position.x;
  const double initial_y = state.pose.pose.position.y;
  const float model_dt = settings_.model_dt;
  const bool holonomic = isHolonomic();
  const auto & shape = state.vx.shape();
  const auto count = std::min(row_count, shape[0]);
  const auto steps = shape[1];
  if (trajectories.x.shape() != shape ||
    trajectories.y.shape() != shape ||
    trajectories.yaws.shape() != shape)
  {
    trajectories.x.resize(shape);
    trajectories.y.resize(shape);
    trajectories.yaws.resize(shape);
  }
  const float initial_cosine = std::cos(initial_yaw);
  const float initial_sine = std::sin(initial_yaw);
  const float * __restrict__ src_vx = state.vx.data();
  const float * __restrict__ src_vy = holonomic ? state.vy.data() : nullptr;
  const float * __restrict__ src_wz = state.wz.data();
  float * __restrict__ dst_x = trajectories.x.data();
  float * __restrict__ dst_y = trajectories.y.data();
  float * __restrict__ dst_yaw = trajectories.yaws.data();

  const auto integrate = [&](auto apply_deadzone) {
      using Batch = xsimd::batch<float>;
      constexpr std::size_t W = Batch::size;
      const Batch init_x_b(static_cast<float>(initial_x));
      const Batch init_y_b(static_cast<float>(initial_y));
      const Batch init_yaw_b(initial_yaw);
      const Batch dt_b(model_dt);
      const Batch init_cos_b(initial_cosine);
      const Batch init_sin_b(initial_sine);
      const Batch zero_b(0.0f);
      const auto & limits = settings_.effective_speed;
      const Batch linear_sq_b(limits.linear * limits.linear);
      const Batch angular_b(limits.angular);

      alignas(64) float vx_buf[W];
      alignas(64) float vy_buf[W];
      alignas(64) float wz_buf[W];
      alignas(64) float x_buf[W];
      alignas(64) float y_buf[W];
      alignas(64) float yaw_buf[W];

      size_t i = 0;
      for (; i + W <= count; i += W) {
        Batch x(0.0f);
        Batch y(0.0f);
        Batch yaw_delta(0.0f);
        Batch yaw(initial_yaw);
        for (size_t j = 0; j < steps; ++j) {
          for (size_t lane = 0; lane < W; ++lane) {
            const size_t idx = (i + lane) * steps + j;
            vx_buf[lane] = src_vx[idx];
            vy_buf[lane] = holonomic ? src_vy[idx] : 0.0f;
            wz_buf[lane] = src_wz[idx];
          }
          Batch vx = Batch::load_aligned(vx_buf);
          Batch vy = Batch::load_aligned(vy_buf);
          Batch wz = Batch::load_aligned(wz_buf);

          Batch sine = init_sin_b;
          Batch cosine = init_cos_b;
          if (j != 0) {
            const auto sc = xsimd::sincos(yaw);
            sine = sc.first;
            cosine = sc.second;
          }

          if constexpr (decltype(apply_deadzone)::value) {
            const auto lin_dead = limits.linear > 0.0f ?
              ((vx * vx + vy * vy) < linear_sq_b) :
              ((vx == zero_b) & (vy == zero_b));
            vx = xsimd::select(lin_dead, zero_b, vx);
            vy = xsimd::select(lin_dead, zero_b, vy);
            if (limits.angular > 0.0f) {
              wz = xsimd::select(lin_dead & (xsimd::abs(wz) < angular_b), zero_b, wz);
            }
          }

          Batch dx = vx * cosine;
          Batch dy = vx * sine;
          if (holonomic) {
            dx -= vy * sine;
            dy += vy * cosine;
          }
          x += dx * dt_b;
          y += dy * dt_b;
          yaw_delta += wz * dt_b;
          yaw = yaw_delta + init_yaw_b;

          (init_x_b + x).store_aligned(x_buf);
          (init_y_b + y).store_aligned(y_buf);
          yaw.store_aligned(yaw_buf);
          for (size_t lane = 0; lane < W; ++lane) {
            const size_t idx = (i + lane) * steps + j;
            dst_x[idx] = x_buf[lane];
            dst_y[idx] = y_buf[lane];
            dst_yaw[idx] = yaw_buf[lane];
          }
        }
      }

      for (; i < count; ++i) {
        // Keep the cumulative sums separate from the initial pose, as in cumsum.
        float x = 0.0f;
        float y = 0.0f;
        float yaw_delta = 0.0f;
        float yaw = initial_yaw;
        const size_t row_offset = i * steps;
        for (size_t j = 0; j < steps; ++j) {
          const float cosine = j == 0 ? initial_cosine : std::cos(yaw);
          const float sine = j == 0 ? initial_sine : std::sin(yaw);
          const size_t idx = row_offset + j;
          float vx = src_vx[idx];
          float vy = holonomic ? src_vy[idx] : 0.0f;
          float wz = src_wz[idx];
          if constexpr (decltype(apply_deadzone)::value) {
            models::applyEffectiveSpeedDeadzone(vx, vy, wz, settings_.effective_speed);
          }
          float dx = vx * cosine;
          float dy = vx * sine;
          if (holonomic) {
            dx -= vy * sine;
            dy += vy * cosine;
          }
          x += dx * model_dt;
          y += dy * model_dt;
          yaw_delta += wz * model_dt;
          yaw = yaw_delta + initial_yaw;
          dst_x[idx] = initial_x + x;
          dst_y[idx] = initial_y + y;
          dst_yaw[idx] = yaw;
        }
      }
    };
  if (settings_.effective_speed.enabled()) {
    integrate(std::true_type{});
  } else {
    integrate(std::false_type{});
  }
}

xt::xtensor<float, 2> Optimizer::getOptimizedTrajectory()
{
  const bool is_holo = isHolonomic();
  auto && sequence =
    xt::xtensor<float, 2>::from_shape({settings_.time_steps, is_holo ? 3u : 2u});
  auto && trajectories = xt::xtensor<float, 2>::from_shape({settings_.time_steps, 3});

  xt::noalias(xt::view(sequence, xt::all(), 0)) = control_sequence_.vx;
  xt::noalias(xt::view(sequence, xt::all(), 1)) = control_sequence_.wz;

  if (is_holo) {
    xt::noalias(xt::view(sequence, xt::all(), 2)) = control_sequence_.vy;
  }

  integrateStateVelocities(trajectories, sequence);
  return std::move(trajectories);
}

void Optimizer::updateControlSequence()
{
  const bool is_holo = isHolonomic();
  auto & s = settings_;
  if (collect_frenet_diagnostics_) {
    critic_costs_ = costs_;
  }
  const auto add_control_cost = [&](const auto & controls, const auto & nominal, float stddev) {
      if (stddev <= 0.0f) {
        return;
      }
      auto per_row = xt::sum(xt::view(nominal, xt::newaxis(), xt::all()) *
          (controls - nominal), 1, immediate);
      if (noisy_row_count_ < s.batch_size && s.time_steps > 0) {
        // Coherent deterministic candidates (Frenet, turn, straight, escape) persist across
        // the rollout. Normalize their cross term over time instead of counting it as
        // independent per-step Gaussian noise.
        xt::view(per_row, xt::range(noisy_row_count_, s.batch_size)) /=
          static_cast<float>(s.time_steps);
      }
      xt::noalias(costs_) += s.gamma / powf(stddev, 2) * per_row;
    };
  add_control_cost(state_.cvx, control_sequence_.vx, s.sampling_std.vx);
  add_control_cost(state_.cwz, control_sequence_.wz, s.sampling_std.wz);
  if (is_holo) {
    add_control_cost(state_.cvy, control_sequence_.vy, s.sampling_std.vy);
  }

  const std::size_t batch = costs_.size();
  const std::size_t steps = control_sequence_.vx.size();
  const float * costs_data = costs_.data();
  float min_cost = batch > 0 ? costs_data[0] : 0.0f;
  for (std::size_t row = 1; row < batch; ++row) {
    if (costs_data[row] < min_cost) {
      min_cost = costs_data[row];
    }
  }

  float temperature = settings_.temperature;
  if (settings_.ess_target > 0.0f && batch > 1) {
    const auto ess = [costs_data, batch, min_cost](float lambda) {
        const float inv_lambda = 1.0f / lambda;
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (std::size_t row = 0; row < batch; ++row) {
          const float w = std::exp((min_cost - costs_data[row]) * inv_lambda);
          sum += w;
          sum_sq += w * w;
        }
        return sum * sum / std::max(sum_sq, 1e-12f);
      };
    float lo = std::max(settings_.ess_temp_min, 1e-4f);
    float hi = std::max(settings_.ess_temp_max, lo);
    if (ess(lo) >= settings_.ess_target) {
      temperature = lo;
    } else if (ess(hi) <= settings_.ess_target) {
      temperature = hi;
    } else {
      for (int iter = 0; iter < 10; ++iter) {
        const float mid = 0.5f * (lo + hi);
        if (ess(mid) < settings_.ess_target) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      temperature = 0.5f * (lo + hi);
    }
  }

  if (softmax_weights_.size() != batch) {
    softmax_weights_.resize(batch);
  }
  const float inv_temp = 1.0f / temperature;
  float weight_sum = 0.0f;
  for (std::size_t row = 0; row < batch; ++row) {
    const float w = std::exp((min_cost - costs_data[row]) * inv_temp);
    softmax_weights_[row] = w;
    weight_sum += w;
  }
  const float inv_weight_sum = weight_sum > 0.0f ? 1.0f / weight_sum : 0.0f;
  float weight_sq_sum = 0.0f;
  for (std::size_t row = 0; row < batch; ++row) {
    const float w = softmax_weights_[row] * inv_weight_sum;
    softmax_weights_[row] = w;
    weight_sq_sum += w * w;
  }

  if (collect_frenet_diagnostics_) {
    auto & diag = frenet_diagnostics_;
    diag.scored = true;
    diag.ess = 1.0f / std::max(weight_sq_sum, 1e-12f);
    const auto empty_group = FrenetDiagnostics::Group{
      std::numeric_limits<float>::max(), 0.0f, std::numeric_limits<float>::max(),
      0.0f, 0.0f, 0.0f, 0.0f};
    diag.frenet = empty_group;
    diag.other = empty_group;
    for (unsigned int row = 0; row < s.batch_size; ++row) {
      auto & group = row >= frenet_first_row_ && row < frenet_first_row_ + frenet_row_count_ ?
        diag.frenet : diag.other;
      const float gamma_cost = costs_(row) - critic_costs_(row);
      if (critic_costs_(row) < group.min_critic_cost) {
        group.min_critic_cost = critic_costs_(row);
        group.gamma_at_min_critic = gamma_cost;
      }
      if (costs_(row) < group.min_total_cost) {
        group.min_total_cost = costs_(row);
        group.gamma_at_min_total = gamma_cost;
        const unsigned int command_index = s.shift_control_sequence && s.time_steps > 1 ? 1 : 0;
        group.best_vx = state_.cvx(row, command_index);
        group.best_wz = state_.cwz(row, command_index);
      }
      group.softmax_mass += softmax_weights_[row];
    }
  }

  float * __restrict__ dst_vx = control_sequence_.vx.data();
  float * __restrict__ dst_wz = control_sequence_.wz.data();
  float * __restrict__ dst_vy = is_holo ? control_sequence_.vy.data() : nullptr;
  std::fill_n(dst_vx, steps, 0.0f);
  std::fill_n(dst_wz, steps, 0.0f);
  if (is_holo) {
    std::fill_n(dst_vy, steps, 0.0f);
  }

  const float * __restrict__ cvx = state_.cvx.data();
  const float * __restrict__ cwz = state_.cwz.data();
  const float * __restrict__ cvy = is_holo ? state_.cvy.data() : nullptr;
  for (std::size_t row = 0; row < batch; ++row) {
    const float w = softmax_weights_[row];
    const std::size_t offset = row * steps;
    for (std::size_t t = 0; t < steps; ++t) {
      dst_vx[t] += w * cvx[offset + t];
      dst_wz[t] += w * cwz[offset + t];
    }
    if (is_holo) {
      for (std::size_t t = 0; t < steps; ++t) {
        dst_vy[t] += w * cvy[offset + t];
      }
    }
  }

  applyControlSequenceConstraints();
}

geometry_msgs::msg::TwistStamped Optimizer::getControlFromSequenceAsTwist(
  const builtin_interfaces::msg::Time & stamp)
{
  unsigned int offset = settings_.shift_control_sequence ? 1 : 0;

  auto vx = control_sequence_.vx(offset);
  auto wz = control_sequence_.wz(offset);

  if (isHolonomic()) {
    auto vy = control_sequence_.vy(offset);
    return utils::toTwistStamped(vx, vy, wz, stamp, costmap_ros_->getBaseFrameID());
  }

  return utils::toTwistStamped(vx, wz, stamp, costmap_ros_->getBaseFrameID());
}

void Optimizer::setMotionModel(const std::string & model)
{
  if (model == "DiffDrive") {
    motion_model_ = std::make_shared<DiffDriveMotionModel>();
  } else if (model == "Omni") {
    motion_model_ = std::make_shared<OmniMotionModel>();
  } else if (model == "Ackermann") {
    motion_model_ = std::make_shared<AckermannMotionModel>(parameters_handler_, name_);
  } else if (model == "OmniEnvelope") {
    auto envelope_model = std::make_shared<OmniEnvelopeMotionModel>(parameters_handler_, name_);
    parameters_handler_->addDynamicParamCallback(
      name_ + ".OmniEnvelope.stair_mode_enabled",
      [this](const rclcpp::Parameter & parameter) {
        setMotionProfile(parameter.as_bool() ? "stair" : default_profile_name_);
      });
    motion_model_ = std::move(envelope_model);
  } else {
    throw nav2_core::ControllerException(
            std::string(
              "Model " + model + " is not valid! Valid options are DiffDrive, Omni, "
              "Ackermann, or OmniEnvelope"));
  }
  motion_model_->initialize(settings_.constraints, settings_.model_dt);
}

void Optimizer::syncMotionModelProfile()
{
  if (!active_profile_) {
    return;
  }
  if (auto * envelope_model = dynamic_cast<OmniEnvelopeMotionModel *>(motion_model_.get())) {
    if (speed_limit_ == nav2_costmap_2d::NO_SPEED_LIMIT) {
      envelope_model->setProfile(active_profile_);
    } else {
      auto effective = std::make_shared<models::MotionProfile>(*active_profile_);
      effective->constraints = settings_.constraints;
      envelope_model->setProfile(std::move(effective));
    }
  }
}

void Optimizer::applyActiveSpeedLimit(bool cap_to_profile)
{
  auto & s = settings_;
  if (speed_limit_ == nav2_costmap_2d::NO_SPEED_LIMIT) {
    s.constraints.vx_max = s.base_constraints.vx_max;
    s.constraints.vx_min = s.base_constraints.vx_min;
    s.constraints.vy = s.base_constraints.vy;
    s.constraints.wz = s.base_constraints.wz;
  } else if (speed_limit_percentage_) {
    // Speed limit is expressed in % from maximum speed of robot
    const double ratio = speed_limit_ / 100.0;
    s.constraints.vx_max = s.base_constraints.vx_max * ratio;
    s.constraints.vx_min = s.base_constraints.vx_min * ratio;
    s.constraints.vy = s.base_constraints.vy * ratio;
    s.constraints.wz = s.base_constraints.wz * ratio;
  } else {
    // Speed limit is expressed in absolute value
    const double base_vx = static_cast<double>(s.base_constraints.vx_max);
    const double effective = cap_to_profile ? std::min(speed_limit_, base_vx) : speed_limit_;
    const double ratio = base_vx > 0.0 ? effective / base_vx : 0.0;
    s.constraints.vx_max = s.base_constraints.vx_max * ratio;
    s.constraints.vx_min = s.base_constraints.vx_min * ratio;
    s.constraints.vy = s.base_constraints.vy * ratio;
    s.constraints.wz = s.base_constraints.wz * ratio;
  }
  motion_model_->initialize(settings_.constraints, settings_.model_dt);
  syncMotionModelProfile();
}

void Optimizer::setSpeedLimit(double speed_limit, bool percentage)
{
  speed_limit_ = speed_limit;
  speed_limit_percentage_ = percentage;
  applyActiveSpeedLimit(false);
}

models::Trajectories & Optimizer::getGeneratedTrajectories()
{
  return generated_trajectories_;
}

}  // namespace gmppi_local_planner
