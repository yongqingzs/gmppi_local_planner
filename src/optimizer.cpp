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
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>
#include <cmath>
#include <xtensor/xmath.hpp>
#include <xtensor/xrandom.hpp>
#include <xtensor/xnoalias.hpp>

#include "nav2_core/controller_exceptions.hpp"
#include "nav2_costmap_2d/costmap_filters/filter_values.hpp"

namespace gmppi_local_planner
{

using namespace xt::placeholders;  // NOLINT
using xt::evaluation_strategy::immediate;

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

  const auto update_sampling_std = [this]() {
      auto & sampling_std = settings_.sampling_std;
      const auto & limits = settings_.base_constraints;
      sampling_std = configured_sampling_std_;
      if (sampling_std.vx < 0.0f) {
        sampling_std.vx = 0.28f * std::max(limits.vx_max - limits.vx_min, 0.5f);
      }
      if (sampling_std.vy < 0.0f) {
        sampling_std.vy = isHolonomic() ? 0.5f * std::max(limits.vy, 0.0f) : 0.0f;
      }
      if (sampling_std.wz < 0.0f) {
        sampling_std.wz = 0.7f * std::max(limits.wz, 0.5f);
      }
    };
  update_sampling_std();
  parameters_handler_->addPostCallback([this, update_sampling_std]() {
      update_sampling_std();
      reset();
    });

  double controller_frequency;
  getParentParam(controller_frequency, "controller_frequency", 0.0, ParameterType::Static);
  setOffset(controller_frequency);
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
    settings_.constraints = settings_.base_constraints;
  }

  costs_ = xt::zeros<float>({settings_.batch_size});
  generated_trajectories_.reset(settings_.batch_size, settings_.time_steps);

  noise_generator_.reset(settings_, isHolonomic());
  motion_model_->initialize(settings_.constraints, settings_.model_dt);

  RCLCPP_DEBUG(logger_, "Optimizer reset");
}

std::shared_ptr<const OmniEnvelopeMotionModel> Optimizer::getOmniEnvelopeModel() const
{
  return std::dynamic_pointer_cast<const OmniEnvelopeMotionModel>(motion_model_);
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
    generateNoisedTrajectories();
    // Each batch needs fresh costs and collision status for its own trajectories.
    costs_.fill(0.0f);
    critics_data_.fail_flag = false;
    critics_data_.iteration = i;
    critic_manager_.evalTrajectoriesScores(critics_data_);
    if (critics_data_.fail_flag) {
      continue;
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

  critics_data_.fail_flag = false;
  critics_data_.goal_checker = goal_checker;
  critics_data_.motion_model = motion_model_;
  critics_data_.furthest_reached_path_point.reset();
  critics_data_.path_pts_valid.reset();
}

void Optimizer::shiftControlSequence()
{
  using namespace xt::placeholders;  // NOLINT
  control_sequence_.vx = xt::roll(control_sequence_.vx, -1);
  control_sequence_.wz = xt::roll(control_sequence_.wz, -1);


  xt::view(control_sequence_.vx, -1) =
    xt::view(control_sequence_.vx, -2);

  xt::view(control_sequence_.wz, -1) =
    xt::view(control_sequence_.wz, -2);


  if (isHolonomic()) {
    control_sequence_.vy = xt::roll(control_sequence_.vy, -1);
    xt::view(control_sequence_.vy, -1) =
      xt::view(control_sequence_.vy, -2);
  }
}

void Optimizer::generateNoisedTrajectories()
{
  noise_generator_.setNoisedControls(state_, control_sequence_);
  noise_generator_.generateNextNoises();

  const auto & s = settings_;
  // Leave at least one noisy row and give the straight candidates priority at the tail.
  const auto available_rows = s.batch_size > 0 ? s.batch_size - 1 : 0;
  const auto straight_count = std::min(
    static_cast<unsigned int>(std::max(0, s.deterministic_straight_samples)), available_rows);
  const auto first_straight = s.batch_size - straight_count;
  const auto turn_pairs = std::min(
    static_cast<unsigned int>(std::max(0, s.deterministic_turn_samples)),
    available_rows - straight_count) / 2;

  if (turn_pairs > 0) {
    const auto first_turn = first_straight - 2 * turn_pairs;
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

  // Give straight-line progress a range of speeds to compete with noisy turns.
  if (straight_count > 0) {
    const float high_speed = s.constraints.vx_max;
    const float low_speed = std::clamp(0.4f * high_speed, s.constraints.vx_min, high_speed);
    for (unsigned int i = 0; i < straight_count; ++i) {
      const float fraction = straight_count == 1 ? 1.0f :
        static_cast<float>(i) / (straight_count - 1);
      const float speed = high_speed - (1.0f - fraction) * (high_speed - low_speed);
      const auto row = first_straight + i;
      xt::view(state_.cvx, row, xt::all()) = speed;
      xt::view(state_.cvy, row, xt::all()) = 0.0f;
      xt::view(state_.cwz, row, xt::all()) = 0.0f;
    }
  }

  updateStateVelocities(state_);
  integrateStateVelocities(generated_trajectories_, state_);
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
  const float initial_yaw = static_cast<float>(tf2::getYaw(state.pose.pose.orientation));
  const double initial_x = state.pose.pose.position.x;
  const double initial_y = state.pose.pose.position.y;
  const float model_dt = settings_.model_dt;
  const bool holonomic = isHolonomic();
  const auto & shape = state.vx.shape();
  const auto count = shape[0];
  const auto steps = shape[1];
  trajectories.x.resize(shape);
  trajectories.y.resize(shape);
  trajectories.yaws.resize(shape);
  const float initial_cosine = std::cos(initial_yaw);
  const float initial_sine = std::sin(initial_yaw);

  const auto integrate = [&](auto apply_deadzone) {
      for (size_t i = 0; i < count; ++i) {
        // Keep the cumulative sums separate from the initial pose, as in cumsum.
        float x = 0.0f;
        float y = 0.0f;
        float yaw_delta = 0.0f;
        float yaw = initial_yaw;
        for (size_t j = 0; j < steps; ++j) {
          const float cosine = j == 0 ? initial_cosine : std::cos(yaw);
          const float sine = j == 0 ? initial_sine : std::sin(yaw);
          float vx = state.vx(i, j);
          float vy = holonomic ? state.vy(i, j) : 0.0f;
          float wz = state.wz(i, j);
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
          trajectories.x(i, j) = initial_x + x;
          trajectories.y(i, j) = initial_y + y;
          trajectories.yaws(i, j) = yaw;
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
  auto bounded_noises_vx = state_.cvx - control_sequence_.vx;
  auto bounded_noises_wz = state_.cwz - control_sequence_.wz;
  xt::noalias(costs_) +=
    s.gamma / powf(s.sampling_std.vx, 2) * xt::sum(
    xt::view(control_sequence_.vx, xt::newaxis(), xt::all()) * bounded_noises_vx, 1, immediate);
  xt::noalias(costs_) +=
    s.gamma / powf(s.sampling_std.wz, 2) * xt::sum(
    xt::view(control_sequence_.wz, xt::newaxis(), xt::all()) * bounded_noises_wz, 1, immediate);

  if (is_holo && s.sampling_std.vy > 0.0f) {
    auto bounded_noises_vy = state_.cvy - control_sequence_.vy;
    xt::noalias(costs_) +=
      s.gamma / powf(s.sampling_std.vy, 2) * xt::sum(
      xt::view(control_sequence_.vy, xt::newaxis(), xt::all()) * bounded_noises_vy,
      1, immediate);
  }

  auto && costs_normalized = costs_ - xt::amin(costs_, immediate);
  auto && exponents = xt::eval(xt::exp(-1 / settings_.temperature * costs_normalized));
  auto && softmaxes = xt::eval(exponents / xt::sum(exponents, immediate));
  auto && softmaxes_extened = xt::eval(xt::view(softmaxes, xt::all(), xt::newaxis()));

  xt::noalias(control_sequence_.vx) = xt::sum(state_.cvx * softmaxes_extened, 0, immediate);
  xt::noalias(control_sequence_.wz) = xt::sum(state_.cwz * softmaxes_extened, 0, immediate);
  if (is_holo) {
    xt::noalias(control_sequence_.vy) = xt::sum(state_.cvy * softmaxes_extened, 0, immediate);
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
      [weak_model = std::weak_ptr<OmniEnvelopeMotionModel>(envelope_model)](
        const rclcpp::Parameter & parameter) {
        if (auto active_model = weak_model.lock()) {
          active_model->setStairMode(parameter.as_bool());
        }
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

void Optimizer::setSpeedLimit(double speed_limit, bool percentage)
{
  auto & s = settings_;
  if (speed_limit == nav2_costmap_2d::NO_SPEED_LIMIT) {
    s.constraints.vx_max = s.base_constraints.vx_max;
    s.constraints.vx_min = s.base_constraints.vx_min;
    s.constraints.vy = s.base_constraints.vy;
    s.constraints.wz = s.base_constraints.wz;
  } else {
    if (percentage) {
      // Speed limit is expressed in % from maximum speed of robot
      double ratio = speed_limit / 100.0;
      s.constraints.vx_max = s.base_constraints.vx_max * ratio;
      s.constraints.vx_min = s.base_constraints.vx_min * ratio;
      s.constraints.vy = s.base_constraints.vy * ratio;
      s.constraints.wz = s.base_constraints.wz * ratio;
    } else {
      // Speed limit is expressed in absolute value
      double ratio = speed_limit / s.base_constraints.vx_max;
      s.constraints.vx_max = s.base_constraints.vx_max * ratio;
      s.constraints.vx_min = s.base_constraints.vx_min * ratio;
      s.constraints.vy = s.base_constraints.vy * ratio;
      s.constraints.wz = s.base_constraints.wz * ratio;
    }
  }
  motion_model_->initialize(settings_.constraints, settings_.model_dt);
}

models::Trajectories & Optimizer::getGeneratedTrajectories()
{
  return generated_trajectories_;
}

}  // namespace gmppi_local_planner
