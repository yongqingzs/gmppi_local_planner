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

#include <chrono>
#include <cmath>
#include <cstring>
#include <string_view>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "nav2_costmap_2d/cost_values.hpp"
#include "rclcpp/rclcpp.hpp"
#include "gmppi_local_planner/optimizer.hpp"

// Tests main optimizer functions

class RosLockGuard
{
public:
  RosLockGuard() {rclcpp::init(0, nullptr);}
  ~RosLockGuard() {rclcpp::shutdown();}
};
RosLockGuard g_rclcpp;

using namespace gmppi_local_planner;  // NOLINT
using namespace gmppi_local_planner::critics;  // NOLINT
using namespace gmppi_local_planner::utils;  // NOLINT
using xt::evaluation_strategy::immediate;

class OptimizerTester : public Optimizer
{
public:
  OptimizerTester()
  : Optimizer() {}

  void testSetDiffModel()
  {
    EXPECT_EQ(motion_model_.get(), nullptr);
    EXPECT_NO_THROW(setMotionModel("DiffDrive"));
    EXPECT_NE(motion_model_.get(), nullptr);
    EXPECT_TRUE(dynamic_cast<DiffDriveMotionModel *>(motion_model_.get()));
    EXPECT_FALSE(isHolonomic());
  }

  float updateTwoCandidateSequence(float ess_target)
  {
    setMotionModel("DiffDrive");
    settings_.batch_size = 2;
    settings_.sampling_std = {1.0f, 0.0f, 1.0f};
    settings_.constraints.vx_max = 1.0f;
    settings_.temperature = 0.25f;
    settings_.ess_target = ess_target;
    settings_.ess_temp_min = 0.02f;
    settings_.ess_temp_max = 0.2f;
    state_.reset(2, 1);
    state_.cvx(1, 0) = 1.0f;
    control_sequence_.reset(1);
    costs_ = {10.0f, 10.1f};
    updateControlSequence();
    return control_sequence_.vx(0);
  }

  void testSetOmniModel()
  {
    EXPECT_EQ(motion_model_.get(), nullptr);
    EXPECT_NO_THROW(setMotionModel("Omni"));
    EXPECT_NE(motion_model_.get(), nullptr);
    EXPECT_TRUE(dynamic_cast<OmniMotionModel *>(motion_model_.get()));
    EXPECT_TRUE(isHolonomic());
  }

  void testSetAckModel()
  {
    EXPECT_EQ(motion_model_.get(), nullptr);
    EXPECT_NO_THROW(setMotionModel("Ackermann"));
    EXPECT_NE(motion_model_.get(), nullptr);
    EXPECT_TRUE(dynamic_cast<AckermannMotionModel *>(motion_model_.get()));
    EXPECT_FALSE(isHolonomic());
  }

  void testSetRandModel()
  {
    EXPECT_EQ(motion_model_.get(), nullptr);
    try {
      setMotionModel("Random");
      FAIL();
    } catch (...) {
      SUCCEED();
    }
    EXPECT_EQ(motion_model_.get(), nullptr);
  }

  void resetMotionModel()
  {
    motion_model_.reset();
  }

  void setOffsetWrapper(const double freq)
  {
    return setOffset(freq);
  }

  bool getShiftControlSequence()
  {
    return settings_.shift_control_sequence;
  }

  void fillOptimizerWithGarbage()
  {
    state_.vx = 0.43432 * xt::ones<float>({1000, 10});
    control_sequence_.vx = 342.0 * xt::ones<float>({30});
    control_history_[0] = {43, 5646, 32432};
    costs_ = 5.32 * xt::ones<float>({56453});
    generated_trajectories_.x = 432.234 * xt::ones<float>({7865, 1});
  }

  void testReset()
  {
    reset();

    EXPECT_EQ(state_.vx, xt::zeros<float>({1000, 50}));
    EXPECT_EQ(control_sequence_.vx, xt::zeros<float>({50}));
    EXPECT_EQ(control_history_[0].vx, 0.0);
    EXPECT_EQ(control_history_[0].vy, 0.0);
    EXPECT_NEAR(xt::sum(costs_, immediate)(), 0, 1e-6);
    EXPECT_EQ(generated_trajectories_.x, xt::zeros<float>({1000, 50}));
  }

  bool fallbackWrapper(bool fail)
  {
    return fallback(fail);
  }

  void testPrepare(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    const geometry_msgs::msg::Twist & robot_speed,
    const nav_msgs::msg::Path & plan,
    const geometry_msgs::msg::Pose & goal,
    nav2_core::GoalChecker * goal_checker)
  {
    prepare(robot_pose, robot_speed, plan, goal, goal_checker);

    EXPECT_EQ(critics_data_.goal_checker, nullptr);
    EXPECT_NEAR(xt::sum(costs_, immediate)(), 0, 1e-6);  // should be reset
    EXPECT_FALSE(critics_data_.fail_flag);  // should be reset
    EXPECT_FALSE(critics_data_.motion_model->isHolonomic());  // object is valid + diff drive
    EXPECT_FALSE(critics_data_.furthest_reached_path_point.has_value());  // val is not set
    EXPECT_FALSE(critics_data_.path_pts_valid.has_value());  // val is not set
    EXPECT_EQ(state_.pose.pose.position.x, 999);
    EXPECT_EQ(state_.speed.linear.y, 4.0);
    EXPECT_EQ(path_.x.shape(0), 17u);
  }

  void shiftControlSequenceWrapper()
  {
    return shiftControlSequence();
  }

  std::pair<double, double> getVelLimits()
  {
    auto & s = settings_;
    return {s.constraints.vx_min, s.constraints.vx_max};
  }

  models::ControlConstraints & getControlConstraints()
  {
    return settings_.constraints;
  }

  models::SamplingStd getSamplingStd() const
  {
    return settings_.sampling_std;
  }

  void applyControlSequenceConstraintsWrapper()
  {
    return applyControlSequenceConstraints();
  }

  models::ControlSequence & grabControlSequence()
  {
    return control_sequence_;
  }

  const models::State & getState() const
  {
    return state_;
  }

  unsigned int getFrenetFirstRow() const
  {
    return frenet_first_row_;
  }

  unsigned int getFrenetRowCount() const
  {
    return frenet_row_count_;
  }

  void testupdateStateVels()
  {
    // updateInitialStateVelocities
    models::State state;
    state.reset(1000, 50);
    state.speed.linear.x = 5.0;
    state.speed.linear.y = 1.0;
    state.speed.angular.z = 6.0;
    state.cvx = 0.75 * xt::ones<float>({1000, 50});
    state.cvy = 0.5 * xt::ones<float>({1000, 50});
    state.cwz = 0.1 * xt::ones<float>({1000, 50});
    updateInitialStateVelocities(state);
    EXPECT_NEAR(state.vx(0, 0), 5.0, 1e-6);
    EXPECT_NEAR(state.vy(0, 0), 1.0, 1e-6);
    EXPECT_NEAR(state.wz(0, 0), 6.0, 1e-6);

    // propagateStateVelocitiesFromInitials
    float max_delta_vx = settings_.constraints.ax_max * settings_.model_dt;
    float min_delta_vx = settings_.constraints.ax_min * settings_.model_dt;
    float max_delta_vy = settings_.constraints.ay_max * settings_.model_dt;
    float min_delta_vy = settings_.constraints.ay_min * settings_.model_dt;
    float max_delta_wz = settings_.constraints.az_max * settings_.model_dt;
    propagateStateVelocitiesFromInitials(state);
    EXPECT_NEAR(state.vx(0, 0), 5.0, 1e-6);
    EXPECT_NEAR(state.vy(0, 0), 1.0, 1e-6);
    EXPECT_NEAR(state.wz(0, 0), 6.0, 1e-6);
    EXPECT_NEAR(state.vx(0, 1), std::clamp(0.75, 5.0 + min_delta_vx, 5.0 + max_delta_vx), 1e-6);
    EXPECT_NEAR(state.vy(0, 1), std::clamp(0.5, 1.0 + min_delta_vy, 1.0 + max_delta_vy), 1e-6);
    EXPECT_NEAR(state.wz(0, 1), std::clamp(0.1, 6.0 - max_delta_wz, 6.0 + max_delta_wz), 1e-6);

    // Putting them together: updateStateVelocities
    state.reset(1000, 50);
    state.speed.linear.x = -5.0;
    state.speed.linear.y = -1.0;
    state.speed.angular.z = -6.0;
    state.cvx = -0.75 * xt::ones<float>({1000, 50});
    state.cvy = -0.5 * xt::ones<float>({1000, 50});
    state.cwz = -0.1 * xt::ones<float>({1000, 50});
    updateStateVelocities(state);
    EXPECT_NEAR(state.vx(0, 0), -5.0, 1e-6);
    EXPECT_NEAR(state.vy(0, 0), -1.0, 1e-6);
    EXPECT_NEAR(state.wz(0, 0), -6.0, 1e-6);
    EXPECT_NEAR(state.vx(0, 1), std::clamp(-0.75, -5.0 + min_delta_vx, -5.0 + max_delta_vx), 1e-6);
    EXPECT_NEAR(state.vy(0, 1), std::clamp(-0.5, -1.0 - max_delta_vy, -1.0 + max_delta_vy), 1e-6);
    EXPECT_NEAR(state.wz(0, 1), std::clamp(-0.1, -6.0 - max_delta_wz, -6.0 + max_delta_wz), 1e-6);
  }

  geometry_msgs::msg::TwistStamped getControlFromSequenceAsTwistWrapper()
  {
    builtin_interfaces::msg::Time stamp;
    return getControlFromSequenceAsTwist(stamp);
  }

  void integrateStateVelocitiesWrapper(
    models::Trajectories & traj,
    const models::State & state)
  {
    return integrateStateVelocities(traj, state);
  }
  void integrateFixture(
    const std::string & motion_model, models::EffectiveSpeedLimits limits,
    const models::State & state, models::Trajectories & batch, xt::xtensor<float, 2> & single)
  {
    settings_.model_dt = 0.05f;
    settings_.effective_speed = limits;
    state_.pose = state.pose;
    setMotionModel(motion_model);
    const bool holonomic = isHolonomic();
    xt::xtensor<float, 2> sequence = xt::zeros<float>(
      {state.vx.shape()[1], holonomic ? size_t{3} : size_t{2}});
    xt::view(sequence, xt::all(), 0) = xt::view(state.vx, 0, xt::all());
    xt::view(sequence, xt::all(), 1) = xt::view(state.wz, 0, xt::all());
    if (holonomic) {
      xt::view(sequence, xt::all(), 2) = xt::view(state.vy, 0, xt::all());
    }
    single.resize({state.vx.shape()[1], size_t{3}});
    integrateStateVelocities(batch, state);
    integrateStateVelocities(single, sequence);
  }
};

TEST(OptimizerTests, AdaptiveTemperatureMatchesTargetAndClampsToBounds)
{
  OptimizerTester optimizer;
  EXPECT_NEAR(optimizer.updateTwoCandidateSequence(0.0f), 1.0 / (1.0 + std::exp(0.4)), 1e-6);
  // Weights 0.75 and 0.25 have ESS 1 / (0.75^2 + 0.25^2) = 1.6.
  EXPECT_NEAR(optimizer.updateTwoCandidateSequence(1.6f), 0.25, 1e-3);
  EXPECT_NEAR(optimizer.updateTwoCandidateSequence(1.0f), 1.0 / (1.0 + std::exp(5.0)), 1e-6);
  EXPECT_NEAR(optimizer.updateTwoCandidateSequence(3.0f), 1.0 / (1.0 + std::exp(0.5)), 1e-6);
}

TEST(OptimizerTests, BasicInitializedFunctions)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.ax_min", rclcpp::ParameterValue(3.0));
  node->declare_parameter("mppic.ay_min", rclcpp::ParameterValue(3.0));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  const auto sampling_std = optimizer_tester.getSamplingStd();
  EXPECT_FLOAT_EQ(sampling_std.vx, 0.2f);
  EXPECT_FLOAT_EQ(sampling_std.vy, 0.2f);
  EXPECT_FLOAT_EQ(sampling_std.wz, 0.4f);

  // Test value of ax_min, ay_min it should be negative
  auto & constraints = optimizer_tester.getControlConstraints();
  EXPECT_EQ(constraints.ax_min, -3.0);
  EXPECT_EQ(constraints.ay_min, -3.0);

  // Should be empty of size batches x time steps
  // and tests getting set params: time_steps, batch_size, controller_frequency
  auto trajs = optimizer_tester.getGeneratedTrajectories();
  EXPECT_EQ(trajs.x.shape(0), 1000u);
  EXPECT_EQ(trajs.x.shape(1), 50u);
  EXPECT_EQ(trajs.x, xt::zeros<float>({1000, 50}));

  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetOmniModel();
  auto traj = optimizer_tester.getOptimizedTrajectory();
  EXPECT_EQ(traj(5, 0), 0.0);  // x
  EXPECT_EQ(traj(5, 1), 0.0);  // y
  EXPECT_EQ(traj(5, 2), 0.0);  // yaw
  EXPECT_EQ(traj.shape(0), 50u);
  EXPECT_EQ(traj.shape(1), 3u);

  optimizer_tester.reset();
  optimizer_tester.shutdown();
}

TEST(OptimizerTests, DerivesNegativeSamplingStdFromVelocityLimits)
{
  for (const auto & model : {"Omni", "DiffDrive"}) {
    SCOPED_TRACE(model);
    auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
    auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
      "dummy_costmap", "", "dummy_costmap", true);
    node->declare_parameter("controller_frequency", 20.0);
    node->declare_parameter("mppic.batch_size", 5);
    node->declare_parameter("mppic.motion_model", std::string(model));
    node->declare_parameter("mppic.vx_max", 2.0);
    node->declare_parameter("mppic.vx_min", -0.5);
    node->declare_parameter("mppic.vy_max", 0.4);
    node->declare_parameter("mppic.wz_max", 1.5);
    node->declare_parameter("mppic.vx_std", -1.0);
    node->declare_parameter("mppic.vy_std", -1.0);
    node->declare_parameter("mppic.wz_std", -1.0);
    ParametersHandler param_handler(node);
    OptimizerTester optimizer;
    optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

    const auto sampling_std = optimizer.getSamplingStd();
    EXPECT_FLOAT_EQ(sampling_std.vx, 0.7f);
    EXPECT_FLOAT_EQ(sampling_std.vy, std::string_view(model) == "Omni" ? 0.2f : 0.0f);
    EXPECT_FLOAT_EQ(sampling_std.wz, 1.05f);

    param_handler.start();
    EXPECT_TRUE(node->set_parameters_atomically({
      rclcpp::Parameter("mppic.vx_max", 0.2),
      rclcpp::Parameter("mppic.vx_min", 0.0),
      rclcpp::Parameter("mppic.vy_max", 0.0),
      rclcpp::Parameter("mppic.wz_std", 0.3)}).successful);
    const auto updated_std = optimizer.getSamplingStd();
    EXPECT_FLOAT_EQ(updated_std.vx, 0.14f);
    EXPECT_FLOAT_EQ(updated_std.vy, 0.0f);
    EXPECT_FLOAT_EQ(updated_std.wz, 0.3f);
    optimizer.shutdown();
  }
}

TEST(OptimizerTests, TestOptimizerMotionModels)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Diff Drive should be non-holonomic
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetDiffModel();

  // Omni Drive should be holonomic
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetOmniModel();

  // // Ackermann should be non-holonomic
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetAckModel();

  // // Rand should fail
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetRandModel();
}

TEST(OptimizerTests, setOffsetTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("mppic.model_dt", rclcpp::ParameterValue(0.1));
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Test offsets are properly set based on relationship of model_dt and controller frequency
  // Also tests getting set model_dt parameter.
  EXPECT_THROW(optimizer_tester.setOffsetWrapper(1.0), std::runtime_error);
  EXPECT_NO_THROW(optimizer_tester.setOffsetWrapper(30.0));
  EXPECT_FALSE(optimizer_tester.getShiftControlSequence());
  EXPECT_NO_THROW(optimizer_tester.setOffsetWrapper(10.0));
  EXPECT_TRUE(optimizer_tester.getShiftControlSequence());
}

TEST(OptimizerTests, resetTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Tests resetting the full state of all the functions after filling with garbage
  optimizer_tester.fillOptimizerWithGarbage();
  optimizer_tester.testReset();
}

TEST(OptimizerTests, FallbackTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  node->declare_parameter("mppic.retry_attempt_limit", rclcpp::ParameterValue(2));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Test fallback logic, also tests getting set param retry_attempt_limit
  // Because retry set to 2, it should attempt soft resets 2x before throwing exception
  // for hard reset.
  // A successful cycle on another optimizer must not reset this one.
  EXPECT_FALSE(optimizer_tester.fallbackWrapper(false));
  EXPECT_TRUE(optimizer_tester.fallbackWrapper(true));
  OptimizerTester other_optimizer;
  EXPECT_FALSE(other_optimizer.fallbackWrapper(false));
  EXPECT_TRUE(optimizer_tester.fallbackWrapper(true));
  EXPECT_THROW(optimizer_tester.fallbackWrapper(true), std::runtime_error);
}

TEST(OptimizerTests, PrepareTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  node->declare_parameter("mppic.retry_attempt_limit", rclcpp::ParameterValue(2));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Test Prepare function to set the state of the robot pose/speed on new cycle
  // Populate the contents with things easily identifiable if correct
  geometry_msgs::msg::PoseStamped pose;
  pose.pose.position.x = 999;
  geometry_msgs::msg::Twist speed;
  speed.linear.y = 4.0;
  nav_msgs::msg::Path path;
  geometry_msgs::msg::Pose goal;
  path.poses.resize(17);

  optimizer_tester.testPrepare(pose, speed, path, goal, nullptr);
}

TEST(OptimizerTests, shiftControlSequenceTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  node->declare_parameter("mppic.retry_attempt_limit", rclcpp::ParameterValue(2));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Test shiftControlSequence by setting the 2nd value to something unique to neighbors
  auto & sequence = optimizer_tester.grabControlSequence();
  sequence.reset(100);
  sequence.vx(0) = 9999;
  sequence.vx(1) = 6;
  sequence.vx(2) = 888;
  sequence.vy(0) = 9999;
  sequence.vy(1) = 6;
  sequence.vy(2) = 888;
  sequence.wz(0) = 9999;
  sequence.wz(1) = 6;
  sequence.wz(2) = 888;

  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetOmniModel();
  optimizer_tester.shiftControlSequenceWrapper();

  EXPECT_EQ(sequence.vx(0), 6);
  EXPECT_EQ(sequence.vy(0), 6);
  EXPECT_EQ(sequence.wz(0), 6);
  EXPECT_EQ(sequence.vx(1), 888);
  EXPECT_EQ(sequence.vy(1), 888);
  EXPECT_EQ(sequence.wz(1), 888);
  EXPECT_EQ(sequence.vx(2), 0);
  EXPECT_EQ(sequence.vy(2), 0);
  EXPECT_EQ(sequence.wz(2), 0);
}

TEST(OptimizerTests, SpeedLimitTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  node->declare_parameter("mppic.retry_attempt_limit", rclcpp::ParameterValue(2));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Test Speed limits API
  auto [v_min, v_max] = optimizer_tester.getVelLimits();
  EXPECT_EQ(v_max, 0.5f);
  EXPECT_EQ(v_min, -0.35f);
  optimizer_tester.setSpeedLimit(0, false);
  auto [v_min2, v_max2] = optimizer_tester.getVelLimits();
  EXPECT_EQ(v_max2, 0.5f);
  EXPECT_EQ(v_min2, -0.35f);
  optimizer_tester.setSpeedLimit(50.0, true);
  auto [v_min3, v_max3] = optimizer_tester.getVelLimits();
  EXPECT_NEAR(v_max3, 0.5 / 2.0, 1e-3);
  EXPECT_NEAR(v_min3, -0.35 / 2.0, 1e-3);
  optimizer_tester.setSpeedLimit(0, true);
  auto [v_min4, v_max4] = optimizer_tester.getVelLimits();
  EXPECT_EQ(v_max4, 0.5f);
  EXPECT_EQ(v_min4, -0.35f);
  optimizer_tester.setSpeedLimit(0.75, false);
  auto [v_min5, v_max5] = optimizer_tester.getVelLimits();
  EXPECT_NEAR(v_max5, 0.75, 1e-3);
  EXPECT_NEAR(v_min5, -0.5249, 1e-2);
}

TEST(OptimizerTests, applyControlSequenceConstraintsTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  node->declare_parameter("mppic.vx_max", rclcpp::ParameterValue(1.0));
  node->declare_parameter("mppic.vx_min", rclcpp::ParameterValue(-1.0));
  node->declare_parameter("mppic.vy_max", rclcpp::ParameterValue(0.75));
  node->declare_parameter("mppic.wz_max", rclcpp::ParameterValue(2.0));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Test constraints being applied to ensure feasibility of trajectories
  // Also tests param get of set vx/vy/wz min/maxes

  // Set model to omni to consider holonomic vy elements
  // Ack is not tested here because `applyConstraints` is covered in detail
  // in motion_models_test.cpp
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetOmniModel();
  auto & sequence = optimizer_tester.grabControlSequence();

  // Test boundary of limits
  sequence.vx = xt::ones<float>({50});
  sequence.vy = 0.75 * xt::ones<float>({50});
  sequence.wz = 2.0 * xt::ones<float>({50});
  optimizer_tester.applyControlSequenceConstraintsWrapper();
  EXPECT_EQ(sequence.vx, xt::ones<float>({50}));
  EXPECT_EQ(sequence.vy, 0.75 * xt::ones<float>({50}));
  EXPECT_EQ(sequence.wz, 2.0 * xt::ones<float>({50}));

  // Test breaking limits sets to maximum
  sequence.vx = 5.0 * xt::ones<float>({50});
  sequence.vy = 5.0 * xt::ones<float>({50});
  sequence.wz = 5.0 * xt::ones<float>({50});
  optimizer_tester.applyControlSequenceConstraintsWrapper();
  EXPECT_EQ(sequence.vx, xt::ones<float>({50}));
  EXPECT_EQ(sequence.vy, 0.75 * xt::ones<float>({50}));
  EXPECT_EQ(sequence.wz, 2.0 * xt::ones<float>({50}));

  // Test breaking limits sets to minimum
  sequence.vx = -5.0 * xt::ones<float>({50});
  sequence.vy = -5.0 * xt::ones<float>({50});
  sequence.wz = -5.0 * xt::ones<float>({50});
  optimizer_tester.applyControlSequenceConstraintsWrapper();
  EXPECT_EQ(sequence.vx, -1.0 * xt::ones<float>({50}));
  EXPECT_EQ(sequence.vy, -0.75 * xt::ones<float>({50}));
  EXPECT_EQ(sequence.wz, -2.0 * xt::ones<float>({50}));
}

TEST(OptimizerTests, DeterministicStraightSamples)
{
  constexpr int batch_size = 96;
  constexpr int straight_samples = 24;
  constexpr int time_steps = 68;
  constexpr int straightaway_steps = 40;
  constexpr double dt = 0.05;

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("straight_samples_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.batch_size", batch_size);
  node->declare_parameter("mppic.time_steps", time_steps);
  node->declare_parameter("mppic.deterministic_straight_samples", straight_samples);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.vx_max", 2.2);
  node->declare_parameter("mppic.vx_std", 0.6);
  node->declare_parameter("mppic.vy_std", 0.12);
  node->declare_parameter("mppic.wz_std", 0.8);
  node->declare_parameter("mppic.temperature", 0.12);
  node->declare_parameter(
    "mppic.critics", std::vector<std::string>{"PathFollowCritic", "TwirlingCritic"});
  node->declare_parameter("mppic.PathFollowCritic.cost_weight", 18.0);
  node->declare_parameter("mppic.TwirlingCritic.cost_weight", 6.0);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  OptimizerTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.orientation.w = 1.0;
  geometry_msgs::msg::Twist speed;
  nav_msgs::msg::Path path;
  for (int i = 0; i <= 80; ++i) {
    auto point = pose;
    point.pose.position.x = i * 0.1;
    path.poses.push_back(point);
  }
  const auto & goal = path.poses.back().pose;
  speed = optimizer.evalControl(pose, speed, path, goal, nullptr).twist;

  const auto & state = optimizer.getState();
  const auto & trajectories = optimizer.getGeneratedTrajectories();
  constexpr int first_straight = batch_size - straight_samples;
  EXPECT_GT(xt::sum(xt::abs(xt::view(state.cwz, first_straight - 1, xt::all())))(), 0.0f);
  for (int row = first_straight; row < batch_size; ++row) {
    for (int step = 0; step < time_steps; ++step) {
      EXPECT_EQ(state.cvy(row, step), 0.0f);
      EXPECT_EQ(state.cwz(row, step), 0.0f);
      EXPECT_EQ(trajectories.y(row, step), 0.0f);
      EXPECT_EQ(trajectories.yaws(row, step), 0.0f);
    }
    const float fraction = static_cast<float>(row - first_straight) / (straight_samples - 1);
    EXPECT_NEAR(state.cvx(row, time_steps - 1), 2.2f * (0.4f + 0.6f * fraction), 1e-6);
  }

  double yaw = 0.0;
  double sum_abs_wz = 0.0;
  for (int step = 0; step < straightaway_steps; ++step) {
    sum_abs_wz += std::abs(speed.angular.z);
    pose.pose.position.x += dt * (speed.linear.x * std::cos(yaw) - speed.linear.y * std::sin(yaw));
    pose.pose.position.y += dt * (speed.linear.x * std::sin(yaw) + speed.linear.y * std::cos(yaw));
    EXPECT_NEAR(pose.pose.position.y, 0.0, 0.05);
    yaw += dt * speed.angular.z;
    pose.pose.orientation.z = std::sin(yaw / 2.0);
    pose.pose.orientation.w = std::cos(yaw / 2.0);
    speed = optimizer.evalControl(pose, speed, path, goal, nullptr).twist;
  }
  EXPECT_LT(sum_abs_wz / straightaway_steps, 0.05);
  EXPECT_GT(pose.pose.position.x, 1.0);
}

TEST(OptimizerTests, DeterministicTurnSamples)
{
  constexpr int batch_size = 16;
  constexpr int time_steps = 8;
  constexpr int straight_samples = 2;
  constexpr int turn_samples = 15;
  constexpr int first_straight = batch_size - straight_samples;
  // The batch caps the turn request at 13 rows, leaving room for six symmetric pairs.
  constexpr int first_turn = first_straight - 12;

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("turn_samples_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.batch_size", batch_size);
  node->declare_parameter("mppic.time_steps", time_steps);
  node->declare_parameter("mppic.deterministic_straight_samples", straight_samples);
  node->declare_parameter("mppic.deterministic_turn_samples", turn_samples);
  node->declare_parameter("mppic.motion_model", std::string("Omni"));
  node->declare_parameter("mppic.vx_max", 2.0);
  node->declare_parameter("mppic.wz_max", 2.0);
  node->declare_parameter("mppic.ax_max", 100.0);
  node->declare_parameter("mppic.ax_min", -100.0);
  node->declare_parameter("mppic.az_max", 100.0);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  OptimizerTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.orientation.w = 1.0;
  geometry_msgs::msg::Twist speed;
  nav_msgs::msg::Path path;
  path.poses.push_back(pose);
  optimizer.evalControl(pose, speed, path, pose.pose, nullptr);

  const auto & state = optimizer.getState();
  for (int row = 0; row < first_turn; ++row) {
    EXPECT_GT(xt::sum(xt::abs(xt::view(state.cvy, row, xt::all())))(), 0.0f);
  }
  const std::vector<float> yaw_speeds{0.8f, 1.4f, 2.0f, 2.0f, 2.0f, 2.0f};
  for (size_t pair = 0; pair < yaw_speeds.size(); ++pair) {
    const auto left = first_turn + 2 * pair;
    const auto right = left + 1;
    const float vx = pair < 3 ? 0.0f : 0.45f;
    for (int step = 0; step < time_steps; ++step) {
      EXPECT_FLOAT_EQ(state.cvx(left, step), vx);
      EXPECT_FLOAT_EQ(state.cvx(right, step), vx);
      EXPECT_FLOAT_EQ(state.cvy(left, step), 0.0f);
      EXPECT_FLOAT_EQ(state.cvy(right, step), 0.0f);
      EXPECT_FLOAT_EQ(state.cwz(left, step), yaw_speeds[pair]);
      EXPECT_FLOAT_EQ(state.cwz(right, step), -yaw_speeds[pair]);
    }
  }
  for (int step = 0; step < time_steps; ++step) {
    EXPECT_FLOAT_EQ(state.cvx(first_straight, step), 0.8f);
    EXPECT_FLOAT_EQ(state.cvx(first_straight + 1, step), 2.0f);
    for (int row = first_straight; row < batch_size; ++row) {
      EXPECT_FLOAT_EQ(state.cvy(row, step), 0.0f);
      EXPECT_FLOAT_EQ(state.cwz(row, step), 0.0f);
    }
  }
}

TEST(OptimizerTests, DeterministicTurnWithBlockedStraightMotion)
{
  constexpr int batch_size = 8;
  constexpr int straight_samples = 3;
  constexpr int first_straight = batch_size - straight_samples;
  constexpr int time_steps = 40;
  constexpr float wz_max = 1.5f;
  constexpr double goal_yaw = 2.6;

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("blocked_straight_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.batch_size", batch_size);
  node->declare_parameter("mppic.time_steps", time_steps);
  node->declare_parameter("mppic.deterministic_straight_samples", straight_samples);
  node->declare_parameter("mppic.deterministic_turn_samples", 2);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.wz_max", static_cast<double>(wz_max));
  node->declare_parameter("mppic.temperature", 0.1);
  node->declare_parameter("mppic.vx_std", 0.001);
  node->declare_parameter("mppic.vy_std", 0.001);
  node->declare_parameter("mppic.wz_std", 0.001);
  node->declare_parameter("mppic.critics",
    std::vector<std::string>{"CostCritic", "GoalAngleCritic"});

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  auto * costmap = costmap_ros->getCostmap();
  costmap->resizeMap(100, 100, 0.02, -1.0, -1.0);
  // Fill the region from x = 0.1 m onward with lethal cells.
  for (unsigned int x = 55; x < costmap->getSizeInCellsX(); ++x) {
    for (unsigned int y = 0; y < costmap->getSizeInCellsY(); ++y) {
      costmap->setCost(x, y, nav2_costmap_2d::LETHAL_OBSTACLE);
    }
  }
  OptimizerTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.orientation.w = 1.0;
  auto goal = pose;
  goal.pose.orientation.z = std::sin(goal_yaw / 2.0);
  goal.pose.orientation.w = std::cos(goal_yaw / 2.0);
  geometry_msgs::msg::Twist speed;
  nav_msgs::msg::Path path;
  path.poses = {pose, goal};
  const auto cmd = optimizer.evalControl(pose, speed, path, goal.pose, nullptr).twist;

  const auto & state = optimizer.getState();
  EXPECT_FLOAT_EQ(state.cwz(first_straight - 2, time_steps - 1), wz_max);
  EXPECT_FLOAT_EQ(state.cwz(first_straight - 1, time_steps - 1), -wz_max);
  const auto & candidates = optimizer.getGeneratedTrajectories();
  for (int row = first_straight; row < batch_size; ++row) {
    EXPECT_GT(candidates.x(row, time_steps - 1), 0.1f);
  }
  EXPECT_NEAR(cmd.linear.x, 0.0, 1e-3);
  EXPECT_NEAR(cmd.linear.y, 0.0, 1e-3);
  EXPECT_GT(cmd.angular.z, 0.1);
  EXPECT_LE(cmd.angular.z, wz_max);

  const auto & trajectory = optimizer.getLastOptimalTrajectory();
  ASSERT_EQ(trajectory.shape(0), time_steps);
  EXPECT_GT(trajectory(time_steps - 1, 2), 2.0f);
  for (int step = 0; step < time_steps; ++step) {
    unsigned int mx = 0;
    unsigned int my = 0;
    ASSERT_TRUE(costmap->worldToMap(trajectory(step, 0), trajectory(step, 1), mx, my));
    EXPECT_EQ(costmap->getCost(mx, my), nav2_costmap_2d::FREE_SPACE);
  }
}

TEST(OptimizerTests, updateStateVelocitiesTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  node->declare_parameter("mppic.vx_max", rclcpp::ParameterValue(1.0));
  node->declare_parameter("mppic.vx_min", rclcpp::ParameterValue(-1.0));
  node->declare_parameter("mppic.vy_max", rclcpp::ParameterValue(0.60));
  node->declare_parameter("mppic.wz_max", rclcpp::ParameterValue(2.0));
  node->declare_parameter("mppic.ax_max", rclcpp::ParameterValue(3.0));
  node->declare_parameter("mppic.ax_min", rclcpp::ParameterValue(-3.0));
  node->declare_parameter("mppic.ay_max", rclcpp::ParameterValue(3.0));
  node->declare_parameter("mppic.ay_min", rclcpp::ParameterValue(-3.0));
  node->declare_parameter("mppic.az_max", rclcpp::ParameterValue(3.5));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Test settings of the state to the initial robot speed to start rollout
  // Set model to omni to consider holonomic vy elements
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetOmniModel();
  optimizer_tester.testupdateStateVels();
}

TEST(OptimizerTests, getControlFromSequenceAsTwistTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  node->declare_parameter("mppic.vx_max", rclcpp::ParameterValue(1.0));
  node->declare_parameter("mppic.vx_min", rclcpp::ParameterValue(-1.0));
  node->declare_parameter("mppic.vy_max", rclcpp::ParameterValue(0.60));
  node->declare_parameter("mppic.wz_max", rclcpp::ParameterValue(2.0));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);

  // Test conversion of control sequence into a Twist command to execute
  auto & sequence = optimizer_tester.grabControlSequence();
  sequence.vx = 0.25 * xt::ones<float>({10});
  sequence.vy = 0.5 * xt::ones<float>({10});
  sequence.wz = 0.1 * xt::ones<float>({10});

  auto diff_t = optimizer_tester.getControlFromSequenceAsTwistWrapper();
  EXPECT_NEAR(diff_t.twist.linear.x, 0.25, 1e-6);
  EXPECT_NEAR(diff_t.twist.linear.y, 0.0, 1e-6);  // Y should not be populated
  EXPECT_NEAR(diff_t.twist.angular.z, 0.1, 1e-6);

  // Set model to omni to consider holonomic vy elements
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetOmniModel();
  auto omni_t = optimizer_tester.getControlFromSequenceAsTwistWrapper();
  EXPECT_NEAR(omni_t.twist.linear.x, 0.25, 1e-6);
  EXPECT_NEAR(omni_t.twist.linear.y, 0.5, 1e-6);  // Now it should be
  EXPECT_NEAR(omni_t.twist.angular.z, 0.1, 1e-6);
}

TEST(OptimizerTests, integrateStateVelocitiesTests)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.model_dt", rclcpp::ParameterValue(0.1));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(50));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetOmniModel();

  // Test integration of velocities for trajectory rollout poses

  // Give it a couple of easy const traj and check rollout, start from 0
  models::State state;
  state.reset(1000, 50);
  models::Trajectories traj;
  state.vx = 0.1 * xt::ones<float>({1000, 50});
  xt::view(state.vx, xt::all(), 0) = xt::zeros<float>({1000});
  state.vy = xt::zeros<float>({1000, 50});
  state.wz = xt::zeros<float>({1000, 50});

  optimizer_tester.integrateStateVelocitiesWrapper(traj, state);
  EXPECT_EQ(traj.y, xt::zeros<float>({1000, 50}));
  EXPECT_EQ(traj.yaws, xt::zeros<float>({1000, 50}));
  for (unsigned int i = 0; i != traj.x.shape(1); i++) {
    EXPECT_NEAR(traj.x(1, i), i * 0.1 /*vel*/ * 0.1 /*dt*/, 1e-3);
  }

  // Give it a bit of a more complex trajectory to crunch
  state.vy = 0.2 * xt::ones<float>({1000, 50});
  xt::view(state.vy, xt::all(), 0) = xt::zeros<float>({1000});
  optimizer_tester.integrateStateVelocitiesWrapper(traj, state);

  EXPECT_EQ(traj.yaws, xt::zeros<float>({1000, 50}));
  for (unsigned int i = 0; i != traj.x.shape(1); i++) {
    EXPECT_NEAR(traj.x(1, i), i * 0.1 /*vel*/ * 0.1 /*dt*/, 1e-3);
    EXPECT_NEAR(traj.y(1, i), i * 0.2 /*vel*/ * 0.1 /*dt*/, 1e-3);
  }

  // Lets add some angular motion to the mix
  state.vy = xt::zeros<float>({1000, 50});
  state.wz = 0.2 * xt::ones<float>({1000, 50});
  xt::view(state.wz, xt::all(), 0) = xt::zeros<float>({1000});
  optimizer_tester.integrateStateVelocitiesWrapper(traj, state);

  float x = 0;
  float y = 0;
  for (unsigned int i = 1; i != traj.x.shape(1); i++) {
    std::cout << i << std::endl;
    x += (0.1 /*vx*/ * cosf(0.2 /*wz*/ * 0.1 /*model_dt*/ * (i - 1))) * 0.1 /*model_dt*/;
    y += (0.1 /*vx*/ * sinf(0.2 /*wz*/ * 0.1 /*model_dt*/ * (i - 1))) * 0.1 /*model_dt*/;

    EXPECT_NEAR(traj.x(1, i), x, 1e-6);
    EXPECT_NEAR(traj.y(1, i), y, 1e-6);
  }
}

TEST(OptimizerTests, EffectiveSpeedThresholdsInBothIntegrators)
{
  using Model = std::pair<std::string, bool>;
  const auto cases = {Model{"Omni", true}, Model{"DiffDrive", false}, Model{"Ackermann", false}};
  for (const auto & [model, holonomic] : cases) {
    SCOPED_TRACE(model);
    OptimizerTester optimizer;
    // These models use the parameter handler when creating their constraints.
    auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("effective_speed_test");
    ParametersHandler parameters(node);
    auto costmap = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
      "dummy", "", "dummy", true);
    costmap->on_configure(rclcpp_lifecycle::State());
    node->declare_parameter("controller_frequency", 20.0);
    optimizer.initialize(node, "FollowPath", costmap, &parameters);

    models::State state;
    state.reset(1, 6);
    state.pose.pose.orientation.w = 1.0;
    state.vx = {{0.0f, 0.10f, 0.10f, 0.11f, 0.0f, 0.15f}};
    state.vy = {{0.10f, 0.0f, 0.10f, 0.11f, 0.0f, 0.0f}};
    state.wz = {{0.0f, 0.0f, 0.10f, 0.0f, -0.16f, 0.15f}};
    models::Trajectories batch;
    xt::xtensor<float, 2> single;
    optimizer.integrateFixture(model, {0.15f, 0.15f}, state, batch, single);
    for (size_t i = 0; i < 3; ++i) {
      EXPECT_EQ(batch.x(0, i), 0.0f);
      EXPECT_EQ(batch.y(0, i), 0.0f);
      EXPECT_EQ(batch.yaws(0, i), 0.0f);
    }
    EXPECT_NEAR(batch.x(0, 3), holonomic ? 0.0055 : 0.0, 1e-7);
    EXPECT_NEAR(batch.y(0, 3), holonomic ? 0.0055 : 0.0, 1e-7);
    EXPECT_NEAR(batch.yaws(0, 4), -0.008, 1e-7);
    EXPECT_NEAR(batch.yaws(0, 5), -0.0005, 1e-7);
    EXPECT_GT(batch.x(0, 5), batch.x(0, 4));
    for (size_t i = 0; i < 6; ++i) {
      EXPECT_FLOAT_EQ(batch.x(0, i), single(i, 0));
      EXPECT_FLOAT_EQ(batch.y(0, i), single(i, 1));
      EXPECT_FLOAT_EQ(batch.yaws(0, i), single(i, 2));
    }
    EXPECT_FLOAT_EQ(state.vy(0, 0), 0.10f);
    EXPECT_FLOAT_EQ(state.wz(0, 2), 0.10f);
  }
}

TEST(OptimizerTests, DisabledEffectiveSpeedPreservesIntegrationBits)
{
  OptimizerTester optimizer;
  models::State state;
  state.reset(1, 3);
  state.pose.pose.orientation.w = 1.0;
  state.pose.pose.position.x = -0.125;
  state.pose.pose.position.y = 0.25;
  state.vx = {{-0.10f, 0.25f, 0.50f}};
  state.vy = {{0.25f, 0.10f, -0.25f}};
  state.wz = {{0.10f, -0.25f, 0.12f}};
  models::Trajectories batch, mapped;
  xt::xtensor<float, 2> single, mapped_single;
  optimizer.integrateFixture("Omni", {}, state, batch, single);
  optimizer.integrateFixture("Omni", {0.01f, 0.01f}, state, mapped, mapped_single);
  const auto same_bits = [](const auto & a, const auto & b) {
      return std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
  EXPECT_TRUE(same_bits(batch.x, mapped.x));
  EXPECT_TRUE(same_bits(batch.y, mapped.y));
  EXPECT_TRUE(same_bits(batch.yaws, mapped.yaws));
  EXPECT_TRUE(same_bits(single, mapped_single));
  EXPECT_LT(batch.x(0, 0), -0.125f);
  EXPECT_GT(batch.yaws(0, 0), 0.0f);
}

TEST(OptimizerTests, Omni_openLoopMppiTest)
{
  // Mirrors mppic.model_dt below. #5617 reads this from getSettings(), which
  // jazzy's OptimizerTester does not expose.
  constexpr double model_dt = 0.05;

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  OptimizerTester optimizer_tester;
  node->declare_parameter("controller_frequency", rclcpp::ParameterValue(30.0));
  node->declare_parameter("mppic.batch_size", rclcpp::ParameterValue(1000));
  node->declare_parameter("mppic.model_dt", rclcpp::ParameterValue(model_dt));
  node->declare_parameter("mppic.time_steps", rclcpp::ParameterValue(80));
  node->declare_parameter("mppic.ax_max", rclcpp::ParameterValue(0.5));
  node->declare_parameter("mppic.az_max", rclcpp::ParameterValue(0.5));
  node->declare_parameter("mppic.ay_max", rclcpp::ParameterValue(0.5));
  node->declare_parameter("mppic.open_loop", rclcpp::ParameterValue(true));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);
  optimizer_tester.initialize(node, "mppic", costmap_ros, &param_handler);
  optimizer_tester.resetMotionModel();
  optimizer_tester.testSetOmniModel();

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.position.x = 999;
  geometry_msgs::msg::Twist robot_speed;
  robot_speed.linear.x = 100.0;
  robot_speed.angular.z = 100.0;
  robot_speed.linear.y = 100.0;
  nav_msgs::msg::Path path;
  geometry_msgs::msg::Pose goal;
  path.poses.resize(17);

  auto cmd1 = optimizer_tester.evalControl(pose, robot_speed, path, goal, nullptr);

  EXPECT_LE(
    std::abs(cmd1.twist.linear.x),
    model_dt * optimizer_tester.getControlConstraints().ax_max);
  EXPECT_LE(
    std::abs(cmd1.twist.angular.z),
    model_dt * optimizer_tester.getControlConstraints().az_max);
  EXPECT_LE(
    std::abs(cmd1.twist.linear.y),
    model_dt * optimizer_tester.getControlConstraints().ay_max);

  auto cmd2 = optimizer_tester.evalControl(pose, robot_speed, path, goal, nullptr);

  const double vx_delta = std::abs(cmd2.twist.linear.x - cmd1.twist.linear.x);
  const double wz_delta = std::abs(cmd2.twist.angular.z - cmd1.twist.angular.z);
  const double vy_delta = std::abs(cmd2.twist.linear.y - cmd1.twist.linear.y);

  EXPECT_LE(vx_delta, model_dt * optimizer_tester.getControlConstraints().ax_max);
  EXPECT_LE(wz_delta, model_dt * optimizer_tester.getControlConstraints().az_max);
  EXPECT_LE(vy_delta, model_dt * optimizer_tester.getControlConstraints().ay_max);
}

TEST(OptimizerTests, MotionProfileSwitchingReprojectsAndPreservesSpeedLimit)
{
  struct ProfileTester : public Optimizer
  {
    const auto & samplingStd() const {return settings_.sampling_std;}
    const auto & stateRef() const {return state_;}
    const auto & criticProfile() const {return critics_data_.motion_profile;}
    auto & sequenceRef() {return control_sequence_;}
    void runGenerateNoised() {generateNoisedTrajectories();}
    void runPrepare(
      const geometry_msgs::msg::PoseStamped & pose,
      const geometry_msgs::msg::Twist & speed,
      const nav_msgs::msg::Path & plan,
      const geometry_msgs::msg::Pose & goal)
    {
      prepare(pose, speed, plan, goal, nullptr);
    }
  };

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("profile_switch_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.critics", std::vector<std::string>{});
  node->declare_parameter("mppic.batch_size", 64);
  node->declare_parameter("mppic.time_steps", 10);
  node->declare_parameter("mppic.vx_max", 2.0);
  node->declare_parameter("mppic.vx_min", -0.5);
  node->declare_parameter("mppic.vy_max", 0.5);
  node->declare_parameter("mppic.wz_max", 1.5);
  node->declare_parameter("mppic.vx_std", 0.4);
  node->declare_parameter("mppic.vy_std", 0.2);
  node->declare_parameter("mppic.wz_std", 0.5);
  node->declare_parameter("mppic.profile_names", std::vector<std::string>{"rough"});
  node->declare_parameter("mppic.profiles.rough.vx_max", 0.8);
  node->declare_parameter("mppic.profiles.rough.vx_min", -0.2);
  node->declare_parameter("mppic.profiles.rough.vy_max", 0.0);
  node->declare_parameter("mppic.profiles.rough.wz_max", 0.9);
  node->declare_parameter("mppic.profiles.rough.min_effective_linear_speed", 0.12);
  node->declare_parameter("mppic.profiles.rough.vx_std", -1.0);
  node->declare_parameter("mppic.profiles.rough.clearance_scale", 1.5);
  node->declare_parameter("mppic.OmniEnvelope.stair_max_forward_speed", 1.0);
  node->declare_parameter("mppic.OmniEnvelope.stair_max_lateral_speed", 0.0);
  node->declare_parameter("mppic.OmniEnvelope.stair_max_yaw_rate", 1.0);
  node->declare_parameter("mppic.Terrain25DCritic.stair_clearance_scale", 0.3);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "profile_switch_costmap", "", "profile_switch_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);

  ProfileTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

  const auto names = optimizer.getAvailableMotionProfiles();
  EXPECT_NE(std::find(names.begin(), names.end(), "normal"), names.end());
  EXPECT_NE(std::find(names.begin(), names.end(), "rough"), names.end());
  EXPECT_NE(std::find(names.begin(), names.end(), "stair"), names.end());
  EXPECT_EQ(optimizer.getActiveMotionProfileName(), "normal");

  // Unknown profile is rejected cleanly without changing state.
  EXPECT_FALSE(optimizer.setMotionProfile("does_not_exist"));
  EXPECT_EQ(optimizer.getActiveMotionProfileName(), "normal");

  // Warm-start re-projection on profile switch.
  optimizer.sequenceRef().vx.fill(1.8f);
  optimizer.sequenceRef().vy.fill(0.4f);
  optimizer.sequenceRef().wz.fill(1.2f);
  ASSERT_TRUE(optimizer.setMotionProfile("rough"));
  EXPECT_EQ(optimizer.getActiveMotionProfileName(), "rough");
  EXPECT_FLOAT_EQ(optimizer.getActiveConstraints().vx_max, 0.8f);
  EXPECT_FLOAT_EQ(optimizer.getActiveConstraints().vx_min, -0.2f);
  EXPECT_FLOAT_EQ(optimizer.getActiveConstraints().vy, 0.0f);
  EXPECT_FLOAT_EQ(optimizer.getActiveConstraints().wz, 0.9f);
  EXPECT_FLOAT_EQ(optimizer.getEffectiveSpeedLimits().linear, 0.12f);
  EXPECT_FLOAT_EQ(optimizer.getActiveMotionProfile()->clearance_scale, 1.5f);
  EXPECT_NEAR(optimizer.samplingStd().vx, 0.28f * (0.8f - (-0.2f)), 1e-5f);
  EXPECT_FLOAT_EQ(optimizer.samplingStd().vy, 0.0f);
  EXPECT_LE(optimizer.sequenceRef().vx(0), 0.8f);
  EXPECT_FLOAT_EQ(optimizer.sequenceRef().vy(0), 0.0f);
  EXPECT_LE(optimizer.sequenceRef().wz(0), 0.9f);

  // Zero vy_std generates zero lateral noise immediately.
  optimizer.runGenerateNoised();
  EXPECT_FLOAT_EQ(xt::amax(xt::abs(optimizer.stateRef().cvy))(), 0.0f);

  // Legacy synthesized stair profile uses stair_clearance_scale and caps lateral speed.
  ASSERT_TRUE(optimizer.setMotionProfile("stair"));
  EXPECT_FLOAT_EQ(optimizer.getActiveConstraints().vx_max, 1.0f);
  EXPECT_FLOAT_EQ(optimizer.getActiveConstraints().vy, 0.0f);
  EXPECT_FLOAT_EQ(optimizer.getActiveConstraints().wz, 1.0f);
  EXPECT_FLOAT_EQ(optimizer.getActiveMotionProfile()->clearance_scale, 0.3f);

  // prepare() passes active motion profile to CriticData.
  geometry_msgs::msg::PoseStamped pose;
  pose.pose.orientation.w = 1.0;
  optimizer.runPrepare(pose, geometry_msgs::msg::Twist{}, nav_msgs::msg::Path{}, pose.pose);
  ASSERT_NE(optimizer.criticProfile(), nullptr);
  EXPECT_EQ(optimizer.criticProfile()->name, "stair");

  // Active speed limit persists across profile switches and caps cleanly.
  ASSERT_TRUE(optimizer.setMotionProfile("normal"));
  optimizer.setSpeedLimit(0.3, false);
  EXPECT_NEAR(optimizer.getActiveConstraints().vx_max, 0.3f, 1e-5f);
  ASSERT_TRUE(optimizer.setMotionProfile("rough"));
  EXPECT_NEAR(optimizer.getActiveConstraints().vx_max, 0.3f, 1e-5f);

  optimizer.setSpeedLimit(50.0, true);
  EXPECT_NEAR(optimizer.getActiveConstraints().vx_max, 0.4f, 1e-5f);
  ASSERT_TRUE(optimizer.setMotionProfile("stair"));
  EXPECT_NEAR(optimizer.getActiveConstraints().vx_max, 0.5f, 1e-5f);

  optimizer.setSpeedLimit(0.9, false);
  ASSERT_TRUE(optimizer.setMotionProfile("rough"));
  EXPECT_NEAR(optimizer.getActiveConstraints().vx_max, 0.8f, 1e-5f);
}

TEST(OptimizerTests, EscapePrimitivesOnlyInjectedOnFallbackAndRespectLimits)
{
  struct EscapeTester : public Optimizer
  {
    void runGenerateNoised() {generateNoisedTrajectories();}
    bool runFallback(bool fail) {return fallback(fail);}
    void setSpeed(double vx, double vy, double wz)
    {
      state_.speed.linear.x = vx;
      state_.speed.linear.y = vy;
      state_.speed.angular.z = wz;
    }
    const auto & stateRef() const {return state_;}
    const auto & settingsRef() const {return settings_;}
  };

  constexpr int batch_size = 64;
  constexpr int time_steps = 40;
  constexpr int straight_samples = 24;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("escape_primitives_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.critics", std::vector<std::string>{});
  node->declare_parameter("mppic.batch_size", batch_size);
  node->declare_parameter("mppic.time_steps", time_steps);
  node->declare_parameter("mppic.deterministic_straight_samples", straight_samples);
  node->declare_parameter("mppic.deterministic_turn_samples", 0);
  node->declare_parameter("mppic.frenet_samples", 0);
  node->declare_parameter("mppic.vx_max", 2.2);
  node->declare_parameter("mppic.vx_min", -0.25);
  node->declare_parameter("mppic.vy_max", 0.5);
  node->declare_parameter("mppic.wz_max", 1.5);
  node->declare_parameter("mppic.ax_max", 1.2);
  node->declare_parameter("mppic.ax_min", -1.6);
  node->declare_parameter("mppic.ay_max", 1.2);
  node->declare_parameter("mppic.ay_min", -1.2);
  node->declare_parameter("mppic.az_max", 2.5);
  node->declare_parameter("mppic.retry_attempt_limit", 1);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "escape_costmap", "", "escape_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);

  EscapeTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

  // Normal round (fallback_count_ == 0): tail keeps high-speed straight samples, no escape.
  optimizer.setSpeed(1.6, 0.0, 0.0);
  optimizer.runGenerateNoised();
  const auto & normal_state = optimizer.stateRef();
  for (int row = batch_size - straight_samples; row < batch_size; ++row) {
    EXPECT_FLOAT_EQ(normal_state.cvy(row, time_steps - 1), 0.0f);
    EXPECT_FLOAT_EQ(normal_state.cwz(row, time_steps - 1), 0.0f);
    EXPECT_GE(normal_state.cvx(row, time_steps - 1), 0.87f);
  }

  // Fallback round (fallback_count_ == 1): tail has 24 dynamically feasible escape primitives.
  ASSERT_TRUE(optimizer.runFallback(true));
  optimizer.setSpeed(1.6, 0.0, 0.0);
  optimizer.runGenerateNoised();
  const auto & retry_state = optimizer.stateRef();
  const auto & limits = optimizer.settingsRef().constraints;
  const float dt = optimizer.settingsRef().model_dt;
  const int first_escape = batch_size - 24;

  // First escape primitive is pure braking (0, 0, 0).
  EXPECT_NEAR(retry_state.cvx(first_escape, time_steps - 1), 0.0f, 1e-3f);
  EXPECT_NEAR(retry_state.cvy(first_escape, time_steps - 1), 0.0f, 1e-3f);
  EXPECT_NEAR(retry_state.cwz(first_escape, time_steps - 1), 0.0f, 1e-3f);

  bool has_brake_turn = false;
  bool has_strafe = false;
  bool has_reverse = false;
  for (int row = first_escape; row < batch_size; ++row) {
    float prev_vx = 1.6f;
    float prev_vy = 0.0f;
    float prev_wz = 0.0f;
    for (int t = 0; t < time_steps; ++t) {
      const float vx = retry_state.cvx(row, t);
      const float vy = retry_state.cvy(row, t);
      const float wz = retry_state.cwz(row, t);
      EXPECT_GE(vx, limits.vx_min - 1e-4f);
      EXPECT_LE(vx, limits.vx_max + 1e-4f);
      EXPECT_LE(std::abs(vy), limits.vy + 1e-4f);
      EXPECT_LE(std::abs(wz), limits.wz + 1e-4f);
      const float dvx_min = prev_vx > 0.0f ? dt * limits.ax_min : -dt * limits.ax_max;
      const float dvx_max = prev_vx < 0.0f ? -dt * limits.ax_min : dt * limits.ax_max;
      EXPECT_GE(vx - prev_vx, dvx_min - 1e-3f);
      EXPECT_LE(vx - prev_vx, dvx_max + 1e-3f);
      EXPECT_LE(std::abs(wz - prev_wz), dt * limits.az_max + 1e-3f);
      prev_vx = vx;
      prev_vy = vy;
      prev_wz = wz;
    }
    const float end_vx = retry_state.cvx(row, time_steps - 1);
    const float end_vy = retry_state.cvy(row, time_steps - 1);
    const float end_wz = retry_state.cwz(row, time_steps - 1);
    has_brake_turn = has_brake_turn || (std::abs(end_vx) < 0.05f && std::abs(end_wz) > 0.5f);
    has_strafe = has_strafe || (std::abs(end_vy) > 0.2f);
    has_reverse = has_reverse || (end_vx < -0.2f);
    (void)prev_vy;
  }
  EXPECT_TRUE(has_brake_turn);
  EXPECT_TRUE(has_strafe);
  EXPECT_TRUE(has_reverse);

  // Non-holonomic without reverse only injects 11 escape primitives at the tail.
  auto diff_node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("escape_diff_test");
  diff_node->declare_parameter("controller_frequency", 20.0);
  diff_node->declare_parameter("mppic.motion_model", std::string("DiffDrive"));
  diff_node->declare_parameter("mppic.critics", std::vector<std::string>{});
  diff_node->declare_parameter("mppic.batch_size", 40);
  diff_node->declare_parameter("mppic.time_steps", 20);
  diff_node->declare_parameter("mppic.vx_max", 1.2);
  diff_node->declare_parameter("mppic.vx_min", 0.0);
  diff_node->declare_parameter("mppic.wz_max", 1.5);
  diff_node->declare_parameter("mppic.retry_attempt_limit", 1);
  auto diff_costmap = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "escape_diff_costmap", "", "escape_diff_costmap", true);
  ParametersHandler diff_handler(diff_node);
  ASSERT_EQ(
    diff_costmap->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);
  EscapeTester diff_opt;
  diff_opt.initialize(diff_node, "mppic", diff_costmap, &diff_handler);
  ASSERT_TRUE(diff_opt.runFallback(true));
  diff_opt.setSpeed(0.8, 0.0, 0.0);
  diff_opt.runGenerateNoised();
  const auto & diff_state = diff_opt.stateRef();
  for (int row = 40 - 11; row < 40; ++row) {
    for (int t = 0; t < 20; ++t) {
      EXPECT_GE(diff_state.cvx(row, t), -1e-5f);
      EXPECT_FLOAT_EQ(diff_state.cvy(row, t), 0.0f);
    }
  }
  optimizer.shutdown();
  diff_opt.shutdown();
}

TEST(OptimizerTests, FallbackRecoversHighSpeedApproachWithBrakeAndTurn)
{
  struct WarmStartTester : public Optimizer
  {
    void setWarmStart(float vx)
    {
      control_sequence_.vx.fill(vx);
      control_sequence_.vy.fill(0.0f);
      control_sequence_.wz.fill(0.0f);
    }
    const auto & lastTraj() const {return last_trajectory_;}
  };

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("high_speed_escape_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.batch_size", 64);
  node->declare_parameter("mppic.time_steps", 40);
  node->declare_parameter("mppic.model_dt", 0.05);
  node->declare_parameter("mppic.iteration_count", 1);
  node->declare_parameter("mppic.deterministic_straight_samples", 24);
  node->declare_parameter("mppic.deterministic_turn_samples", 0);
  node->declare_parameter("mppic.frenet_samples", 0);
  node->declare_parameter("mppic.vx_max", 2.2);
  node->declare_parameter("mppic.vx_min", -0.25);
  node->declare_parameter("mppic.vy_max", 0.5);
  node->declare_parameter("mppic.wz_max", 1.5);
  node->declare_parameter("mppic.ax_max", 1.2);
  node->declare_parameter("mppic.ax_min", -1.6);
  node->declare_parameter("mppic.ay_max", 1.2);
  node->declare_parameter("mppic.ay_min", -1.2);
  node->declare_parameter("mppic.az_max", 2.5);
  node->declare_parameter("mppic.vx_std", 0.001);
  node->declare_parameter("mppic.vy_std", 0.001);
  node->declare_parameter("mppic.wz_std", 0.001);
  node->declare_parameter("mppic.retry_attempt_limit", 1);
  node->declare_parameter("mppic.temperature", 0.15);
  node->declare_parameter("mppic.critics", std::vector<std::string>{"CostCritic"});
  node->declare_parameter("mppic.CostCritic.consider_footprint", false);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "high_speed_escape_costmap", "", "high_speed_escape_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);
  auto * costmap = costmap_ros->getCostmap();
  costmap->resizeMap(160, 160, 0.02, -1.0, -1.6);
  // Block straight ahead from x = 0.85 m across |y| <= 0.18 m.
  // High-speed warm start and deterministic straight samples collide; brake+turn escapes.
  for (unsigned int x = 0; x < costmap->getSizeInCellsX(); ++x) {
    for (unsigned int y = 0; y < costmap->getSizeInCellsY(); ++y) {
      double wx = 0.0;
      double wy = 0.0;
      costmap->mapToWorld(x, y, wx, wy);
      if (wx >= 0.85 && wx <= 2.2 && std::abs(wy) <= 0.18) {
        costmap->setCost(x, y, nav2_costmap_2d::LETHAL_OBSTACLE);
      }
    }
  }

  WarmStartTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);
  optimizer.setWarmStart(1.6f);

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.orientation.w = 1.0;
  geometry_msgs::msg::Twist speed;
  speed.linear.x = 1.6;
  nav_msgs::msg::Path path;
  for (int i = 0; i <= 20; ++i) {
    auto p = pose;
    p.pose.position.x = i * 0.1;
    path.poses.push_back(p);
  }

  geometry_msgs::msg::Twist cmd;
  EXPECT_NO_THROW(
    cmd = optimizer.evalControl(pose, speed, path, path.poses.back().pose, nullptr).twist);
  EXPECT_LT(cmd.linear.x, 1.6);
  const auto & traj = optimizer.lastTraj();
  ASSERT_EQ(traj.shape(0), 40u);
  for (size_t step = 0; step < traj.shape(0); ++step) {
    unsigned int mx = 0;
    unsigned int my = 0;
    ASSERT_TRUE(costmap->worldToMap(traj(step, 0), traj(step, 1), mx, my));
    EXPECT_EQ(costmap->getCost(mx, my), nav2_costmap_2d::FREE_SPACE);
  }
  optimizer.shutdown();
}

TEST(OptimizerTests, FallbackRecoversNarrowBlockedCorridorWithReverse)
{
  struct WarmStartTester : public Optimizer
  {
    void setWarmStart(float vx)
    {
      control_sequence_.vx.fill(vx);
      control_sequence_.vy.fill(0.0f);
      control_sequence_.wz.fill(0.0f);
    }
  };

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("narrow_corridor_escape_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.batch_size", 64);
  node->declare_parameter("mppic.time_steps", 30);
  node->declare_parameter("mppic.model_dt", 0.05);
  node->declare_parameter("mppic.iteration_count", 1);
  node->declare_parameter("mppic.deterministic_straight_samples", 24);
  node->declare_parameter("mppic.deterministic_turn_samples", 0);
  node->declare_parameter("mppic.frenet_samples", 0);
  node->declare_parameter("mppic.vx_max", 1.5);
  node->declare_parameter("mppic.vx_min", -0.3);
  node->declare_parameter("mppic.vy_max", 0.5);
  node->declare_parameter("mppic.wz_max", 1.5);
  node->declare_parameter("mppic.vx_std", 0.001);
  node->declare_parameter("mppic.vy_std", 0.001);
  node->declare_parameter("mppic.wz_std", 0.001);
  node->declare_parameter("mppic.retry_attempt_limit", 1);
  node->declare_parameter("mppic.temperature", 0.15);
  node->declare_parameter("mppic.critics", std::vector<std::string>{"CostCritic"});
  node->declare_parameter("mppic.CostCritic.consider_footprint", false);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "narrow_corridor_costmap", "", "narrow_corridor_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);
  auto * costmap = costmap_ros->getCostmap();
  costmap->resizeMap(100, 100, 0.02, -1.0, -1.0);
  // Dead-end box: forward blocked at x >= 0.08, high cost right behind the wall,
  // sides blocked at |y| >= 0.12, rear open (free space for x < -0.02).
  for (unsigned int x = 0; x < costmap->getSizeInCellsX(); ++x) {
    for (unsigned int y = 0; y < costmap->getSizeInCellsY(); ++y) {
      double wx = 0.0;
      double wy = 0.0;
      costmap->mapToWorld(x, y, wx, wy);
      if (wx >= 0.08 || std::abs(wy) >= 0.12) {
        costmap->setCost(x, y, nav2_costmap_2d::LETHAL_OBSTACLE);
      } else if (wx >= -0.02) {
        costmap->setCost(x, y, 200);
      }
    }
  }

  WarmStartTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);
  // Forward warm start guarantees round 0 hits the wall and triggers fallback.
  optimizer.setWarmStart(0.5f);

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.orientation.w = 1.0;
  geometry_msgs::msg::Twist speed;
  speed.linear.x = 0.0;
  nav_msgs::msg::Path path;
  path.poses = {pose};
  auto goal = pose;
  goal.pose.position.x = 1.0;
  path.poses.push_back(goal);

  geometry_msgs::msg::Twist cmd;
  EXPECT_NO_THROW(cmd = optimizer.evalControl(pose, speed, path, goal.pose, nullptr).twist);
  EXPECT_LT(cmd.linear.x, -0.05);
  const auto & traj = optimizer.getLastOptimalTrajectory();
  ASSERT_EQ(traj.shape(0), 30u);
  EXPECT_LT(traj(29, 0), -0.1f);
  for (size_t step = 0; step < traj.shape(0); ++step) {
    unsigned int mx = 0;
    unsigned int my = 0;
    ASSERT_TRUE(costmap->worldToMap(traj(step, 0), traj(step, 1), mx, my));
    EXPECT_NE(costmap->getCost(mx, my), nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  optimizer.shutdown();
}

TEST(OptimizerTests, DeterministicRowCacheMatchesUncachedAndPreventsFalseFailFlag)
{
  struct CacheTester : public Optimizer
  {
    void runIter0And1()
    {
      state_.pose.pose.position.x = 0.0;
      state_.pose.pose.position.y = 0.0;
      state_.pose.pose.orientation.w = 1.0;
      goal_.position.x = 2.0;
      goal_.position.y = 0.0;
      goal_.orientation.w = 1.0;

      path_.reset(2);
      path_.x(0) = 0.0f;
      path_.y(0) = 0.0f;
      path_.x(1) = 2.0f;
      path_.y(1) = 0.0f;

      const size_t total = settings_.batch_size;
      const size_t det_start = total - 4;
      noisy_row_count_ = det_start;

      // Setup: noisy rows all collide, deterministic rows are free.
      generated_trajectories_.reset(total, settings_.time_steps);
      for (size_t i = 0; i < total; ++i) {
        const float x_val = i < det_start ? 1.0f : 0.1f;
        const float y_val = i < det_start ? 0.5f : 0.0f;
        for (size_t j = 0; j < settings_.time_steps; ++j) {
          generated_trajectories_.x(i, j) = x_val;
          generated_trajectories_.y(i, j) = y_val;
          generated_trajectories_.yaws(i, j) = 0.0f;
        }
      }

      // Full pass (iter 0): populates deterministic_feasible_count and cached costs.
      critics_data_.iteration = 0;
      critics_data_.solve_sequence = 1;
      critics_data_.active_batch_size = total;
      critics_data_.deterministic_start_row = det_start;
      critics_data_.deterministic_feasible_count = 0;
      critics_data_.fail_flag = false;
      costs_.fill(0.0f);
      critic_manager_.evalTrajectoriesScores(critics_data_);
      EXPECT_FALSE(critics_data_.fail_flag);
      EXPECT_EQ(critics_data_.deterministic_feasible_count, 4u);
      const xt::xtensor<float, 1> uncached_costs = costs_;

      // Cached pass (iter 1): evaluates only noisy rows [0, det_start) which all collide.
      // Because deterministic_feasible_count == 4 > 0, fail_flag MUST remain false!
      cached_deterministic_costs_.assign(
        uncached_costs.data() + det_start, uncached_costs.data() + total);
      has_cached_deterministic_ = true;
      critics_data_.iteration = 1;
      critics_data_.active_batch_size = det_start;
      critics_data_.fail_flag = false;
      costs_.fill(0.0f);
      critic_manager_.evalTrajectoriesScores(critics_data_);
      EXPECT_FALSE(critics_data_.fail_flag);
      std::copy(
        cached_deterministic_costs_.begin(),
        cached_deterministic_costs_.end(),
        costs_.data() + det_start);
      for (size_t i = 0; i < total; ++i) {
        EXPECT_NEAR(costs_(i), uncached_costs(i), 1e-4f);
      }

      // When deterministic_feasible_count == 0 and all noisy rows collide, fail_flag MUST be true.
      critics_data_.deterministic_feasible_count = 0;
      critics_data_.fail_flag = false;
      costs_.fill(0.0f);
      critic_manager_.evalTrajectoriesScores(critics_data_);
      EXPECT_TRUE(critics_data_.fail_flag);
    }
  };

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("det_cache_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.motion_model", std::string("Omni"));
  node->declare_parameter("mppic.batch_size", 16);
  node->declare_parameter("mppic.time_steps", 10);
  node->declare_parameter("mppic.model_dt", 0.05);
  node->declare_parameter("mppic.iteration_count", 2);
  node->declare_parameter(
    "mppic.critics", std::vector<std::string>{"Terrain25DCritic", "TwirlingCritic"});
  node->declare_parameter("mppic.Terrain25DCritic.consider_footprint", false);
  node->declare_parameter("mppic.Terrain25DCritic.cost_weight", 3.0);
  node->declare_parameter("mppic.TwirlingCritic.cost_weight", 5.0);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "det_cache_costmap", "", "det_cache_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);
  auto * costmap = costmap_ros->getCostmap();
  costmap->resizeMap(40, 40, 0.1, -1.0, -1.0);
  // Place lethal obstacle around (1.0, 0.5) where noisy rows go; keep (0.1, 0.0) free.
  for (unsigned int x = 0; x < costmap->getSizeInCellsX(); ++x) {
    for (unsigned int y = 0; y < costmap->getSizeInCellsY(); ++y) {
      double wx = 0.0, wy = 0.0;
      costmap->mapToWorld(x, y, wx, wy);
      if (std::hypot(wx - 1.0, wy - 0.5) < 0.25) {
        costmap->setCost(x, y, nav2_costmap_2d::LETHAL_OBSTACLE);
      }
    }
  }

  CacheTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);
  optimizer.runIter0And1();
  optimizer.shutdown();
}

TEST(OptimizerTests, DeterministicStraightCrossTermNormalizedPreventsSpeedLock)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("straight_cross_term_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.batch_size", 900);
  node->declare_parameter("mppic.time_steps", 50);
  node->declare_parameter("mppic.model_dt", 0.05);
  node->declare_parameter("mppic.frenet_samples", 64);
  node->declare_parameter("mppic.deterministic_straight_samples", 24);
  node->declare_parameter("mppic.vx_max", 2.2);
  node->declare_parameter("mppic.gamma", 0.08);
  node->declare_parameter("mppic.vx_std", 0.45);
  node->declare_parameter("mppic.vy_std", 0.2);
  node->declare_parameter("mppic.wz_std", 0.7);
  node->declare_parameter("mppic.ess_target", 15.0);
  node->declare_parameter("mppic.ess_temp_min", 0.03);
  node->declare_parameter("mppic.ess_temp_max", 0.25);
  node->declare_parameter("mppic.temperature", 0.25);
  node->declare_parameter(
    "mppic.critics", std::vector<std::string>{"RouteProgressCritic", "TwirlingCritic"});
  node->declare_parameter("mppic.RouteProgressCritic.cost_weight", 50.0);
  node->declare_parameter("mppic.RouteProgressCritic.lookahead_distance", -1.0);
  node->declare_parameter("mppic.TwirlingCritic.cost_weight", 3.0);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "straight_cross_term_costmap", "", "straight_cross_term_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);

  OptimizerTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.orientation.w = 1.0;
  geometry_msgs::msg::Twist speed;
  speed.linear.x = 1.6;

  constexpr double path_yaw = 15.0 * M_PI / 180.0;
  const double cos_yaw = std::cos(path_yaw);
  const double sin_yaw = std::sin(path_yaw);
  nav_msgs::msg::Path path;
  for (int i = 0; i <= 200; ++i) {
    const double s = i * 0.1;
    geometry_msgs::msg::PoseStamped p;
    p.pose.position.x = s * cos_yaw;
    p.pose.position.y = s * sin_yaw;
    p.pose.orientation.z = std::sin(path_yaw / 2.0);
    p.pose.orientation.w = std::cos(path_yaw / 2.0);
    path.poses.push_back(p);
  }
  const auto & goal = path.poses.back().pose;

  geometry_msgs::msg::Twist cmd = speed;
  constexpr double dt = 0.05;
  double yaw = 0.0;
  for (int frame = 0; frame < 3; ++frame) {
    cmd = optimizer.evalControl(pose, cmd, path, goal, nullptr).twist;
    pose.pose.position.x += dt * (cmd.linear.x * std::cos(yaw) - cmd.linear.y * std::sin(yaw));
    pose.pose.position.y += dt * (cmd.linear.x * std::sin(yaw) + cmd.linear.y * std::cos(yaw));
    yaw += dt * cmd.angular.z;
    pose.pose.orientation.z = std::sin(yaw / 2.0);
    pose.pose.orientation.w = std::cos(yaw / 2.0);
  }

  EXPECT_GT(cmd.linear.x, 1.3);
  EXPECT_GT(cmd.angular.z, 0.05);
  optimizer.shutdown();
}

TEST(OptimizerTests, UniformControlCostNormalizationPreventsSpeedLockPureNoise)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("pure_noise_speed_lock_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.batch_size", 900);
  node->declare_parameter("mppic.time_steps", 50);
  node->declare_parameter("mppic.model_dt", 0.05);
  node->declare_parameter("mppic.frenet_samples", 0);
  node->declare_parameter("mppic.deterministic_straight_samples", 0);
  node->declare_parameter("mppic.deterministic_turn_samples", 0);
  node->declare_parameter("mppic.vx_max", 2.2);
  node->declare_parameter("mppic.gamma", 0.08);
  node->declare_parameter("mppic.vx_std", 0.45);
  node->declare_parameter("mppic.vy_std", 0.2);
  node->declare_parameter("mppic.wz_std", 0.7);
  node->declare_parameter("mppic.ess_target", 15.0);
  node->declare_parameter("mppic.ess_temp_min", 0.03);
  node->declare_parameter("mppic.ess_temp_max", 0.25);
  node->declare_parameter("mppic.temperature", 0.25);
  node->declare_parameter(
    "mppic.critics", std::vector<std::string>{"RouteProgressCritic", "TwirlingCritic"});
  node->declare_parameter("mppic.RouteProgressCritic.cost_weight", 50.0);
  node->declare_parameter("mppic.RouteProgressCritic.lookahead_distance", -1.0);
  node->declare_parameter("mppic.TwirlingCritic.cost_weight", 3.0);

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "pure_noise_speed_lock_costmap", "", "pure_noise_speed_lock_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);

  OptimizerTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.orientation.w = 1.0;
  geometry_msgs::msg::Twist speed;
  speed.linear.x = 1.5;

  nav_msgs::msg::Path path;
  for (int i = 0; i <= 300; ++i) {
    geometry_msgs::msg::PoseStamped p;
    p.pose.position.x = i * 0.1;
    p.pose.orientation.w = 1.0;
    path.poses.push_back(p);
  }
  const auto & goal = path.poses.back().pose;

  geometry_msgs::msg::Twist cmd = speed;
  constexpr double dt = 0.05;
  double yaw = 0.0;
  for (int frame = 0; frame < 15; ++frame) {
    cmd = optimizer.evalControl(pose, cmd, path, goal, nullptr).twist;
    pose.pose.position.x += dt * (cmd.linear.x * std::cos(yaw) - cmd.linear.y * std::sin(yaw));
    pose.pose.position.y += dt * (cmd.linear.x * std::sin(yaw) + cmd.linear.y * std::cos(yaw));
    yaw += dt * cmd.angular.z;
    pose.pose.orientation.z = std::sin(yaw / 2.0);
    pose.pose.orientation.w = std::cos(yaw / 2.0);
  }

  // Without uniform time_steps normalization, pure noisy rows lock around 1.2-1.4 m/s.
  EXPECT_GT(cmd.linear.x, 1.7);
  optimizer.shutdown();
}

TEST(OptimizerTests, HighSpeedFrenetLookaheadPreventsSteeringOvershoot)
{
  constexpr int batch_size = 128;
  constexpr int frenet_samples = 64;
  constexpr int time_steps = 50;

  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("frenet_lookahead_test");
  node->declare_parameter("controller_frequency", 20.0);
  node->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node->declare_parameter("mppic.batch_size", batch_size);
  node->declare_parameter("mppic.time_steps", time_steps);
  node->declare_parameter("mppic.model_dt", 0.05);
  node->declare_parameter("mppic.frenet_samples", frenet_samples);
  node->declare_parameter("mppic.deterministic_straight_samples", 0);
  node->declare_parameter("mppic.deterministic_turn_samples", 0);
  node->declare_parameter("mppic.vx_max", 2.2);
  node->declare_parameter("mppic.wz_max", 1.5);
  node->declare_parameter("mppic.az_max", 2.5);
  node->declare_parameter(
    "mppic.critics", std::vector<std::string>{"RouteProgressCritic", "TwirlingCritic"});

  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "frenet_lookahead_costmap", "", "frenet_lookahead_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);

  OptimizerTester optimizer;
  optimizer.initialize(node, "mppic", costmap_ros, &param_handler);

  geometry_msgs::msg::PoseStamped pose;
  pose.pose.position.y = 0.15;
  pose.pose.orientation.w = 1.0;
  geometry_msgs::msg::Twist speed;
  speed.linear.x = 2.0;

  nav_msgs::msg::Path path;
  for (int i = 0; i <= 200; ++i) {
    geometry_msgs::msg::PoseStamped p;
    p.pose.position.x = i * 0.1;
    p.pose.orientation.w = 1.0;
    path.poses.push_back(p);
  }
  const auto & goal = path.poses.back().pose;
  optimizer.evalControl(pose, speed, path, goal, nullptr);

  // Inspect the centerline (offset_fraction == 0.0) max-speed (speed_index == 7) Frenet rows:
  // offset_index == (offset_group + profile % 2) % 8 == 0 for profile 0 and 2 in group 0.
  ASSERT_EQ(optimizer.getFrenetRowCount(), static_cast<unsigned int>(frenet_samples));
  const unsigned int first_frenet = optimizer.getFrenetFirstRow();
  const auto & state = optimizer.getState();
  float max_abs_wz = 0.0f;
  for (int profile : {0, 2}) {
    const unsigned int row = first_frenet + profile * 8 + 7;
    for (int step = 0; step < 15; ++step) {
      max_abs_wz = std::max(max_abs_wz, std::abs(state.cwz(row, step)));
    }
  }
  // With 0.22s velocity lookahead, a 0.15m offset at vx=2.0 m/s induces |wz| > 0.7 rad/s;
  // with 0.55s lookahead, corrective yaw rate stays gentle and well-damped.
  EXPECT_LT(max_abs_wz, 0.45f);
  optimizer.shutdown();
}
