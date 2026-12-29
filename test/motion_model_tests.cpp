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

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "rclcpp/rclcpp.hpp"
#include "gmppi_local_planner/motion_models.hpp"
#include "gmppi_local_planner/models/state.hpp"
#include "gmppi_local_planner/models/control_sequence.hpp"
#include "gmppi_local_planner/optimizer.hpp"

// Tests motion models

class RosLockGuard
{
public:
  RosLockGuard() {rclcpp::init(0, nullptr);}
  ~RosLockGuard() {rclcpp::shutdown();}
};
RosLockGuard g_rclcpp;

using namespace gmppi_local_planner;  // NOLINT

class OmniEnvelopeTest : public ::testing::Test
{
protected:
  rclcpp_lifecycle::LifecycleNode::SharedPtr node_ =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("omni_envelope_motion_model_test");
  ParametersHandler parameters_{node_};
};

TEST_F(OmniEnvelopeTest, NormalEnvelopeIsSymmetricAndInterpolatesYaw)
{
  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  EXPECT_TRUE(model.isHolonomic());
  EXPECT_FALSE(model.isStairMode());

  const std::vector<float> speeds{0.0f, 0.5f, 0.8f, 0.9f, 1.0f, 1.5f, 2.0f, 2.5f};
  const std::vector<float> lateral_limits{0.5f, 0.5f, 0.5f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f};
  const std::vector<float> yaw_limits{1.5f, 1.25f, 1.1f, 1.05f, 1.0f, 0.75f, 0.5f, 0.5f};
  models::ControlSequence controls;
  controls.reset(2 * speeds.size() + 1);
  for (std::size_t i = 0; i < speeds.size(); ++i) {
    controls.vx(2 * i) = speeds[i];
    controls.vx(2 * i + 1) = -speeds[i];
    controls.vy(2 * i) = 1.0f;
    controls.vy(2 * i + 1) = -1.0f;
    controls.wz(2 * i) = 2.0f;
    controls.wz(2 * i + 1) = -2.0f;
  }
  controls.vx.back() = 0.25f;
  controls.vy.back() = -0.25f;
  controls.wz.back() = 0.75f;

  model.applyConstraints(controls);

  for (std::size_t i = 0; i < speeds.size(); ++i) {
    SCOPED_TRACE(speeds[i]);
    EXPECT_FLOAT_EQ(controls.vx(2 * i), speeds[i]);
    EXPECT_FLOAT_EQ(controls.vx(2 * i + 1), -speeds[i]);
    EXPECT_NEAR(controls.vy(2 * i), lateral_limits[i], 1e-5f);
    EXPECT_NEAR(controls.vy(2 * i + 1), -lateral_limits[i], 1e-5f);
    EXPECT_NEAR(controls.wz(2 * i), yaw_limits[i], 1e-5f);
    EXPECT_NEAR(controls.wz(2 * i + 1), -yaw_limits[i], 1e-5f);
  }
  EXPECT_FLOAT_EQ(controls.vy.back(), -0.25f);
  EXPECT_FLOAT_EQ(controls.wz.back(), 0.75f);
}

TEST_F(OmniEnvelopeTest, ConfiguredYawTableClampsAtBothEndpoints)
{
  node_->declare_parameter(
    "mppic.OmniEnvelope.yaw_forward_speed_samples", std::vector<double>{0.5, 1.5});
  node_->declare_parameter(
    "mppic.OmniEnvelope.yaw_rate_samples", std::vector<double>{2.0, 0.75});
  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  models::ControlSequence controls;
  controls.reset(3);
  controls.vx = {0.0f, 1.0f, 2.0f};
  controls.wz.fill(3.0f);

  model.applyConstraints(controls);

  EXPECT_FLOAT_EQ(controls.wz(0), 2.0f);
  EXPECT_FLOAT_EQ(controls.wz(1), 1.375f);
  EXPECT_FLOAT_EQ(controls.wz(2), 0.75f);
}

TEST_F(OmniEnvelopeTest, ConfiguredLateralTableInterpolatesClampsAndCouplesForwardSpeed)
{
  node_->declare_parameter(
    "mppic.OmniEnvelope.lateral_forward_speed_samples", std::vector<double>{0.0, 0.25, 0.55});
  node_->declare_parameter(
    "mppic.OmniEnvelope.lateral_speed_samples", std::vector<double>{0.40, 0.25, 0.0});
  node_->declare_parameter("mppic.OmniEnvelope.max_lateral_speed", 0.5);
  OmniEnvelopeMotionModel model(&parameters_, "mppic");

  const std::vector<float> speeds{0.0f, 0.125f, 0.25f, 0.40f, 0.55f, 0.80f};
  const std::vector<float> expected_vy{0.40f, 0.325f, 0.25f, 0.125f, 0.0f, 0.0f};
  models::ControlSequence controls;
  controls.reset(2 * speeds.size());
  for (std::size_t i = 0; i < speeds.size(); ++i) {
    controls.vx(2 * i) = speeds[i];
    controls.vx(2 * i + 1) = -speeds[i];
    controls.vy(2 * i) = 1.0f;
    controls.vy(2 * i + 1) = -1.0f;
    controls.wz(2 * i) = 0.0f;
    controls.wz(2 * i + 1) = 0.0f;
  }

  model.applyConstraints(controls);
  for (std::size_t i = 0; i < speeds.size(); ++i) {
    SCOPED_TRACE(speeds[i]);
    EXPECT_NEAR(controls.vy(2 * i), expected_vy[i], 1e-5f);
    EXPECT_NEAR(controls.vy(2 * i + 1), -expected_vy[i], 1e-5f);
  }

  // Profile constraints.vy caps the interpolated table value and updates maxPlanarSpeed().
  auto capped = std::make_shared<models::MotionProfile>(*model.getDefaultProfile());
  capped->constraints.vx_max = 0.25f;
  capped->constraints.vx_min = -0.25f;
  capped->constraints.vy = 0.20f;
  capped->validate();
  EXPECT_NEAR(capped->maxPlanarSpeed(), std::hypot(0.25, 0.20), 1e-6);

  capped->constraints.vx_max = 0.80f;
  capped->constraints.vy = 0.50f;
  EXPECT_NEAR(capped->maxPlanarSpeed(), 0.80, 1e-6);

  // Validation rejects mismatched, non-increasing, or negative lateral sample arrays.
  auto bad = std::make_shared<models::MotionProfile>(*model.getDefaultProfile());
  bad->lateral_speed_samples.pop_back();
  EXPECT_THROW(bad->validate(), std::invalid_argument);
  bad = std::make_shared<models::MotionProfile>(*model.getDefaultProfile());
  bad->lateral_forward_speed_samples = {0.25, 0.25, 0.55};
  EXPECT_THROW(bad->validate(), std::invalid_argument);
  bad = std::make_shared<models::MotionProfile>(*model.getDefaultProfile());
  bad->lateral_speed_samples = {0.40, -0.10, 0.0};
  EXPECT_THROW(bad->validate(), std::invalid_argument);

  // predict() holds back forward acceleration until lateral speed can decelerate along the taper.
  const models::ControlConstraints limits{
    1.5f, -1.5f, 0.5f, 1.5f, 1.0f, -1.0f, 1.0f, -0.5f, 1.0f};
  model.initialize(limits, 0.2f);
  models::State state;
  state.reset(1, 2);
  state.vx(0, 0) = 0.25f;
  state.vy(0, 0) = 0.25f;
  state.wz(0, 0) = 0.0f;
  state.cvx.fill(0.55f);
  state.cvy.fill(0.0f);
  state.cwz.fill(0.0f);

  model.predict(state);

  // At step 0, vy can only drop from 0.25 to 0.15, where lateralLimit(0.25) = 0.25 >= 0.15
  // while lateralLimit(0.45) = 0.0833 < 0.15. Forward speed must be held at 0.25 (not 0.45).
  EXPECT_NEAR(state.cvx(0, 0), 0.25f, 1e-5f);
  EXPECT_NEAR(state.cvy(0, 0), 0.15f, 1e-5f);
  // At step 1, vy drops further to 0.05, allowing forward speed to advance within the envelope.
  EXPECT_GT(state.cvx(0, 1), 0.25f);
  const float step1_limit = std::clamp(
    0.25f * (0.55f - state.cvx(0, 1)) / (0.55f - 0.25f), 0.0f, 0.25f);
  EXPECT_LE(std::abs(state.cvy(0, 1)), step1_limit + 1e-5f);
  // projectCommand() mirrors the same coupling.
  const auto projected = model.projectCommand(
    {0.55f, 0.0f, 0.0f}, {0.25f, 0.25f, 0.0f}, limits, 0.2f);
  EXPECT_NEAR(projected.vx, state.cvx(0, 0), 1e-5f);
  EXPECT_NEAR(projected.vy, state.cvy(0, 0), 1e-5f);
}

TEST_F(OmniEnvelopeTest, StairModeOverridesNormalEnvelopeAndCanBeToggled)
{
  node_->declare_parameter("mppic.OmniEnvelope.stair_mode_enabled", true);
  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  EXPECT_TRUE(model.isStairMode());

  models::ControlSequence controls;
  controls.reset(3);
  controls.vx = {0.9f, -2.0f, 2.0f};
  controls.vy = {0.75f, -0.75f, 0.75f};
  controls.wz = {1.5f, -1.5f, 1.5f};
  model.applyConstraints(controls);

  EXPECT_FLOAT_EQ(controls.vx(0), 0.9f);
  EXPECT_FLOAT_EQ(controls.vx(1), -1.0f);
  EXPECT_FLOAT_EQ(controls.vx(2), 1.0f);
  EXPECT_FLOAT_EQ(controls.vy(0), 0.5f);
  EXPECT_FLOAT_EQ(controls.vy(1), -0.5f);
  EXPECT_FLOAT_EQ(controls.vy(2), 0.5f);
  EXPECT_FLOAT_EQ(controls.wz(0), 1.0f);
  EXPECT_FLOAT_EQ(controls.wz(1), -1.0f);
  EXPECT_FLOAT_EQ(controls.wz(2), 1.0f);

  model.setStairMode(false);
  EXPECT_FALSE(model.isStairMode());
  controls.wz(0) = 1.5f;
  model.applyConstraints(controls);
  EXPECT_FLOAT_EQ(controls.wz(0), 1.05f);
}

TEST_F(OmniEnvelopeTest, PredictRespectsAsymmetricAccelerationAndSpeedCoupledLimits)
{
  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  model.initialize({2.5f, -2.5f, 0.5f, 1.5f, 2.0f, -1.0f, 1.0f, -0.5f, 1.0f}, 0.25f);
  models::State state;
  state.reset(4, 4);
  for (std::size_t i = 0; i < 4; ++i) {
    const float sign = i % 2 == 0 ? 1.0f : -1.0f;
    state.vx(i, 0) = sign * (i < 2 ? 1.5f : 0.875f);
    state.vy(i, 0) = sign * (i < 2 ? 0.0f : 0.375f);
    state.wz(i, 0) = sign * (i < 2 ? 0.75f : 1.0f);
    for (std::size_t j = 0; j < 4; ++j) {
      state.cvx(i, j) = sign * (i < 2 ? 0.0f : 2.0f);
      state.cvy(i, j) = sign * 2.0f;
      state.cwz(i, j) = sign * 2.0f;
    }
  }

  model.predict(state);

  const std::vector<models::Control> slowing{
    {1.25f, 0.0f, 0.875f}, {1.0f, 0.0f, 1.0f},
    {0.75f, 0.25f, 1.125f}, {0.5f, 0.5f, 1.25f}};
  const std::vector<models::Control> speeding_up{
    {0.875f, 0.25f, 0.8125f}, {0.875f, 0.125f, 0.8125f},
    {1.375f, 0.0f, 0.8125f}, {1.875f, 0.0f, 0.5625f}};
  for (std::size_t i = 0; i < 4; ++i) {
    const float sign = i % 2 == 0 ? 1.0f : -1.0f;
    const auto & expected = i < 2 ? slowing : speeding_up;
    for (std::size_t j = 0; j < expected.size(); ++j) {
      SCOPED_TRACE(::testing::Message() << "batch " << i << ", control " << j);
      EXPECT_NEAR(state.cvx(i, j), sign * expected[j].vx, 1e-5f);
      EXPECT_NEAR(state.cvy(i, j), sign * expected[j].vy, 1e-5f);
      EXPECT_NEAR(state.cwz(i, j), sign * expected[j].wz, 1e-5f);
      if (j + 1 < expected.size()) {
        EXPECT_FLOAT_EQ(state.vx(i, j + 1), state.cvx(i, j));
        EXPECT_FLOAT_EQ(state.vy(i, j + 1), state.cvy(i, j));
        EXPECT_FLOAT_EQ(state.wz(i, j + 1), state.cwz(i, j));
      }
    }
  }
}

TEST_F(OmniEnvelopeTest, PredictRespectsStairEnvelopeAndAccelerationFromRest)
{
  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  model.setStairMode(true);
  model.initialize({2.5f, -2.5f, 0.5f, 1.5f, 2.0f, -1.0f, 1.0f, -0.5f, 1.0f}, 0.25f);
  models::State state;
  state.reset(1, 6);
  state.cvx.fill(2.0f);
  state.cvy.fill(-2.0f);
  state.cwz.fill(2.0f);

  model.predict(state);

  for (std::size_t j = 0; j < 6; ++j) {
    const float elapsed = 0.25f * (j + 1);
    EXPECT_FLOAT_EQ(state.cvx(0, j), std::min(2.0f * elapsed, 1.0f));
    EXPECT_FLOAT_EQ(state.cvy(0, j), -std::min(elapsed, 0.5f));
    EXPECT_FLOAT_EQ(state.cwz(0, j), std::min(elapsed, 1.0f));
    if (j + 1 < 6) {
      EXPECT_FLOAT_EQ(state.vx(0, j + 1), state.cvx(0, j));
      EXPECT_FLOAT_EQ(state.vy(0, j + 1), state.cvy(0, j));
      EXPECT_FLOAT_EQ(state.wz(0, j + 1), state.cwz(0, j));
    }
  }
}

TEST_F(OmniEnvelopeTest, PredictDelaysSpeedIncreaseUntilYawCanDecelerate)
{
  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  model.initialize({2.5f, -2.5f, 0.5f, 1.5f, 4.0f, -1.0f, 1.0f, -0.5f, 1.0f}, 0.25f);
  models::State state;
  state.reset(1, 2);
  state.wz(0, 0) = 1.5f;
  state.cvx.fill(1.0f);
  state.cwz.fill(1.5f);

  model.predict(state);

  EXPECT_FLOAT_EQ(state.vx(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(state.wz(0, 0), 1.5f);
  EXPECT_FLOAT_EQ(state.vx(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(state.wz(0, 1), 1.25f);
  EXPECT_FLOAT_EQ(state.cvx(0, 1), 1.0f);
  EXPECT_FLOAT_EQ(state.cwz(0, 1), 1.0f);
}

TEST_F(OmniEnvelopeTest, PredictClampsToStairEnvelopeWhenMeasuredVelocityIsOutOfRange)
{
  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  model.setStairMode(true);
  model.initialize({2.5f, -2.5f, 0.5f, 1.5f, 2.0f, -1.0f, 1.0f, -0.5f, 1.0f}, 0.25f);
  models::State state;
  state.reset(1, 2);
  state.vx(0, 0) = 2.0f;
  state.vy(0, 0) = -0.75f;
  state.wz(0, 0) = 1.5f;

  model.predict(state);

  EXPECT_FLOAT_EQ(state.vx(0, 0), 2.0f);
  EXPECT_FLOAT_EQ(state.vy(0, 0), -0.75f);
  EXPECT_FLOAT_EQ(state.wz(0, 0), 1.5f);
  EXPECT_FLOAT_EQ(state.vx(0, 1), 1.0f);
  EXPECT_FLOAT_EQ(state.vy(0, 1), -0.5f);
  EXPECT_FLOAT_EQ(state.wz(0, 1), 1.0f);
}

TEST_F(OmniEnvelopeTest, OptimizerLoadsOmniEnvelopeAndUpdatesStairMode)
{
  struct TestOptimizer : public Optimizer
  {
    const auto & motionModel() const {return motion_model_;}
  };

  node_->declare_parameter("mppic.motion_model", std::string("OmniEnvelope"));
  node_->declare_parameter("mppic.critics", std::vector<std::string>{});
  node_->declare_parameter("controller_frequency", 20.0);
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "omni_envelope_costmap", "", "omni_envelope_costmap", true);
  ASSERT_EQ(
    costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);
  TestOptimizer optimizer;
  optimizer.initialize(node_, "mppic", costmap_ros, &parameters_);

  auto model = std::dynamic_pointer_cast<OmniEnvelopeMotionModel>(optimizer.motionModel());
  ASSERT_NE(model, nullptr);
  EXPECT_TRUE(model->isHolonomic());
  EXPECT_FALSE(model->isStairMode());

  parameters_.start();
  EXPECT_TRUE(node_->set_parameter(
    rclcpp::Parameter("mppic.OmniEnvelope.stair_mode_enabled", true)).successful);
  EXPECT_TRUE(model->isStairMode());
  EXPECT_EQ(optimizer.getActiveMotionProfileName(), "stair");
}

TEST_F(OmniEnvelopeTest, SwitchesBetweenNamedMotionProfilesAndValidates)
{
  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  auto rough = std::make_shared<models::MotionProfile>();
  rough->name = "rough";
  rough->constraints = {0.8f, -0.2f, 0.3f, 0.9f, 1.0f, -1.0f, 1.0f, -1.0f, 1.5f};
  rough->lateral_forward_speed_samples = {0.0};
  rough->lateral_speed_samples = {0.3};
  rough->yaw_forward_speed_samples = {0.0, 0.4, 0.8};
  rough->yaw_rate_samples = {0.9, 0.6, 0.3};
  rough->clearance_scale = 1.5f;
  EXPECT_NO_THROW(rough->validate());
  EXPECT_NEAR(rough->maxPlanarSpeed(), std::hypot(0.8, 0.3), 1e-6);

  model.setProfile(rough);
  EXPECT_EQ(model.getProfile()->name, "rough");
  EXPECT_FALSE(model.isStairMode());

  models::ControlSequence controls;
  controls.reset(3);
  controls.vx = {1.5f, -0.5f, 0.6f};
  controls.vy = {0.5f, -0.5f, 0.5f};
  controls.wz = {1.5f, -1.5f, 1.5f};
  model.applyConstraints(controls);

  EXPECT_FLOAT_EQ(controls.vx(0), 0.8f);
  EXPECT_FLOAT_EQ(controls.vx(1), -0.2f);
  EXPECT_FLOAT_EQ(controls.vx(2), 0.6f);
  EXPECT_FLOAT_EQ(controls.vy(0), 0.3f);
  EXPECT_FLOAT_EQ(controls.vy(1), -0.3f);
  EXPECT_FLOAT_EQ(controls.vy(2), 0.3f);
  EXPECT_FLOAT_EQ(controls.wz(0), 0.3f);
  EXPECT_FLOAT_EQ(controls.wz(1), -0.75f);
  EXPECT_FLOAT_EQ(controls.wz(2), 0.45f);

  EXPECT_THROW(model.setProfile(nullptr), std::invalid_argument);
  auto bad = std::make_shared<models::MotionProfile>(*rough);
  bad->clearance_scale = 0.0f;
  EXPECT_THROW(model.setProfile(bad), std::invalid_argument);
  bad = std::make_shared<models::MotionProfile>(*rough);
  bad->constraints.vx_min = 1.0f;
  bad->constraints.vx_max = 0.5f;
  EXPECT_THROW(bad->validate(), std::invalid_argument);
  bad = std::make_shared<models::MotionProfile>(*rough);
  bad->yaw_forward_speed_samples = {0.5, 0.5};
  bad->yaw_rate_samples = {1.0, 0.5};
  EXPECT_THROW(bad->validate(), std::invalid_argument);
}

TEST(MotionModelTests, DiffDriveTest)
{
  models::ControlSequence control_sequence;
  models::State state;
  int batches = 1000;
  int timesteps = 50;
  control_sequence.reset(timesteps);  // populates with zeros
  state.reset(batches, timesteps);  // populates with zeros
  std::unique_ptr<DiffDriveMotionModel> model =
    std::make_unique<DiffDriveMotionModel>();

  // Check that predict properly populates the trajectory velocities with the control velocities
  state.cvx = 10 * xt::ones<float>({batches, timesteps});
  state.cvy = 5 * xt::ones<float>({batches, timesteps});
  state.cwz = 1 * xt::ones<float>({batches, timesteps});

  // Manually set state index 0 from initial conditions which would be the speed of the robot
  xt::view(state.vx, xt::all(), 0) = 10;
  xt::view(state.wz, xt::all(), 0) = 1;

  model->predict(state);

  EXPECT_EQ(state.vx, state.cvx);
  EXPECT_EQ(state.vy, xt::zeros<float>({batches, timesteps}));  // non-holonomic
  EXPECT_EQ(state.wz, state.cwz);

  // Check that application of constraints are empty for Diff Drive
  for (unsigned int i = 0; i != control_sequence.vx.shape(0); i++) {
    control_sequence.vx(i) = i * i * i;
    control_sequence.wz(i) = i * i * i;
  }

  models::ControlSequence initial_control_sequence = control_sequence;
  model->applyConstraints(control_sequence);
  EXPECT_EQ(initial_control_sequence.vx, control_sequence.vx);
  EXPECT_EQ(initial_control_sequence.vy, control_sequence.vy);
  EXPECT_EQ(initial_control_sequence.wz, control_sequence.wz);

  // Check that Diff Drive is properly non-holonomic
  EXPECT_EQ(model->isHolonomic(), false);

  // Check it cleanly destructs
  model.reset();
}

TEST(MotionModelTests, OmniTest)
{
  models::ControlSequence control_sequence;
  models::State state;
  int batches = 1000;
  int timesteps = 50;
  control_sequence.reset(timesteps);  // populates with zeros
  state.reset(batches, timesteps);  // populates with zeros
  std::unique_ptr<OmniMotionModel> model =
    std::make_unique<OmniMotionModel>();

  // Check that predict properly populates the trajectory velocities with the control velocities
  state.cvx = 10 * xt::ones<float>({batches, timesteps});
  state.cvy = 5 * xt::ones<float>({batches, timesteps});
  state.cwz = 1 * xt::ones<float>({batches, timesteps});

  // Manually set state index 0 from initial conditions which would be the speed of the robot
  xt::view(state.vx, xt::all(), 0) = 10;
  xt::view(state.vy, xt::all(), 0) = 5;
  xt::view(state.wz, xt::all(), 0) = 1;

  model->predict(state);

  EXPECT_EQ(state.vx, state.cvx);
  EXPECT_EQ(state.vy, state.cvy);  // holonomic
  EXPECT_EQ(state.wz, state.cwz);

  // Check that application of constraints are empty for Omni Drive
  for (unsigned int i = 0; i != control_sequence.vx.shape(0); i++) {
    control_sequence.vx(i) = i * i * i;
    control_sequence.vy(i) = i * i * i;
    control_sequence.wz(i) = i * i * i;
  }

  models::ControlSequence initial_control_sequence = control_sequence;
  model->applyConstraints(control_sequence);
  EXPECT_EQ(initial_control_sequence.vx, control_sequence.vx);
  EXPECT_EQ(initial_control_sequence.vy, control_sequence.vy);
  EXPECT_EQ(initial_control_sequence.wz, control_sequence.wz);

  // Check that Omni Drive is properly holonomic
  EXPECT_EQ(model->isHolonomic(), true);

  // Check it cleanly destructs
  model.reset();
}

TEST(MotionModelTests, AckermannTest)
{
  models::ControlSequence control_sequence;
  models::State state;
  int batches = 1000;
  int timesteps = 50;
  control_sequence.reset(timesteps);  // populates with zeros
  state.reset(batches, timesteps);  // populates with zeros
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  ParametersHandler param_handler(node);
  std::unique_ptr<AckermannMotionModel> model =
    std::make_unique<AckermannMotionModel>(&param_handler, node->get_name());

  // Check that predict properly populates the trajectory velocities with the control velocities
  state.cvx = 10 * xt::ones<float>({batches, timesteps});
  state.cvy = 5 * xt::ones<float>({batches, timesteps});
  state.cwz = 1 * xt::ones<float>({batches, timesteps});

  // Manually set state index 0 from initial conditions which would be the speed of the robot
  xt::view(state.vx, xt::all(), 0) = 10;
  xt::view(state.wz, xt::all(), 0) = 1;

  model->predict(state);

  EXPECT_EQ(state.vx, state.cvx);
  EXPECT_EQ(state.vy, xt::zeros<float>({batches, timesteps}));  // non-holonomic
  EXPECT_EQ(state.wz, state.cwz);

  // Check that application of constraints are non-empty for Ackermann Drive
  for (unsigned int i = 0; i != control_sequence.vx.shape(0); i++) {
    control_sequence.vx(i) = i * i * i;
    control_sequence.wz(i) = i * i * i * i;
  }

  models::ControlSequence initial_control_sequence = control_sequence;
  model->applyConstraints(control_sequence);
  // VX equal since this doesn't change, the WZ is reduced if breaking the constraint
  EXPECT_EQ(initial_control_sequence.vx, control_sequence.vx);
  EXPECT_NE(initial_control_sequence.wz, control_sequence.wz);
  for (unsigned int i = 1; i != control_sequence.wz.shape(0); i++) {
    EXPECT_GT(control_sequence.wz(i), 0.0);
  }

  // Now, check the specifics of the minimum curvature constraint
  EXPECT_NEAR(model->getMinTurningRadius(), 0.2, 1e-6);
  for (unsigned int i = 1; i != control_sequence.vx.shape(0); i++) {
    EXPECT_TRUE(fabs(control_sequence.vx(i)) / fabs(control_sequence.wz(i)) >= 0.2);
  }

  // Check that Ackermann Drive is properly non-holonomic and parameterized
  EXPECT_EQ(model->isHolonomic(), false);

  // Check it cleanly destructs
  model.reset();
}

TEST(MotionModelTests, AckermannReversingTest)
{
  models::ControlSequence control_sequence;
  models::ControlSequence control_sequence2;
  models::State state;
  int batches = 1000;
  int timesteps = 50;
  control_sequence.reset(timesteps);  // populates with zeros
  control_sequence2.reset(timesteps);  // populates with zeros
  state.reset(batches, timesteps);  // populates with zeros
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  ParametersHandler param_handler(node);
  std::unique_ptr<AckermannMotionModel> model =
    std::make_unique<AckermannMotionModel>(&param_handler, node->get_name());

  // Check that predict properly populates the trajectory velocities with the control velocities
  state.cvx = 10 * xt::ones<float>({batches, timesteps});
  state.cvy = 5 * xt::ones<float>({batches, timesteps});
  state.cwz = 1 * xt::ones<float>({batches, timesteps});

  // Manually set state index 0 from initial conditions which would be the speed of the robot
  xt::view(state.vx, xt::all(), 0) = 10;
  xt::view(state.wz, xt::all(), 0) = 1;

  model->predict(state);

  EXPECT_EQ(state.vx, state.cvx);
  EXPECT_EQ(state.vy, xt::zeros<float>({batches, timesteps}));  // non-holonomic
  EXPECT_EQ(state.wz, state.cwz);

  // Check that application of constraints are non-empty for Ackermann Drive
  for (unsigned int i = 0; i != control_sequence.vx.shape(0); i++) {
    float idx = static_cast<float>(i);
    control_sequence.vx(i) = -idx * idx * idx;  // now reversing
    control_sequence.wz(i) = idx * idx * idx * idx;
  }

  models::ControlSequence initial_control_sequence = control_sequence;
  model->applyConstraints(control_sequence);
  // VX equal since this doesn't change, the WZ is reduced if breaking the constraint
  EXPECT_EQ(initial_control_sequence.vx, control_sequence.vx);
  EXPECT_NE(initial_control_sequence.wz, control_sequence.wz);
  for (unsigned int i = 1; i != control_sequence.wz.shape(0); i++) {
    EXPECT_GT(control_sequence.wz(i), 0.0);
  }

  // Repeat with negative rotation direction
  for (unsigned int i = 0; i != control_sequence2.vx.shape(0); i++) {
    float idx = static_cast<float>(i);
    control_sequence2.vx(i) = -idx * idx * idx;  // now reversing
    control_sequence2.wz(i) = -idx * idx * idx * idx;
  }

  models::ControlSequence initial_control_sequence2 = control_sequence2;
  model->applyConstraints(control_sequence2);
  // VX equal since this doesn't change, the WZ is reduced if breaking the constraint
  EXPECT_EQ(initial_control_sequence2.vx, control_sequence2.vx);
  EXPECT_NE(initial_control_sequence2.wz, control_sequence2.wz);
  for (unsigned int i = 1; i != control_sequence2.wz.shape(0); i++) {
    EXPECT_LT(control_sequence2.wz(i), 0.0);
  }

  // Now, check the specifics of the minimum curvature constraint
  EXPECT_NEAR(model->getMinTurningRadius(), 0.2, 1e-6);
  for (unsigned int i = 1; i != control_sequence2.vx.shape(0); i++) {
    EXPECT_TRUE(fabs(control_sequence2.vx(i)) / fabs(control_sequence2.wz(i)) >= 0.2);
  }

  // Check that Ackermann Drive is properly non-holonomic and parameterized
  EXPECT_EQ(model->isHolonomic(), false);

  // Check it cleanly destructs
  model.reset();
}

TEST_F(OmniEnvelopeTest, RejectsNonMonotonicEnvelopeSamples)
{
  node_->declare_parameter(
    "mppic.OmniEnvelope.lateral_forward_speed_samples", std::vector<double>{0.0, 0.5, 1.0});
  node_->declare_parameter(
    "mppic.OmniEnvelope.lateral_speed_samples", std::vector<double>{0.2, 0.5, 0.0});
  EXPECT_THROW(OmniEnvelopeMotionModel(&parameters_, "mppic"), std::invalid_argument);

  models::MotionProfile profile;
  profile.constraints = {2.0f, -0.25f, 0.5f, 1.5f, 1.2f, -1.6f, 1.2f, -1.2f, 2.5f};
  profile.lateral_forward_speed_samples = {0.0, 0.5, 1.0};
  profile.lateral_speed_samples = {0.2, 0.5, 0.0};
  EXPECT_THROW(profile.validate(), std::invalid_argument);

  profile.lateral_speed_samples = {0.5, 0.5, 0.0};
  profile.yaw_forward_speed_samples = {0.0, 1.0, 2.0};
  profile.yaw_rate_samples = {1.0, 1.5, 0.5};
  EXPECT_THROW(profile.validate(), std::invalid_argument);
}

TEST_F(OmniEnvelopeTest, MaxPlanarSpeedEvaluatesInteriorEnvelopeKnots)
{
  models::MotionProfile profile;
  profile.constraints = {0.9f, -0.25f, 0.5f, 1.5f, 1.2f, -1.6f, 1.2f, -1.2f, 2.5f};
  profile.lateral_forward_speed_samples = {0.0, 0.8, 1.0};
  profile.lateral_speed_samples = {0.5, 0.5, 0.0};
  profile.yaw_forward_speed_samples = {0.0, 1.0, 2.0};
  profile.yaw_rate_samples = {1.5, 1.0, 0.5};
  EXPECT_NO_THROW(profile.validate());
  // At vx = 0.8, vy = 0.5 -> hypot(0.8, 0.5) = 0.9434 > hypot(0.9, 0.25) = 0.9341.
  EXPECT_NEAR(profile.maxPlanarSpeed(), std::hypot(0.8, 0.5), 1e-6);
}

TEST_F(OmniEnvelopeTest, PredictRowsMatchesProjectCommandPointwise)
{
  node_->declare_parameter(
    "mppic.OmniEnvelope.lateral_forward_speed_samples", std::vector<double>{0.0, 0.6, 1.2});
  node_->declare_parameter(
    "mppic.OmniEnvelope.lateral_speed_samples", std::vector<double>{0.5, 0.35, 0.0});
  node_->declare_parameter(
    "mppic.OmniEnvelope.yaw_forward_speed_samples", std::vector<double>{0.0, 0.8, 1.5});
  node_->declare_parameter(
    "mppic.OmniEnvelope.yaw_rate_samples", std::vector<double>{1.5, 1.0, 0.4});

  OmniEnvelopeMotionModel model(&parameters_, "mppic");
  models::ControlConstraints limits{1.5f, -0.5f, 0.5f, 1.5f, 2.0f, -2.0f, 1.5f, -1.5f, 3.0f};
  const float dt = 0.05f;
  model.initialize(limits, dt);

  auto profile = std::make_shared<models::MotionProfile>(*model.getDefaultProfile());
  profile->constraints = limits;
  model.setProfile(profile);

  constexpr std::size_t kRows = 16;
  constexpr std::size_t kSteps = 20;
  models::State state_batch;
  models::State state_ref;
  state_batch.reset(kRows, kSteps);
  state_ref.reset(kRows, kSteps);

  for (std::size_t i = 0; i < kRows; ++i) {
    const float vx0 = -0.3f + 0.1f * static_cast<float>(i);
    const float vy0 = -0.4f + 0.05f * static_cast<float>(i);
    const float wz0 = -1.0f + 0.12f * static_cast<float>(i);
    state_batch.vx(i, 0) = vx0;
    state_batch.vy(i, 0) = vy0;
    state_batch.wz(i, 0) = wz0;
    state_ref.vx(i, 0) = vx0;
    state_ref.vy(i, 0) = vy0;
    state_ref.wz(i, 0) = wz0;
    for (std::size_t j = 0; j < kSteps; ++j) {
      const float cvx = std::sin(0.3f * i + 0.25f * j) * 1.8f;
      const float cvy = std::cos(0.4f * i - 0.3f * j) * 0.7f;
      const float cwz = std::sin(0.5f * i - 0.2f * j) * 1.8f;
      state_batch.cvx(i, j) = cvx;
      state_batch.cvy(i, j) = cvy;
      state_batch.cwz(i, j) = cwz;
      state_ref.cvx(i, j) = cvx;
      state_ref.cvy(i, j) = cvy;
      state_ref.cwz(i, j) = cwz;
    }
  }

  model.predictRows(state_batch, 12);

  for (std::size_t i = 0; i < 12; ++i) {
    models::Control prev{state_ref.vx(i, 0), state_ref.vy(i, 0), state_ref.wz(i, 0)};
    for (std::size_t j = 0; j < kSteps; ++j) {
      const models::Control target{
        state_ref.cvx(i, j), state_ref.cvy(i, j), state_ref.cwz(i, j)};
      const auto projected = model.projectCommand(target, prev, limits, dt, *profile);
      EXPECT_NEAR(state_batch.cvx(i, j), projected.vx, 1e-5f);
      EXPECT_NEAR(state_batch.cvy(i, j), projected.vy, 1e-5f);
      EXPECT_NEAR(state_batch.cwz(i, j), projected.wz, 1e-5f);
      if (j + 1 < kSteps) {
        EXPECT_NEAR(state_batch.vx(i, j + 1), projected.vx, 1e-5f);
        EXPECT_NEAR(state_batch.vy(i, j + 1), projected.vy, 1e-5f);
        EXPECT_NEAR(state_batch.wz(i, j + 1), projected.wz, 1e-5f);
      }
      prev = projected;
    }
  }

  // Rows >= row_count must remain untouched.
  for (std::size_t i = 12; i < kRows; ++i) {
    for (std::size_t j = 0; j < kSteps; ++j) {
      EXPECT_FLOAT_EQ(state_batch.cvx(i, j), state_ref.cvx(i, j));
      EXPECT_FLOAT_EQ(state_batch.cvy(i, j), state_ref.cvy(i, j));
      EXPECT_FLOAT_EQ(state_batch.cwz(i, j), state_ref.cwz(i, j));
    }
  }
}
