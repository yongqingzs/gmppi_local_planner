// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <memory>

#include "gtest/gtest.h"
#include "../src/adapter/cmd_vel_executive.hpp"

namespace gmppi_local_planner::adapter
{
using namespace std::chrono_literals;

TEST(CmdVelExecutive, ReplansFromContinuousSpeedAcrossThreeSolvePeriods)
{
  CmdVelExecutive executive;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, 1.2f, -6.6f, 1.2f, -1.2f, 2.5f},
      {}, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}});
  geometry_msgs::msg::Twist odom, command;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);
  models::ControlSequence sequence;
  sequence.reset(1);
  const auto start = CmdVelExecutive::Clock::time_point{} + 1s;
  const double expected_anchor[] = {0.0, 0.048, 0.108};
  auto tick = start + 20ms;
  for (int solve = 0; solve < 3; ++solve) {
    const auto time = start + solve * 50ms;
    const auto speed = executive.planningSpeed(odom, time);
    EXPECT_NEAR(speed.linear.x, expected_anchor[solve], 1e-6);
    // A deterministic solve requests one 50 ms acceleration step from its input.
    sequence.vx(0) = speed.linear.x + 1.2 * 0.05;
    sequence.wz(0) = speed.angular.z - 2.5 * 0.05;
    executive.accept(sequence, 0.05, true, time);
    for (; tick <= time + 50ms; tick += 20ms) {
      executive.tick(publish, tick);
      if (solve < 2) {
        EXPECT_EQ(command.linear.x, 0.0);
      }
    }
  }
  EXPECT_NEAR(command.linear.x, 0.156, 1e-6);
  EXPECT_LT(command.angular.z, -0.15);

  odom.linear.x = 0.09;
  odom.linear.y = -0.12;
  odom.angular.z = 0.15;
  const auto feedback = executive.planningSpeed(odom, start + 151ms);
  EXPECT_NEAR(feedback.linear.x, command.linear.x, 1e-6);
  EXPECT_EQ(feedback.linear.y, 0.0);
  EXPECT_NEAR(feedback.angular.z, command.angular.z, 1e-6);

  odom = geometry_msgs::msg::Twist{};
  EXPECT_GT(executive.planningSpeed(odom, start + 399ms).linear.x, 0.15);
  EXPECT_EQ(executive.planningSpeed(odom, start + 400ms), odom);
  executive.tick(publish, start + 400ms);
  EXPECT_EQ(command, odom);

  for (const auto invalidate : {&CmdVelExecutive::fail, &CmdVelExecutive::reset}) {
    executive.accept(sequence, 0.05, true, start + 450ms);
    executive.tick(publish, start + 470ms);
    EXPECT_GT(executive.planningSpeed(odom, start + 470ms).linear.x, 0.0);
    (executive.*invalidate)();
    EXPECT_EQ(executive.planningSpeed(odom, start + 470ms), odom);
    executive.tick(publish, start + 490ms);
    EXPECT_EQ(command, odom);
  }
  executive.accept(sequence, 0.05, true, start + 500ms);
  executive.tick(publish, start + 520ms);
  executive.stop(publish);
  EXPECT_EQ(command, odom);
  EXPECT_EQ(executive.planningSpeed(odom, start + 520ms), odom);
}

TEST(CmdVelExecutive, AnchorsToCurrentCommandDuringHighSpeedBraking)
{
  CmdVelExecutive executive;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, 1.2f, -1.6f, 1.2f, -1.2f, 2.5f},
      {}, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}});
  geometry_msgs::msg::Twist odom, command;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);
  models::ControlSequence sequence;
  sequence.reset(1);
  sequence.vx(0) = 1.55f;
  const auto start = CmdVelExecutive::Clock::time_point{} + 1s;
  for (int step = 0; step < 65; ++step) {
    executive.accept(sequence, 0.05, true, start + step * 20ms);
    executive.tick(publish, start + step * 20ms);
  }
  ASSERT_NEAR(command.linear.x, 1.55, 1e-6);
  sequence.vx(0) = 1.39f;
  executive.accept(sequence, 0.05, true, start + 1300ms);
  for (int step = 65; step < 70; ++step) {
    executive.tick(publish, start + step * 20ms);
  }
  ASSERT_NEAR(command.linear.x, 1.39, 1e-6);
  odom.linear.x = 1.60;
  for (int cycle = 0; cycle < 3; ++cycle) {
    const auto now = start + 1400ms + cycle * 100ms;
    const auto anchor = executive.planningSpeed(odom, now);
    EXPECT_NEAR(anchor.linear.x, 1.39, 1e-6);
    sequence.vx(0) = anchor.linear.x;
    executive.accept(sequence, 0.05, true, now);
    executive.tick(publish, now);
    EXPECT_NEAR(command.linear.x, 1.39, 1e-6);
  }
}

TEST(CmdVelExecutive, BoundsPlanningSpeedWhenOdometryStalls)
{
  CmdVelExecutive executive;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, 1.2f, -1.6f, 1.2f, -1.2f, 2.5f},
      {}, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}});
  geometry_msgs::msg::Twist command, odom;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);
  models::ControlSequence sequence;
  sequence.reset(1);
  sequence.vx(0) = 1.50f;
  const auto start = CmdVelExecutive::Clock::time_point{} + 1s;
  for (int step = 0; step < 63; ++step) {
    executive.accept(sequence, 0.05, true, start + step * 20ms);
    executive.tick(publish, start + step * 20ms);
  }
  ASSERT_NEAR(command.linear.x, 1.50, 1e-6);
  EXPECT_NEAR(executive.planningSpeed(odom, start + 1300ms).linear.x, 0.36, 1e-6);
}

TEST(CmdVelExecutive, ZeroUnifiedLimitsPreserveTheLegacyFloor)
{
  CmdVelExecutive executive;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, 30.0f, -30.0f, 30.0f, -30.0f, 30.0f},
      {}, 2.2, 0.05, 0.05, 0.17, {}});

  geometry_msgs::msg::Twist command;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);
  models::ControlSequence sequence;
  sequence.reset(1);
  sequence.vx(0) = 0.10f;
  executive.accept(sequence, 0.05, true);
  executive.tick(publish);
  EXPECT_EQ(command.linear.x, static_cast<double>(0.17f));
  geometry_msgs::msg::Twist odom;
  odom.linear.x = 0.08;
  EXPECT_EQ(executive.planningSpeed(odom), odom);

  executive.stop(publish);
  sequence.vx(0) = 0.0f;
  sequence.vy(0) = 0.10f;
  executive.accept(sequence, 0.05, true);
  executive.tick(publish);
  EXPECT_EQ(command.linear.y, static_cast<double>(0.10f));
}

TEST(CmdVelExecutive, UnifiedDeadzonePreservesTheProjectedRamp)
{
  rclcpp::init(0, nullptr);
  {
    auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("executive_test");
    ParametersHandler parameters(node);
    auto model = std::make_shared<OmniEnvelopeMotionModel>(&parameters, "FollowPath");
    CmdVelExecutive executive;
    executive.updateLimits({
        {2.2f, -0.25f, 0.5f, 1.5f, 3.0f, -3.0f, 3.0f, -3.0f, 3.0f},
        model, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}});

    geometry_msgs::msg::Twist command;
    const auto publish = [&](const auto & value) {command = value;};
    executive.stop(publish);
    models::ControlSequence sequence;
    sequence.reset(1);
    sequence.vy(0) = 0.25f;
    sequence.wz(0) = -0.25f;

    auto now = CmdVelExecutive::Clock::time_point{} + 1s;
    for (int step = 1; step <= 3; ++step) {
      now += 20ms;
      executive.accept(sequence, 0.05, true, now);
      executive.tick(publish, now);
      EXPECT_EQ(command.linear.x, 0.0);
      EXPECT_NEAR(command.linear.y, step < 3 ? 0.0 : 0.18, 1e-6);
      EXPECT_NEAR(command.angular.z, step < 3 ? 0.0 : -0.18, 1e-6);
    }

    executive.fail();
    now += 20ms;
    executive.tick(publish, now);
    EXPECT_EQ(command.linear.y, 0.0);
    EXPECT_EQ(command.angular.z, 0.0);
  }
  rclcpp::shutdown();
}

TEST(CmdVelExecutive, ContinuousAngularCrossingWhileMovingHasNoStepJump)
{
  CmdVelExecutive executive;
  constexpr float az_max = 2.5f;
  constexpr double dt = 0.02;
  constexpr double max_dwz = dt * az_max;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, 1.2f, -1.6f, 1.2f, -1.2f, az_max},
      {}, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}});

  geometry_msgs::msg::Twist command;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);

  models::ControlSequence sequence;
  sequence.reset(1);
  auto now = CmdVelExecutive::Clock::time_point{} + 1s;

  // Accelerate into moving regime with positive yaw rate above the startup deadzone.
  sequence.vx(0) = 0.50f;
  sequence.wz(0) = 0.25f;
  for (int step = 0; step < 25; ++step) {
    now += 20ms;
    executive.accept(sequence, 0.05, true, now);
    executive.tick(publish, now);
  }
  ASSERT_GE(command.linear.x, 0.15);
  ASSERT_NEAR(command.angular.z, 0.25, 1e-5);

  // Sweep wz repeatedly across +/-0.15 rad/s while moving.
  bool saw_sub_deadzone_wz = false;
  double prev_wz = command.angular.z;
  for (const float target_wz : {-0.25f, 0.05f, 0.25f}) {
    sequence.wz(0) = target_wz;
    for (int step = 0; step < 12; ++step) {
      now += 20ms;
      executive.accept(sequence, 0.05, true, now);
      executive.tick(publish, now);
      EXPECT_GE(command.linear.x, 0.15);
      EXPECT_LE(std::abs(command.angular.z - prev_wz), max_dwz + 1e-5);
      if (std::abs(command.angular.z) > 1e-4 && std::abs(command.angular.z) < 0.15) {
        saw_sub_deadzone_wz = true;
      }
      prev_wz = command.angular.z;
    }
  }
  EXPECT_TRUE(saw_sub_deadzone_wz);
}

TEST(CmdVelExecutive, SwitchingFromInPlaceRotationToForwardMotionSlewsSmoothly)
{
  CmdVelExecutive executive;
  constexpr float ax_max = 1.2f;
  constexpr float az_max = 2.5f;
  constexpr double dt = 0.02;
  constexpr double max_dwz = dt * az_max;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, ax_max, -1.6f, 1.2f, -1.2f, az_max},
      {}, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}});

  geometry_msgs::msg::Twist command;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);

  models::ControlSequence turn;
  turn.reset(1);
  turn.wz(0) = -1.5f;
  auto now = CmdVelExecutive::Clock::time_point{} + 1s;
  for (int step = 0; step < 30; ++step) {
    now += 20ms;
    executive.accept(turn, 0.05, false, now);
    executive.tick(publish, now);
  }
  ASSERT_EQ(command.linear.x, 0.0);
  ASSERT_NEAR(command.angular.z, -1.5, 1e-5);

  // Switch directly to a forward MPPI sequence without calling reset().
  models::ControlSequence forward;
  forward.reset(1);
  forward.vx(0) = 0.6f;
  forward.wz(0) = 0.0f;

  double prev_wz = command.angular.z;
  bool saw_sub_deadzone_wz = false;
  for (int step = 0; step < 35; ++step) {
    now += 20ms;
    executive.accept(forward, 0.05, true, now);
    executive.tick(publish, now);
    if (step == 0) {
      EXPECT_NEAR(command.angular.z, -1.45, 1e-5);
    }
    EXPECT_LE(std::abs(command.angular.z - prev_wz), max_dwz + 1e-5);
    if (std::abs(command.angular.z) > 1e-4 && std::abs(command.angular.z) < 0.15) {
      saw_sub_deadzone_wz = true;
    }
    prev_wz = command.angular.z;
  }
  EXPECT_TRUE(saw_sub_deadzone_wz);
  EXPECT_NEAR(command.linear.x, 0.6, 1e-5);
  EXPECT_NEAR(command.angular.z, 0.0, 1e-5);
}

TEST(CmdVelExecutive, MultiStepSequenceInterpolatesDirectlyByAgeWithoutExtraLag)
{
  CmdVelExecutive executive;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, 1.2f, -1.6f, 1.2f, -1.2f, 2.5f},
      {}, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}});

  geometry_msgs::msg::Twist command;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);

  auto now = CmdVelExecutive::Clock::time_point{} + 1s;
  models::ControlSequence seed;
  seed.reset(1);
  seed.vx(0) = 0.50f;
  seed.vy(0) = 0.0f;
  seed.wz(0) = 0.20f;
  for (int step = 0; step < 30; ++step) {
    now += 20ms;
    executive.accept(seed, 0.05, true, now);
    executive.tick(publish, now);
  }
  ASSERT_NEAR(command.linear.x, 0.50, 1e-5);
  ASSERT_NEAR(command.linear.y, 0.0, 1e-5);
  ASSERT_NEAR(command.angular.z, 0.20, 1e-5);

  // Multi-step sequence interpolates directly from sequence(0) at age = 0 without a 1-step shift.
  models::ControlSequence sequence;
  sequence.reset(3);
  sequence.vx = {0.505f, 0.515f, 0.525f};
  sequence.vy = {0.01f, 0.03f, 0.05f};
  sequence.wz = {0.18f, 0.14f, 0.10f};
  executive.accept(sequence, 0.05, true, now);

  // At age = 20 ms (position = 0.4), output interpolates 40% from sequence(0) to sequence(1).
  executive.tick(publish, now + 20ms);
  EXPECT_NEAR(command.linear.x, 0.505 + 0.4 * 0.01, 1e-5);
  EXPECT_NEAR(command.linear.y, 0.01 + 0.4 * 0.02, 1e-5);
  EXPECT_NEAR(command.angular.z, 0.18 - 0.4 * 0.04, 1e-5);

  // At age = 50 ms (position = 1.0), output reaches sequence(1).
  executive.tick(publish, now + 50ms);
  EXPECT_NEAR(command.linear.x, 0.515, 1e-5);
  EXPECT_NEAR(command.linear.y, 0.03, 1e-5);
  EXPECT_NEAR(command.angular.z, 0.14, 1e-5);
}

TEST(CmdVelExecutive, JerkLimitUsesClampedActualStepDtUnderTimerJitter)
{
  constexpr float jx_max = 12.0f;
  constexpr float jy_max = 10.0f;
  constexpr float jz_max = 20.0f;

  CmdVelExecutive executive;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, 1.2f, -1.6f, 1.2f, -1.2f, 2.5f},
      {}, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}, {jx_max, jy_max, jz_max}});

  geometry_msgs::msg::Twist command;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);

  auto now = CmdVelExecutive::Clock::time_point{} + 1s;
  models::ControlSequence seed;
  seed.reset(1);
  seed.vx(0) = 0.40f;
  for (int step = 0; step < 30; ++step) {
    now += 20ms;
    executive.accept(seed, 0.05, true, now);
    executive.tick(publish, now);
  }
  ASSERT_NEAR(command.linear.x, 0.40, 1e-5);

  models::ControlSequence target;
  target.reset(1);
  target.vx(0) = 1.00f;
  target.vy(0) = 0.20f;
  target.wz(0) = 0.50f;

  double prev_vx = command.linear.x;
  double prev_vy = command.linear.y;
  double prev_wz = command.angular.z;
  double prev_ax = 0.0;
  double prev_ay = 0.0;
  double prev_az = 0.0;

  const std::vector<std::chrono::milliseconds> jitter_steps{
    15ms, 25ms, 15ms, 25ms, 20ms, 15ms, 25ms, 20ms};
  for (const auto step : jitter_steps) {
    executive.accept(target, 0.05, true, now);
    now += step;
    executive.tick(publish, now);
    const double step_dt = std::chrono::duration<double>(step).count();
    const double ax = (command.linear.x - prev_vx) / step_dt;
    const double ay = (command.linear.y - prev_vy) / step_dt;
    const double az = (command.angular.z - prev_wz) / step_dt;
    EXPECT_LE(std::abs(ax - prev_ax) / step_dt, jx_max + 1e-3);
    EXPECT_LE(std::abs(ay - prev_ay) / step_dt, jy_max + 1e-3);
    EXPECT_LE(std::abs(az - prev_az) / step_dt, jz_max + 1e-3);
    prev_vx = command.linear.x;
    prev_vy = command.linear.y;
    prev_wz = command.angular.z;
    prev_ax = ax;
    prev_ay = ay;
    prev_az = az;
  }
}

TEST(CmdVelExecutive, JerkLimitSuppressesReplanBoundaryAccelerationReversals)
{
  constexpr float jx_max = 12.0f;
  constexpr float jy_max = 10.0f;
  constexpr float jz_max = 20.0f;
  constexpr double dt = 0.02;

  CmdVelExecutive executive;
  executive.updateLimits({
      {2.2f, -0.25f, 0.5f, 1.5f, 1.2f, -1.6f, 1.2f, -1.2f, 2.5f},
      {}, 2.2, 0.05, 0.05, 0.17, {0.15f, 0.15f}, {jx_max, jy_max, jz_max}});

  geometry_msgs::msg::Twist command;
  const auto publish = [&](const auto & value) {command = value;};
  executive.stop(publish);

  auto now = CmdVelExecutive::Clock::time_point{} + 1s;
  models::ControlSequence cruise;
  cruise.reset(1);
  cruise.vx(0) = 0.60f;
  for (int step = 0; step < 35; ++step) {
    now += 20ms;
    executive.accept(cruise, 0.05, true, now);
    executive.tick(publish, now);
  }
  ASSERT_NEAR(command.linear.x, 0.60, 1e-5);

  double prev_vx = command.linear.x;
  double prev_vy = command.linear.y;
  double prev_wz = command.angular.z;
  double prev_ax = 0.0;
  double prev_ay = 0.0;
  double prev_az = 0.0;
  int reversal_checks = 0;

  // Alternate replan targets every 100 ms between accelerating/left and braking/right.
  for (int replan = 0; replan < 6; ++replan) {
    models::ControlSequence seq;
    seq.reset(1);
    const bool accel_phase = (replan % 2 == 0);
    seq.vx(0) = accel_phase ? 1.0f : 0.20f;
    seq.vy(0) = accel_phase ? 0.30f : -0.30f;
    seq.wz(0) = accel_phase ? 0.50f : -0.50f;
    executive.accept(seq, 0.05, true, now);

    for (int tick = 0; tick < 5; ++tick) {
      now += 20ms;
      executive.tick(publish, now);
      const double ax = (command.linear.x - prev_vx) / dt;
      const double ay = (command.linear.y - prev_vy) / dt;
      const double az = (command.angular.z - prev_wz) / dt;
      // Jerk must stay strictly within configured limits in BOTH directions on every step.
      EXPECT_LE(std::abs(ax - prev_ax) / dt, jx_max + 1e-3);
      EXPECT_LE(std::abs(ay - prev_ay) / dt, jy_max + 1e-3);
      EXPECT_LE(std::abs(az - prev_az) / dt, jz_max + 1e-3);
      if (ax * prev_ax < 0.0 || (ax > 0.0 && prev_ax >= 0.0 && ax > prev_ax) ||
        (ax < 0.0 && prev_ax <= 0.0 && ax < prev_ax))
      {
        ++reversal_checks;
      }
      prev_vx = command.linear.x;
      prev_vy = command.linear.y;
      prev_wz = command.angular.z;
      prev_ax = ax;
      prev_ay = ay;
      prev_az = az;
    }
  }
  EXPECT_GT(reversal_checks, 0);

  // Settle onto a steady target and verify convergence with zero overshoot.
  executive.stop(publish);
  models::ControlSequence start_speed;
  start_speed.reset(1);
  start_speed.vx(0) = 0.50f;
  for (int step = 0; step < 30; ++step) {
    now += 20ms;
    executive.accept(start_speed, 0.05, true, now);
    executive.tick(publish, now);
  }
  ASSERT_NEAR(command.linear.x, 0.50, 1e-5);

  // First build positive acceleration so settling tests same-direction convergence.
  models::ControlSequence ramp_up;
  ramp_up.reset(1);
  ramp_up.vx(0) = 1.20f;
  executive.accept(ramp_up, 0.05, true, now);
  for (int tick = 0; tick < 3; ++tick) {
    now += 20ms;
    executive.tick(publish, now);
  }
  ASSERT_LT(command.linear.x, 0.80);

  models::ControlSequence settle;
  settle.reset(1);
  settle.vx(0) = 0.80f;
  settle.vy(0) = 0.0f;
  settle.wz(0) = 0.0f;
  for (int tick = 0; tick < 30; ++tick) {
    if (tick % 5 == 0) {
      executive.accept(settle, 0.05, true, now);
    }
    now += 20ms;
    executive.tick(publish, now);
    EXPECT_LE(command.linear.x, 0.80 + 1e-5);
  }
  EXPECT_NEAR(command.linear.x, 0.80, 1e-5);
  EXPECT_NEAR(command.linear.y, 0.0, 1e-5);
  EXPECT_NEAR(command.angular.z, 0.0, 1e-5);
}
}  // namespace gmppi_local_planner::adapter
