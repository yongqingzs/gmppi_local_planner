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

    for (int step = 1; step <= 3; ++step) {
      executive.accept(sequence, 0.05, true);
      executive.tick(publish);
      EXPECT_EQ(command.linear.x, 0.0);
      EXPECT_NEAR(command.linear.y, step < 3 ? 0.0 : 0.18, 1e-6);
      EXPECT_NEAR(command.angular.z, step < 3 ? 0.0 : -0.18, 1e-6);
    }

    executive.fail();
    executive.tick(publish);
    EXPECT_EQ(command.linear.y, 0.0);
    EXPECT_EQ(command.angular.z, 0.0);
  }
  rclcpp::shutdown();
}
}  // namespace gmppi_local_planner::adapter
