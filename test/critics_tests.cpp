// Copyright (c) 2022 Samsung Research America, @artofnothingness Alexey Budyakov
// Copyright (c) 2023 Open Navigation LLC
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

#include <array>
#include <chrono>
#include <cmath>
#include <initializer_list>
#include <thread>

#include "gtest/gtest.h"
#include "rclcpp/rclcpp.hpp"
#include "gmppi_local_planner/tools/utils.hpp"
#include "gmppi_local_planner/motion_models.hpp"
#include "gmppi_local_planner/critics/constraint_critic.hpp"
#include "gmppi_local_planner/critics/goal_angle_critic.hpp"
#include "gmppi_local_planner/critics/goal_critic.hpp"
#include "gmppi_local_planner/critics/mecanum_critic.hpp"
#include "gmppi_local_planner/critics/obstacles_critic.hpp"
#include "gmppi_local_planner/critics/omni_constraint_critic.hpp"
#include "gmppi_local_planner/critics/cost_critic.hpp"
#include "gmppi_local_planner/critics/terrain_25d_critic.hpp"
#include "gmppi_local_planner/omni_envelope_motion_model.hpp"
#include "gmppi_local_planner/critics/path_align_critic.hpp"
#include "gmppi_local_planner/critics/path_angle_critic.hpp"
#include "gmppi_local_planner/critics/path_follow_critic.hpp"
#include "gmppi_local_planner/critics/prefer_forward_critic.hpp"
#include "gmppi_local_planner/critics/route_progress_critic.hpp"
#include "gmppi_local_planner/critics/twirling_critic.hpp"
#include "gmppi_local_planner/critics/velocity_deadband_critic.hpp"
#include "utils_test.cpp"  // NOLINT

// Tests the various critic plugin functions

// ROS lock used from utils_test.cpp

using namespace gmppi_local_planner;  // NOLINT
using namespace gmppi_local_planner::critics;  // NOLINT
using namespace gmppi_local_planner::utils;  // NOLINT
using xt::evaluation_strategy::immediate;

class PathAngleCriticWrapper : public PathAngleCritic
{
public:
  PathAngleCriticWrapper()
  : PathAngleCritic()
  {
  }

  void setMode(int mode)
  {
    mode_ = static_cast<PathAngleMode>(mode);
  }
};

TEST(CriticTests, ConstraintsCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();

  // Initialization testing

  // Make sure initializes correctly and that defaults are reasonable
  ConstraintCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");
  EXPECT_TRUE(critic.getMaxVelConstraint() > 0.0);
  EXPECT_TRUE(critic.getMinVelConstraint() < 0.0);

  // Scoring testing

  // provide velocities in constraints, should not have any costs
  state.vx = 0.40 * xt::ones<float>({1000, 30});
  state.vy = xt::zeros<float>({1000, 30});
  state.wz = xt::ones<float>({1000, 30});
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0, 1e-6);

  // provide out of maximum velocity constraint
  auto last_batch_traj_in_full = xt::view(state.vx, -1, xt::all());
  last_batch_traj_in_full = 0.60 * xt::ones<float>({30});
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // 4.0 weight * 0.1 model_dt * 0.1 error introduced * 30 timesteps = 1.2
  EXPECT_NEAR(costs(999), 1.2, 0.01);
  costs = xt::zeros<float>({1000});

  // provide out of minimum velocity constraint
  auto first_batch_traj_in_full = xt::view(state.vx, 1, xt::all());
  first_batch_traj_in_full = -0.45 * xt::ones<float>({30});
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // 4.0 weight * 0.1 model_dt * 0.1 error introduced * 30 timesteps = 1.2
  EXPECT_NEAR(costs(1), 1.2, 0.01);
  costs = xt::zeros<float>({1000});

  // Now with ackermann, all in constraint so no costs to score
  state.vx = 0.40 * xt::ones<float>({1000, 30});
  state.wz = 1.5 * xt::ones<float>({1000, 30});
  data.motion_model = std::make_shared<AckermannMotionModel>(&param_handler, node->get_name());
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0, 1e-6);

  // Now violating the ackermann constraints
  state.wz = 2.5 * xt::ones<float>({1000, 30});
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // 4.0 weight * 0.1 model_dt * (0.2 - 0.4/2.5) * 30 timesteps = 0.48
  EXPECT_NEAR(costs(1), 0.48, 0.01);
}

TEST(CriticTests, OmniConstraintCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  state.vx = xt::zeros<float>({1000, 30});
  state.vy = xt::zeros<float>({1000, 30});
  state.wz = xt::zeros<float>({1000, 30});
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();

  // Make sure initializes correctly and that defaults are reasonable
  OmniConstraintCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Non-holonomic models have no vy to combine, so they are left to the constraint critic
  state.vx.fill(0.6f);
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0, 1e-6);
  costs = xt::zeros<float>({1000});

  // Semi-axes are vx_max = 0.5 forward, vx_min = -0.35 reverse and vy_max = 0.3 lateral
  node->set_parameter(rclcpp::Parameter("mppi.vy_max", 0.3));
  critic = OmniConstraintCritic();
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  data.motion_model = std::make_shared<OmniMotionModel>();

  // Inside the ellipse, no cost
  state.vx.fill(0.4f);
  state.vy.fill(0.0f);
  critic.score(data);
  EXPECT_LT(xt::amax(costs)(), 1e-5);
  costs = xt::zeros<float>({1000});

  // Exactly on the ellipse, no cost
  state.vx.fill(0.0f);
  state.vy.fill(0.3f);
  critic.score(data);
  EXPECT_LT(xt::amax(costs)(), 1e-5);
  costs = xt::zeros<float>({1000});

  // Corner of the per-axis box, which the ellipse excludes. Each axis is at its own limit, so the
  // constraint critic would score this as feasible.
  state.vx.fill(0.0f);
  state.vy.fill(0.0f);
  xt::view(state.vx, 999, xt::all()) = 0.5f;
  xt::view(state.vy, 999, xt::all()) = 0.3f;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // speed sqrt(0.5^2 + 0.3^2) = 0.5831 is scaled by (1 - 1/sqrt(2)), leaving 0.1708 excess
  // 4.0 weight * 0.1 model_dt * 0.1708 excess * 30 timesteps = 2.049
  EXPECT_NEAR(costs(999), 2.049, 0.01);
  costs = xt::zeros<float>({1000});

  // The reverse semi-axis is shorter than the forward one
  state.vx.fill(0.0f);
  state.vy.fill(0.0f);
  xt::view(state.vx, 1, xt::all()) = -0.7f;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // 4.0 weight * 0.1 model_dt * (0.7 - 0.35) excess * 30 timesteps = 4.2
  EXPECT_NEAR(costs(1), 4.2, 0.01);
  costs = xt::zeros<float>({1000});

  // Test with different cost power
  node->set_parameter(rclcpp::Parameter("critic.cost_power", 2));
  critic = OmniConstraintCritic();
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // 4.2^2 = 17.64
  EXPECT_NEAR(costs(1), 17.64, 0.01);
  costs = xt::zeros<float>({1000});

  // A zero semi-axis collapses the ellipse but must stay finite
  node->set_parameter(rclcpp::Parameter("critic.cost_power", 1));
  node->set_parameter(rclcpp::Parameter("mppi.vy_max", 0.0));
  critic = OmniConstraintCritic();
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  state.vx.fill(0.4f);
  state.vy.fill(0.0f);
  critic.score(data);
  EXPECT_LT(xt::amax(costs)(), 1e-5);
  costs = xt::zeros<float>({1000});

  xt::view(state.vy, 999, xt::all()) = 0.1f;
  critic.score(data);
  EXPECT_TRUE(xt::all(xt::isfinite(costs)));
  EXPECT_GT(costs(999), 0);
  costs = xt::zeros<float>({1000});
}

TEST(CriticTests, MecanumCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  state.vx = xt::zeros<float>({1000, 30});
  state.vy = xt::zeros<float>({1000, 30});
  state.wz = xt::zeros<float>({1000, 30});
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();

  // Make sure initializes correctly and that defaults are reasonable
  MecanumCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Non-holonomic models have no vy to combine, so they are left to the constraint critic
  state.vx.fill(0.6f);
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0, 1e-6);
  costs = xt::zeros<float>({1000});

  // Test with a Omni motion model
  data.motion_model = std::make_shared<OmniMotionModel>();

  // Inside the diamond, no cost
  state.vx.fill(0.4f);
  state.vy.fill(0.0f);
  critic.score(data);
  EXPECT_LT(xt::amax(costs)(), 1e-5);
  costs = xt::zeros<float>({1000});

  // Exactly on the diamond, no cost.
  state.vx.fill(0.25f);
  state.vy.fill(0.25f);
  critic.score(data);
  EXPECT_LT(xt::amax(costs)(), 1e-5);
  costs = xt::zeros<float>({1000});

  // Feasible for an omni robot, infeasible for a mecanum: each axis is at 70% of its own limit,
  // so the wheels are asked for 140% of what they can do
  state.vx.fill(0.0f);
  state.vy.fill(0.0f);
  xt::view(state.vx, 999, xt::all()) = 0.35f;
  xt::view(state.vy, 999, xt::all()) = 0.35f;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // the fastest wheel runs at 1.4 of its limit, 0.5 wheel limit * 0.4 = 0.2 m/s excess
  // 4.0 weight * 0.1 model_dt * 0.2 excess * 30 timesteps = 2.4
  EXPECT_NEAR(costs(999), 2.4, 0.01);
  costs = xt::zeros<float>({1000});

  // Corner of the per-axis box, which the diamond excludes twice over
  state.vx.fill(0.0f);
  state.vy.fill(0.0f);
  xt::view(state.vx, 999, xt::all()) = 0.5f;
  xt::view(state.vy, 999, xt::all()) = 0.5f;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // the fastest wheel runs at 2.0 of its limit, 0.5 wheel limit * 1.0 = 0.5 m/s excess
  // 4.0 weight * 0.1 model_dt * 0.5 excess * 30 timesteps = 6.0
  EXPECT_NEAR(costs(999), 6.0, 0.01);
  costs = xt::zeros<float>({1000});

  // Mecanum wheels drive both ways equally, so reverse is bounded by vx_max too
  state.vx.fill(0.0f);
  state.vy.fill(0.0f);
  xt::view(state.vx, 1, xt::all()) = -0.7f;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // 4.0 weight * 0.1 model_dt * (0.7 - 0.5) excess * 30 timesteps = 2.4
  EXPECT_NEAR(costs(1), 2.4, 0.01);
  costs = xt::zeros<float>({1000});

  // Test with different cost power
  node->set_parameter(rclcpp::Parameter("critic.cost_power", 2));
  critic = MecanumCritic();
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // 2.4^2 = 5.76
  EXPECT_NEAR(costs(1), 5.76, 0.01);
  costs = xt::zeros<float>({1000});

  // Rotation draws on the same wheels: vx alone at 80% of its limit is feasible, and becomes
  // infeasible once half the rotational budget is spent
  node->set_parameter(rclcpp::Parameter("critic.cost_power", 1));
  critic = MecanumCritic();
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  state.vx.fill(0.4f);
  state.vy.fill(0.0f);
  state.wz.fill(0.0f);
  critic.score(data);
  EXPECT_LT(xt::amax(costs)(), 1e-5);
  costs = xt::zeros<float>({1000});

  xt::view(state.wz, 999, xt::all()) = 0.85f;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  // the fastest wheel runs at 0.8 + 0.5 = 1.3 of its limit, 0.5 wheel limit * 0.3 = 0.15 m/s excess
  // 4.0 weight * 0.1 model_dt * 0.15 excess * 30 timesteps = 1.8
  EXPECT_NEAR(costs(999), 1.8, 0.01);
  costs = xt::zeros<float>({1000});

  // Rotation alone is charged too
  state.vx.fill(0.0f);
  state.wz.fill(2.0f);
  critic.score(data);
  EXPECT_GT(xt::amin(costs)(), 0);
  // the fastest wheel runs at 2.0 / 1.7 = 1.1765 of its limit, 0.5 * 0.1765 = 0.0882 m/s excess
  // 4.0 weight * 0.1 model_dt * 0.0882 excess * 30 timesteps = 1.059
  EXPECT_NEAR(costs(0), 1.059, 0.01);
  costs = xt::zeros<float>({1000});
  state.wz.fill(0.0f);

  // Roller slip lowers the limit of the axis driving through the rollers, the cost stays in wheel
  // speed scaled by the limit of the pure rolling axis, whichever of x and y that is
  node->set_parameter(rclcpp::Parameter("critic.vy_max", 0.4));
  critic = MecanumCritic();
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  state.vx.fill(0.0f);
  state.vy.fill(0.0f);
  xt::view(state.vy, 999, xt::all()) = 0.5f;
  critic.score(data);
  // the fastest wheel runs at 0.5 / 0.4 = 1.25 of its limit, 0.5 vx_max * 0.25 = 0.125 m/s excess
  // 4.0 weight * 0.1 model_dt * 0.125 excess * 30 timesteps = 1.5
  EXPECT_NEAR(costs(999), 1.5, 0.01);
  costs = xt::zeros<float>({1000});

  node->set_parameter(rclcpp::Parameter("critic.vx_max", 0.4));
  node->set_parameter(rclcpp::Parameter("critic.vy_max", 0.5));
  critic = MecanumCritic();
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  state.vx.fill(0.0f);
  state.vy.fill(0.0f);
  xt::view(state.vx, 999, xt::all()) = 0.5f;
  critic.score(data);
  // the fastest wheel runs at 0.5 / 0.4 = 1.25 of its limit, 0.5 vy_max * 0.25 = 0.125 m/s excess
  // 4.0 weight * 0.1 model_dt * 0.125 excess * 30 timesteps = 1.5
  EXPECT_NEAR(costs(999), 1.5, 0.01);
  costs = xt::zeros<float>({1000});
  node->set_parameter(rclcpp::Parameter("critic.vx_max", 0.5));

  // A zero vertex collapses the diamond but must stay finite
  node->set_parameter(rclcpp::Parameter("critic.vy_max", 0.0));
  critic = MecanumCritic();
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  state.vx.fill(0.4f);
  state.vy.fill(0.0f);
  critic.score(data);
  EXPECT_LT(xt::amax(costs)(), 1e-5);
  costs = xt::zeros<float>({1000});

  xt::view(state.vy, 999, xt::all()) = 0.1f;
  critic.score(data);
  EXPECT_TRUE(xt::all(xt::isfinite(costs)));
  EXPECT_GT(costs(999), 0);
  costs = xt::zeros<float>({1000});
}

TEST(CriticTests, ObstacleCriticMisalignedParams) {
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  auto getParam = param_handler.getParamGetter("critic");
  bool consider_footprint;
  getParam(consider_footprint, "consider_footprint", true);

  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  ObstaclesCritic critic;
  // Expect throw when settings mismatched
  EXPECT_THROW(
    critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler),
    nav2_core::ControllerException
  );
}

TEST(CriticTests, ObstacleCriticAlignedParams) {
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  auto getParam = param_handler.getParamGetter("critic");
  bool consider_footprint;
  getParam(consider_footprint, "consider_footprint", false);

  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  ObstaclesCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");
}


TEST(CriticTests, CostCriticMisAlignedParams) {
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
   auto getParam = param_handler.getParamGetter("critic");
  bool consider_footprint;
  getParam(consider_footprint, "consider_footprint", true);
  costmap_ros->on_configure(lstate);

  CostCritic critic;
  // Expect throw when settings mismatched
  EXPECT_THROW(
    critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler),
    nav2_core::ControllerException
  );
}

TEST(CriticTests, CostCriticAlignedParams) {
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
   auto getParam = param_handler.getParamGetter("critic");
  bool consider_footprint;
  getParam(consider_footprint, "consider_footprint", false);
  costmap_ros->on_configure(lstate);

  CostCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");
}

class CostCriticFootprintTest : public testing::Test
{
protected:
  void SetUp() override
  {
    node->declare_parameter("critic.consider_footprint", true);
    ASSERT_TRUE(costmap_ros->set_parameter(rclcpp::Parameter(
        "footprint", "[[0.5, 0.235], [0.5, -0.235], [-0.5, -0.235], [-0.5, 0.235]]"))
      .successful);
    ASSERT_TRUE(costmap_ros->set_parameter(rclcpp::Parameter("footprint_padding", 0.0)).successful);
    costmap_ros->declare_parameter("inflation_layer.inflation_radius", 0.45);
    ASSERT_EQ(costmap_ros->on_configure(rclcpp_lifecycle::State()),
      rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);
    costmap = costmap_ros->getCostmap();
    costmap->resizeMap(400, 400, 0.01, -2.004, -2.004);
    state.pose.pose.orientation.w = 1.0;
    goal.position.x = 1.5;
    trajectories.reset(1, 8);
    critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  }

  void setCost(double x, double y, unsigned char cost)
  {
    unsigned int mx, my;
    ASSERT_TRUE(costmap->worldToMap(x, y, mx, my));
    costmap->setCost(mx, my, cost);
  }

  std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler{node};
  CostCritic critic;
  nav2_costmap_2d::Costmap2D * costmap{nullptr};
  models::State state;
  models::Trajectories trajectories;
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1});
  float model_dt = 0.05f;
  CriticData data{state, trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
};

TEST_F(CostCriticFootprintTest, RepelsFootprintCornerWithFreeCenter)
{
  unsigned int mx, my;
  ASSERT_TRUE(costmap->worldToMap(0.0, 0.0, mx, my));
  ASSERT_EQ(costmap->getCost(mx, my), nav2_costmap_2d::FREE_SPACE);
  setCost(-0.52, -0.235, nav2_costmap_2d::LETHAL_OBSTACLE);
  setCost(-0.50, -0.235, 180);

  critic.score(data);

  EXPECT_FALSE(data.fail_flag);
  EXPECT_NEAR(costs(0), 180.0f * 3.81f / 254.0f, 1e-5f);

  setCost(-0.50, -0.235, nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_NEAR(costs(0), 253.0f * 3.81f / 254.0f, 1e-5f);

  setCost(0.0, 0.0, nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_NEAR(costs(0), 300.0f * 3.81f / 254.0f, 1e-5f);
}

TEST_F(CostCriticFootprintTest, EscapesGrazingCollisionByDeadline)
{
  setCost(-0.50, -0.235, nav2_costmap_2d::LETHAL_OBSTACLE);
  for (size_t j = 5; j < 8; ++j) {
    trajectories.x(0, j) = 0.05f;
  }

  critic.score(data);

  EXPECT_FALSE(data.fail_flag);
  EXPECT_NEAR(costs(0), 5.0f * 300.0f * 3.81f / (8.0f * 254.0f), 1e-5f);

  // A collision after the escape deadline rejects the entire trajectory.
  trajectories.x(0, 7) = 0.0f;
  critic.score(data);
  EXPECT_TRUE(data.fail_flag);
}

TEST_F(CostCriticFootprintTest, RejectsBoxedInTrajectories)
{
  for (int x = -50; x <= 50; ++x) {
    setCost(x * 0.01, -0.235, nav2_costmap_2d::LETHAL_OBSTACLE);
    setCost(x * 0.01, 0.235, nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  for (int y = -23; y <= 23; ++y) {
    setCost(-0.50, y * 0.01, nav2_costmap_2d::LETHAL_OBSTACLE);
    setCost(0.50, y * 0.01, nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  trajectories.reset(3, 8);
  xt::view(trajectories.x, 1, xt::all()) = 0.02f;
  xt::view(trajectories.x, 2, xt::all()) = -0.02f;
  costs = xt::zeros<float>({3});

  critic.score(data);

  EXPECT_TRUE(data.fail_flag);
  for (float cost : costs) {
    EXPECT_NEAR(cost, 1000000.0f * 3.81f / 254.0f / 8.0f, 0.001f);
  }
}

TEST_F(CostCriticFootprintTest, RejectsEarlyCollisionFromFreePose)
{
  setCost(-0.50, -0.235, nav2_costmap_2d::LETHAL_OBSTACLE);
  state.pose.pose.position.x = 0.05;
  for (size_t j = 1; j < 8; ++j) {
    trajectories.x(0, j) = 0.05f;
  }

  critic.score(data);

  EXPECT_TRUE(data.fail_flag);
}

namespace gmppi_local_planner::critics
{
struct Terrain25DTestAccess
{
  static bool usedFallback(const Terrain25DCritic & critic)
  {
    return critic.used_exact_fallback_;
  }

  static bool packed(const Terrain25DCritic & critic)
  {
    return !critic.obstacle_words_.empty();
  }
};
}  // namespace gmppi_local_planner::critics

class Terrain25DCriticTest : public testing::Test
{
protected:
  void SetUp() override
  {
    ASSERT_TRUE(costmap_ros->set_parameter(rclcpp::Parameter(
        "footprint", "[[0.25, 0.15], [0.25, -0.15], [-0.25, -0.15], [-0.25, 0.15]]"))
      .successful);
    ASSERT_TRUE(costmap_ros->set_parameter(rclcpp::Parameter("footprint_padding", 0.0)).successful);
    ASSERT_EQ(costmap_ros->on_configure(rclcpp_lifecycle::State()),
      rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);
    costmap = costmap_ros->getCostmap();
    costmap->resizeMap(80, 80, 0.05, -2.025, -2.025);
    state.pose.pose.position.x = -1.0;
    state.pose.pose.orientation.w = 1.0;
    goal.position.x = 1.5;
    trajectories.reset(2, 5);
    xt::view(trajectories.x, 1, xt::all()) = 1.0f;
    critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
    param_handler.start();
  }

  void setCost(double x, double y, unsigned char cost)
  {
    unsigned int mx, my;
    ASSERT_TRUE(costmap->worldToMap(x, y, mx, my));
    costmap->setCost(mx, my, cost);
  }

  void setFootprint(std::initializer_list<std::array<double, 2>> vertices)
  {
    std::vector<geometry_msgs::msg::Point> footprint;
    for (const auto & [x, y] : vertices) {
      geometry_msgs::msg::Point point;
      point.x = x;
      point.y = y;
      footprint.push_back(point);
    }
    costmap_ros->setRobotFootprint(footprint);
  }

  void setPaddedRectangle()
  {
    setFootprint({{0.55, 0.285}, {0.55, -0.285}, {-0.55, -0.285}, {-0.55, 0.285}});
  }

  void setCorridor(int free_cells)
  {
    // Choose a map origin that puts the centerline between the two middle rows.
    costmap->resizeMap(80, 80, 0.05, -2.0, -2.0);
    for (unsigned int x = 0; x < 80; ++x) {
      costmap->setCost(x, 39 - free_cells / 2, nav2_costmap_2d::LETHAL_OBSTACLE);
      costmap->setCost(x, 40 + free_cells / 2, nav2_costmap_2d::LETHAL_OBSTACLE);
    }
  }

  bool collides(float x = 0.0f, float y = 0.0f, float yaw = 0.0f)
  {
    // Match current state pose to the probed pose so unrelated SetUp() coordinates
    // do not accidentally trigger recovery-window logic.
    const auto saved_pose = state.pose;
    state.pose.pose.position.x = x;
    state.pose.pose.position.y = y;
    state.pose.pose.orientation.x = 0.0;
    state.pose.pose.orientation.y = 0.0;
    state.pose.pose.orientation.z = std::sin(yaw * 0.5f);
    state.pose.pose.orientation.w = std::cos(yaw * 0.5f);
    // Include out-of-bounds rollouts to trigger the narrow phase while probing one pose.
    trajectories.reset(21, 16);
    trajectories.x.fill(100.0f);
    xt::view(trajectories.x, 0, xt::all()) = x;
    xt::view(trajectories.y, 0, xt::all()) = y;
    xt::view(trajectories.yaws, 0, xt::all()) = yaw;
    costs.resize({21});
    costs.fill(0.0f);
    data.fail_flag = false;
    critic.score(data);
    state.pose = saved_pose;
    EXPECT_TRUE(Terrain25DTestAccess::usedFallback(critic));
    EXPECT_EQ(data.fail_flag, costs(0) == 3000000.0f);
    return data.fail_flag;
  }

  std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("terrain_critic_test");
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler{node};
  Terrain25DCritic critic;
  nav2_costmap_2d::Costmap2D * costmap{nullptr};
  models::State state;
  models::Trajectories trajectories;
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({2});
  float model_dt = 0.05f;
  CriticData data{state, trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
};

TEST_F(Terrain25DCriticTest, RejectsLethalCornerAndInscribedCenter)
{
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.soft_footprint_padding", 0.0))
    .successful);
  setCost(0.25, 0.15, nav2_costmap_2d::LETHAL_OBSTACLE);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3000000.0f);
  EXPECT_FLOAT_EQ(costs(1), 0.0f);

  setCost(1.0, 0.0, nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_TRUE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(1), 3000000.0f);
}

TEST_F(Terrain25DCriticTest, RejectsLethalCellBetweenFootprintCorners)
{
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.soft_footprint_padding", 0.0))
    .successful);
  setCost(0.25, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3000000.0f);
  EXPECT_FLOAT_EQ(costs(1), 0.0f);
}

TEST_F(Terrain25DCriticTest, WideCorridorUsesOriginalCostsAndNeverPacks)
{
  setPaddedRectangle();
  setCorridor(24);
  setCost(0.0, 0.0, 126);
  costs.fill(7.0f);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FALSE(Terrain25DTestAccess::usedFallback(critic));
  EXPECT_FALSE(Terrain25DTestAccess::packed(critic));
  const auto fast_costs = costs;
  EXPECT_GT(fast_costs(0), 7.0f);

  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.lazy_exact_fallback_ratio", -1.0))
    .successful);
  costs.fill(7.0f);
  critic.score(data);
  EXPECT_EQ(fast_costs(0), costs(0));
  EXPECT_EQ(fast_costs(1), costs(1));
  EXPECT_FALSE(Terrain25DTestAccess::packed(critic));
}

TEST_F(Terrain25DCriticTest, RescuesNarrowCorridorRolloutWithMostRolloutsFeasible)
{
  setPaddedRectangle();
  setCorridor(16);
  // A protruding cell enters the middle circle beside the corner but clears the raw body.
  setCost(0.0, 0.30, nav2_costmap_2d::LETHAL_OBSTACLE);
  trajectories.reset(10, 16);
  xt::view(trajectories.x, xt::range(2, 10), xt::all()) = 1.0f;
  xt::view(trajectories.yaws, 1, xt::all()) = static_cast<float>(M_PI / 2);
  costs.resize({10});
  costs.fill(7.0f);

  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.lazy_exact_fallback_ratio", -1.0))
    .successful);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FALSE(Terrain25DTestAccess::usedFallback(critic));
  EXPECT_FALSE(Terrain25DTestAccess::packed(critic));
  EXPECT_FLOAT_EQ(costs(0), 3000007.0f);
  EXPECT_FLOAT_EQ(costs(1), 3000007.0f);
  for (size_t i = 2; i < 10; ++i) {
    EXPECT_LT(costs(i), 3000007.0f);
  }
  const auto broad_costs = costs;

  for (const double ratio : {0.05, 0.0}) {
    SCOPED_TRACE(ratio);
    ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.lazy_exact_fallback_ratio", ratio))
      .successful);
    costs.fill(7.0f);
    critic.score(data);
    EXPECT_TRUE(Terrain25DTestAccess::usedFallback(critic));
    EXPECT_TRUE(Terrain25DTestAccess::packed(critic));
    EXPECT_FALSE(data.fail_flag);
    EXPECT_LT(costs(0), 3000007.0f);
    EXPECT_FLOAT_EQ(costs(1), 3000007.0f);
    for (size_t i = 2; i < 10; ++i) {
      EXPECT_FLOAT_EQ(costs(i), broad_costs(i));
    }
  }

  trajectories.x.fill(1.0f);
  trajectories.yaws.fill(0.0f);
  costs.fill(7.0f);
  critic.score(data);
  EXPECT_FALSE(Terrain25DTestAccess::usedFallback(critic));
}

TEST_F(Terrain25DCriticTest, SoftBandPenaltyIncreasesContinuouslyTowardRawBody)
{
  setPaddedRectangle();
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.clearance_weight", 0.0)).successful);
  // The obstacle cell's near face is at y = 0.270. The raw edge is at y + 0.235.
  costmap->resizeMap(80, 80, 0.05, -2.025, -2.03);
  setCost(0.0, 0.295, nav2_costmap_2d::LETHAL_OBSTACLE);
  float previous = 0.0f;
  for (const float y : {-0.01f, 0.0f, 0.01f, 0.02f, 0.03f}) {
    EXPECT_FALSE(collides(0.0f, y));
    const float expected = 18.0f * (1.0f - (0.035f - y) / 0.05f);
    EXPECT_NEAR(costs(0), expected, 1e-4f);
    EXPECT_GT(costs(0), previous);
    previous = costs(0);
  }
  EXPECT_TRUE(collides(0.0f, 0.036f));
}

TEST_F(Terrain25DCriticTest, ZeroRatioRescuesWhenAllBroadPhaseRolloutsCollide)
{
  setPaddedRectangle();
  setCost(0.0, 0.30, nav2_costmap_2d::LETHAL_OBSTACLE);
  trajectories.reset(1, 16);
  costs.resize({1});
  costs.fill(0.0f);
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.lazy_exact_fallback_ratio", -1.0))
    .successful);
  critic.score(data);
  EXPECT_TRUE(data.fail_flag);
  EXPECT_FALSE(Terrain25DTestAccess::packed(critic));

  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.lazy_exact_fallback_ratio", 0.0))
    .successful);
  costs.fill(0.0f);
  data.fail_flag = false;
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_TRUE(Terrain25DTestAccess::usedFallback(critic));
  EXPECT_LT(costs(0), 3000000.0f);
}

TEST_F(Terrain25DCriticTest, ClearsCellsStrictlyOutsidePaddedRectangle)
{
  setPaddedRectangle();
  // Use an origin that centers the first cell at y = 0.315, so its lower
  // face at 0.290 leaves a 5 mm gap from the rectangle.
  costmap->resizeMap(80, 80, 0.05, -2.025, -2.010);
  const std::array<std::array<double, 2>, 4> outside{{
    {0.0, 0.315}, {0.0, -0.335}, {0.60, 0.0}, {-0.60, 0.0}
  }};
  for (const auto & [x, y] : outside) {
    SCOPED_TRACE(testing::Message() << x << ", " << y);
    setCost(x, y, nav2_costmap_2d::LETHAL_OBSTACLE);
    EXPECT_FALSE(collides());
    setCost(x, y, nav2_costmap_2d::FREE_SPACE);
  }
}

TEST_F(Terrain25DCriticTest, DetectsRawBodyAtCornersEdgesSeamsAndCenter)
{
  setPaddedRectangle();
  const std::array<std::array<double, 2>, 13> inside{{
    {0.50, 0.235}, {0.50, -0.235}, {-0.50, 0.235}, {-0.50, -0.235},
    {0.50, 0.0}, {-0.50, 0.0}, {0.0, 0.235}, {0.0, -0.235},
    {0.183, 0.235}, {0.183, -0.235}, {-0.183, 0.235}, {-0.183, -0.235}, {0.0, 0.0}
  }};
  // Put the robot off the cell center to exercise sub-cell translation.
  constexpr float px = 0.018f, py = -0.021f;
  for (const double degrees : {0.0, 2.49, 30.0, 45.0, 90.0, 175.0, -177.49}) {
    const float yaw = degrees * M_PI / 180.0;
    for (const auto & [x, y] : inside) {
      SCOPED_TRACE(testing::Message() << degrees << " deg, " << x << ", " << y);
      const double rx = px + std::cos(yaw) * x - std::sin(yaw) * y;
      const double ry = py + std::sin(yaw) * x + std::cos(yaw) * y;
      setCost(rx, ry, nav2_costmap_2d::LETHAL_OBSTACLE);
      EXPECT_TRUE(collides(px, py, yaw));
      setCost(rx, ry, nav2_costmap_2d::FREE_SPACE);
    }

    // Even the nearest point of this cell stays outside the rotated long edge.
    const double rx = px - std::sin(yaw) * 0.36;
    const double ry = py + std::cos(yaw) * 0.36;
    setCost(rx, ry, nav2_costmap_2d::LETHAL_OBSTACLE);
    EXPECT_FALSE(collides(px, py, yaw)) << degrees << " deg";
    setCost(rx, ry, nav2_costmap_2d::FREE_SPACE);
  }
}

TEST_F(Terrain25DCriticTest, KeepsConcaveNotchAndOffCenterOriginClear)
{
  // The footprint lies entirely to one side of the robot origin.
  setFootprint({{0.10, -0.30}, {0.65, -0.30}, {0.65, -0.10}, {0.30, -0.10},
      {0.30, 0.10}, {0.65, 0.10}, {0.65, 0.30}, {0.10, 0.30}});
  constexpr float yaw = M_PI / 2.0;
  setCost(0.0, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
  setCost(0.0, 0.50, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_FALSE(collides(0.0f, 0.0f, yaw));
  setCost(-0.22, 0.50, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_TRUE(collides(0.0f, 0.0f, yaw));
}

TEST_F(Terrain25DCriticTest, ChecksMultipleWordsAfterResolutionChange)
{
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.soft_footprint_padding", 0.0))
    .successful);
  setPaddedRectangle();
  costmap->resizeMap(240, 240, 0.05, -1.205, -1.205);
  EXPECT_FALSE(collides());
  costmap->resizeMap(240, 240, 0.01, -1.205, -1.205);
  ++data.iteration;
  setCost(0.54, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_TRUE(collides());

  data.iteration = 0;
  setCost(0.54, 0.0, nav2_costmap_2d::FREE_SPACE);
  setCost(-0.54, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_TRUE(collides());
  setCost(-0.54, 0.0, nav2_costmap_2d::FREE_SPACE);
  setCost(0.56, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_FALSE(collides());
}

TEST_F(Terrain25DCriticTest, AppliesUnknownPolicyAtMapBordersAndInsidePartialWord)
{
  setPaddedRectangle();
  costmap->resizeMap(70, 80, 0.05, -2.0, -2.0);
  EXPECT_TRUE(collides(-1.8f, 0.0f));
  EXPECT_TRUE(collides(1.3f, 0.0f));
  EXPECT_FALSE(Terrain25DTestAccess::packed(critic));

  costmap->setDefaultValue(nav2_costmap_2d::NO_INFORMATION);
  ++data.iteration;
  EXPECT_FALSE(collides(-1.8f, 0.0f));
  EXPECT_FALSE(collides(1.3f, 0.0f));

  data.iteration = 0;
  costmap->setCost(69, 40, nav2_costmap_2d::NO_INFORMATION);
  EXPECT_FALSE(collides(1.3f, 0.0f));
  costmap->setCost(69, 40, nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_TRUE(collides(1.3f, 0.0f));

  costmap->setDefaultValue(nav2_costmap_2d::FREE_SPACE);
  setCost(0.0, 0.0, nav2_costmap_2d::NO_INFORMATION);
  EXPECT_TRUE(collides());
}

TEST_F(Terrain25DCriticTest, ChecksHardCollisionsBetweenSoftSamples)
{
  setCost(0.0, 0.10, nav2_costmap_2d::LETHAL_OBSTACLE);
  trajectories.x.fill(1.0f);
  trajectories.x(0, 1) = 0.0f;
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3000000.0f);
  EXPECT_FLOAT_EQ(costs(1), 0.0f);
}

TEST_F(Terrain25DCriticTest, ChecksRotatedAsymmetricFootprintAtMapBoundary)
{
  std::vector<geometry_msgs::msg::Point> footprint(4);
  footprint[0].x = footprint[1].x = 0.85;
  footprint[2].x = footprint[3].x = -0.1;
  footprint[0].y = footprint[3].y = 0.12;
  footprint[1].y = footprint[2].y = -0.12;
  costmap_ros->setRobotFootprint(footprint);
  xt::view(trajectories.yaws, 0, xt::all()) = 1.5707963f;
  xt::view(trajectories.y, 0, xt::all()) = 1.3f;
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3000000.0f);
  EXPECT_FLOAT_EQ(costs(1), 0.0f);
}

TEST_F(Terrain25DCriticTest, ChecksCornerBeyondCenterDistanceThreshold)
{
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.soft_footprint_padding", 0.0))
    .successful);
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.clearance_weight", 0.0)).successful);
  // The grid distance to this cell exceeds the radius, but the footprint corner touches it.
  setCost(0.25, 0.15, nav2_costmap_2d::LETHAL_OBSTACLE);
  trajectories.reset(256, 5);
  costs.resize({256});
  costs.fill(0.0f);
  xt::view(trajectories.x, 255, xt::all()) = 1.0f;
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3000000.0f);
  EXPECT_FLOAT_EQ(costs(255), 0.0f);

  ++data.iteration;
  trajectories.x.fill(0.0f);
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_TRUE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(255), 3000000.0f);

  data.iteration = 0;
  data.fail_flag = false;
  setCost(0.25, 0.15, nav2_costmap_2d::FREE_SPACE);
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 0.0f);
  EXPECT_FLOAT_EQ(costs(255), 0.0f);
}

TEST_F(Terrain25DCriticTest, AllowsRecoveryUntilEscapeWindowExpires)
{
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.soft_footprint_padding", 0.0))
    .successful);
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.clearance_weight", 0.0)).successful);
  setCost(-1.25, 0.15, nav2_costmap_2d::LETHAL_OBSTACLE);
  trajectories.reset(2, 16);
  trajectories.x.fill(-1.0f);
  // Clear the rear corner at 0.45 s for the first rollout and 0.70 s for the second.
  xt::view(trajectories.x, 0, xt::range(9, 16)) = -0.9f;
  xt::view(trajectories.x, 1, xt::range(14, 16)) = -0.9f;

  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3.0f * 250.0f * 9.0f / 16.0f);
  EXPECT_FLOAT_EQ(costs(1), 3000000.0f);

  xt::view(trajectories.x, 0, xt::range(9, 14)) = -1.0f;
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_TRUE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3000000.0f);
}

TEST_F(Terrain25DCriticTest, AdaptsEscapeWindowToFootprintAndProfileSpeed)
{
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.soft_footprint_padding", 0.0))
    .successful);
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.clearance_weight", 0.0)).successful);
  setPaddedRectangle();  // length = 1.10 m ([-0.55, 0.55])
  setCost(-1.55, 0.15, nav2_costmap_2d::LETHAL_OBSTACLE);
  trajectories.reset(2, 40);
  trajectories.x.fill(-1.0f);
  trajectories.y.fill(0.0f);
  trajectories.yaws.fill(0.0f);
  costs.resize({2});

  // Normal profile (vx_max = 2.2 m/s): clamp(1.10 / 2.2, 0.60, 1.40) = 0.60 s.
  auto normal_profile = std::make_shared<models::MotionProfile>();
  normal_profile->name = "normal";
  normal_profile->constraints.vx_max = 2.2f;
  data.motion_profile = normal_profile;
  xt::view(trajectories.x, 0, xt::range(11, 40)) = -0.9f;  // clears at 0.55 s
  xt::view(trajectories.x, 1, xt::range(14, 40)) = -0.9f;  // clears at 0.70 s
  costs.fill(0.0f);
  data.fail_flag = false;
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3.0f * 250.0f * 11.0f / 40.0f);
  EXPECT_FLOAT_EQ(costs(1), 3000000.0f);

  // Stair / low-speed profile (vx_max = 1.0 m/s): clamp(1.10 / 1.0, 0.60, 1.40) = 1.10 s.
  auto stair_profile = std::make_shared<models::MotionProfile>();
  stair_profile->name = "stair";
  stair_profile->constraints.vx_max = 1.0f;
  data.motion_profile = stair_profile;
  trajectories.x.fill(-1.0f);
  xt::view(trajectories.x, 0, xt::range(17, 40)) = -0.9f;  // clears at 0.85 s
  xt::view(trajectories.x, 1, xt::range(23, 40)) = -0.9f;  // clears at 1.15 s
  costs.fill(0.0f);
  data.fail_flag = false;
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3.0f * 250.0f * 17.0f / 40.0f);
  EXPECT_FLOAT_EQ(costs(1), 3000000.0f);

  // Very low speed profile (vx_max = 0.3 m/s): clamped at upper bound 1.40 s.
  auto slow_profile = std::make_shared<models::MotionProfile>();
  slow_profile->name = "slow";
  slow_profile->constraints.vx_max = 0.3f;
  data.motion_profile = slow_profile;
  trajectories.x.fill(-1.0f);
  xt::view(trajectories.x, 0, xt::range(27, 40)) = -0.9f;  // clears at 1.35 s
  xt::view(trajectories.x, 1, xt::range(29, 40)) = -0.9f;  // clears at 1.45 s
  costs.fill(0.0f);
  data.fail_flag = false;
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3.0f * 250.0f * 27.0f / 40.0f);
  EXPECT_FLOAT_EQ(costs(1), 3000000.0f);

  // Non-recovering pose is unaffected even under low-speed profile.
  setCost(-1.55, 0.15, nav2_costmap_2d::FREE_SPACE);
  setCost(0.0, 0.0, nav2_costmap_2d::LETHAL_OBSTACLE);
  data.motion_profile = stair_profile;
  trajectories.x.fill(-1.0f);
  xt::view(trajectories.x, 0, xt::range(10, 40)) = 0.0f;  // hits at 0.50 s
  xt::view(trajectories.x, 1, xt::all()) = -1.0f;
  costs.fill(0.0f);
  data.fail_flag = false;
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3000000.0f);
  EXPECT_FLOAT_EQ(costs(1), 0.0f);
}

TEST_F(Terrain25DCriticTest, NormalizesSoftTerrainOverSampledHorizon)
{
  setCost(0.25, 0.15, 126);
  setCost(1.0, 0.0, 252);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 6.0f);
  EXPECT_FLOAT_EQ(costs(1), 12.0f);

  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.consider_footprint", false))
    .successful);
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 0.0f);
  EXPECT_FLOAT_EQ(costs(1), 12.0f);
}

TEST_F(Terrain25DCriticTest, IncreasesConfiguredClearanceWithForwardSpeedUpToCap)
{
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.consider_footprint", false))
    .successful);
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.clearance_margin", 0.28))
    .successful);
  setCost(0.0, 0.40, nav2_costmap_2d::LETHAL_OBSTACLE);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 0.0f);

  state.speed.linear.x = 1.0;
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_NEAR(costs(0), 18.0f * std::pow(1.0f - 0.40f / 0.46f, 2), 1e-5f);

  state.speed.linear.x = 2.0;
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_NEAR(costs(0), 18.0f * std::pow(1.0f - 0.40f / 0.56f, 2), 1e-5f);
  EXPECT_FLOAT_EQ(costs(1), 0.0f);
}

TEST_F(Terrain25DCriticTest, ScalesClearanceWeightWithPlanarSpeed)
{
  ASSERT_TRUE(node->set_parameter(rclcpp::Parameter("critic.consider_footprint", false))
    .successful);
  setCost(0.0, 0.20, nav2_costmap_2d::LETHAL_OBSTACLE);
  const float full_clearance_cost = 18.0f * std::pow(1.0f - 0.20f / 0.45f, 2);
  // Lateral motion changes the weight while keeping the forward-speed margin fixed.
  for (const double speed : {0.0, 0.5, 1.0, 2.0}) {
    SCOPED_TRACE(speed);
    state.speed.linear.y = speed;
    costs.fill(0.0f);
    critic.score(data);
    EXPECT_FALSE(data.fail_flag);
    EXPECT_NEAR(costs(0), full_clearance_cost * (0.2 + 0.8 * std::min(speed, 1.0)), 1e-5f);
    EXPECT_FLOAT_EQ(costs(1), 0.0f);
  }
}

TEST_F(Terrain25DCriticTest, ReducesClearanceInStairModeWithoutRelaxingHardCollisions)
{
  auto normal_profile = std::make_shared<models::MotionProfile>();
  normal_profile->name = "normal";
  normal_profile->clearance_scale = 1.0f;
  data.motion_profile = normal_profile;
  for (int x = -5; x <= 5; ++x) {
    setCost(x * 0.05, -0.30, nav2_costmap_2d::LETHAL_OBSTACLE);
    setCost(x * 0.05, 0.30, nav2_costmap_2d::LETHAL_OBSTACLE);
  }
  // An inscribed cell outside the footprint still contributes soft clearance.
  setCost(1.0, 0.20, nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_NEAR(costs(0), 0.2f * 8.0f, 1e-5f);
  EXPECT_NEAR(costs(1), 0.2f * 18.0f * std::pow(1.0f - 0.05f / 0.45f, 2), 1e-5f);

  auto stair_profile = std::make_shared<models::MotionProfile>();
  stair_profile->name = "stair";
  stair_profile->clearance_scale = 0.25f;
  data.motion_profile = stair_profile;
  state.speed.linear.x = 2.0;
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 0.0f);

  auto cautious_profile = std::make_shared<models::MotionProfile>();
  cautious_profile->name = "cautious";
  cautious_profile->clearance_scale = 1.5f;
  data.motion_profile = cautious_profile;
  state.speed.linear.x = 0.0;
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  const float expected_cautious = 0.2f * 18.0f * std::pow(1.0f - 0.05f / (0.45f * 1.5f), 2);
  EXPECT_NEAR(costs(1), expected_cautious, 1e-5f);

  data.motion_profile = stair_profile;
  state.speed.linear.x = 2.0;
  costs.fill(0.0f);
  setCost(0.20, 0.10, nav2_costmap_2d::LETHAL_OBSTACLE);
  critic.score(data);
  EXPECT_FALSE(data.fail_flag);
  EXPECT_FLOAT_EQ(costs(0), 3000000.0f);
}

TEST(CriticTests, GoalAngleCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  generated_trajectories.reset(1000, 30);
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();

  // Initialization testing

  // Make sure initializes correctly
  GoalAngleCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing

  // provide state poses and path too far from `threshold_to_consider` to consider
  state.pose.pose.position.x = 1.0;
  path.reset(10);
  path.x(9) = 10.0;
  path.y(9) = 0.0;
  path.yaws(9) = 3.14;
  goal.position.x = 10.0;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0, 1e-6);

  // Lets move it even closer, just to be sure it still doesn't trigger
  state.pose.pose.position.x = 9.2;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0, 1e-6);

  // provide state pose and path below `threshold_to_consider` to consider
  state.pose.pose.position.x = 9.7;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  EXPECT_NEAR(costs(0), 9.42, 0.02);  // (3.14 - 0.0) * 3.0 weight
}

TEST(CriticTests, GoalAngleSymmetricCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  generated_trajectories.reset(1000, 30);
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();

  // Initialization testing

  // Make sure initializes correctly
  auto getParam = param_handler.getParamGetter("critic");
  bool symmetric_yaw_tolerance = true;
  getParam(symmetric_yaw_tolerance, "symmetric_yaw_tolerance", true);
  GoalAngleCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing

  // provide state poses and path too far from `threshold_to_consider` to consider
  state.pose.pose.position.x = 9.7;
  path.reset(10);
  path.x(9) = 10.0;
  path.y(9) = 0.0;
  path.yaws(9) = 3.14;
  goal.position.x = 10.0;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0);
  EXPECT_NEAR(costs(0), 0, 0.02);  // Should be zero cost due to symmetry

  path.yaws(9) = 0.0;
  critic.score(data);
  EXPECT_NEAR(costs(0), 0, 0.02);  // (0.0 - 0.0) * 3.0 weight
}

TEST(CriticTests, GoalCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  generated_trajectories.reset(1000, 30);
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();

  // Initialization testing

  // Make sure initializes correctly
  GoalCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing with all trajectories set to 0

  // provide state poses and path far, should not trigger
  state.pose.pose.position.x = 1.0;
  path.reset(10);
  path.x(9) = 10.0;
  path.y(9) = 0.0;
  goal.position.x = 10.0;
  critic.score(data);
  EXPECT_NEAR(costs(2), 0.0, 1e-6);  // (0 * 5.0 weight
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);  // Should all be 0 * 1000
  costs = xt::zeros<float>({1000});

  // provide state pose and path close
  path.x(9) = 0.5;
  path.y(9) = 0.0;
  goal.position.x = 0.5;
  critic.score(data);
  EXPECT_NEAR(costs(2), 2.5, 1e-6);  // (sqrt(10.0 * 10.0) * 5.0 weight
  EXPECT_NEAR(xt::sum(costs, immediate)(), 2500.0, 1e-6);  // should be 2.5 * 1000
}

TEST(CriticTests, PathAngleCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  state.reset(1000, 30);
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  generated_trajectories.reset(1000, 30);
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();
  TestGoalChecker goal_checker;  // from utils_tests tolerance of 0.25 positionally

  // Initialization testing

  // Make sure initializes correctly
  PathAngleCriticWrapper critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing

  // provide state poses and path close, within pose tolerance so won't do anything
  state.pose.pose.position.x = 0.0;
  state.pose.pose.position.y = 0.0;
  path.reset(10);
  path.x(9) = 0.15;
  goal.position.x = 0.15;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path close but outside of tol. with less than PI/2 angular diff.
  path.x(9) = 0.95;
  goal.position.x = 0.95;
  data.furthest_reached_path_point = 2;  // So it grabs the 2 + offset_from_furthest_ = 6th point
  path.x(6) = 1.0;  // angle between path point and pose = 0 < max_angle_to_furthest_
  path.y(6) = 0.0;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path close but outside of tol. with more than PI/2 angular diff.
  path.x(6) = -1.0;  // angle between path point and pose > max_angle_to_furthest_
  path.y(6) = 4.0;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0.0);
  EXPECT_NEAR(costs(0), 3.9947, 1e-2);  // atan2(4,-1) [1.81] * 2.2 weight

  // Set mode to no directional preferences + reset costs
  critic.setMode(1);
  costs = xt::zeros<float>({1000});

  // provide state pose and path close but outside of tol. with more than PI/2 angular diff.
  path.x(6) = 1.0;  // angle between path point and pose < max_angle_to_furthest_
  path.y(6) = 0.0;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path close but outside of tol. with more than PI/2 angular diff.
  path.x(6) = -1.0;  // angle between path pt and pose < max_angle_to_furthest_ IF non-directional
  path.y(6) = 0.0;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path close but outside of tol. with more than PI/2 angular diff.
  path.x(6) = -1.0;  // angle between path point and pose < max_angle_to_furthest_
  path.y(6) = 4.0;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0.0);
  // should use reverse orientation as the closer angle in no dir preference mode
  EXPECT_NEAR(costs(0), 2.9167, 1e-2);

  // Set mode to consider path directionality + reset costs
  critic.setMode(2);
  costs = xt::zeros<float>({1000});

  // provide state pose and path close but outside of tol. with more than PI/2 angular diff.
  path.x(6) = 1.0;  // angle between path point and pose < max_angle_to_furthest_
  path.y(6) = 0.0;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path close but outside of tol. with more than PI/2 angular diff.
  path.x(6) = -1.0;  // angle between path pt and pose < max_angle_to_furthest_ IF non-directional
  path.y(6) = 0.0;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path close but outside of tol. with more than PI/2 angular diff.
  path.x(6) = -1.0;  // angle between path point and pose < max_angle_to_furthest_
  path.y(6) = 4.0;
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0.0);
  // should use reverse orientation as the closer angle in no dir preference mode
  EXPECT_NEAR(costs(0), 2.9167, 1e-2);

  PathAngleMode mode;
  mode = PathAngleMode::FORWARD_PREFERENCE;
  EXPECT_EQ(modeToStr(mode), std::string("Forward Preference"));
  mode = PathAngleMode::CONSIDER_FEASIBLE_PATH_ORIENTATIONS;
  EXPECT_EQ(modeToStr(mode), std::string("Consider Feasible Path Orientations"));
  mode = PathAngleMode::NO_DIRECTIONAL_PREFERENCE;
  EXPECT_EQ(modeToStr(mode), std::string("No Directional Preference"));
  mode = static_cast<PathAngleMode>(4);
  EXPECT_EQ(modeToStr(mode), std::string("Invalid mode!"));
}

TEST(CriticTests, PreferForwardCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  state.reset(1000, 30);
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  generated_trajectories.reset(1000, 30);
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();
  TestGoalChecker goal_checker;  // from utils_tests tolerance of 0.25 positionally

  // Initialization testing

  // Make sure initializes correctly
  PreferForwardCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing

  // provide state poses and path far away, not within positional tolerances
  state.pose.pose.position.x = 1.0;
  path.reset(10);
  path.x(9) = 10.0;
  goal.position.x = 10.0;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0f, 1e-6f);

  // provide state pose and path close to trigger behavior but with all forward motion
  path.x(9) = 0.15;
  goal.position.x = 0.15;
  state.vx = xt::ones<float>({1000, 30});
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0f, 1e-6f);

  // provide state pose and path close to trigger behavior but with all reverse motion
  state.vx = -1.0 * xt::ones<float>({1000, 30});
  critic.score(data);
  EXPECT_GT(xt::sum(costs, immediate)(), 0.0f);
  EXPECT_NEAR(costs(0), 15.0f, 1e-3f);  // 1.0 * 0.1 model_dt * 5.0 weight * 30 length
}

TEST(CriticTests, TwirlingCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  state.reset(1000, 30);
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  generated_trajectories.reset(1000, 30);
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();
  TestGoalChecker goal_checker;  // from utils_tests tolerance of 0.25 positionally
  data.goal_checker = &goal_checker;

  // Initialization testing

  // Make sure initializes correctly
  TwirlingCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing

  // provide state poses and path far away, not within positional tolerances
  state.pose.pose.position.x = 1.0;
  path.reset(10);
  path.x(9) = 10.0;
  goal.position.x = 10.0;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path close to trigger behavior but with no angular variation
  path.x(9) = 0.15;
  goal.position.x = 0.15;
  state.wz = xt::zeros<float>({1000, 30});
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // Provide nearby with some motion
  auto traj_view = xt::view(state.wz, 0, xt::all());
  traj_view = 10.0;
  critic.score(data);
  EXPECT_NEAR(costs(0), 100.0, 1e-6);  // (mean(10.0) * 10.0 weight
  costs = xt::zeros<float>({1000});

  // Now try again with some wiggling noise
  traj_view = xt::random::randn<float>({30}, 0.0, 0.5);
  critic.score(data);
  EXPECT_NEAR(costs(0), 3.3, 4e-1);  // (mean of noise with mu=0, sigma=0.5 * 10.0 weight
}

TEST(CriticTests, PathFollowCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  state.reset(1000, 30);
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  generated_trajectories.reset(1000, 30);
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();
  TestGoalChecker goal_checker;  // from utils_tests tolerance of 0.25 positionally
  data.goal_checker = &goal_checker;

  // Initialization testing

  // Make sure initializes correctly
  PathFollowCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing

  // provide state poses and goal close within positional tolerances
  state.pose.pose.position.x = 2.0;
  path.reset(6);
  path.x(5) = 1.8;
  goal.position.x = 1.8;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path far enough to enable
  // pose differential is (0, 0) and (0.15, 0)
  path.x(5) = 0.15;
  goal.position.x = 0.15;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 750.0, 1e-2);  // 0.15 * 5 weight * 1000
}

TEST(CriticTests, PathFollowCriticArcLengthLookahead)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  node->declare_parameter("critic.lookahead_distance", 1.25);
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  PathFollowCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);

  models::State state;
  models::Trajectories trajectories;
  trajectories.reset(1, 2);
  models::Path path;
  path.reset(6);
  path.x = {0.25f, 1.25f, 1.25f, 1.75f, 2.5f, 3.5f};
  path.y = {0.25f, 0.25f, 1.0f, 1.0f, 1.0f, 1.0f};
  geometry_msgs::msg::Pose goal;
  goal.position.x = path.x(5);
  goal.position.y = path.y(5);
  trajectories.x(0, 1) = 1.25f;
  trajectories.y(0, 1) = 1.0f;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1});
  float model_dt = 0.1f;
  CriticData data =
  {state, trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.furthest_reached_path_point = 1;

  // The 0.75 m and 0.50 m segments reach the target exactly around the corner.
  critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 2.5f);

  auto * costmap = costmap_ros->getCostmap();
  unsigned int mx, my;
  ASSERT_TRUE(costmap->worldToMap(path.x(3), path.y(3), mx, my));
  costmap->setCost(mx, my, nav2_costmap_2d::LETHAL_OBSTACLE);
  data.path_pts_valid.reset();
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 6.25f);

  ASSERT_TRUE(costmap->worldToMap(path.x(4), path.y(4), mx, my));
  costmap->setCost(mx, my, nav2_costmap_2d::LETHAL_OBSTACLE);
  data.path_pts_valid.reset();
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 11.25f);

  // Only 1.0 m remains from the new furthest point.
  data.furthest_reached_path_point = 4;
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 11.25f);
}

class RouteProgressCriticTest : public testing::Test
{
protected:
  void SetUp() override
  {
    node->declare_parameter("FollowPath.vx_max", 2.0);
    critic.on_configure(node, "FollowPath", "FollowPath.RouteProgressCritic", costmap_ros,
      &param_handler);
    state.reset(2, 5);
    trajectories.reset(2, 5);
    path.reset(4);
    path.x = {0.0f, 3.0f, 6.0f, 9.0f};
    goal.position.x = 9.0;
    goal.orientation.w = 1.0;
  }

  std::shared_ptr<rclcpp_lifecycle::LifecycleNode> node =
    std::make_shared<rclcpp_lifecycle::LifecycleNode>("route_progress_critic_test");
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros =
    std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler{node};
  RouteProgressCritic critic;
  models::State state;
  models::Trajectories trajectories;
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({2});
  float model_dt = 0.05f;
  CriticData data{state, trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::vector<bool>{true, true, true}, std::nullopt};
};

TEST_F(RouteProgressCriticTest, PrefersFasterForwardProgress)
{
  xt::view(trajectories.x, 0, xt::all()) = xt::linspace<float>(0.0f, 3.0f, 5);
  xt::view(trajectories.x, 1, xt::all()) = xt::linspace<float>(0.0f, 1.0f, 5);
  xt::view(state.vx, 0, xt::all()) = 1.5f;
  xt::view(state.vx, 1, xt::all()) = 0.5f;

  critic.score(data);

  EXPECT_LT(costs(0), costs(1));
  EXPECT_NEAR(costs(1) - costs(0), 10.0f * 2.5f / 5.5f, 1e-5f);
}

TEST_F(RouteProgressCriticTest, DerivesNonpositiveLookaheadFromParentHorizon)
{
  node->declare_parameter("AutoRoute.vx_max", 2.5);
  node->declare_parameter("AutoRoute.time_steps", 10);
  node->declare_parameter("AutoRoute.model_dt", 0.1);
  node->declare_parameter("AutoRoute.RouteProgressCritic.lookahead_distance", -1.0);
  RouteProgressCritic auto_critic;
  auto_critic.on_configure(
    node, "AutoRoute", "AutoRoute.RouteProgressCritic", costmap_ros, &param_handler);
  data.furthest_reached_path_point = 0;
  trajectories.x.fill(1.0f);

  // Twice the 2.5 m lookahead reaches the waypoint at 6 m.
  auto_critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 30.0f);

  param_handler.start();
  ASSERT_TRUE(node->set_parameter(
    rclcpp::Parameter("AutoRoute.RouteProgressCritic.lookahead_distance", 0.0)).successful);
  costs.fill(0.0f);
  auto_critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 30.0f);
}

TEST_F(RouteProgressCriticTest, PrefersStayingOnPathBetweenWaypoints)
{
  data.furthest_reached_path_point = 0;
  trajectories.x = {{0.5f, 1.0f, 1.5f, 2.0f, 2.5f}, {0.5f, 1.0f, 1.5f, 2.0f, 2.5f}};
  trajectories.y(1, 0) = 1.0f;

  critic.score(data);

  EXPECT_LT(costs(0), costs(1));
  EXPECT_NEAR(costs(1) - costs(0), 10.0f * 0.35f / 2.0f, 1e-5f);
}

TEST_F(RouteProgressCriticTest, PrefersFollowingUTurnOverFacingReturnLegAcrossWall)
{
  param_handler.start();
  ASSERT_TRUE(node->set_parameter(
    rclcpp::Parameter("FollowPath.RouteProgressCritic.route_heading_weight", 0.5)).successful);
  path.x = {0.0f, 1.8f, 1.8f, -2.4f};
  path.y = {0.0f, 0.0f, 0.65f, 0.65f};
  goal.position.x = -2.4;
  goal.position.y = 0.65;
  state.reset(2, 50);
  trajectories.reset(2, 50);
  for (size_t j = 0; j < 50; ++j) {
    const float arc = 0.055f * j;
    trajectories.x(0, j) = std::min(arc, 1.8f) - std::max(arc - 2.45f, 0.0f);
    trajectories.y(0, j) = std::clamp(arc - 1.8f, 0.0f, 0.65f);
    trajectories.x(1, j) = 1.05f;
    trajectories.y(1, j) = 0.40f;
    trajectories.yaws(1, j) = M_PIF_2;
  }
  trajectories.yaws(0, 49) = M_PIF;

  critic.score(data);

  ASSERT_TRUE(data.furthest_reached_path_point.has_value());
  EXPECT_EQ(*data.furthest_reached_path_point, 0u);
  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressCriticTest, PenalizesProcrastinatedRouteTurn)
{
  param_handler.start();
  ASSERT_TRUE(node->set_parameter(
    rclcpp::Parameter("FollowPath.RouteProgressCritic.route_heading_weight", 0.5)).successful);
  ASSERT_TRUE(node->set_parameter(
    rclcpp::Parameter("FollowPath.RouteProgressCritic.route_heading_deadband", 0.0)).successful);

  path.reset(3);
  path.x = {0.0f, 1.0f, 1.0f};
  path.y = {0.0f, 0.0f, 1.0f};
  state.reset(2, 50);
  trajectories.reset(2, 50);
  for (size_t j = 0; j < 50; ++j) {
    const float distance = 1.5f * static_cast<float>(j) / 49.0f;
    trajectories.x(0, j) = trajectories.x(1, j) = std::min(distance, 1.0f);
    trajectories.y(0, j) = trajectories.y(1, j) = std::max(distance - 1.0f, 0.0f);
    trajectories.yaws(0, j) = std::min(M_PIF_2, M_PIF_2 * static_cast<float>(j) / 10.0f);
    trajectories.yaws(1, j) = j < 40 ? 0.0f : M_PIF_2 * static_cast<float>(j - 40) / 9.0f;
  }

  critic.score(data);

  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressCriticTest, UsesTerminalPoseBetweenSampledSteps)
{
  state.reset(2, 50);
  trajectories.reset(2, 50);
  trajectories.x(0, 49) = 0.25f;

  critic.score(data);

  EXPECT_NEAR(costs(1) - costs(0), 10.0f * 0.25f / 5.5f, 1e-5f);
}

TEST_F(RouteProgressCriticTest, PenalizesMeanBackwardVelocityUsingParentLimit)
{
  data.furthest_reached_path_point = 0;
  trajectories.x.fill(3.0f);
  xt::view(state.vx, 0, xt::all()) = 0.5f;
  xt::view(state.vx, 1, xt::all()) = xt::xtensor<float, 1>{-0.5f, 0.5f, -0.5f, 0.5f, 0.0f};

  critic.score(data);

  EXPECT_LT(costs(0), costs(1));
  EXPECT_NEAR(costs(1) - costs(0), 10.0f * 1.5f * 0.2f / 2.0f, 1e-5f);
}

TEST_F(RouteProgressCriticTest, SkipsTerminalStopCostWhenPathIsPrunedBeforeGoal)
{
  // Path ends at x=4.0 while the real goal is at x=12.0 (sliding prune window).
  path.x = {0.0f, 2.0f, 4.0f};
  path.y = {0.0f, 0.0f, 0.0f};
  goal.position.x = 12.0;
  goal.position.y = 0.0;
  data.furthest_reached_path_point = 0;
  data.path_pts_valid = std::vector<bool>(2, true);
  state.reset(2, 50);
  trajectories.reset(2, 50);
  costs = xt::zeros<float>({2});
  xt::view(trajectories.x, 0, xt::all()) = xt::linspace<float>(0.0f, 2.2f * 2.45f, 50);
  xt::view(trajectories.x, 1, xt::all()) = xt::linspace<float>(0.0f, 2.2f * 2.45f, 50);

  node->declare_parameter("NoStop.RouteProgressCritic.terminal_stop_weight", 0.0);
  RouteProgressCritic no_stop;
  no_stop.on_configure(
    node, "NoStop", "NoStop.RouteProgressCritic", costmap_ros, &param_handler);

  critic.score(data);
  const float with_stop = costs(0);
  costs.fill(0.0f);
  no_stop.score(data);
  EXPECT_NEAR(with_stop, costs(0), 1e-5f);
}

TEST_F(RouteProgressCriticTest, PenalizesOverspeedWhenPathReachesGoal)
{
  path.x = {0.0f, 1.0f, 2.0f, 3.0f};
  path.y = {0.0f, 0.0f, 0.0f, 0.0f};
  goal.position.x = 3.0;
  goal.position.y = 0.0;
  data.furthest_reached_path_point = 0;
  data.path_pts_valid = std::vector<bool>(3, true);
  state.reset(2, 50);
  trajectories.reset(2, 50);
  costs = xt::zeros<float>({2});
  xt::view(trajectories.x, 0, xt::all()) = xt::linspace<float>(0.0f, 2.2f * 2.45f, 50);
  xt::view(trajectories.x, 1, xt::all()) = xt::linspace<float>(0.0f, 2.2f * 2.45f, 50);

  node->declare_parameter("NoStopGoal.RouteProgressCritic.terminal_stop_weight", 0.0);
  RouteProgressCritic no_stop;
  no_stop.on_configure(
    node, "NoStopGoal", "NoStopGoal.RouteProgressCritic", costmap_ros, &param_handler);

  critic.score(data);
  const float with_stop = costs(0);
  costs.fill(0.0f);
  no_stop.score(data);
  EXPECT_GT(with_stop, costs(0));
}

class RouteProgressGuideTest : public RouteProgressCriticTest
{
protected:
  void SetUp() override
  {
    RouteProgressCriticTest::SetUp();
    rclcpp_lifecycle::State lstate;
    costmap_ros->on_configure(lstate);
    auto * layered = costmap_ros->getLayeredCostmap();
    layered->setFootprint(nav2_costmap_2d::makeFootprintFromRadius(0.24));
    layered->getCostmap()->resizeMap(220, 100, 0.05, -1.0, -2.5);
    state.pose.pose.orientation.w = 1.0;
    data.furthest_reached_path_point = 0;
    trajectories.x = {{0.0f, 0.15f, 0.30f, 0.45f, 0.60f},
      {0.0f, 0.15f, 0.30f, 0.45f, 0.60f}};
    trajectories.y = {{0.0f, -0.12f, -0.24f, -0.36f, -0.48f},
      {0.0f, 0.12f, 0.24f, 0.36f, 0.48f}};
  }

  void markObstacle(double front, bool full_width = false)
  {
    auto * map = costmap_ros->getLayeredCostmap()->getCostmap();
    for (unsigned int x = 0; x < map->getSizeInCellsX(); ++x) {
      for (unsigned int y = 0; y < map->getSizeInCellsY(); ++y) {
        double px, py;
        map->mapToWorld(x, y, px, py);
        const bool blocked = (px > front && px < front + 0.30 &&
          (full_width || std::abs(py) < 0.2)) || py > 0.45;
        map->setCost(x, y, blocked ? nav2_costmap_2d::LETHAL_OBSTACLE : 0);
      }
    }
  }

  void markSlot(double upper_clearance)
  {
    auto * layered = costmap_ros->getLayeredCostmap();
    auto footprint = nav2_costmap_2d::makeFootprintFromRadius(1.0);
    const double apothem = nav2_costmap_2d::calculateMinAndMaxDistances(footprint).first;
    for (auto & point : footprint) {
      point.x *= 0.285 / apothem;
      point.y *= 0.285 / apothem;
    }
    layered->setFootprint(footprint);
    auto * map = layered->getCostmap();
    map->resizeMap(220, 102, 0.05, -1.0, -2.525);
    for (unsigned int x = 0; x < map->getSizeInCellsX(); ++x) {
      for (unsigned int y = 0; y < map->getSizeInCellsY(); ++y) {
        double px, py;
        map->mapToWorld(x, y, px, py);
        const bool slot = px > 0.85 && px < 1.4;
        const bool upper_wall = py > upper_clearance + 0.02;
        const bool lower_wall = std::abs(py + 0.40) < 0.074;
        map->setCost(x, y, slot && (upper_wall || lower_wall) ?
          nav2_costmap_2d::LETHAL_OBSTACLE : 0);
      }
    }
  }

  void nextSolve(double vx, double vy = 0.0)
  {
    state.speed.linear.x = vx;
    state.speed.linear.y = vy;
    state.pose.header.stamp.nanosec += 50000000;
    ++data.solve_sequence;
    data.iteration = 0;
    costs.fill(0.0f);
    critic.score(data);
  }

  void expectRouteScore() const
  {
    const float expected = 10.0f * (
      (9.0f - 0.60f + 0.5f * (9.0f - 0.30f)) / 5.5f + 0.35f * 0.48f / 2.0f);
    EXPECT_NEAR(costs(0), expected, 1e-5f);
    EXPECT_NEAR(costs(1), expected, 1e-5f);
  }
};

TEST_F(RouteProgressGuideTest, ClearRouteUsesArcProgressScore)
{
  markObstacle(3.5);
  nextSolve(0.8);
  expectRouteScore();
}

TEST_F(RouteProgressGuideTest, KeepsTheRouteThroughAPassableSlotAcrossSolves)
{
  markSlot(0.325);
  nextSolve(0.4);
  expectRouteScore();
  nextSolve(0.4);
  expectRouteScore();
}

TEST_F(RouteProgressGuideTest, DetoursWhenTheSlotIntrudesOnTheInscribedDisc)
{
  markSlot(0.275);
  nextSolve(0.4);
  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressGuideTest, DetectsBlockageAtHighSpeed)
{
  markObstacle(2.0);
  data.measured_planar_speed = 0.9;
  nextSolve(0.9);
  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressGuideTest, ChoosesTheOpenSideOfAHeadOnObstacle)
{
  markObstacle(0.75);
  nextSolve(0.0);
  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressGuideTest, PrefersTheTrailingSideOfACrossingObstacle)
{
  auto * map = costmap_ros->getLayeredCostmap()->getCostmap();
  const auto place_obstacle = [&](float lateral) {
      for (unsigned int x = 0; x < map->getSizeInCellsX(); ++x) {
        for (unsigned int y = 0; y < map->getSizeInCellsY(); ++y) {
          double px, py;
          map->mapToWorld(x, y, px, py);
          const bool blocked = std::hypot(px - 1.15, py - lateral) < 0.22;
          map->setCost(x, y, blocked ? nav2_costmap_2d::LETHAL_OBSTACLE : 0);
        }
      }
    };

  place_obstacle(-0.28f);
  nextSolve(0.8);
  ASSERT_LT(costs(1), costs(0));
  place_obstacle(-0.13f);
  nextSolve(0.8);
  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressGuideTest, PreservesAClearPassageBetweenNativeObstacleCells)
{
  auto * layered = costmap_ros->getLayeredCostmap();
  layered->setFootprint(nav2_costmap_2d::makeFootprintFromRadius(0.29));
  auto * map = layered->getCostmap();
  for (unsigned int x = 0; x < map->getSizeInCellsX(); ++x) {
    for (unsigned int y = 0; y < map->getSizeInCellsY(); ++y) {
      double px, py;
      map->mapToWorld(x, y, px, py);
      const bool obstacle = (px > 0.75) && (px < 1.05) && (py > -0.15) && (py < 0.30);
      const bool wall = (py < -0.95) || (py > 0.45);
      map->setCost(x, y, obstacle || wall ? nav2_costmap_2d::LETHAL_OBSTACLE : 0);
    }
  }

  nextSolve(0.8);
  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressGuideTest, DetoursBeyondThePreviousLookaheadCostLimit)
{
  param_handler.start();
  ASSERT_TRUE(node->set_parameter(
    rclcpp::Parameter("FollowPath.RouteProgressCritic.lookahead_distance", 2.0)).successful);
  auto * map = costmap_ros->getLayeredCostmap()->getCostmap();
  for (unsigned int x = 0; x < map->getSizeInCellsX(); ++x) {
    for (unsigned int y = 0; y < map->getSizeInCellsY(); ++y) {
      double px, py;
      map->mapToWorld(x, y, px, py);
      // A 1.2 m offset is required in both directions around this wall.
      const bool blocked = px > 0.65 && px<1.35 && py>-0.95;
      map->setCost(x, y, blocked ? nav2_costmap_2d::LETHAL_OBSTACLE : 0);
    }
  }

  nextSolve(0.8);
  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressGuideTest, RejoinsBeforeAnOutOfMapWaypoint)
{
  path.x(1) = 15.0f;
  path.x(2) = 16.0f;
  path.x(3) = 17.0f;
  markObstacle(0.75);
  nextSolve(0.8);
  EXPECT_LT(costs(0), costs(1));
}

TEST_F(RouteProgressGuideTest, FallsBackToRouteScoreWhenNoGuideExists)
{
  markObstacle(0.75, true);
  nextSolve(0.8);
  expectRouteScore();
}

TEST_F(RouteProgressGuideTest, IgnoresBlockageBehindTheRobotOnThePrunedPath)
{
  markObstacle(0.75);
  state.pose.pose.position.x = 1.5;
  nextSolve(0.0);
  expectRouteScore();
}

TEST_F(RouteProgressGuideTest, ReusesFirstIterationOnlyWithinTheSameSolve)
{
  markObstacle(0.75);
  nextSolve(0.0);
  ASSERT_LT(costs(0), costs(1));
  const auto active_costs = costs;
  markObstacle(0.75, true);
  costs.fill(0.0f);
  data.iteration = 1;
  critic.score(data);
  EXPECT_EQ(costs(0), active_costs(0));
  EXPECT_EQ(costs(1), active_costs(1));

  costs.fill(0.0f);
  ++data.solve_sequence;
  critic.score(data);
  expectRouteScore();
  nextSolve(0.0);
  expectRouteScore();
}

TEST_F(RouteProgressCriticTest, PrefersConvergingToGoalPositionAndYaw)
{
  state.pose.pose.position.x = 8.8;
  tf2::Quaternion orientation;
  orientation.setRPY(0.0, 0.0, M_PI_2);
  goal.orientation = tf2::toMsg(orientation);
  trajectories.x = {{8.8f, 8.9f, 9.0f, 9.0f, 9.0f}, {8.8f, 8.8f, 8.8f, 8.8f, 8.8f}};
  trajectories.yaws(0, 4) = M_PI_2;

  critic.score(data);

  EXPECT_LT(costs(0), costs(1));
  // Trajectory 0 reaches M_PI_2 on the final step (mean error 0.8 * pi/2, terminal 0),
  // trajectory 1 holds 0 throughout (mean error pi/2, terminal pi/2).
  EXPECT_NEAR(costs(0), 10.0f * (0.06f / 1.4f + 0.25f * 0.2f), 1e-5f);
  EXPECT_NEAR(costs(1), 10.0f * (0.2f / 1.4f + 0.25f * 0.5f), 1e-5f);
}

TEST_F(RouteProgressCriticTest, PrefersTurningPromptlyNearGoal)
{
  state.pose.pose.position.x = 8.95;
  tf2::Quaternion orientation;
  orientation.setRPY(0.0, 0.0, M_PI_2);
  goal.orientation = tf2::toMsg(orientation);
  trajectories.x.fill(9.0f);
  trajectories.yaws = {
    {M_PIF_2, M_PIF_2, M_PIF_2, M_PIF_2, M_PIF_2},
    {0.0f, 0.0f, 0.0f, 0.0f, M_PIF_2}
  };

  critic.score(data);

  EXPECT_LT(costs(0), costs(1));
  EXPECT_NEAR(costs(0), 0.0f, 1e-5f);
  EXPECT_NEAR(costs(1), 10.0f * 0.25f * 0.2f, 1e-5f);
}

TEST_F(RouteProgressCriticTest, ScoresSinglePointPathNearGoal)
{
  path.reset(1);
  path.x = {9.0f};
  path.y = {0.0f};
  goal.position.x = 9.0;
  goal.position.y = 0.0;
  tf2::Quaternion orientation;
  orientation.setRPY(0.0, 0.0, M_PI_2);
  goal.orientation = tf2::toMsg(orientation);
  trajectories.x.fill(9.0f);
  xt::view(trajectories.yaws, 0, xt::all()) = M_PIF_2;
  xt::view(trajectories.yaws, 1, xt::all()) = 0.0f;

  // Outside goal_approach_distance: single-point path is skipped.
  state.pose.pose.position.x = 0.0;
  critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 0.0f);
  EXPECT_FLOAT_EQ(costs(1), 0.0f);

  // Within goal_approach_distance: scoreGoal runs safely with zero terminalStopCost.
  state.pose.pose.position.x = 8.95;
  critic.score(data);
  EXPECT_NEAR(costs(0), 0.0f, 1e-5f);
  EXPECT_NEAR(costs(1), 10.0f * 0.25f * 0.5f, 1e-5f);

  // Empty path is always skipped.
  path.reset(0);
  costs.fill(0.0f);
  critic.score(data);
  EXPECT_FLOAT_EQ(costs(0), 0.0f);
  EXPECT_FLOAT_EQ(costs(1), 0.0f);
}

TEST_F(RouteProgressCriticTest, ScoresRouteForGoalOnAnotherFloor)
{
  state.pose.pose.position = goal.position;
  goal.position.z = 3.0;
  trajectories.x.fill(9.0f);
  xt::view(state.vx, 1, xt::all()) = -1.0f;

  critic.score(data);

  ASSERT_TRUE(data.furthest_reached_path_point.has_value());
  EXPECT_NEAR(costs(1) - costs(0), 10.0f * 1.5f / 2.0f, 1e-5f);

  goal.position.z = 0.5;
  costs.fill(0.0f);
  data.furthest_reached_path_point.reset();
  critic.score(data);

  EXPECT_FALSE(data.furthest_reached_path_point.has_value());
  EXPECT_NEAR(costs(0), costs(1), 1e-5f);
}

TEST(CriticTests, PathAlignCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  state.reset(1000, 30);
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  generated_trajectories.reset(1000, 30);
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<DiffDriveMotionModel>();
  TestGoalChecker goal_checker;  // from utils_tests tolerance of 0.25 positionally
  data.goal_checker = &goal_checker;

  // Initialization testing

  // Make sure initializes correctly
  PathAlignCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing

  // provide state poses and path close within positional tolerances
  state.pose.pose.position.x = 1.0;
  path.reset(10);
  path.x(9) = 0.85;
  goal.position.x = 0.85;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path far enough to enable
  // but data furthest point reached is 0 and offset default is 20, so returns
  path.x(9) = 0.15;
  goal.position.x = 0.15;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path far enough to enable, with data to pass condition
  // but with empty trajectories and paths, should still be zero
  *data.furthest_reached_path_point = 21;
  path.x(9) = 0.15;
  goal.position.x = 0.15;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);

  // provide state pose and path far enough to enable, with data to pass condition
  // and with a valid path to pass invalid path condition
  state.pose.pose.position.x = 0.0;
  data.path_pts_valid.reset();  // Recompute on new path
  path.reset(22);
  path.x(0) = 0;
  path.x(1) = 0.1;
  path.x(2) = 0.2;
  path.x(3) = 0.3;
  path.x(4) = 0.4;
  path.x(5) = 0.5;
  path.x(6) = 0.6;
  path.x(7) = 0.7;
  path.x(8) = 0.8;
  path.x(9) = 0.9;
  path.x(10) = 0.9;
  path.x(11) = 0.9;
  path.x(12) = 0.9;
  path.x(13) = 0.9;
  path.x(14) = 0.9;
  path.x(15) = 0.9;
  path.x(16) = 0.9;
  path.x(17) = 0.9;
  path.x(18) = 0.9;
  path.x(19) = 0.9;
  path.x(20) = 0.9;
  path.x(21) = 0.9;
  goal.position.x = 0.9;
  generated_trajectories.x = 0.66 * xt::ones<float>({1000, 30});
  critic.score(data);
  // 0.66 * 1000 * 10 weight * 6 num pts eval / 6 normalization term
  EXPECT_NEAR(xt::sum(costs, immediate)(), 6600.0, 1e-2);

  // provide state pose and path far enough to enable, with data to pass condition
  // but path is blocked in collision
  auto * costmap = costmap_ros->getCostmap();
  // island in the middle of lethal cost to cross. Costmap defaults to size 5x5 @ 10cm resolution
  for (unsigned int i = 11; i <= 30; ++i) {  // 1.1m-3m
    for (unsigned int j = 11; j <= 30; ++j) {  // 1.1m-3m
      costmap->setCost(i, j, 254);
    }
  }

  data.path_pts_valid.reset();  // Recompute on new path
  costs = xt::zeros<float>({1000});
  path.x = 1.5 * xt::ones<float>({22});
  path.y = 1.5 * xt::ones<float>({22});
  goal.position.x = 1.5;
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0.0, 1e-6);
}

TEST(CriticTests, VelocityDeadbandCritic)
{
  // Standard preamble
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  auto getParam = param_handler.getParamGetter("critic");
  std::vector<double> deadband_velocities_;
  getParam(deadband_velocities_, "deadband_velocities", std::vector<double>{0.08, 0.08, 0.08});
  rclcpp_lifecycle::State lstate;
  costmap_ros->on_configure(lstate);

  models::State state;
  models::ControlSequence control_sequence;
  models::Trajectories generated_trajectories;
  models::Path path;
  geometry_msgs::msg::Pose goal;
  xt::xtensor<float, 1> costs = xt::zeros<float>({1000});
  float model_dt = 0.1;
  CriticData data =
  {state, generated_trajectories, path, goal, costs, model_dt,
    false, nullptr, nullptr, std::nullopt, std::nullopt};
  data.motion_model = std::make_shared<OmniMotionModel>();

  // Initialization testing

  // Make sure initializes correctly and that defaults are reasonable
  VelocityDeadbandCritic critic;
  critic.on_configure(node, "mppi", "critic", costmap_ros, &param_handler);
  EXPECT_EQ(critic.getName(), "critic");

  // Scoring testing

  // provide velocities out of deadband bounds, should not have any costs
  state.vx = 0.80 * xt::ones<float>({1000, 30});
  state.vy = 0.60 * xt::ones<float>({1000, 30});
  state.wz = 0.80 * xt::ones<float>({1000, 30});
  critic.score(data);
  EXPECT_NEAR(xt::sum(costs, immediate)(), 0, 1e-6);

  // Test cost value
  state.vx = 0.01 * xt::ones<float>({1000, 30});
  state.vy = 0.02 * xt::ones<float>({1000, 30});
  state.wz = 0.021 * xt::ones<float>({1000, 30});
  critic.score(data);
  // 35.0 weight * 0.1 model_dt * (0.07 + 0.06 + 0.059) * 30 timesteps = 56.7
  EXPECT_NEAR(costs(1), 19.845, 0.01);
}
