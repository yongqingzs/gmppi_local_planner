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
#include <thread>

#include "gtest/gtest.h"
#include "rclcpp/rclcpp.hpp"
#include "gmppi_local_planner/tools/path_handler.hpp"
#include "gmppi_local_planner/tools/utils.hpp"
#include "tf2_ros/transform_broadcaster.h"

// Tests path handling

class RosLockGuard
{
public:
  RosLockGuard() {rclcpp::init(0, nullptr);}
  ~RosLockGuard() {rclcpp::shutdown();}
};
RosLockGuard g_rclcpp;

using namespace gmppi_local_planner;  // NOLINT

class PathHandlerWrapper : public PathHandler
{
public:
  PathHandlerWrapper()
  : PathHandler() {}

  void pruneGlobalPlanWrapper(nav_msgs::msg::Path & path, const PathIterator end)
  {
    return prunePlan(path, end);
  }

  double getMaxCostmapDistWrapper()
  {
    return getMaxCostmapDist();
  }

  double getMaxRobotPoseSearchDist() const
  {
    return max_robot_pose_search_dist_;
  }

  std::pair<nav_msgs::msg::Path, PathIterator>
  getGlobalPlanConsideringBoundsInCostmapFrameWrapper(const geometry_msgs::msg::PoseStamped & pose)
  {
    return getGlobalPlanConsideringBoundsInCostmapFrame(pose);
  }

  bool transformPoseWrapper(
    const std::string & frame, const geometry_msgs::msg::PoseStamped & in_pose,
    geometry_msgs::msg::PoseStamped & out_pose) const
  {
    return transformPose(frame, in_pose, out_pose);
  }

  geometry_msgs::msg::PoseStamped transformToGlobalPlanFrameWrapper(
    const geometry_msgs::msg::PoseStamped & pose)
  {
    return transformToGlobalPlanFrame(pose);
  }

  void setGlobalPlanUpToInversion(const nav_msgs::msg::Path & path)
  {
    global_plan_up_to_inversion_ = path;
  }

  bool isWithinInversionTolerancesWrapper(const geometry_msgs::msg::PoseStamped & robot_pose)
  {
    return isWithinInversionTolerances(robot_pose);
  }

  nav_msgs::msg::Path & getInvertedPath()
  {
    return global_plan_up_to_inversion_;
  }
};

TEST(PathHandlerTests, GetAndPrunePath)
{
  nav_msgs::msg::Path path;
  PathHandlerWrapper handler;

  path.header.frame_id = "fkframe";
  path.poses.resize(11);

  handler.setPath(path);
  auto & rtn_path = handler.getPath();
  EXPECT_EQ(path.header.frame_id, rtn_path.header.frame_id);
  EXPECT_EQ(path.poses.size(), rtn_path.poses.size());

  PathIterator it = rtn_path.poses.begin() + 5;
  handler.pruneGlobalPlanWrapper(rtn_path, it);
  auto rtn2_path = handler.getPath();
  EXPECT_EQ(rtn2_path.poses.size(), 6u);
}

TEST(PathHandlerTests, DerivesNegativePoseSearchDistanceFromRollout)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  node->declare_parameter("FollowPath.vx_max", 2.0);
  node->declare_parameter("FollowPath.time_steps", 10);
  node->declare_parameter("FollowPath.model_dt", 0.125);
  node->declare_parameter("FollowPath.max_robot_pose_search_dist", -1.0);
  rclcpp_lifecycle::State state;
  costmap_ros->on_configure(state);
  ParametersHandler param_handler(node);
  PathHandlerWrapper handler;
  handler.initialize(node, "FollowPath", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  EXPECT_DOUBLE_EQ(handler.getMaxRobotPoseSearchDist(), 3.0);

  param_handler.start();
  ASSERT_TRUE(node->set_parameter(
    rclcpp::Parameter("FollowPath.max_robot_pose_search_dist", 4.0)).successful);
  EXPECT_DOUBLE_EQ(handler.getMaxRobotPoseSearchDist(), 4.0);
}

TEST(PathHandlerTests, TestBounds)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  auto results = costmap_ros->set_parameters_atomically(
    {rclcpp::Parameter("global_frame", "odom"),
      rclcpp::Parameter("robot_base_frame", "base_link")});
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State state;
  costmap_ros->on_configure(state);

  // Test initialization and getting costmap basic metadata
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);
  EXPECT_EQ(handler.getMaxCostmapDistWrapper(), 2.5);

  // Set tf between map odom and base_link
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_ =
    std::make_unique<tf2_ros::TransformBroadcaster>(node);
  geometry_msgs::msg::TransformStamped t;
  t.header.frame_id = "map";
  t.child_frame_id = "base_link";
  tf_broadcaster_->sendTransform(t);
  t.header.frame_id = "map";
  t.child_frame_id = "odom";
  tf_broadcaster_->sendTransform(t);

  // Test getting the global plans within a bounds window
  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.resize(100);
  for (unsigned int i = 0; i != path.poses.size(); i++) {
    path.poses[i].pose.position.x = i;
    path.poses[i].header.frame_id = "map";
  }
  geometry_msgs::msg::PoseStamped robot_pose;
  robot_pose.header.frame_id = "odom";
  robot_pose.pose.position.x = 25.0;

  handler.setPath(path);
  auto [transformed_plan, closest] =
    handler.getGlobalPlanConsideringBoundsInCostmapFrameWrapper(robot_pose);
  auto & path_inverted = handler.getInvertedPath();
  EXPECT_EQ(closest - path_inverted.poses.begin(), 25);
  handler.pruneGlobalPlanWrapper(path_inverted, closest);
  auto & path_pruned = handler.getInvertedPath();
  EXPECT_EQ(path_pruned.poses.size(), 75u);
}

TEST(PathHandlerTests, PrunesFromSameFloorAndFallsBackForPlanarPlans)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("path_floor_test");
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  ASSERT_EQ(costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);

  nav_msgs::msg::Path path;
  path.header.frame_id = costmap_ros->getGlobalFrameID();
  path.poses.resize(3);
  path.poses[0].pose.position.x = 0.25;
  path.poses[0].pose.position.z = 3.0;
  path.poses[1].pose.position.x = 0.5;
  path.poses[1].pose.position.z = 0.0;
  path.poses[2].pose.position.x = 1.0;
  path.poses[2].pose.position.z = 3.0;
  geometry_msgs::msg::PoseStamped robot_pose;
  robot_pose.header = path.header;
  robot_pose.pose.position.x = 0.5;
  robot_pose.pose.position.z = 3.0;

  handler.setPath(path);
  const auto same_floor = handler.transformPath(robot_pose);
  ASSERT_FALSE(same_floor.poses.empty());
  EXPECT_DOUBLE_EQ(same_floor.poses.front().pose.position.x, 0.25);
  EXPECT_DOUBLE_EQ(same_floor.poses.front().pose.position.z, 3.0);

  path.poses[0].pose.position.z = 0.0;
  path.poses[2].pose.position.z = 0.0;
  handler.setPath(path);
  const auto planar = handler.transformPath(robot_pose);
  ASSERT_FALSE(planar.poses.empty());
  EXPECT_DOUBLE_EQ(planar.poses.front().pose.position.x, 0.5);
  EXPECT_EQ(handler.getInvertedPath().poses.size(), 2u);
}

TEST(PathHandlerTests, TruncatesStackedFloorPathAsRobotClimbs)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("stacked_floor_test");
  node->declare_parameter("FollowPath.max_robot_pose_search_dist", 6.0);
  node->declare_parameter("FollowPath.prune_distance", 6.0);
  node->declare_parameter("FollowPath.max_vertical_distance", 1.0);
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ASSERT_EQ(costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);

  const auto costmap_frame = costmap_ros->getGlobalFrameID();
  auto tf_buffer = costmap_ros->getTfBuffer();
  geometry_msgs::msg::TransformStamped transform;
  transform.header.frame_id = costmap_frame;
  transform.child_frame_id = "plan_frame";
  transform.transform.translation.z = 4.0;
  transform.transform.rotation.w = 1.0;
  ASSERT_TRUE(tf_buffer->setTransform(transform, "stacked_floor_test", true));

  ParametersHandler param_handler(node);
  PathHandler handler;
  handler.initialize(node, "FollowPath", costmap_ros, tf_buffer, &param_handler);

  nav_msgs::msg::Path path;
  path.header.frame_id = transform.child_frame_id;
  for (const auto & pose : {
    utils::createPose(0.5, 0.5, 0.0), utils::createPose(1.5, 0.5, 1.0),
    utils::createPose(1.5, 1.5, 2.0), utils::createPose(0.5, 1.5, 2.5),
    utils::createPose(0.5, 0.5, 3.0)})
  {
    geometry_msgs::msg::PoseStamped stamped_pose;
    stamped_pose.header = path.header;
    stamped_pose.pose = pose;
    path.poses.push_back(stamped_pose);
  }
  handler.setPath(path);

  const auto lower_plan = handler.transformPath(path.poses[0]);
  EXPECT_EQ(lower_plan.header.frame_id, costmap_frame);
  ASSERT_EQ(lower_plan.poses.size(), 2u);
  EXPECT_DOUBLE_EQ(lower_plan.poses.front().pose.position.z, 4.0);
  EXPECT_DOUBLE_EQ(lower_plan.poses.back().pose.position.z, 5.0);

  const auto middle_plan = handler.transformPath(path.poses[1]);
  ASSERT_EQ(middle_plan.poses.size(), 2u);
  EXPECT_DOUBLE_EQ(middle_plan.poses.front().pose.position.z, 5.0);
  EXPECT_DOUBLE_EQ(middle_plan.poses.back().pose.position.z, 6.0);

  const auto upper_plan = handler.transformPath(path.poses[2]);
  ASSERT_EQ(upper_plan.poses.size(), 3u);
  EXPECT_DOUBLE_EQ(upper_plan.poses.front().pose.position.z, 6.0);
  EXPECT_DOUBLE_EQ(upper_plan.poses.back().pose.position.z, 7.0);
}

TEST(PathHandlerTests, DisablesVerticalFilteringFor2DPlansWhenLimitNonPositive)
{
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("planar_height_disabled_test");
  node->declare_parameter("FollowPath.max_robot_pose_search_dist", 6.0);
  node->declare_parameter("FollowPath.prune_distance", 6.0);
  node->declare_parameter("FollowPath.max_vertical_distance", 0.0);
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ASSERT_EQ(costmap_ros->on_configure(rclcpp_lifecycle::State()),
    rclcpp_lifecycle::node_interfaces::LifecycleNodeInterface::CallbackReturn::SUCCESS);

  ParametersHandler param_handler(node);
  PathHandler handler;
  handler.initialize(node, "FollowPath", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);

  nav_msgs::msg::Path path;
  path.header.frame_id = costmap_ros->getGlobalFrameID();
  for (int i = 0; i <= 20; ++i) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = path.header;
    pose.pose = utils::createPose(0.1 * i, 0.0, 0.0);
    path.poses.push_back(pose);
  }

  for (const double robot_z : {1.54, 3.5}) {
    geometry_msgs::msg::PoseStamped robot_pose;
    robot_pose.header = path.header;
    robot_pose.pose = utils::createPose(0.0, 0.0, robot_z);

    handler.setPath(path);
    const auto transformed = handler.transformPath(robot_pose);
    EXPECT_EQ(transformed.poses.size(), path.poses.size());
    EXPECT_DOUBLE_EQ(transformed.poses.back().pose.position.x, 2.0);
  }

  // Negative values also disable vertical filtering.
  param_handler.start();
  ASSERT_TRUE(node->set_parameter(
    rclcpp::Parameter("FollowPath.max_vertical_distance", -1.0)).successful);
  geometry_msgs::msg::PoseStamped robot_pose;
  robot_pose.header = path.header;
  robot_pose.pose = utils::createPose(0.0, 0.0, 1.54);
  handler.setPath(path);
  EXPECT_EQ(handler.transformPath(robot_pose).poses.size(), path.poses.size());

  // Re-enabling a positive limit restores truncation to 2 poses.
  ASSERT_TRUE(node->set_parameter(
    rclcpp::Parameter("FollowPath.max_vertical_distance", 1.2)).successful);
  handler.setPath(path);
  EXPECT_EQ(handler.transformPath(robot_pose).poses.size(), 2u);
}

TEST(PathHandlerTests, TestTransforms)
{
  PathHandlerWrapper handler;
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("my_node");
  node->declare_parameter("dummy.max_robot_pose_search_dist", rclcpp::ParameterValue(99999.9));
  auto costmap_ros = std::make_shared<nav2_costmap_2d::Costmap2DROS>(
    "dummy_costmap", "", "dummy_costmap", true);
  ParametersHandler param_handler(node);
  rclcpp_lifecycle::State state;
  costmap_ros->on_configure(state);

  // Test basic transformations and path handling
  handler.initialize(node, "dummy", costmap_ros, costmap_ros->getTfBuffer(), &param_handler);

  // Set tf between map odom and base_link
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_ =
    std::make_unique<tf2_ros::TransformBroadcaster>(node);
  geometry_msgs::msg::TransformStamped t;
  t.header.frame_id = "map";
  t.child_frame_id = "base_link";
  tf_broadcaster_->sendTransform(t);
  t.header.frame_id = "map";
  t.child_frame_id = "odom";
  tf_broadcaster_->sendTransform(t);

  nav_msgs::msg::Path path;
  path.header.frame_id = "map";
  path.poses.resize(100);
  for (unsigned int i = 0; i != path.poses.size(); i++) {
    path.poses[i].pose.position.x = i;
    path.poses[i].header.frame_id = "map";
  }

  geometry_msgs::msg::PoseStamped robot_pose, output_pose;
  robot_pose.header.frame_id = "odom";
  robot_pose.pose.position.x = 2.5;

  EXPECT_TRUE(handler.transformPoseWrapper("map", robot_pose, output_pose));
  EXPECT_EQ(output_pose.pose.position.x, 2.5);

  EXPECT_THROW(handler.transformToGlobalPlanFrameWrapper(robot_pose), std::runtime_error);
  handler.setPath(path);
  EXPECT_NO_THROW(handler.transformToGlobalPlanFrameWrapper(robot_pose));

  auto [path_out, closest] =
    handler.getGlobalPlanConsideringBoundsInCostmapFrameWrapper(robot_pose);

  // Put it all together
  auto final_path = handler.transformPath(robot_pose);
  EXPECT_EQ(final_path.poses.size(), path_out.poses.size());
}

TEST(PathHandlerTests, TestInversionToleranceChecks)
{
  nav_msgs::msg::Path path;
  for (unsigned int i = 0; i != 10; i++) {
    geometry_msgs::msg::PoseStamped pose;
    pose.pose.position.x = static_cast<double>(i);
    path.poses.push_back(pose);
  }
  path.poses.back().pose.orientation.w = 1;

  PathHandlerWrapper handler;
  handler.setGlobalPlanUpToInversion(path);

  // Not near (0,0)
  geometry_msgs::msg::PoseStamped robot_pose;
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // Exactly on top of it
  robot_pose.pose.position.x = 9;
  robot_pose.pose.orientation.w = 1.0;
  EXPECT_TRUE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // Laterally of it
  robot_pose.pose.position.y = 9;
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // On top but off angled
  robot_pose.pose.position.y = 0;
  robot_pose.pose.orientation.z = 0.8509035;
  robot_pose.pose.orientation.w = 0.525322;
  EXPECT_FALSE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // On top but off angled within tolerances
  robot_pose.pose.position.y = 0;
  robot_pose.pose.orientation.w = 0.9961947;
  robot_pose.pose.orientation.z = 0.0871558;
  EXPECT_TRUE(handler.isWithinInversionTolerancesWrapper(robot_pose));

  // Offset spatially + off angled but both within tolerances
  robot_pose.pose.position.x = 9.10;
  EXPECT_TRUE(handler.isWithinInversionTolerancesWrapper(robot_pose));
}
