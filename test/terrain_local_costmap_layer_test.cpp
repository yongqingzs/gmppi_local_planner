// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <array>
#include <chrono>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "gtest/gtest.h"
#include "gmppi_local_planner/terrain_local_costmap_layer.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "nav2_util/lifecycle_node.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "tf2_ros/buffer.hpp"

namespace gmppi_local_planner
{
namespace
{

using nav2_costmap_2d::FREE_SPACE;
using nav2_costmap_2d::LETHAL_OBSTACLE;
using nav2_costmap_2d::MAX_NON_OBSTACLE;
using nav2_costmap_2d::NO_INFORMATION;
using Cloud = sensor_msgs::msg::PointCloud2;

class TestTerrainLayer : public TerrainLocalCostmapLayer
{
public:
  using TerrainLocalCostmapLayer::receiveCloud;
};

Cloud::SharedPtr makeCloud(
  const std::string & frame, const std::vector<std::array<float, 4>> & points,
  bool has_intensity = true)
{
  auto cloud = std::make_shared<Cloud>();
  cloud->header.frame_id = frame;
  cloud->height = 1;
  sensor_msgs::PointCloud2Modifier modifier(*cloud);
  using Field = sensor_msgs::msg::PointField;
  if (has_intensity) {
    modifier.setPointCloud2Fields(
      4, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32,
      "z", 1, Field::FLOAT32, "intensity", 1, Field::FLOAT32);
  } else {
    modifier.setPointCloud2Fields(3, "x", 1, Field::FLOAT32, "y", 1, Field::FLOAT32,
      "z", 1, Field::FLOAT32);
  }
  modifier.resize(points.size());
  if (points.empty()) {
    return cloud;
  }

  sensor_msgs::PointCloud2Iterator<float> x(*cloud, "x"), y(*cloud, "y"), z(*cloud, "z");
  for (const auto & point : points) {
    *x = point[0];
    *y = point[1];
    *z = point[2];
    ++x;
    ++y;
    ++z;
  }
  if (has_intensity) {
    sensor_msgs::PointCloud2Iterator<float> intensity(*cloud, "intensity");
    for (const auto & point : points) {
      *intensity = point[3];
      ++intensity;
    }
  }
  return cloud;
}

TEST(TerrainIntensityTest, MapsThresholdsAndNaN)
{
  constexpr double obstacle_threshold = 0.2;
  constexpr double cost_threshold = 1.0;
  const auto cost = [](float intensity) {
      return TerrainLocalCostmapLayer::intensityToCost(
        intensity, obstacle_threshold, cost_threshold);
    };

  EXPECT_EQ(cost(0.19f), LETHAL_OBSTACLE);
  EXPECT_EQ(cost(0.2f), MAX_NON_OBSTACLE);
  EXPECT_EQ(cost(0.6f), 126);
  EXPECT_EQ(cost(0.999f), 1);
  EXPECT_EQ(cost(1.0f), FREE_SPACE);
  EXPECT_EQ(cost(1.1f), FREE_SPACE);
  EXPECT_EQ(cost(std::numeric_limits<float>::quiet_NaN()), NO_INFORMATION);

  auto previous = MAX_NON_OBSTACLE;
  for (int i = 200; i < 1000; ++i) {
    const auto mapped = cost(i / 1000.0f);
    EXPECT_GE(mapped, 1);
    EXPECT_LE(mapped, previous);
    previous = mapped;
  }
}

class TerrainLocalCostmapLayerTest : public testing::TestWithParam<bool>
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void SetUp() override
  {
    node_ = std::make_shared<nav2_util::LifecycleNode>("terrain_layer_test");
    tf_ = std::make_unique<tf2_ros::Buffer>(node_->get_clock());
    tf_->setUsingDedicatedThread(true);
    setTransform("base_link", 0.0, 2.0);

    costmap_ = std::make_unique<nav2_costmap_2d::LayeredCostmap>("map", GetParam(), false);
    costmap_->resizeMap(24, 24, 0.5, -6.0, -6.0);
    node_->declare_parameter("terrain.isolated_lethal_neighbor_radius", 0.0);
    layer_ = std::make_shared<TestTerrainLayer>();
    auto group = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    layer_->initialize(costmap_.get(), "terrain", tf_.get(), node_, group);
    costmap_->addPlugin(layer_);
  }

  void setTransform(const std::string & frame, double x, double z)
  {
    geometry_msgs::msg::TransformStamped transform;
    transform.header.frame_id = "map";
    transform.child_frame_id = frame;
    transform.transform.translation.x = x;
    transform.transform.translation.z = z;
    transform.transform.rotation.w = 1.0;
    ASSERT_TRUE(tf_->setTransform(transform, "terrain_layer_test", true));
  }

  unsigned char masterCost(double x, double y)
  {
    auto & grid = *costmap_->getCostmap();
    unsigned int mx, my;
    if (!grid.worldToMap(x, y, mx, my)) {
      ADD_FAILURE() << "Test point is outside the costmap";
      return NO_INFORMATION;
    }
    return grid.getCost(mx, my);
  }

  nav2_util::LifecycleNode::SharedPtr node_;
  std::unique_ptr<tf2_ros::Buffer> tf_;
  std::unique_ptr<nav2_costmap_2d::LayeredCostmap> costmap_;
  std::shared_ptr<TestTerrainLayer> layer_;
};

TEST_P(TerrainLocalCostmapLayerTest, ProjectsAndFiltersSyntheticCloud)
{
  layer_->receiveCloud(makeCloud(
    "map", {
        {1.0f, 0.0f, 2.0f, 0.1f},
        // A free return in the same cell.
        {1.1f, 0.0f, 2.0f, 1.0f},
        {2.0f, 0.0f, 2.0f, 0.6f},
        {3.0f, 0.0f, 2.0f, 1.0f},
        // Inside the grid and beyond max_range.
        {4.5f, 0.0f, 2.0f, 0.1f},
        // Above and below the relative height band.
        {0.0f, 1.0f, 3.5f, 0.1f},
        {0.0f, 2.0f, 0.5f, 0.1f},
    }));

  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_TRUE(layer_->isCurrent());
  EXPECT_EQ(masterCost(1.0, 0.0), LETHAL_OBSTACLE);
  EXPECT_EQ(masterCost(2.0, 0.0), 126);
  EXPECT_EQ(masterCost(3.0, 0.0), FREE_SPACE);
  EXPECT_EQ(masterCost(4.5, 0.0), FREE_SPACE);
  EXPECT_EQ(masterCost(0.0, 1.0), FREE_SPACE);
  EXPECT_EQ(masterCost(0.0, 2.0), FREE_SPACE);

  costmap_->updateMap(0.75, 0.0, 0.0);
  EXPECT_DOUBLE_EQ(layer_->getOriginX(), costmap_->getCostmap()->getOriginX());
  EXPECT_EQ(masterCost(1.0, 0.0), LETHAL_OBSTACLE);

  layer_->receiveCloud(makeCloud("map", {{2.0f, 0.0f, 2.0f, 1.0f}}));
  costmap_->updateMap(0.75, 0.0, 0.0);
  EXPECT_EQ(masterCost(1.0, 0.0), FREE_SPACE);
  EXPECT_EQ(masterCost(2.0, 0.0), FREE_SPACE);
}

TEST_P(TerrainLocalCostmapLayerTest, ClearsOnReset)
{
  layer_->receiveCloud(makeCloud("map", {{1.0f, 0.0f, 2.0f, 0.0f}}));
  costmap_->updateMap(0.0, 0.0, 0.0);
  ASSERT_EQ(masterCost(1.0, 0.0), LETHAL_OBSTACLE);

  layer_->reset();
  EXPECT_FALSE(layer_->hasPendingObservation());
  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_EQ(masterCost(1.0, 0.0), FREE_SPACE);
  EXPECT_FALSE(layer_->isCurrent());
}

TEST_P(TerrainLocalCostmapLayerTest, CertifiesOnlyClearEvaluatedTerrain)
{
  const auto stamp = node_->now();
  const auto project = [&](const std::vector<std::array<float, 4>> & points) {
      auto cloud = makeCloud("map", points);
      cloud->header.stamp = stamp;
      layer_->receiveCloud(cloud);
      costmap_->updateMap(0.0, 0.0, 0.0);
      return layer_->isObservationClear();
    };
  const std::array<float, 4> free_point{1.0f, 0.0f, 2.0f, 1.0f};
  const std::array<float, 4> out_of_range{4.5f, 0.0f, 2.0f, 0.0f};
  const std::array<float, 4> out_of_height{1.0f, 0.0f, 3.5f, 0.0f};
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  const auto inf = std::numeric_limits<float>::infinity();

  EXPECT_FALSE(layer_->isObservationClear());
  EXPECT_TRUE(project({free_point, {4.0f, 0.0f, 3.0f, 1.0f}}));
  EXPECT_FALSE(project({free_point, {2.0f, 0.0f, 2.0f, 0.0f}}));
  EXPECT_FALSE(project({free_point, {2.0f, 0.0f, 2.0f, 0.2f}}));
  EXPECT_FALSE(project({free_point, {2.0f, 0.0f, 2.0f, 0.999f}}));
  EXPECT_FALSE(project({free_point, {nan, 0.0f, 3.5f, 1.0f}}));
  EXPECT_FALSE(project({free_point, {4.5f, 0.0f, 2.0f, nan}}));
  EXPECT_FALSE(project({free_point, {4.5f, 0.0f, 2.0f, inf}}));
  EXPECT_TRUE(project({free_point, out_of_range, out_of_height}));
  EXPECT_FALSE(project({out_of_range, out_of_height}));
  EXPECT_FALSE(project({}));
}

TEST_P(TerrainLocalCostmapLayerTest, InvalidatesClearObservation)
{
  const auto project_free = [this]() {
      layer_->receiveCloud(makeCloud("map", {{1.0f, 0.0f, 2.0f, 1.0f}}));
      costmap_->updateMap(0.0, 0.0, 0.0);
      return layer_->isObservationClear();
    };

  ASSERT_TRUE(project_free());
  layer_->matchSize();
  EXPECT_FALSE(layer_->isObservationClear());

  ASSERT_TRUE(project_free());
  layer_->reset();
  EXPECT_FALSE(layer_->isObservationClear());

  ASSERT_TRUE(project_free());
  auto malformed = makeCloud("map", {{1.0f, 0.0f, 2.0f, 1.0f}});
  malformed->data.clear();
  layer_->receiveCloud(malformed);
  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_FALSE(layer_->isObservationClear());

  ASSERT_TRUE(project_free());
  rclcpp::sleep_for(std::chrono::milliseconds(550));
  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_FALSE(layer_->isObservationClear());
}

TEST_P(TerrainLocalCostmapLayerTest, BoundsLatestTransformFallbackByCloudTimestamp)
{
  tf_->setUsingDedicatedThread(false);
  const auto stamp = node_->now() - rclcpp::Duration::from_seconds(0.35);
  geometry_msgs::msg::TransformStamped transform;
  transform.header.stamp = stamp;
  transform.header.frame_id = "map";
  transform.child_frame_id = "horizon";
  transform.transform.translation.x = 0.5;
  transform.transform.rotation.w = 1.0;
  ASSERT_TRUE(tf_->setTransform(transform, "odom", false));

  auto nearby = makeCloud("horizon", {{1.0f, 0.0f, 0.0f, 0.0f}});
  nearby->header.stamp = stamp + rclcpp::Duration::from_seconds(0.1);
  layer_->receiveCloud(nearby);
  costmap_->updateMap(0.5, 0.0, 0.0);
  EXPECT_TRUE(layer_->isCurrent());
  EXPECT_EQ(masterCost(1.5, 0.0), LETHAL_OBSTACLE);

  auto distant = makeCloud("horizon", {{1.0f, 0.0f, 0.0f, 0.0f}});
  distant->header.stamp = stamp + rclcpp::Duration::from_seconds(0.3);
  layer_->receiveCloud(distant);
  costmap_->updateMap(0.5, 0.0, 0.0);
  EXPECT_FALSE(layer_->isCurrent());
  EXPECT_EQ(layer_->projectedStamp(), 0);
}

TEST_P(TerrainLocalCostmapLayerTest, ProjectsPendingObservationAndReusesStableGrid)
{
  EXPECT_FALSE(layer_->hasPendingObservation());
  auto cloud = makeCloud("map", {{1.0f, 0.0f, 2.0f, 0.0f}});
  const auto stamp = node_->now();
  cloud->header.stamp = stamp;
  layer_->receiveCloud(cloud);
  EXPECT_TRUE(layer_->hasPendingObservation());

  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_FALSE(layer_->hasPendingObservation());
  EXPECT_EQ(layer_->projectedStamp(), stamp.nanoseconds());
  ASSERT_EQ(masterCost(1.0, 0.0), LETHAL_OBSTACLE);

  layer_->addExtraBounds(-1.0, -2.0, 2.0, 3.0);
  double min_x = 1e6, min_y = 1e6, max_x = -1e6, max_y = -1e6;
  layer_->updateBounds(0.0, 0.0, 0.0, &min_x, &min_y, &max_x, &max_y);
  EXPECT_DOUBLE_EQ(min_x, -1.0);
  EXPECT_DOUBLE_EQ(min_y, -2.0);
  EXPECT_DOUBLE_EQ(max_x, 2.0);
  EXPECT_DOUBLE_EQ(max_y, 3.0);
  EXPECT_FALSE(layer_->hasPendingObservation());
  EXPECT_EQ(layer_->projectedStamp(), stamp.nanoseconds());

  const double origin_x = costmap_->getCostmap()->getOriginX();
  costmap_->updateMap(0.75, 0.0, 0.0);
  if (GetParam()) {
    EXPECT_NE(costmap_->getCostmap()->getOriginX(), origin_x);
  }
  EXPECT_DOUBLE_EQ(layer_->getOriginX(), costmap_->getCostmap()->getOriginX());
  EXPECT_FALSE(layer_->hasPendingObservation());
  EXPECT_EQ(layer_->projectedStamp(), stamp.nanoseconds());
  EXPECT_EQ(masterCost(1.0, 0.0), LETHAL_OBSTACLE);

  auto next_cloud = makeCloud("map", {{2.0f, 0.0f, 2.0f, 0.0f}});
  next_cloud->header.stamp = stamp + rclcpp::Duration(0, 1);
  layer_->receiveCloud(next_cloud);
  EXPECT_TRUE(layer_->hasPendingObservation());
  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_FALSE(layer_->hasPendingObservation());
  EXPECT_EQ(masterCost(1.0, 0.0), FREE_SPACE);
  EXPECT_EQ(masterCost(2.0, 0.0), LETHAL_OBSTACLE);
}

TEST_P(TerrainLocalCostmapLayerTest, ReprojectsAfterResizeAtSameOrigin)
{
  layer_->receiveCloud(makeCloud("map", {{1.0f, 0.0f, 2.0f, 0.0f}}));
  costmap_->updateMap(0.0, 0.0, 0.0);
  ASSERT_EQ(masterCost(1.0, 0.0), LETHAL_OBSTACLE);

  costmap_->resizeMap(24, 24, 0.5, -6.0, -6.0);
  EXPECT_TRUE(layer_->hasPendingObservation());
  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_FALSE(layer_->hasPendingObservation());
  EXPECT_EQ(masterCost(1.0, 0.0), LETHAL_OBSTACLE);
}

TEST_P(TerrainLocalCostmapLayerTest, TransformsBodyCloudWithoutIntensity)
{
  setTransform("horizon", 1.0, 4.0);
  layer_->receiveCloud(makeCloud(
    "horizon", {{0.0f, 0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 1.5f, 0.0f}}, false));
  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_TRUE(layer_->isCurrent());
  EXPECT_FALSE(layer_->isObservationClear());
  EXPECT_EQ(masterCost(1.0, 0.0), LETHAL_OBSTACLE);
  EXPECT_EQ(masterCost(2.0, 0.0), FREE_SPACE);
}

TEST_P(TerrainLocalCostmapLayerTest, DropsExpiredCloud)
{
  auto cloud = makeCloud("map", {{1.0f, 0.0f, 2.0f, 0.0f}});
  cloud->header.stamp = node_->now() - rclcpp::Duration::from_seconds(1.0);
  layer_->receiveCloud(cloud);
  EXPECT_TRUE(layer_->hasPendingObservation());
  costmap_->updateMap(0.0, 0.0, 0.0);
  EXPECT_FALSE(layer_->hasPendingObservation());
  EXPECT_FALSE(layer_->isCurrent());
  EXPECT_EQ(masterCost(1.0, 0.0), FREE_SPACE);
}

INSTANTIATE_TEST_SUITE_P(WindowModes, TerrainLocalCostmapLayerTest, testing::Bool());

class IsolatedLethalFilterTest : public testing::Test
{
protected:
  static void SetUpTestSuite() {rclcpp::init(0, nullptr);}
  static void TearDownTestSuite() {rclcpp::shutdown();}

  void SetUp() override
  {
    node_ = std::make_shared<nav2_util::LifecycleNode>("isolated_lethal_test");
    tf_ = std::make_unique<tf2_ros::Buffer>(node_->get_clock());
    tf_->setUsingDedicatedThread(true);
    geometry_msgs::msg::TransformStamped transform;
    transform.header.frame_id = "map";
    transform.child_frame_id = "base_link";
    transform.transform.rotation.w = 1.0;
    ASSERT_TRUE(tf_->setTransform(transform, "isolated_lethal_test", true));
  }

  std::shared_ptr<TestTerrainLayer> createLayer(
    std::unique_ptr<nav2_costmap_2d::LayeredCostmap> & costmap,
    double radius, int min_neighbors, int downgrade_cost)
  {
    costmap = std::make_unique<nav2_costmap_2d::LayeredCostmap>("map", true, false);
    costmap->resizeMap(80, 80, 0.05, -2.0, -2.0);
    static int counter = 0;
    const std::string ns = "terrain_" + std::to_string(++counter);
    node_->declare_parameter(ns + ".isolated_lethal_neighbor_radius", radius);
    node_->declare_parameter(ns + ".isolated_lethal_min_neighbors", min_neighbors);
    node_->declare_parameter(ns + ".isolated_lethal_downgrade_cost", downgrade_cost);
    auto layer = std::make_shared<TestTerrainLayer>();
    auto group = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    layer->initialize(costmap.get(), ns, tf_.get(), node_, group);
    costmap->addPlugin(layer);
    return layer;
  }

  static unsigned char masterCost(nav2_costmap_2d::LayeredCostmap & costmap, double x, double y)
  {
    auto & grid = *costmap.getCostmap();
    unsigned int mx, my;
    if (!grid.worldToMap(x, y, mx, my)) {
      ADD_FAILURE() << "Test point is outside the costmap";
      return NO_INFORMATION;
    }
    return grid.getCost(mx, my);
  }

  nav2_util::LifecycleNode::SharedPtr node_;
  std::unique_ptr<tf2_ros::Buffer> tf_;
};

TEST_F(IsolatedLethalFilterTest, DowngradesIsolatedSingleCellAndPreservesClearFlag)
{
  std::unique_ptr<nav2_costmap_2d::LayeredCostmap> costmap;
  auto layer = createLayer(costmap, 0.16, 1, 230);

  layer->receiveCloud(makeCloud(
    "map", {
        {0.5f, 0.5f, 0.0f, 0.0f},
        {1.0f, 0.5f, 0.0f, 1.0f},
    }));
  costmap->updateMap(0.0, 0.0, 0.0);
  EXPECT_EQ(masterCost(*costmap, 0.5, 0.5), 230);
  EXPECT_EQ(masterCost(*costmap, 1.0, 0.5), FREE_SPACE);
  EXPECT_FALSE(layer->isObservationClear());
}

TEST_F(IsolatedLethalFilterTest, PreservesNeighborsWithinRadiusAndDowngradesDistantPair)
{
  std::unique_ptr<nav2_costmap_2d::LayeredCostmap> costmap;
  auto layer = createLayer(costmap, 0.16, 1, 230);

  layer->receiveCloud(makeCloud(
    "map", {
        // 0.10 m apart (2 cells): both remain lethal.
        {0.025f, 0.025f, 0.0f, 0.0f},
        {0.125f, 0.025f, 0.0f, 0.0f},
        // 0.141 m diagonal apart (2, 2 cells): both remain lethal.
        {-0.525f, 0.025f, 0.0f, 0.0f},
        {-0.425f, 0.125f, 0.0f, 0.0f},
        // 0.20 m apart (4 cells > 0.16 m): both downgrade to 230.
        {0.025f, -0.525f, 0.0f, 0.0f},
        {0.225f, -0.525f, 0.0f, 0.0f},
        // Isolated duplicate hits in the same cell still count as one cell.
        {1.025f, 1.025f, 0.0f, 0.0f},
        {1.025f, 1.025f, 0.0f, 0.0f},
    }));
  costmap->updateMap(0.0, 0.0, 0.0);

  EXPECT_EQ(masterCost(*costmap, 0.025, 0.025), LETHAL_OBSTACLE);
  EXPECT_EQ(masterCost(*costmap, 0.125, 0.025), LETHAL_OBSTACLE);
  EXPECT_EQ(masterCost(*costmap, -0.525, 0.025), LETHAL_OBSTACLE);
  EXPECT_EQ(masterCost(*costmap, -0.425, 0.125), LETHAL_OBSTACLE);
  EXPECT_EQ(masterCost(*costmap, 0.025, -0.525), 230);
  EXPECT_EQ(masterCost(*costmap, 0.225, -0.525), 230);
  EXPECT_EQ(masterCost(*costmap, 1.025, 1.025), 230);
}

TEST_F(IsolatedLethalFilterTest, DisabledWhenRadiusOrMinNeighborsNonPositive)
{
  std::unique_ptr<nav2_costmap_2d::LayeredCostmap> costmap_r0;
  auto layer_r0 = createLayer(costmap_r0, 0.0, 1, 230);
  layer_r0->receiveCloud(makeCloud("map", {{0.525f, 0.525f, 0.0f, 0.0f}}));
  costmap_r0->updateMap(0.0, 0.0, 0.0);
  EXPECT_EQ(masterCost(*costmap_r0, 0.525, 0.525), LETHAL_OBSTACLE);

  std::unique_ptr<nav2_costmap_2d::LayeredCostmap> costmap_n0;
  auto layer_n0 = createLayer(costmap_n0, 0.16, 0, 230);
  layer_n0->receiveCloud(makeCloud("map", {{0.525f, 0.525f, 0.0f, 0.0f}}));
  costmap_n0->updateMap(0.0, 0.0, 0.0);
  EXPECT_EQ(masterCost(*costmap_n0, 0.525, 0.525), LETHAL_OBSTACLE);
}

}  // namespace
}  // namespace gmppi_local_planner
