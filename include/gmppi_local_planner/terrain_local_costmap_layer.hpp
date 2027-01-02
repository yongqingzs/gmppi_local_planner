// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#ifndef GMPPI_LOCAL_PLANNER__TERRAIN_LOCAL_COSTMAP_LAYER_HPP_
#define GMPPI_LOCAL_PLANNER__TERRAIN_LOCAL_COSTMAP_LAYER_HPP_

#include <cstdint>
#include <string>

#include "nav2_costmap_2d/costmap_layer.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/header.hpp"

namespace gmppi_local_planner
{

class TerrainLocalCostmapLayer : public nav2_costmap_2d::CostmapLayer
{
public:
  void updateBounds(
    double robot_x, double robot_y, double robot_yaw,
    double * min_x, double * min_y, double * max_x, double * max_y) override;

  void updateCosts(
    nav2_costmap_2d::Costmap2D & master_grid,
    int min_i, int min_j, int max_i, int max_j) override;

  // Stamp of the nonempty observation last projected into the rolling grid.
  int64_t projectedStamp();
  bool hasPendingObservation();
  bool isObservationClear();
  void matchSize() override;
  void reset() override;
  bool isClearable() override {return true;}

  static unsigned char intensityToCost(
    float intensity, double obstacle_threshold, double cost_threshold);

protected:
  void onInitialize() override;
  void receiveCloud(sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud);

private:
  using Cloud = sensor_msgs::msg::PointCloud2;
  using Header = std_msgs::msg::Header;

  void receiveReset(const Header & reset);
  bool projectCloud(const Cloud & cloud, double robot_x, double robot_y);

  std::string robot_base_frame_;
  double obstacle_threshold_{0.2};
  double cost_threshold_{1.0};
  double min_rel_z_{-1.0};
  double max_rel_z_{1.0};
  double max_range_{4.0};
  double observation_timeout_{0.5};
  double transform_tolerance_{0.2};
  double isolated_lethal_neighbor_radius_{0.16};
  int isolated_lethal_min_neighbors_{1};
  int isolated_lethal_downgrade_cost_{230};
  nav2_costmap_2d::CombinationMethod combination_method_{
    nav2_costmap_2d::CombinationMethod::Max};

  // The Costmap2D mutex protects the observation and cell data.
  Cloud::ConstSharedPtr latest_cloud_;
  bool has_projected_{false};
  bool clear_observation_{false};
  int64_t projected_stamp_{0};
  rclcpp::Time observation_stamp_{0, 0, RCL_ROS_TIME};
  rclcpp::Time localization_reset_stamp_{0, 0, RCL_ROS_TIME};

  rclcpp::Subscription<Cloud>::SharedPtr cloud_sub_;
  rclcpp::Subscription<Header>::SharedPtr reset_sub_;
};

}  // namespace gmppi_local_planner

#endif  // GMPPI_LOCAL_PLANNER__TERRAIN_LOCAL_COSTMAP_LAYER_HPP_
