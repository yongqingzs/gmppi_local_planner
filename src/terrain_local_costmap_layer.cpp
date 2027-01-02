// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include "gmppi_local_planner/terrain_local_costmap_layer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "geometry_msgs/msg/transform_stamped.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/layered_costmap.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "tf2/LinearMath/Transform.hpp"
#include "tf2/exceptions.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2_ros/buffer.hpp"

namespace gmppi_local_planner
{
namespace
{

using sensor_msgs::msg::PointField;

const PointField * findField(const sensor_msgs::msg::PointCloud2 & cloud, const char * name)
{
  const auto it = std::find_if(
    cloud.fields.begin(), cloud.fields.end(),
    [name](const PointField & field) {return field.name == name;});
  return it == cloud.fields.end() ? nullptr : &*it;
}

bool isFloatField(const PointField * field, std::size_t point_step)
{
  return field && field->datatype == PointField::FLOAT32 && field->count > 0 &&
         field->offset + sizeof(float) <= point_step;
}

float readFloat(const std::uint8_t * data, bool swap_bytes)
{
  std::array<std::uint8_t, sizeof(float)> bytes;
  std::copy_n(data, bytes.size(), bytes.begin());
  if (swap_bytes) {
    std::reverse(bytes.begin(), bytes.end());
  }
  float value;
  std::memcpy(&value, bytes.data(), sizeof(value));
  return value;
}

}  // namespace

void TerrainLocalCostmapLayer::onInitialize()
{
  const auto node = node_.lock();
  if (!node) {
    throw std::runtime_error("TerrainLocalCostmapLayer requires a costmap node");
  }

  const auto parameter = [this, &node](const std::string & name, const auto & fallback) {
      declareParameter(name, rclcpp::ParameterValue(fallback));
      return node->get_parameter(getFullName(name)).get_value<
        std::decay_t<decltype(fallback)>>();
    };

  enabled_ = parameter("enabled", true);
  const auto terrain_topic = parameter("terrain_topic", std::string("/terrain_map"));
  const auto reset_topic = parameter("reset_topic", std::string("/localization_reset"));
  obstacle_threshold_ = parameter("obstacle_traversability_threshold", 0.2);
  cost_threshold_ = parameter("cost_traversability_threshold", 1.0);
  min_rel_z_ = parameter("min_rel_z", -1.0);
  max_rel_z_ = parameter("max_rel_z", 1.0);
  max_range_ = parameter("max_range", 4.0);
  observation_timeout_ = parameter("observation_timeout", 0.5);
  transform_tolerance_ = parameter("transform_tolerance", 0.2);
  isolated_lethal_neighbor_radius_ = parameter("isolated_lethal_neighbor_radius", 0.16);
  isolated_lethal_min_neighbors_ = parameter("isolated_lethal_min_neighbors", 1);
  isolated_lethal_downgrade_cost_ = parameter("isolated_lethal_downgrade_cost", 230);
  const auto combination = parameter("combination_method", 1);
  if (combination != 0 && combination != 1) {
    throw std::invalid_argument("TerrainLocalCostmapLayer combination_method must be 0 or 1");
  }
  combination_method_ = static_cast<nav2_costmap_2d::CombinationMethod>(combination);
  node->get_parameter_or("robot_base_frame", robot_base_frame_, std::string("base_link"));

  if (!(std::isfinite(obstacle_threshold_) && std::isfinite(cost_threshold_) &&
    obstacle_threshold_ < cost_threshold_ && std::isfinite(min_rel_z_) &&
    std::isfinite(max_rel_z_) && min_rel_z_ <= max_rel_z_ &&
    std::isfinite(max_range_) && max_range_ >= 0.0 &&
    std::isfinite(observation_timeout_) && observation_timeout_ >= 0.0 &&
    std::isfinite(transform_tolerance_) && transform_tolerance_ >= 0.0 &&
    std::isfinite(isolated_lethal_neighbor_radius_) &&
    isolated_lethal_downgrade_cost_ >= 0 &&
    isolated_lethal_downgrade_cost_ <= nav2_costmap_2d::MAX_NON_OBSTACLE))
  {
    throw std::invalid_argument("Invalid TerrainLocalCostmapLayer thresholds or limits");
  }

  const auto clock_type = clock_->get_clock_type();
  observation_stamp_ = rclcpp::Time(0, 0, clock_type);
  localization_reset_stamp_ = observation_stamp_;
  setDefaultValue(
    layered_costmap_->isRolling() ? nav2_costmap_2d::FREE_SPACE : nav2_costmap_2d::NO_INFORMATION);
  matchSize();
  current_ = !enabled_;
  if (!enabled_) {
    return;
  }

  rclcpp::SubscriptionOptions options;
  options.callback_group = callback_group_;
  cloud_sub_ = node->create_subscription<Cloud>(
    terrain_topic, rclcpp::SensorDataQoS().keep_last(1),
    [this](Cloud::ConstSharedPtr cloud) {receiveCloud(std::move(cloud));}, options);
  reset_sub_ = node->create_subscription<Header>(
    reset_topic, rclcpp::QoS(1).transient_local().reliable(),
    [this](Header::ConstSharedPtr message) {receiveReset(*message);}, options);
}

unsigned char TerrainLocalCostmapLayer::intensityToCost(
  float intensity, double obstacle_threshold, double cost_threshold)
{
  if (std::isnan(intensity)) {
    return nav2_costmap_2d::NO_INFORMATION;
  }
  if (intensity < obstacle_threshold) {
    return nav2_costmap_2d::LETHAL_OBSTACLE;
  }
  if (intensity >= cost_threshold) {
    return nav2_costmap_2d::FREE_SPACE;
  }

  const double fraction = (cost_threshold - intensity) / (cost_threshold - obstacle_threshold);
  return static_cast<unsigned char>(
    1 + std::lround(fraction * (nav2_costmap_2d::MAX_NON_OBSTACLE - 1)));
}

void TerrainLocalCostmapLayer::receiveCloud(Cloud::ConstSharedPtr cloud)
{
  const auto now = clock_->now();
  const rclcpp::Time stamp(cloud->header.stamp, now.get_clock_type());
  const auto observation_stamp = stamp.nanoseconds() == 0 ? now : stamp;
  std::lock_guard<mutex_t> lock(*getMutex());
  if ((localization_reset_stamp_.nanoseconds() != 0 &&
    observation_stamp <= localization_reset_stamp_) ||
    (latest_cloud_ && observation_stamp < observation_stamp_))
  {
    return;
  }
  observation_stamp_ = observation_stamp;
  latest_cloud_ = std::move(cloud);
  has_projected_ = false;
}

void TerrainLocalCostmapLayer::receiveReset(const Header & message)
{
  const auto now = clock_->now();
  const rclcpp::Time stamp(message.stamp, now.get_clock_type());
  const auto reset_stamp = stamp.nanoseconds() == 0 ? now : stamp;
  std::lock_guard<mutex_t> lock(*getMutex());
  localization_reset_stamp_ = std::max(localization_reset_stamp_, reset_stamp);
  if (!latest_cloud_ || observation_stamp_ <= localization_reset_stamp_) {
    reset();
  }
}

int64_t TerrainLocalCostmapLayer::projectedStamp()
{
  std::lock_guard<mutex_t> lock(*getMutex());
  return projected_stamp_;
}

bool TerrainLocalCostmapLayer::hasPendingObservation()
{
  std::lock_guard<mutex_t> lock(*getMutex());
  return latest_cloud_ && !has_projected_;
}

bool TerrainLocalCostmapLayer::isObservationClear()
{
  std::lock_guard<mutex_t> lock(*getMutex());
  return clear_observation_;
}

void TerrainLocalCostmapLayer::matchSize()
{
  std::lock_guard<mutex_t> lock(*getMutex());
  nav2_costmap_2d::CostmapLayer::matchSize();
  has_projected_ = false;
  clear_observation_ = false;
  projected_stamp_ = 0;
}

void TerrainLocalCostmapLayer::reset()
{
  std::lock_guard<mutex_t> lock(*getMutex());
  latest_cloud_.reset();
  has_projected_ = false;
  clear_observation_ = false;
  projected_stamp_ = 0;
  if (costmap_) {
    resetMaps();
  }
  current_ = !enabled_;
}

void TerrainLocalCostmapLayer::updateBounds(
  double robot_x, double robot_y, double /*robot_yaw*/,
  double * min_x, double * min_y, double * max_x, double * max_y)
{
  if (!enabled_) {
    return;
  }

  std::lock_guard<mutex_t> lock(*getMutex());
  const auto & master = *layered_costmap_->getCostmap();
  const bool observation_expired = latest_cloud_ &&
    (clock_->now() - observation_stamp_).seconds() > observation_timeout_;
  useExtraBounds(min_x, min_y, max_x, max_y);
  if (latest_cloud_ && !observation_expired && has_projected_ && current_ &&
    origin_x_ == master.getOriginX() && origin_y_ == master.getOriginY())
  {
    return;
  }

  // The master origin is already snapped to its grid.
  origin_x_ = master.getOriginX();
  origin_y_ = master.getOriginY();
  resetMaps();
  touch(origin_x_, origin_y_, min_x, min_y, max_x, max_y);
  touch(
    origin_x_ + size_x_ * resolution_, origin_y_ + size_y_ * resolution_,
    min_x, min_y, max_x, max_y);

  if (!latest_cloud_ || observation_expired) {
    latest_cloud_.reset();
    current_ = false;
    has_projected_ = false;
    clear_observation_ = false;
    projected_stamp_ = 0;
    return;
  }

  current_ = projectCloud(*latest_cloud_, robot_x, robot_y);
  has_projected_ = current_;
  projected_stamp_ = current_ && latest_cloud_->width && latest_cloud_->height &&
    !latest_cloud_->data.empty() ? observation_stamp_.nanoseconds() : 0;
}

bool TerrainLocalCostmapLayer::projectCloud(const Cloud & cloud, double robot_x, double robot_y)
{
  clear_observation_ = false;
  if (cloud.width == 0 || cloud.height == 0) {
    return true;
  }

  const auto * x_field = findField(cloud, "x");
  const auto * y_field = findField(cloud, "y");
  const auto * z_field = findField(cloud, "z");
  const auto * intensity_field = findField(cloud, "intensity");
  const std::size_t point_step = cloud.point_step;
  const std::size_t packed_row_size = point_step * cloud.width;
  if (!isFloatField(x_field, point_step) || !isFloatField(y_field, point_step) ||
    !isFloatField(z_field, point_step) ||
    (intensity_field && !isFloatField(intensity_field, point_step)) ||
    cloud.row_step < packed_row_size ||
    cloud.data.size() < static_cast<std::size_t>(cloud.row_step) * cloud.height)
  {
    RCLCPP_WARN_THROTTLE(logger_, *clock_, 5000, "Skipping malformed terrain point cloud");
    return false;
  }

  const auto global_frame = layered_costmap_->getGlobalFrameID();
  const auto & cloud_frame = cloud.header.frame_id;
  // The horizon odometry frame is also centered on the robot.
  const bool robot_relative = cloud_frame == robot_base_frame_ || cloud_frame == "horizon";
  auto cloud_to_global = tf2::Transform::getIdentity();
  double robot_z = 0.0;
  const auto tolerance = rclcpp::Duration::from_seconds(transform_tolerance_);
  const auto timeout = tf_->isUsingDedicatedThread() ? tolerance : rclcpp::Duration(0, 0);
  try {
    if (cloud_frame != global_frame) {
      const rclcpp::Time stamp(cloud.header.stamp, clock_->get_clock_type());
      geometry_msgs::msg::TransformStamped transform;
      try {
        transform = tf_->lookupTransform(global_frame, cloud_frame, stamp, timeout);
      } catch (const tf2::ExtrapolationException &) {
        transform = tf_->lookupTransform(global_frame, cloud_frame, tf2::TimePointZero);
        const rclcpp::Time latest(transform.header.stamp, clock_->get_clock_type());
        if (std::abs((stamp - latest).nanoseconds()) > tolerance.nanoseconds()) {
          throw;
        }
      }
      tf2::fromMsg(transform.transform, cloud_to_global);
    }
    if (!robot_relative && robot_base_frame_ != global_frame) {
      // updateBounds receives the robot's latest x/y from Nav2. Use the latest z as well.
      robot_z = tf_->lookupTransform(
        global_frame, robot_base_frame_, rclcpp::Time(0, 0, clock_->get_clock_type()),
        timeout).transform.translation.z;
    }
  } catch (const tf2::TransformException & error) {
    RCLCPP_WARN_THROTTLE(
      logger_, *clock_, 5000, "Skipping terrain point cloud: %s", error.what());
    return false;
  }

  const std::uint16_t endian_probe = 1;
  const bool native_big_endian = *reinterpret_cast<const unsigned char *>(&endian_probe) == 0;
  const bool swap_bytes = cloud.is_bigendian != native_big_endian;
  const auto aligned = [](const PointField * field) {
      return !field || field->offset % alignof(float) == 0;
    };
  const bool use_iterators = !swap_bytes && cloud.row_step == packed_row_size &&
    point_step % alignof(float) == 0 && aligned(x_field) && aligned(y_field) &&
    aligned(z_field) && aligned(intensity_field);

  using Iterator = sensor_msgs::PointCloud2ConstIterator<float>;
  std::optional<Iterator> x, y, z, intensity;
  if (use_iterators) {
    x.emplace(cloud, "x");
    y.emplace(cloud, "y");
    z.emplace(cloud, "z");
    if (intensity_field) {
      intensity.emplace(cloud, "intensity");
    }
  }

  const auto range_squared = max_range_ * max_range_;
  const bool filter_isolated_lethal =
    isolated_lethal_neighbor_radius_ > 0.0 && isolated_lethal_min_neighbors_ > 0 &&
    resolution_ > 0.0;
  std::vector<std::pair<unsigned int, unsigned int>> lethal_cells;
  bool all_clear = true;
  bool evaluated_point = false;
  for (std::size_t row = 0; row < cloud.height; ++row) {
    for (std::size_t col = 0; col < cloud.width; ++col) {
      const auto * point = cloud.data.data() + row * cloud.row_step + col * point_step;
      const bool more_points = col + 1 < cloud.width || row + 1 < cloud.height;
      const auto read = [&](std::optional<Iterator> & iterator, const PointField & field) {
          if (!iterator) {
            return readFloat(point + field.offset, swap_bytes);
          }
          const float value = **iterator;
          if (more_points) {
            ++(*iterator);
          }
          return value;
        };
      const float point_x = read(x, *x_field);
      const float point_y = read(y, *y_field);
      const float point_z = read(z, *z_field);
      const float point_intensity = intensity_field ? read(intensity, *intensity_field) : 0.0f;
      const auto cost = intensity_field ?
        intensityToCost(point_intensity, obstacle_threshold_, cost_threshold_) :
        nav2_costmap_2d::LETHAL_OBSTACLE;

      all_clear = all_clear && std::isfinite(point_intensity);
      if (cost == nav2_costmap_2d::NO_INFORMATION ||
        !std::isfinite(point_x) || !std::isfinite(point_y) || !std::isfinite(point_z))
      {
        all_clear = false;
        continue;
      }

      const auto world = cloud_to_global * tf2::Vector3(point_x, point_y, point_z);
      const double relative_z = robot_relative ? point_z : world.z() - robot_z;
      const double dx = world.x() - robot_x;
      const double dy = world.y() - robot_y;
      if (relative_z < min_rel_z_ || relative_z > max_rel_z_ || dx * dx + dy * dy > range_squared) {
        continue;
      }

      evaluated_point = true;
      all_clear = all_clear && cost == nav2_costmap_2d::FREE_SPACE;
      unsigned int mx, my;
      if (worldToMap(world.x(), world.y(), mx, my)) {
        const auto previous = getCost(mx, my);
        const auto updated = previous == nav2_costmap_2d::NO_INFORMATION ? cost :
          std::max(previous, cost);
        setCost(mx, my, updated);
        if (filter_isolated_lethal && updated == nav2_costmap_2d::LETHAL_OBSTACLE &&
          previous != nav2_costmap_2d::LETHAL_OBSTACLE)
        {
          lethal_cells.emplace_back(mx, my);
        }
      }
    }
  }
  if (filter_isolated_lethal && !lethal_cells.empty()) {
    const double radius_cells = isolated_lethal_neighbor_radius_ / resolution_;
    const double radius_cells_sq = radius_cells * radius_cells + 1e-9;
    const int cell_radius = std::max(1, static_cast<int>(std::ceil(radius_cells)));
    const int width = static_cast<int>(size_x_);
    const int height = static_cast<int>(size_y_);
    const auto downgrade_cost = static_cast<unsigned char>(isolated_lethal_downgrade_cost_);
    std::vector<std::pair<unsigned int, unsigned int>> to_downgrade;
    to_downgrade.reserve(lethal_cells.size());

    for (const auto & [mx, my] : lethal_cells) {
      const int cx = static_cast<int>(mx);
      const int cy = static_cast<int>(my);
      const int x0 = std::max(0, cx - cell_radius);
      const int x1 = std::min(width - 1, cx + cell_radius);
      const int y0 = std::max(0, cy - cell_radius);
      const int y1 = std::min(height - 1, cy + cell_radius);
      int neighbors = 0;
      for (int ny = y0; ny <= y1 && neighbors < isolated_lethal_min_neighbors_; ++ny) {
        const int dy = ny - cy;
        for (int nx = x0; nx <= x1 && neighbors < isolated_lethal_min_neighbors_; ++nx) {
          const int dx = nx - cx;
          if (dx == 0 && dy == 0) {
            continue;
          }
          if (static_cast<double>(dx * dx + dy * dy) > radius_cells_sq) {
            continue;
          }
          if (getCost(static_cast<unsigned int>(nx), static_cast<unsigned int>(ny)) ==
            nav2_costmap_2d::LETHAL_OBSTACLE)
          {
            ++neighbors;
          }
        }
      }
      if (neighbors < isolated_lethal_min_neighbors_) {
        to_downgrade.emplace_back(mx, my);
      }
    }

    for (const auto & [mx, my] : to_downgrade) {
      setCost(mx, my, downgrade_cost);
    }
  }
  clear_observation_ = all_clear && evaluated_point;
  return true;
}

void TerrainLocalCostmapLayer::updateCosts(
  nav2_costmap_2d::Costmap2D & master_grid,
  int min_i, int min_j, int max_i, int max_j)
{
  if (!enabled_) {
    return;
  }
  std::lock_guard<mutex_t> lock(*getMutex());
  if (combination_method_ == nav2_costmap_2d::CombinationMethod::Overwrite) {
    updateWithOverwrite(master_grid, min_i, min_j, max_i, max_j);
  } else {
    updateWithMax(master_grid, min_i, min_j, max_i, max_j);
  }
}

}  // namespace gmppi_local_planner

PLUGINLIB_EXPORT_CLASS(gmppi_local_planner::TerrainLocalCostmapLayer, nav2_costmap_2d::Layer)
