// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "geometry_msgs/msg/point.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"

namespace gmppi_local_planner::adapter
{

// The caller holds the costmap mutex while querying the map.
class CostmapGeometry
{
public:
  static bool isHardObstacle(unsigned char cost)
  {
    return cost == nav2_costmap_2d::LETHAL_OBSTACLE ||
           cost == nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
  }

  static bool isPointClear(const nav2_costmap_2d::Costmap2D & map, double wx, double wy)
  {
    unsigned int x, y;
    return map.worldToMap(wx, wy, x, y) && map.getCost(x, y) < nav2_costmap_2d::LETHAL_OBSTACLE;
  }

  static bool isPointHardClear(const nav2_costmap_2d::Costmap2D & map, double wx, double wy)
  {
    unsigned int x, y;
    return map.worldToMap(wx, wy, x, y) && !isHardObstacle(map.getCost(x, y));
  }

  // Check the transformed footprint vertices. The caller can check the center separately.
  static bool isFootprintClear(
    const nav2_costmap_2d::Costmap2D & map,
    const std::vector<geometry_msgs::msg::Point> & footprint, double wx, double wy, double yaw)
  {
    const double cosine = std::cos(yaw);
    const double sine = std::sin(yaw);
    for (const auto & corner : footprint) {
      if (!isPointHardClear(
          map, wx + corner.x * cosine - corner.y * sine, wy + corner.x * sine + corner.y * cosine))
      {
        return false;
      }
    }
    return true;
  }

  // Use a unit direction so the returned ray parameter is a distance.
  static double rayClearLength(
    const nav2_costmap_2d::Costmap2D & map,
    double start_x, double start_y, double dx, double dy, double max_range)
  {
    unsigned int mx, my;
    if (!map.worldToMap(start_x, start_y, mx, my)) {
      return 0.0;
    }
    int x = static_cast<int>(mx);
    int y = static_cast<int>(my);
    const double resolution = map.getResolution();
    // Visit each cell along the ray, including short crossings near grid corners.
    double entry = 0.0;
    while (entry < max_range) {
      if (x < 0 || y < 0 || static_cast<unsigned int>(x) >= map.getSizeInCellsX() ||
        static_cast<unsigned int>(y) >= map.getSizeInCellsY() ||
        isHardObstacle(map.getCost(x, y)))
      {
        return std::max(0.0, entry);
      }
      const double exit_x = cellExit(x, map.getOriginX(), start_x, dx, resolution);
      const double exit_y = cellExit(y, map.getOriginY(), start_y, dy, resolution);
      entry = std::min(exit_x, exit_y);
      if (exit_x <= exit_y) {
        x += dx > 0.0 ? 1 : -1;
      }
      if (exit_y <= exit_x) {
        y += dy > 0.0 ? 1 : -1;
      }
    }
    return max_range;
  }

  // Subdivide each interval between fixed offsets independently to preserve the ray spacing.
  static double corridorClearLength(
    const nav2_costmap_2d::Costmap2D & map,
    double origin_x, double origin_y, double heading, double half_width, double max_range,
    int lateral_intervals = 4)
  {
    const double dx = std::cos(heading);
    const double dy = std::sin(heading);
    double clearance = max_range;
    const auto cast = [&](double lateral) {
        clearance = rayClearLength(
          map, origin_x - lateral * dy, origin_y + lateral * dx, dx, dy, clearance);
      };
    double previous_offset = -half_width;
    cast(previous_offset);
    for (int i = 1; i <= lateral_intervals; ++i) {
      const double offset = half_width * (2.0 * i / lateral_intervals - 1.0);
      const double width = offset - previous_offset;
      const int steps = std::ceil(width / map.getResolution());
      for (int step = 1; step <= steps; ++step) {
        cast(previous_offset + width * step / steps);
      }
      previous_offset = offset;
    }
    return clearance;
  }

  // Return the distance from the start of the sweep to the first in-map hard obstacle.
  static std::optional<double> forwardBrakingClearance(
    const nav2_costmap_2d::Costmap2D & map,
    double origin_x, double origin_y, double heading, double half_width,
    double start_distance, double forward_step, int forward_steps)
  {
    const double cosine = std::cos(heading);
    const double sine = std::sin(heading);
    for (int i = 0; i <= forward_steps; ++i) {
      const double forward = start_distance + i * forward_step;
      for (int offset = -2; offset <= 2; ++offset) {
        const double lateral = half_width * (0.5 * offset);
        unsigned int x, y;
        if (map.worldToMap(
            origin_x + forward * cosine - lateral * sine,
            origin_y + forward * sine + lateral * cosine, x, y) &&
          isHardObstacle(map.getCost(x, y)))
        {
          return std::max(0.0, forward - start_distance);
        }
      }
    }
    return std::nullopt;
  }

private:
  static double cellExit(
    int cell, double grid_origin, double start, double direction, double resolution)
  {
    if (std::abs(direction) < 1e-12) {
      return std::numeric_limits<double>::infinity();
    }
    const double edge = grid_origin + (cell + (direction > 0.0)) * resolution;
    return (edge - start) / direction;
  }
};

}  // namespace gmppi_local_planner::adapter
