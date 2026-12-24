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

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "gmppi_local_planner/critics/terrain_25d_critic.hpp"
#include "gmppi_local_planner/omni_envelope_motion_model.hpp"
#include "gmppi_local_planner/tools/utils.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "tf2/utils.hpp"

namespace gmppi_local_planner::critics
{

namespace
{
bool isHardObstacle(unsigned char cost, bool track_unknown)
{
  return cost == nav2_costmap_2d::LETHAL_OBSTACLE ||
         cost == nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE ||
         (cost == nav2_costmap_2d::NO_INFORMATION && !track_unknown);
}
}  // namespace

void Terrain25DCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);
  getParam(weight_, "cost_weight", 3.0f);
  getParam(collision_cost_, "collision_cost", 1000000.0f);
  getParam(critical_cost_, "critical_cost", 250.0f);
  getParam(terrain_cost_weight_, "terrain_cost_weight", 4.0f);
  getParam(clearance_margin_, "clearance_margin", 0.45f);
  getParam(clearance_weight_, "clearance_weight", 6.0f);
  getParam(stair_clearance_scale_, "stair_clearance_scale", 0.25f);
  getParam(consider_footprint_, "consider_footprint", true);
  getParam(trajectory_point_step_, "trajectory_point_step", 2);
  getParam(power_, "cost_power", 1);
  getParam(near_goal_distance_, "near_goal_distance", 0.5f);

  auto getParentParam = parameters_handler_->getParamGetter(parent_name_);
  getParentParam(max_vertical_distance_, "max_vertical_distance", 1.2,
      ParameterType::DynamicShared);
}

void Terrain25DCritic::computeClearance(
  const nav2_costmap_2d::Costmap2D & costmap, float limit, bool track_unknown)
{
  const size_t width = costmap.getSizeInCellsX();
  const size_t height = costmap.getSizeInCellsY();
  const size_t stride = width + 2;
  const float axial = costmap.getResolution();
  const float diagonal = axial * std::sqrt(2.0f);
  const auto * cells = costmap.getCharMap();

  // A one-cell border keeps neighbor lookups inside the grid in both passes.
  lethal_distances_.assign(stride * (height + 2), limit);
  auto * distances = lethal_distances_.data();
  has_soft_terrain_ = false;
  for (size_t y = 0; y < height; ++y) {
    for (size_t x = 0; x < width; ++x) {
      const size_t i = (y + 1) * stride + x + 1;
      const auto cost = cells[y * width + x];
      const bool hard = isHardObstacle(cost, track_unknown);
      has_soft_terrain_ |= cost > 0 && cost < nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
      if (hard) {
        distances[i] = 0.0f;
      } else {
        const float orthogonal = std::min(distances[i - 1], distances[i - stride]);
        const float oblique = std::min(distances[i - stride - 1], distances[i - stride + 1]);
        distances[i] = std::min(limit, std::min(orthogonal + axial, oblique + diagonal));
      }
    }
  }
  for (size_t y = height; y > 0; --y) {
    for (size_t x = width; x > 0; --x) {
      const size_t i = y * stride + x;
      const float orthogonal = std::min(distances[i + 1], distances[i + stride]);
      const float oblique = std::min(distances[i + stride - 1], distances[i + stride + 1]);
      distances[i] = std::min(distances[i], std::min(orthogonal + axial, oblique + diagonal));
    }
  }
  cached_width_ = width;
  cached_height_ = height;
  cached_limit_ = limit;
  cached_track_unknown_ = track_unknown;
}

void Terrain25DCritic::score(CriticData & data)
{
  const size_t count = data.trajectories.x.shape(0);
  const size_t steps = data.trajectories.x.shape(1);
  if (!enabled_ || data.fail_flag || count == 0 || steps == 0) {
    return;
  }

  const auto & costmap = *costmap_ros_->getCostmap();
  const auto & footprint = costmap_ros_->getRobotFootprint();
  const auto * envelope_model =
    dynamic_cast<const OmniEnvelopeMotionModel *>(data.motion_model.get());
  const float v = std::max(0.0f, static_cast<float>(data.state.speed.linear.x));
  const float base_margin = std::max(0.0f, clearance_margin_);
  const float max_margin = base_margin + 0.28f;
  const float margin = envelope_model && envelope_model->isStairMode() ?
    base_margin * stair_clearance_scale_ :
    std::clamp(base_margin + 0.18f * v, base_margin, max_margin);
  const bool score_clearance = margin > 0.0f && clearance_weight_ > 0.0f &&
    !utils::withinPositionGoalTolerance(
    near_goal_distance_, data.state.pose.pose, data.goal, max_vertical_distance_);
  std::vector<std::array<float, 2>> offsets;
  std::array<std::array<float, 2>, 3> circles{};
  float circle_radius = 0.0f;
  float footprint_radius = 0.0f;
  float circumradius = 0.0f;
  if (consider_footprint_) {
    offsets.reserve(2 * footprint.size());
    for (size_t i = 0; i < footprint.size(); ++i) {
      const auto & corner = footprint[i];
      const auto & next = footprint[(i + 1) % footprint.size()];
      offsets.push_back({static_cast<float>(corner.x), static_cast<float>(corner.y)});
      offsets.push_back({
          static_cast<float>((corner.x + next.x) * 0.5),
          static_cast<float>((corner.y + next.y) * 0.5)});
    }
    for (const auto & corner : footprint) {
      footprint_radius = std::max(footprint_radius, static_cast<float>(std::hypot(corner.x, corner.y)));
    }
  }
  if (!offsets.empty()) {
    // Find an oriented bounding box along the principal axis of the vertices.
    double mean_x = 0.0, mean_y = 0.0;
    for (const auto & corner : footprint) {
      mean_x += corner.x;
      mean_y += corner.y;
    }
    mean_x /= footprint.size();
    mean_y /= footprint.size();
    double xx = 0.0, yy = 0.0, xy = 0.0;
    for (const auto & corner : footprint) {
      const double x = corner.x - mean_x;
      const double y = corner.y - mean_y;
      xx += x * x;
      yy += y * y;
      xy += x * y;
    }
    const double axis = 0.5 * std::atan2(2.0 * xy, xx - yy);
    const double c = std::cos(axis), s = std::sin(axis);
    double left = c * footprint.front().x + s * footprint.front().y;
    double bottom = -s * footprint.front().x + c * footprint.front().y;
    double right = left, top = bottom;
    for (const auto & corner : footprint) {
      const double along = c * corner.x + s * corner.y;
      const double across = -s * corner.x + c * corner.y;
      left = std::min(left, along);
      right = std::max(right, along);
      bottom = std::min(bottom, across);
      top = std::max(top, across);
    }
    // Each circle encloses one third of the box, including its corners.
    const double half_slice = (right - left) / (2.0 * circles.size());
    const double across = (top + bottom) * 0.5;
    circle_radius = std::hypot(half_slice, (top - bottom) * 0.5);
    for (size_t i = 0; i < circles.size(); ++i) {
      const double along = left + (2 * i + 1) * half_slice;
      circles[i] = {static_cast<float>(c * along - s * across),
        static_cast<float>(s * along + c * across)};
      circumradius = std::max(
        circumradius, static_cast<float>(std::hypot(along, across)) + circle_radius);
    }
  }

  const size_t width = costmap.getSizeInCellsX();
  const size_t height = costmap.getSizeInCellsY();
  const double resolution = costmap.getResolution();
  const double min_x = costmap.getOriginX();
  const double min_y = costmap.getOriginY();
  const double inverse_resolution = 1.0 / resolution;
  const size_t stride = width + 2;
  const auto * cells = costmap.getCharMap();
  const bool track_unknown = costmap_ros_->getLayeredCostmap()->isTrackingUnknown();
  // The existing octile field can overestimate Euclidean distance by 8.24%.
  // Include the displacement from snapping the two query points to grid cells.
  constexpr float octile_ratio = 1.082393f;
  const float cell_diagonal = resolution * std::sqrt(2.0);
  const float collision_reach = octile_ratio * circumradius + cell_diagonal;
  const float footprint_reach = octile_ratio * footprint_radius + cell_diagonal;
  const float clearance_reach = score_clearance ?
    footprint_reach + margin : 0.0f;
  const float limit = std::max(collision_reach, clearance_reach) + resolution;
  // The controller holds the costmap lock across all iterations.
  if (data.iteration == 0 || width != cached_width_ || height != cached_height_ ||
    limit != cached_limit_ || track_unknown != cached_track_unknown_ || lethal_distances_.empty())
  {
    computeClearance(costmap, limit, track_unknown);
  }
  const auto * distances = lethal_distances_.data();
  const double bounds_radius = circumradius * inverse_resolution;
  const double circle_grid_radius = circle_radius * inverse_resolution;
  const auto in_bounds = [&](double x, double y) {
      return x >= 0.0 && y >= 0.0 && x < width && y < height;
    };

  struct PoseCost
  {
    unsigned char terrain;
    float distance;
    bool collided;
  };
  const auto evaluate = [&](float x, float y, float yaw, bool soft) -> PoseCost {
      const double gx = (x - min_x) * inverse_resolution;
      const double gy = (y - min_y) * inverse_resolution;
      if (!in_bounds(gx, gy)) {
        return {0, margin, true};
      }
      const auto mx = static_cast<size_t>(gx), my = static_cast<size_t>(gy);
      const float center_distance = distances[(my + 1) * stride + mx + 1];
      if (center_distance == 0.0f) {
        return {0, margin, true};
      }
      const bool near_edge = gx < bounds_radius || gy < bounds_radius ||
        gx + bounds_radius >= width || gy + bounds_radius >= height;
      const bool check_circles = circle_radius > 0.0f &&
        (center_distance <= collision_reach || near_edge);
      const bool sample_terrain = soft && has_soft_terrain_;
      const bool sample_clearance = soft && score_clearance && center_distance < clearance_reach;
      PoseCost pose{0, margin, false};
      if (sample_terrain) {
        const auto cell = cells[my * width + mx];
        pose.terrain = cell < nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE ? cell : 0;
      }
      if (sample_clearance) {
        pose.distance = std::min(margin, center_distance);
      }
      const bool check_samples = center_distance <= footprint_reach;
      if (!check_circles && ((!sample_terrain && !sample_clearance) || offsets.empty())) {
        return pose;
      }
      const double c = std::cos(yaw) * inverse_resolution;
      const double s = std::sin(yaw) * inverse_resolution;
      if (check_circles) {
        for (const auto & [dx, dy] : circles) {
          const double cx = gx + dx * c - dy * s;
          const double cy = gy + dx * s + dy * c;
          if (near_edge && (!in_bounds(cx, cy) || (!track_unknown &&
            (cx < circle_grid_radius || cy < circle_grid_radius ||
            cx + circle_grid_radius >= width || cy + circle_grid_radius >= height))))
          {
            return {0, margin, true};
          }
          const auto ix = static_cast<size_t>(cx), iy = static_cast<size_t>(cy);
          if (distances[(iy + 1) * stride + ix + 1] < circle_radius) {
            return {0, margin, true};
          }
        }
      }
      // Retain the vertex and midpoint checks already used for soft costs.
      // They also catch occupied boundary cells missed by the sampled octile field.
      if (sample_terrain || sample_clearance || check_samples) {
        for (const auto & [dx, dy] : offsets) {
          const double fx = gx + dx * c - dy * s;
          const double fy = gy + dx * s + dy * c;
          if (in_bounds(fx, fy)) {
            const auto ix = static_cast<size_t>(fx), iy = static_cast<size_t>(fy);
            const float distance = distances[(iy + 1) * stride + ix + 1];
            if (distance == 0.0f) {
              return {0, margin, true};
            }
            if (sample_terrain) {
              const auto cell = cells[iy * width + ix];
              if (cell < nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE) {
                pose.terrain = std::max(pose.terrain, cell);
              }
            }
            if (sample_clearance) {
              pose.distance = std::min(pose.distance, distance);
            }
          }
        }
      }
      return pose;
    };

  const auto & current = data.state.pose.pose;
  const bool recovering = evaluate(
    current.position.x, current.position.y, tf2::getYaw(current.orientation), false).collided;
  // Give a footprint already in collision time to clear a cell at low speed.
  constexpr float escape_window = 0.60f;
  const size_t point_step = recovering ? 1 : std::max(1, trajectory_point_step_);
  const float inverse_steps = 1.0f / static_cast<float>(steps);
  bool all_collide = true;
  for (size_t i = 0; i < count; ++i) {
    bool collided = false;
    bool escaped = !recovering;
    float cost = 0.0f;
    size_t next_soft_point = 0;
    for (size_t point = 0; point < steps; ++point) {
      const bool sample_soft = point == next_soft_point;
      next_soft_point += sample_soft ? point_step : 0;
      const auto pose = evaluate(
        data.trajectories.x(i, point), data.trajectories.y(i, point),
        data.trajectories.yaws(i, point), sample_soft);
      const bool in_escape_window = recovering && point * data.model_dt < escape_window;
      // Average the time-integrated soft terms over the prediction horizon.
      if (pose.collided) {
        if (in_escape_window) {
          cost += critical_cost_ * inverse_steps;
          continue;
        }
        collided = true;
        break;
      }
      escaped |= !in_escape_window;
      if (!sample_soft) {
        continue;
      }
      const float dt_scale = std::min(point_step, steps - point) * inverse_steps;
      cost += terrain_cost_weight_ * (pose.terrain / 252.0f) * dt_scale;
      if (score_clearance && pose.distance < margin) {
        const float proximity = 1.0f - pose.distance / margin;
        cost += clearance_weight_ * proximity * proximity * dt_scale;
      }
    }
    if (collided || !escaped) {
      cost = collision_cost_;
    } else {
      all_collide = false;
    }
    const float weighted_cost = weight_ * cost;
    data.costs(i) += power_ > 1 ? std::pow(weighted_cost,
        static_cast<float>(power_)) : weighted_cost;
  }
  data.fail_flag = all_collide;
}

}  // namespace gmppi_local_planner::critics

#include "pluginlib/class_list_macros.hpp"

PLUGINLIB_EXPORT_CLASS(
  gmppi_local_planner::critics::Terrain25DCritic,
  gmppi_local_planner::CriticFunction)
