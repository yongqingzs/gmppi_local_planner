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
#include <cmath>

#include "mppi_local_planner/critics/terrain_25d_critic.hpp"
#include "mppi_local_planner/d1m_turn_feasible_motion_model.hpp"
#include "mppi_local_planner/tools/utils.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "tf2/utils.hpp"

namespace mppi_local_planner::critics
{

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
  const nav2_costmap_2d::Costmap2D & costmap, float margin)
{
  const size_t width = costmap.getSizeInCellsX();
  const size_t height = costmap.getSizeInCellsY();
  const size_t stride = width + 2;
  const float axial = costmap.getResolution();
  const float diagonal = axial * std::sqrt(2.0f);
  const auto * cells = costmap.getCharMap();

  // A one-cell border keeps neighbor lookups inside the grid in both passes.
  lethal_distances_.assign(stride * (height + 2), margin);
  auto * distances = lethal_distances_.data();
  for (size_t y = 0; y < height; ++y) {
    for (size_t x = 0; x < width; ++x) {
      const size_t i = (y + 1) * stride + x + 1;
      if (cells[y * width + x] == nav2_costmap_2d::LETHAL_OBSTACLE) {
        distances[i] = 0.0f;
      } else {
        const float orthogonal = std::min(distances[i - 1], distances[i - stride]);
        const float oblique = std::min(distances[i - stride - 1], distances[i - stride + 1]);
        distances[i] = std::min(margin, std::min(orthogonal + axial, oblique + diagonal));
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
  const auto * d1m_model =
    dynamic_cast<const D1MTurnFeasibleMotionModel *>(data.motion_model.get());
  const float v = std::max(0.0f, static_cast<float>(data.state.speed.linear.x));
  const float base_margin = std::min(clearance_margin_, 0.45f);
  const float max_margin = std::max(clearance_margin_, 1.05f);
  const float margin = d1m_model && d1m_model->isStairMode() ?
    clearance_margin_ * stair_clearance_scale_ :
    std::clamp(base_margin + 0.30f * v, base_margin, max_margin);
  const bool score_clearance = margin > 0.0f && clearance_weight_ > 0.0f &&
    !utils::withinPositionGoalTolerance(
    near_goal_distance_, data.state.pose.pose, data.goal, max_vertical_distance_);
  if (score_clearance) {
    computeClearance(costmap, margin);
  }

  const size_t width = costmap.getSizeInCellsX();
  const auto * cells = costmap.getCharMap();
  const bool track_unknown = costmap_ros_->getLayeredCostmap()->isTrackingUnknown();
  struct PoseCost
  {
    unsigned char terrain{0};
    float distance;
    bool collided{false};
  };
  const auto evaluate = [&](float x, float y, float yaw) {
      PoseCost pose{0, margin, false};
      const auto sample = [&](float wx, float wy) {
          unsigned int mx, my;
          const bool in_map = costmap.worldToMap(wx, wy, mx, my);
          const auto cost = in_map ? cells[my * width + mx] : nav2_costmap_2d::NO_INFORMATION;
          if (cost == nav2_costmap_2d::LETHAL_OBSTACLE ||
            cost == nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE ||
            (cost == nav2_costmap_2d::NO_INFORMATION && !track_unknown))
          {
            pose.collided = true;
          } else if (cost != nav2_costmap_2d::NO_INFORMATION) {
            pose.terrain = std::max(pose.terrain, cost);
          }
          if (in_map && score_clearance) {
            const size_t index = (static_cast<size_t>(my) + 1) * (width + 2) + mx + 1;
            pose.distance = std::min(pose.distance, lethal_distances_[index]);
          }
        };
      sample(x, y);
      if (consider_footprint_ && !pose.collided) {
        const float cosine = std::cos(yaw);
        const float sine = std::sin(yaw);
        const auto sample_offset = [&](float dx, float dy) {
            sample(x + dx * cosine - dy * sine, y + dx * sine + dy * cosine);
          };
        for (size_t i = 0; i < footprint.size() && !pose.collided; ++i) {
          const auto & corner = footprint[i];
          sample_offset(corner.x, corner.y);
          if (!pose.collided) {
            // Check between corners with a fixed number of lookups per footprint edge.
            const auto & next = footprint[(i + 1) % footprint.size()];
            sample_offset((corner.x + next.x) * 0.5, (corner.y + next.y) * 0.5);
          }
        }
      }
      return pose;
    };

  const auto & current = data.state.pose.pose;
  const bool recovering = evaluate(
    current.position.x, current.position.y, tf2::getYaw(current.orientation)).collided;
  // Match CostCritic's bounded escape window for a footprint already in collision.
  constexpr float escape_window = 0.30f;
  const size_t point_step = recovering ? 1 : std::max(1, trajectory_point_step_);
  const float inverse_steps = 1.0f / static_cast<float>(steps);
  bool all_collide = true;
  for (size_t i = 0; i < count; ++i) {
    bool collided = false;
    bool escaped = !recovering;
    float cost = 0.0f;
    for (size_t point = 0; point < steps; point += point_step) {
      const auto pose = evaluate(
        data.trajectories.x(i, point), data.trajectories.y(i, point),
        data.trajectories.yaws(i, point));
      const bool in_escape_window = recovering && point * data.model_dt < escape_window;
      // Average the time-integrated soft terms over the prediction horizon.
      const float dt_scale = std::min(point_step, steps - point) * inverse_steps;
      if (pose.collided) {
        if (in_escape_window) {
          cost += critical_cost_ * dt_scale;
          continue;
        }
        collided = true;
        break;
      }
      escaped |= !in_escape_window;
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

}  // namespace mppi_local_planner::critics

#include "pluginlib/class_list_macros.hpp"

PLUGINLIB_EXPORT_CLASS(
  mppi_local_planner::critics::Terrain25DCritic,
  mppi_local_planner::CriticFunction)
