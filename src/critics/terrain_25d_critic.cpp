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
// Coordinates are in cells. The tolerance handles roundoff at exact contact.
constexpr double contact_epsilon = 1e-6;
constexpr double full_turn = 6.2831853071795864769;
// The octile field can overestimate Euclidean distance by up to 8.24%.
constexpr float octile_ratio = 1.082393f;
using Polygon = std::vector<std::array<double, 2>>;

float computeFootprintLength(const std::vector<geometry_msgs::msg::Point> & footprint)
{
  if (footprint.empty()) {
    return 1.0f;
  }
  double min_x = footprint.front().x;
  double max_x = min_x;
  for (const auto & corner : footprint) {
    min_x = std::min(min_x, corner.x);
    max_x = std::max(max_x, corner.x);
  }
  const double length = max_x - min_x;
  return (models::detail::isFiniteDouble(length) && length > 0.0) ?
         static_cast<float>(length) : 1.0f;
}

bool overlapsBox(const Polygon & polygon, double x, double y, double half_size)
{
  bool inside = false;
  for (size_t i = 0, j = polygon.size() - 1; i < polygon.size(); j = i++) {
    const auto & [ax, ay] = polygon[j];
    const auto & [bx, by] = polygon[i];
    const double dx = bx - ax, dy = by - ay;
    // Segment/box SAT: the two box axes and the segment normal.
    if (std::max(ax, bx) >= x - half_size && std::min(ax, bx) <= x + half_size &&
      std::max(ay, by) >= y - half_size && std::min(ay, by) <= y + half_size &&
      std::abs(dx * (y - ay) - dy * (x - ax)) <= half_size * (std::abs(dx) + std::abs(dy)))
    {
      return true;
    }
    // If no edge crosses the box, a contained box has its center inside.
    if ((ay > y) != (by > y) && x < ax + (y - ay) * dx / dy) {
      inside = !inside;
    }
  }
  return inside;
}

std::vector<geometry_msgs::msg::Point> insetFootprint(
  const std::vector<geometry_msgs::msg::Point> & footprint, double padding)
{
  if (padding <= 0.0) {
    return footprint;
  }

  double area = 0.0;
  for (size_t i = 0; i < footprint.size(); ++i) {
    const auto & a = footprint[i];
    const auto & b = footprint[(i + 1) % footprint.size()];
    area += a.x * b.y - a.y * b.x;
  }
  if (area == 0.0) {
    return footprint;
  }
  const double winding = std::copysign(1.0, area);
  auto inset = footprint;
  for (size_t i = 0; i < footprint.size(); ++i) {
    const auto & a = footprint[i];
    const auto & b = footprint[(i + 1) % footprint.size()];
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double length = std::hypot(dx, dy);
    if (length == 0.0) {
      continue;
    }
    const auto signed_distance = [&](const auto & point) {
        return winding * (dx * (point.y - a.y) - dy * (point.x - a.x)) / length;
      };
    // Retain a concave footprint or one that cannot support the requested inset.
    if (std::any_of(footprint.begin(), footprint.end(), [&](const auto & point) {
        return signed_distance(point) < -1e-9;
      }))
    {
      return footprint;
    }

    std::vector<geometry_msgs::msg::Point> clipped;
    auto previous = inset.back();
    double previous_distance = signed_distance(previous) - padding;
    for (const auto & point : inset) {
      const double distance = signed_distance(point) - padding;
      if ((previous_distance >= 0.0) != (distance >= 0.0)) {
        const double t = previous_distance / (previous_distance - distance);
        auto intersection = previous;
        intersection.x += t * (point.x - previous.x);
        intersection.y += t * (point.y - previous.y);
        clipped.push_back(intersection);
      }
      if (distance >= 0.0) {
        clipped.push_back(point);
      }
      previous = point;
      previous_distance = distance;
    }
    if (clipped.size() < 3) {
      return footprint;
    }
    inset.swap(clipped);
  }
  return inset;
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
  getParam(consider_footprint_, "consider_footprint", true);
  getParam(trajectory_point_step_, "trajectory_point_step", 2);
  getParam(power_, "cost_power", 1);
  getParam(lazy_exact_fallback_ratio_, "lazy_exact_fallback_ratio", 0.05f);
  getParam(soft_footprint_padding_, "soft_footprint_padding", 0.05f);
  getParam(soft_padding_cost_, "soft_padding_cost", 6.0f);
  getParam(near_goal_distance_, "near_goal_distance", 0.5f);

  auto getParentParam = parameters_handler_->getParamGetter(parent_name_);
  getParentParam(max_vertical_distance_, "max_vertical_distance", 1.2,
      ParameterType::DynamicShared);
}

void Terrain25DCritic::updateBroadFootprint(
  const std::vector<geometry_msgs::msg::Point> & footprint)
{
  if (broad_initialized_ &&
    consider_footprint_ == broad_cached_consider_footprint_ &&
    std::equal(footprint.begin(), footprint.end(), broad_cached_footprint_.begin(),
    broad_cached_footprint_.end(), [](const auto & a, const auto & b) {
      return a.x == b.x && a.y == b.y;
    }))
  {
    return;
  }

  broad_initialized_ = true;
  broad_cached_consider_footprint_ = consider_footprint_;
  broad_cached_footprint_ = footprint;
  broad_offsets_.clear();
  broad_circles_ = {};
  broad_circle_radius_ = 0.0f;
  broad_footprint_radius_ = 0.0f;
  broad_circumradius_ = 0.0f;
  footprint_length_ = computeFootprintLength(footprint);

  if (consider_footprint_) {
    broad_offsets_.reserve(2 * footprint.size());
    for (size_t i = 0; i < footprint.size(); ++i) {
      const auto & corner = footprint[i];
      const auto & next = footprint[(i + 1) % footprint.size()];
      broad_offsets_.push_back({static_cast<float>(corner.x), static_cast<float>(corner.y)});
      broad_offsets_.push_back({
          static_cast<float>((corner.x + next.x) * 0.5),
          static_cast<float>((corner.y + next.y) * 0.5)});
    }
    for (const auto & corner : footprint) {
      broad_footprint_radius_ = std::max(broad_footprint_radius_,
          static_cast<float>(std::hypot(corner.x, corner.y)));
    }
  }
  if (!broad_offsets_.empty()) {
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
    const double half_slice = (right - left) / (2.0 * broad_circles_.size());
    const double across = (top + bottom) * 0.5;
    broad_circle_radius_ = std::hypot(half_slice, (top - bottom) * 0.5);
    for (size_t i = 0; i < broad_circles_.size(); ++i) {
      const double along = left + (2 * i + 1) * half_slice;
      broad_circles_[i] = {static_cast<float>(c * along - s * across),
        static_cast<float>(s * along + c * across)};
      broad_circumradius_ = std::max(
        broad_circumradius_, static_cast<float>(std::hypot(along, across)) + broad_circle_radius_);
    }
  }
}

void Terrain25DCritic::updateFootprint(
  const std::vector<geometry_msgs::msg::Point> & footprint, double resolution)
{
  if (resolution == footprint_resolution_ && soft_footprint_padding_ == cached_padding_ &&
    std::equal(footprint.begin(), footprint.end(), cached_footprint_.begin(),
    cached_footprint_.end(), [](const auto & a, const auto & b) {
      return a.x == b.x && a.y == b.y;
    }))
  {
    return;
  }

  footprint_resolution_ = resolution;
  cached_padding_ = soft_footprint_padding_;
  cached_footprint_ = footprint;
  inner_footprint_ = insetFootprint(footprint, soft_footprint_padding_);
  inner_radius_ = 0.0;
  inner_offsets_.clear();
  Polygon polygon(inner_footprint_.size());
  for (size_t i = 0; i < inner_footprint_.size(); ++i) {
    const auto & corner = inner_footprint_[i];
    const auto & next = inner_footprint_[(i + 1) % inner_footprint_.size()];
    polygon[i] = {corner.x / resolution, corner.y / resolution};
    inner_radius_ = std::max(inner_radius_, std::hypot(corner.x, corner.y));
    inner_offsets_.push_back({static_cast<float>(corner.x), static_cast<float>(corner.y)});
    inner_offsets_.push_back({
        static_cast<float>((corner.x + next.x) * 0.5),
        static_cast<float>((corner.y + next.y) * 0.5)});
  }
  footprint_contains_origin_ = overlapsBox(polygon, 0.0, 0.0, 0.0);

  const double yaw_step = full_turn / yaw_bins_;
  const double radius = inner_radius_ / resolution;
  // Relative to the anchor cell center, the pose can shift by half a cell on
  // each axis. Yaw rounding moves any point by at most 2R sin(yaw_step / 4).
  // At 5 cm resolution and R = 62 cm these add 2.5 + 2.7 cm per axis to
  // candidate cells only. Exact cell-box overlap below removes this margin.
  const double half_size = 1.0 + 2.0 * radius * std::sin(yaw_step / 4.0) + contact_epsilon;
  Polygon rotated(polygon.size());
  for (size_t bin = 0; bin < yaw_bins_; ++bin) {
    auto & mask = footprint_masks_[bin];
    mask.words.clear();
    const double c = std::cos(bin * yaw_step), s = std::sin(bin * yaw_step);
    double left = radius, right = -radius, bottom = radius, top = -radius;
    for (size_t i = 0; i < polygon.size(); ++i) {
      const auto & [x, y] = polygon[i];
      const double rx = c * x - s * y, ry = s * x + c * y;
      rotated[i] = {rx, ry};
      left = std::min(left, rx);
      right = std::max(right, rx);
      bottom = std::min(bottom, ry);
      top = std::max(top, ry);
    }
    mask.x = std::ceil(left - half_size);
    mask.y = std::ceil(bottom - half_size);
    const int last_x = std::floor(right + half_size), last_y = std::floor(top + half_size);
    mask.rows = last_y - mask.y + 1;
    mask.words_per_row = (last_x - mask.x) / 64 + 1;
    mask.words.reserve(static_cast<size_t>(mask.rows) * mask.words_per_row);
    for (int y = mask.y; y <= last_y; ++y) {
      for (int x = mask.x; x <= last_x; x += 64) {
        uint64_t bits = 0;
        for (int dx = 0; dx < 64 && x + dx <= last_x; ++dx) {
          if (overlapsBox(rotated, x + dx, y, half_size)) {
            bits |= uint64_t{1} << dx;
          }
        }
        mask.words.push_back(bits);
      }
    }
  }
}

void Terrain25DCritic::packObstacles(
  const nav2_costmap_2d::Costmap2D & costmap, bool track_unknown)
{
  const size_t width = costmap.getSizeInCellsX(), height = costmap.getSizeInCellsY();
  // Zero sentinels allow an unaligned read across either end of a row.
  // Exact rotated bounds handle a footprint leaving a non-unknown map.
  obstacle_stride_ = (width + 63) / 64 + 2;
  obstacle_words_.assign(height * obstacle_stride_, 0);
  const auto * cells = costmap.getCharMap();
  for (size_t y = 0; y < height; ++y) {
    auto * row = obstacle_words_.data() + y * obstacle_stride_ + 1;
    for (size_t x = 0; x < width; x += 64) {
      uint64_t bits = 0;
      const size_t count = std::min(size_t{64}, width - x);
      for (size_t bit = 0; bit < count; ++bit) {
        bits |= static_cast<uint64_t>(isHardObstacle(cells[x + bit], track_unknown)) << bit;
      }
      row[x / 64] = bits;
    }
    cells += width;
  }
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
  has_hard_obstacles_ = false;
  has_soft_terrain_ = false;
  for (size_t y = 0; y < height; ++y) {
    for (size_t x = 0; x < width; ++x) {
      const size_t i = (y + 1) * stride + x + 1;
      const auto cost = cells[y * width + x];
      const bool hard = isHardObstacle(cost, track_unknown);
      has_soft_terrain_ |= cost > 0 && cost < nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
      if (hard) {
        has_hard_obstacles_ = true;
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

template<bool Exact, typename Evaluate>
size_t Terrain25DCritic::scoreBatch(
  const CriticData & data, const Evaluate & evaluate_pose, float clearance_weight, float margin,
  float escape_window, bool check_exact)
{
  static_assert(decltype(data.trajectories.x)::static_layout == xt::layout_type::row_major);
  const size_t total_count = data.trajectories.x.shape(0);
  const size_t active_count =
    (data.active_batch_size > 0 && data.active_batch_size < total_count) ?
    data.active_batch_size : total_count;
  const size_t count = Exact ? collided_rollouts_.size() : active_count;
  const size_t steps = data.trajectories.x.shape(1);
  const auto & current = data.state.pose.pose;
  const bool recovering = evaluate_pose(
      current.position.x, current.position.y,
      static_cast<float>(tf2::getYaw(current.orientation)), false).collided;
  const size_t point_step = recovering ? 1 : std::max(1, trajectory_point_step_);
  const float inverse_steps = 1.0f / static_cast<float>(steps);
  size_t feasible_count = 0;
  for (size_t index = 0; index < count; ++index) {
    const size_t i = Exact ? collided_rollouts_[index] : index;
    const auto * x = &data.trajectories.x(i, 0);
    const auto * y = &data.trajectories.y(i, 0);
    const auto * yaws = &data.trajectories.yaws(i, 0);
    bool collided = false;
    bool escaped = !recovering;
    float cost = 0.0f;
    size_t next_soft_point = 0;
    for (size_t point = 0; point < steps; ++point) {
      const bool sample_soft = point == next_soft_point;
      next_soft_point += sample_soft ? point_step : 0;
      const auto pose = evaluate_pose(x[point], y[point], yaws[point], sample_soft);
      const bool in_escape_window = recovering && point * data.model_dt < escape_window;
      // Average the time-integrated soft terms over the prediction horizon.
      if (pose.collided) {
        // Resolve broad-phase contacts before applying the recovery window.
        if (!Exact && check_exact) {
          collided = true;
          break;
        }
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
      if constexpr (Exact) {
        cost += soft_padding_cost_ * pose.padding * dt_scale;
      }
      cost += terrain_cost_weight_ * (pose.terrain / 252.0f) * dt_scale;
      if (clearance_weight > 0.0f && pose.distance < margin) {
        const float proximity = 1.0f - pose.distance / margin;
        cost += clearance_weight * proximity * proximity * dt_scale;
      }
    }
    if (collided || !escaped) {
      if constexpr (Exact) {
        // The broad phase already assigned the collision cost.
        continue;
      } else {
        collided_rollouts_.push_back(i);
        cost = collision_cost_;
      }
    } else {
      feasible_flags_[i] = 1;
      ++feasible_count;
    }
    const float weighted_cost = weight_ * cost;
    batch_costs_[i] = power_ > 1 ? std::pow(weighted_cost,
          static_cast<float>(power_)) : weighted_cost;
  }
  return feasible_count;
}

void Terrain25DCritic::score(CriticData & data)
{
  const size_t total_count = data.trajectories.x.shape(0);
  const size_t steps = data.trajectories.x.shape(1);
  if (!enabled_ || data.fail_flag || total_count == 0 || steps == 0) {
    return;
  }
  const size_t active_count =
    (data.active_batch_size > 0 && data.active_batch_size < total_count) ?
    data.active_batch_size : total_count;

  const auto & costmap = *costmap_ros_->getCostmap();
  const auto & footprint = costmap_ros_->getRobotFootprint();
  const float profile_clearance_scale =
    data.motion_profile ? data.motion_profile->clearance_scale : 1.0f;
  const float v = std::max(0.0f, static_cast<float>(data.state.speed.linear.x));
  const float base_margin = std::max(0.0f, clearance_margin_);
  const float max_margin = base_margin + 0.28f;
  const float margin = profile_clearance_scale < 1.0f ?
    base_margin * profile_clearance_scale :
    std::clamp(base_margin + 0.18f * v, base_margin, max_margin) * profile_clearance_scale;
  const bool score_clearance = margin > 0.0f && clearance_weight_ > 0.0f &&
    !utils::withinPositionGoalTolerance(
    near_goal_distance_, data.state.pose.pose, data.goal, max_vertical_distance_);
  const float speed = std::hypot(
    static_cast<float>(data.state.speed.linear.x), static_cast<float>(data.state.speed.linear.y));
  const float clearance_scale = 0.20f + 0.80f * std::clamp(speed / 1.0f, 0.0f, 1.0f);
  const float clearance_weight = score_clearance ? clearance_weight_ * clearance_scale : 0.0f;

  updateBroadFootprint(footprint);
  const auto & offsets = broad_offsets_;
  const auto & circles = broad_circles_;
  const float circle_radius = broad_circle_radius_;
  const float footprint_radius = broad_footprint_radius_;
  const float circumradius = broad_circumradius_;

  const size_t width = costmap.getSizeInCellsX();
  const size_t height = costmap.getSizeInCellsY();
  const double resolution = costmap.getResolution();
  const double min_x = costmap.getOriginX();
  const double min_y = costmap.getOriginY();
  const double inverse_resolution = 1.0 / resolution;
  const size_t stride = width + 2;
  const auto * cells = costmap.getCharMap();
  const bool track_unknown = costmap_ros_->getLayeredCostmap()->isTrackingUnknown();
  // Include the displacement from snapping the two query points to grid cells.
  const float cell_diagonal = resolution * std::sqrt(2.0);
  const float collision_reach = octile_ratio * circumradius + cell_diagonal;
  const float footprint_reach = octile_ratio * footprint_radius + cell_diagonal;
  const float clearance_reach = score_clearance ?
    footprint_reach + margin : 0.0f;
  const float limit = std::max(collision_reach, clearance_reach) + resolution;
  // The controller holds the costmap lock across all iterations.
  const bool map_changed = data.iteration == 0 || data.solve_sequence != cached_solve_sequence_ ||
    width != cached_width_ || height != cached_height_ || resolution != cached_resolution_ ||
    min_x != cached_origin_x_ || min_y != cached_origin_y_ ||
    track_unknown != cached_track_unknown_ || lethal_distances_.empty();
  if (map_changed) {
    obstacles_packed_ = false;
    cached_solve_sequence_ = data.solve_sequence;
    cached_resolution_ = resolution;
    cached_origin_x_ = min_x;
    cached_origin_y_ = min_y;
  }
  if (map_changed || limit != cached_limit_) {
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
  // Keep the three-circle check inlined in the trajectory loop.
  const auto evaluate = [&](float x, float y, float yaw, bool soft)
  __attribute__((always_inline))->PoseCost {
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

  batch_costs_.resize(total_count);
  feasible_flags_.assign(active_count, 0);
  collided_rollouts_.clear();
  collided_rollouts_.reserve(active_count);
  // Keep the legacy parameter as an enable switch. A negative value disables exact checking.
  const bool check_exact = consider_footprint_ && footprint.size() >= 3 &&
    lazy_exact_fallback_ratio_ >= 0.0f;
  // Scale recovery time with footprint length over the active speed cap.
  const float raw_v_cap = data.motion_profile ? data.motion_profile->constraints.vx_max : 1.0f;
  const float v_cap = models::detail::isFiniteFloat(raw_v_cap) ? raw_v_cap : 1.0f;
  const float escape_window = std::clamp(
    footprint_length_ / std::max(v_cap, 0.5f), 0.60f, 1.40f);
  size_t feasible_count = scoreBatch<false>(
    data, evaluate, clearance_weight, margin, escape_window, check_exact);
  used_exact_fallback_ = check_exact && feasible_count < active_count;
  if (used_exact_fallback_) {
    feasible_count += scoreExact(
      data, clearance_weight, margin, footprint_reach, clearance_reach, escape_window);
  }
  float * __restrict__ costs_ptr = data.costs.data();
  for (size_t i = 0; i < active_count; ++i) {
    costs_ptr[i] += batch_costs_[i];
  }
  if (active_count == total_count) {
    if (data.deterministic_start_row > 0 && data.deterministic_start_row < total_count) {
      size_t det_feasible = 0;
      for (size_t i = data.deterministic_start_row; i < total_count; ++i) {
        det_feasible += feasible_flags_[i];
      }
      data.deterministic_feasible_count = det_feasible;
    } else {
      data.deterministic_feasible_count = 0;
    }
    data.fail_flag = feasible_count == 0;
  } else {
    data.fail_flag = (feasible_count + data.deterministic_feasible_count) == 0;
  }
}

size_t Terrain25DCritic::scoreExact(
  const CriticData & data, float clearance_weight, float margin, float footprint_reach,
  float clearance_reach, float escape_window)
{
  const auto & costmap = *costmap_ros_->getCostmap();
  const auto & footprint = costmap_ros_->getRobotFootprint();
  const size_t width = cached_width_, height = cached_height_;
  const double resolution = cached_resolution_, inverse_resolution = 1.0 / resolution;
  const double min_x = cached_origin_x_, min_y = cached_origin_y_;
  const size_t stride = width + 2;
  const auto * cells = costmap.getCharMap();
  const auto * distances = lethal_distances_.data();
  const bool track_unknown = cached_track_unknown_;
  const float cell_diagonal = resolution * std::sqrt(2.0);
  const auto in_bounds = [&](double x, double y) {
      return x >= 0.0 && y >= 0.0 && x < width && y < height;
    };

  const bool score_clearance = clearance_weight > 0.0f;

  updateFootprint(footprint, resolution);
  if (has_hard_obstacles_ && !obstacles_packed_) {
    packObstacles(costmap, track_unknown);
    obstacles_packed_ = true;
  }
  const double inner_bounds_radius = inner_radius_ * inverse_resolution + contact_epsilon;
  Polygon rotated(inner_footprint_.size());
  const float padding_cost = soft_footprint_padding_ > 0.0f ? soft_padding_cost_ : 0.0f;
  const float padding_reach =
    octile_ratio * (inner_radius_ + std::max(0.0f, soft_footprint_padding_)) + cell_diagonal;
  const float half_cell = 0.5 * resolution;
  // Bilinear interpolation of the cell-centered field gives sub-cell distances.
  const auto sampleDistance = [&](double gx, double gy) {
      const double x = gx - 0.5, y = gy - 0.5;
      const auto ix = static_cast<std::ptrdiff_t>(std::floor(x));
      const auto iy = static_cast<std::ptrdiff_t>(std::floor(y));
      const float tx = x - ix, ty = y - iy;
      const auto * row = distances + (iy + 1) * stride + (ix + 1);
      const float a = row[0] + tx * (row[1] - row[0]);
      const float b = row[stride] + tx * (row[stride + 1] - row[stride]);
      return a + ty * (b - a);
    };
  struct ExactPoseCost
  {
    unsigned char terrain;
    float distance;
    bool collided;
    float padding{0.0f};
  };
  const auto evaluate_exact = [&](float x, float y, float yaw, bool soft) -> ExactPoseCost {
      const double gx = (x - min_x) * inverse_resolution;
      const double gy = (y - min_y) * inverse_resolution;
      if (!in_bounds(gx, gy)) {
        return {0, margin, true};
      }
      const auto mx = static_cast<size_t>(gx), my = static_cast<size_t>(gy);
      const float center_distance = distances[(my + 1) * stride + mx + 1];
      if (center_distance == 0.0f && footprint_contains_origin_) {
        return {0, margin, true};
      }
      const bool near_edge = gx < inner_bounds_radius || gy < inner_bounds_radius ||
        gx + inner_bounds_radius >= width || gy + inner_bounds_radius >= height;
      const bool sample_terrain = soft && has_soft_terrain_;
      const bool sample_clearance = soft && score_clearance && center_distance < clearance_reach;
      const bool sample_padding = soft && padding_cost > 0.0f &&
        center_distance < padding_reach;
      double c = 0.0, s = 0.0;
      bool have_rotation = false;
      const auto rotate = [&]() {
          c = std::cos(yaw) * inverse_resolution;
          s = std::sin(yaw) * inverse_resolution;
          have_rotation = true;
        };

      bool have_polygon = false;
      const auto rotate_polygon = [&]() {
          rotate();
          for (size_t i = 0; i < inner_footprint_.size(); ++i) {
            const auto & corner = inner_footprint_[i];
            rotated[i] = {corner.x * c - corner.y * s, corner.x * s + corner.y * c};
          }
          have_polygon = true;
        };
      if (near_edge && !track_unknown) {
        rotate_polygon();
        for (const auto & [dx, dy] : rotated) {
          if (gx + dx <= contact_epsilon || gy + dy <= contact_epsilon ||
            gx + dx >= width - contact_epsilon || gy + dy >= height - contact_epsilon)
          {
            return {0, margin, true};
          }
        }
      }
      if (has_hard_obstacles_ && center_distance <= footprint_reach) {
        constexpr int num_bins = static_cast<int>(yaw_bins_);
        constexpr float two_pi = static_cast<float>(full_turn);
        constexpr float bins_per_radian_f = static_cast<float>(yaw_bins_ / full_turn);
        int nearest;
        if (std::abs(yaw) <= two_pi) {
          const float scaled = yaw * bins_per_radian_f;
          nearest = static_cast<int>(scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
          if (nearest >= num_bins) {
            nearest -= num_bins;
          } else if (nearest < 0) {
            nearest += num_bins;
          }
        } else {
          constexpr double bins_per_radian = yaw_bins_ / full_turn;
          const double wrapped_yaw = std::remainder(static_cast<double>(yaw), full_turn);
          nearest = std::lround(wrapped_yaw * bins_per_radian) % num_bins;
          if (nearest < 0) {
            nearest += num_bins;
          }
        }
        const auto & mask = footprint_masks_[nearest];
        const auto col = static_cast<std::ptrdiff_t>(mx) + mask.x;
        const auto row = static_cast<std::ptrdiff_t>(my) + mask.y;
        // Clip whole words horizontally and rows vertically. Every remaining
        // word shares one shift, with a zero guard word at each end of a row.
        const auto first_word = std::max<std::ptrdiff_t>(0, (-col - 1) / 64);
        const auto end_word = std::min<std::ptrdiff_t>(
          mask.words_per_row, (static_cast<std::ptrdiff_t>(width) - col + 63) / 64);
        const auto first_row = std::max<std::ptrdiff_t>(0, -row);
        const auto end_row = std::min<std::ptrdiff_t>(mask.rows,
          static_cast<std::ptrdiff_t>(height) - row);
        if (first_word < end_word) {
          const size_t start = col + 64 * (first_word + 1);
          const unsigned int shift = start % 64;
          for (auto j = first_row; j < end_row; ++j) {
            const auto * words = obstacle_words_.data() + (row + j) * obstacle_stride_ +
              start / 64;
            const auto * footprint_words =
              mask.words.data() + j * mask.words_per_row + first_word;
            for (auto k = first_word; k < end_word; ++k, ++words, ++footprint_words) {
              const uint64_t aligned = shift == 0 ? words[0] :
                (words[0] >> shift) | (words[1] << (64 - shift));
              uint64_t hits = aligned & *footprint_words;
              if (hits != 0 && !have_polygon) {
                rotate_polygon();
              }
              while (hits != 0) {
                const int bit = __builtin_ctzll(hits);
                if (overlapsBox(rotated, col + 64 * k + bit + 0.5 - gx, row + j + 0.5 - gy,
                  0.5 + contact_epsilon))
                {
                  return {0, margin, true};
                }
                hits &= hits - 1;
              }
            }
          }
        }
      }

      ExactPoseCost pose{0, margin, false};
      if (sample_terrain) {
        const auto cell = cells[my * width + mx];
        pose.terrain = cell < nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE ? cell : 0;
      }
      if (sample_clearance) {
        pose.distance = std::min(margin, center_distance);
      }
      if (sample_terrain || sample_clearance || sample_padding) {
        if (!have_rotation) {
          rotate();
        }
        for (const auto & [dx, dy] : inner_offsets_) {
          const double fx = gx + dx * c - dy * s;
          const double fy = gy + dx * s + dy * c;
          if (in_bounds(fx, fy)) {
            const auto ix = static_cast<size_t>(fx), iy = static_cast<size_t>(fy);
            if (sample_terrain) {
              const auto cell = cells[iy * width + ix];
              if (cell < nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE) {
                pose.terrain = std::max(pose.terrain, cell);
              }
            }
            if (sample_padding) {
              // Approximate the obstacle surface from the cell center.
              const float gap = sampleDistance(fx, fy) - half_cell;
              pose.padding = std::max(pose.padding,
                std::clamp(1.0f - gap / soft_footprint_padding_, 0.0f, 1.0f));
            }
            if (sample_clearance) {
              pose.distance = std::min(pose.distance, distances[(iy + 1) * stride + ix + 1]);
            }
          }
        }
      }
      return pose;
    };
  return scoreBatch<true>(data, evaluate_exact, clearance_weight, margin, escape_window);
}

}  // namespace gmppi_local_planner::critics

#include "pluginlib/class_list_macros.hpp"

PLUGINLIB_EXPORT_CLASS(
  gmppi_local_planner::critics::Terrain25DCritic,
  gmppi_local_planner::CriticFunction)
