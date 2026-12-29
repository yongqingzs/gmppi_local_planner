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

#include "gmppi_local_planner/critics/route_progress_critic.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <queue>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "Eigen/Core"
#include "angles/angles.h"
#include "xsimd/xsimd.hpp"
#include "gmppi_local_planner/tools/utils.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace gmppi_local_planner::critics
{

namespace
{
using Point = Eigen::Vector2f;

bool hardCost(unsigned char cost, bool track_unknown)
{
  return cost == nav2_costmap_2d::LETHAL_OBSTACLE ||
         cost == nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE ||
         (cost == nav2_costmap_2d::NO_INFORMATION && !track_unknown);
}

bool obstacleWithin(
  const nav2_costmap_2d::Costmap2D & map, const Point & point, float radius, bool track_unknown)
{
  const float resolution = map.getResolution();
  const float x = (point.x() - map.getOriginX()) / resolution;
  const float y = (point.y() - map.getOriginY()) / resolution;
  const float reach = radius / resolution;
  const float reach_sq = reach * reach;
  const int width = map.getSizeInCellsX(), height = map.getSizeInCellsY();
  const auto * raw = map.getCharMap();
  const int left = std::max(0, static_cast<int>(std::floor(x - reach)));
  const int right = std::min(width - 1, static_cast<int>(x + reach));
  const int bottom = std::max(0, static_cast<int>(std::floor(y - reach)));
  const int top = std::min(height - 1, static_cast<int>(y + reach));
  for (int iy = bottom; iy <= top; ++iy) {
    const float dy = std::max(0.0f, std::abs(y - (iy + 0.5f)) - 0.5f);
    const auto * row = raw + iy * width;
    for (int ix = left; ix <= right; ++ix) {
      if (hardCost(row[ix], track_unknown)) {
        const float dx = std::max(0.0f, std::abs(x - (ix + 0.5f)) - 0.5f);
        if (dx * dx + dy * dy <= reach_sq) {
          return true;
        }
      }
    }
  }
  return false;
}

std::optional<Point> compactObstacleCenter(
  const nav2_costmap_2d::Costmap2D & map, const Point & window, float radius, bool track_unknown)
{
  const float reach = radius + 0.65f;
  unsigned int left, bottom, right, top;
  if (!map.worldToMap(window.x() - reach, window.y() - reach, left, bottom) ||
    !map.worldToMap(window.x() + reach, window.y() + reach, right, top))
  {
    return std::nullopt;
  }
  const auto * raw = map.getCharMap();
  const auto width = map.getSizeInCellsX();
  unsigned int count = 0, sum_x = 0, sum_y = 0;
  for (unsigned int y = bottom; y <= top; ++y) {
    const auto * row = raw + y * width;
    for (unsigned int x = left; x <= right; ++x) {
      if (!hardCost(row[x], track_unknown)) {
        continue;
      }
      // A clipped obstacle or a wall can change the centroid as the map rolls.
      if (x == left || x == right || y == bottom || y == top) {
        return std::nullopt;
      }
      ++count;
      sum_x += x;
      sum_y += y;
    }
  }
  if (count < 4) {
    return std::nullopt;
  }
  const auto resolution = map.getResolution();
  return Point(
    map.getOriginX() + resolution * (0.5f + static_cast<float>(sum_x) / count),
    map.getOriginY() + resolution * (0.5f + static_cast<float>(sum_y) / count));
}

struct RouteBlockage
{
  Point point;
  Point direction;
  size_t segment;
};

std::optional<RouteBlockage> firstRouteBlockage(
  const models::Path & path, const Point & robot, const nav2_costmap_2d::Costmap2D & map,
  float distance, float radius, bool track_unknown)
{
  const float spacing = map.getResolution() * 0.5f;
  // obstacleWithin measures to the occupied cell boundary. At an interior
  // closest point, half a sample spacing adds only a perpendicular offset.
  const float trigger_radius = std::hypot(radius, spacing * 0.5f);
  float traversed = 0.0f;
  for (size_t i = 1; i < path.x.size() && traversed < distance; ++i) {
    Point start{path.x(i - 1), path.y(i - 1)};
    const Point delta = Point(path.x(i), path.y(i)) - start;
    const float length = delta.norm();
    if (length <= 1e-6f) {
      continue;
    }
    const Point direction = delta / length;
    // The pruned path can begin at a waypoint slightly behind the robot.
    const float passed = i == 1 ? std::clamp((robot - start).dot(direction), 0.0f, length) : 0.0f;
    start += passed * direction;
    const float extent = std::min(distance - traversed, length - passed);
    const int samples = std::max(1, static_cast<int>(std::ceil(extent / spacing)));
    for (int j = 0; j <= samples; ++j) {
      const Point point = start + direction * (extent * j / samples);
      unsigned int x, y;
      if (!map.worldToMap(point.x(), point.y(), x, y)) {
        return std::nullopt;
      }
      if (obstacleWithin(map, point, trigger_radius, track_unknown)) {
        return RouteBlockage{point, direction, i};
      }
    }
    traversed += extent;
  }
  return std::nullopt;
}

struct GuideGrid
{
  static constexpr int unreachable = -1;
  static constexpr unsigned char blocked = 254;
  static constexpr unsigned char unvisited = 3;
  const int scale;
  const int width, height;
  const float resolution;
  const Point origin;
  std::vector<unsigned char> costs;

  GuideGrid(
    const nav2_costmap_2d::Costmap2D & map, float radius, bool track_unknown,
    float minimum_resolution)
  : scale(std::max(1, static_cast<int>(std::ceil(minimum_resolution / map.getResolution())))),
    width(map.getSizeInCellsX() / scale), height(map.getSizeInCellsY() / scale),
    resolution(map.getResolution() * scale), origin(map.getOriginX(), map.getOriginY()),
    costs(width * height, 0)
  {
    if (width == 0 || height == 0) {
      return;
    }
    // Inflate native obstacle runs directly onto search cell centers. Expanding
    // pooled obstacle cells would add a second quantization margin in narrow gaps.
    const int stride = map.getSizeInCellsX();
    const auto * raw = map.getCharMap();
    const float margin = radius / map.getResolution() + scale * std::sqrt(0.5f);
    const float inverse_scale = 1.0f / scale;
    const auto lower_cell = [inverse_scale](float coordinate) {
        return static_cast<int>(std::ceil(coordinate * inverse_scale - 0.5f));
      };
    const auto upper_cell = [inverse_scale](float coordinate) {
        return static_cast<int>(std::floor(coordinate * inverse_scale - 0.5f));
      };
    // Inflation reach repeats at each native row offset within a search cell.
    const int row_radius = static_cast<int>(std::ceil(margin * inverse_scale)) + 1;
    const int row_count = 2 * row_radius + 1;
    std::vector<float> reach_by_row(scale * row_count);
    for (int phase = 0; phase < scale; ++phase) {
      for (int offset = -row_radius; offset <= row_radius; ++offset) {
        const float gap = std::max(
          0.0f, std::abs((offset + 0.5f) * scale - (phase + 0.5f)) - 0.5f);
        reach_by_row[phase * row_count + offset + row_radius] =
          std::sqrt(std::max(0.0f, margin * margin - gap * gap));
      }
    }
    for (int y = 0; y < height * scale; ++y) {
      const auto * native = raw + y * stride;
      const int coarse_y = y / scale;
      auto * coarse = costs.data() + coarse_y * width;
      const auto * reach = reach_by_row.data() + (y % scale) * row_count + row_radius;
      const int bottom = std::max(0, lower_cell(y - margin));
      const int top = std::min(height - 1, upper_cell(y + 1 + margin));
      for (int x = 0; x < width * scale; ) {
        const auto value = native[x];
        if (!hardCost(value, track_unknown)) {
          if (value > 0 && value < nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE) {
            coarse[x / scale] = std::max(coarse[x / scale], value);
          }
          ++x;
          continue;
        }
        const int first = x++;
        while (x < width * scale && hardCost(native[x], track_unknown)) {
          ++x;
        }
        for (int row = bottom; row <= top; ++row) {
          const float span = reach[row - coarse_y];
          const int left = std::clamp(lower_cell(first - span), 0, width);
          const int right = std::clamp(upper_cell(x + span) + 1, left, width);
          auto * target = costs.data() + row * width;
          std::fill(target + left, target + right, blocked);
        }
      }
    }
    // A guide must stay far enough inside the map to check clearance.
    const int margin_cells = static_cast<int>(std::ceil(margin * inverse_scale));
    const int border = std::min({margin_cells, width, height});
    for (int y = 0; y < height; ++y) {
      auto * row = costs.data() + y * width;
      if (y < border || y >= height - border) {
        std::fill_n(row, width, blocked);
      } else {
        std::fill_n(row, border, blocked);
        std::fill_n(row + width - border, border, blocked);
      }
    }
  }

  int cell(const Point & point) const
  {
    const Point index = (point - origin) / resolution;
    if (index.x() < 0 || index.y() < 0 || index.x() >= width || index.y() >= height) {
      return unreachable;
    }
    return static_cast<int>(index.y()) * width + static_cast<int>(index.x());
  }

  Point center(int id) const
  {
    return origin + resolution * Point(id % width + 0.5f, id / width + 0.5f);
  }

  bool clear(int id) const
  {
    return id != unreachable && costs[id] < blocked;
  }

  unsigned char proximity(int id) const
  {
    if (!clear(id - 1) || !clear(id + 1) || !clear(id - width) || !clear(id + width)) {
      return 2;
    }
    const int x = id % width, y = id / width;
    return x < 2 || x + 2 >= width || y < 2 || y + 2 >= height ||
           !clear(id - width - 1) || !clear(id - width + 1) ||
           !clear(id + width - 1) || !clear(id + width + 1) ||
           !clear(id - 2) || !clear(id + 2) || !clear(id - 2 * width) || !clear(id + 2 * width);
  }

  bool clearLine(
    const Point & start, const Point & end, std::vector<unsigned char> & proximity_costs,
    float maximum_exposure, int & sample_budget) const
  {
    const Point delta = end - start;
    const float length = delta.norm();
    const int steps = std::max(1, static_cast<int>(std::ceil(length / (resolution * 0.5f))));
    if (steps > sample_budget) {
      return false;
    }
    int previous = cell(start);
    if (!clear(previous)) {
      return false;
    }
    const auto at = [&](int id) {
        auto & cached = proximity_costs[id];
        if (cached == unvisited) {
          cached = proximity(id);
        }
        return cached;
      };
    float exposure = 0.5f * at(previous);
    for (int i = 1; i <= steps; ++i) {
      --sample_budget;
      const int next = cell(start + (static_cast<float>(i) / steps) * delta);
      if (!clear(next)) {
        return false;
      }
      if (next / width != previous / width && next % width != previous % width &&
        (!clear(next / width * width + previous % width) ||
        !clear(previous / width * width + next % width)))
      {
        return false;
      }
      exposure += (i == steps ? 0.5f : 1.0f) * at(next);
      previous = next;
    }
    return exposure * (length / steps) <= maximum_exposure;
  }

  int startCell(
    const Point & start, const nav2_costmap_2d::Costmap2D & map,
    float radius, bool track_unknown) const
  {
    const int initial = cell(start);
    if (initial == unreachable) {
      return unreachable;
    }
    if (clear(initial)) {
      return initial;
    }
    // The coarse grid can cover a start pose that still has true clearance.
    const float sample_step = map.getResolution() * 0.25f;
    const float checked_radius = radius + sample_step * 0.5f;
    if (obstacleWithin(map, start, checked_radius, track_unknown)) {
      return unreachable;
    }
    const auto connector_clear = [&](const Point & point, float length) {
        const int steps = std::max(1, static_cast<int>(std::ceil(length / sample_step)));
        for (int i = 1; i <= steps; ++i) {
          const Point sample = start + (point - start) * (static_cast<float>(i) / steps);
          if (obstacleWithin(map, sample, checked_radius, track_unknown)) {
            return false;
          }
        }
        return true;
      };
    int best = unreachable;
    float best_distance = 2.5f * 2.5f * resolution * resolution;
    for (int dy = -2; dy <= 2; ++dy) {
      for (int dx = -2; dx <= 2; ++dx) {
        const int x = initial % width + dx, y = initial / width + dy;
        if (x < 0 || y < 0 || x >= width || y >= height) {
          continue;
        }
        const int id = y * width + x;
        if (clear(id)) {
          const Point point = center(id);
          const float distance = (point - start).squaredNorm();
          if (distance < best_distance && connector_clear(point, std::sqrt(distance))) {
            best_distance = distance;
            best = id;
          }
        }
      }
    }
    return best;
  }
};

std::optional<Point> guideGoal(
  const models::Path & path, const RouteBlockage & blockage, const GuideGrid & grid,
  const nav2_costmap_2d::Costmap2D & map, float lookahead, float radius, bool track_unknown)
{
  // Include points between waypoints so a sparse route can rejoin inside the map.
  Point previous = blockage.point;
  float remaining = lookahead;
  for (size_t i = blockage.segment; i < path.x.size() && remaining > 0.0f; ++i) {
    const Point point{path.x(i), path.y(i)};
    const Point delta = point - previous;
    const float length = delta.norm();
    const float extent = std::min(length, remaining);
    const int steps = std::max(1, static_cast<int>(std::ceil(extent / grid.resolution)));
    for (int step = 1; step <= steps; ++step) {
      const Point candidate =
        previous + (extent * step / (std::max(length, 1e-6f) * steps)) * delta;
      const int id = grid.cell(candidate);
      if (id == GuideGrid::unreachable) {
        return std::nullopt;
      }
      if (grid.clear(id) && !obstacleWithin(
          map, candidate, radius + 1.25f * map.getResolution(), track_unknown))
      {
        return candidate;
      }
    }
    remaining -= length;
    previous = point;
  }
  return std::nullopt;
}

enum class GuideStatus {found, blocked_start, no_rejoin, no_path, budget_exhausted};

struct GuidePlan
{
  GuideStatus status;
  std::vector<Point> points{};
};

GuidePlan searchGuide(
  const GuideGrid & grid, const Point & robot, int start, const Point & goal,
  const RouteBlockage & blockage, const Point & preferred_side, float side_penalty,
  float maximum_distance, int expansion_limit, float heuristic_weight)
{
  const int destination = grid.cell(goal);
  const int width = grid.width;
  const int gx = destination % width, gy = destination / width;
  constexpr float diagonal = 1.41421356f;
  const auto heuristic = [gx, gy, heuristic_weight](int x, int y) {
      const int dx = std::abs(x - gx), dy = std::abs(y - gy);
      return heuristic_weight * (std::max(dx, dy) + (diagonal - 1.0f) * std::min(dx, dy));
    };
  struct Node
  {
    int id;
    float cost, estimate;

    bool operator<(const Node & other) const
    {
      // Prefer the deeper node at equal estimated total cost.
      return estimate == other.estimate ? (cost < other.cost) : (estimate > other.estimate);
    }
  };
  std::priority_queue<Node> open;
  std::vector<float> costs(grid.costs.size(), std::numeric_limits<float>::max());
  std::vector<int> parent(grid.costs.size(), GuideGrid::unreachable);
  std::vector<unsigned char> proximity_costs(grid.costs.size(), GuideGrid::unvisited);
  proximity_costs[start] = grid.proximity(start);
  costs[start] = 0.0f;
  open.push({start, 0.0f, heuristic(start % width, start / width)});
  const bool prefer_side = preferred_side.squaredNorm() > 0.0f;
  const float side_threshold = -0.5f * grid.resolution;
  int expanded = 0;
  bool reached = false;
  while (!open.empty()) {
    const auto node = open.top();
    open.pop();
    if (node.cost > costs[node.id]) {
      continue;
    }
    if (node.id == destination) {
      reached = true;
      break;
    }
    if (expanded++ == expansion_limit) {
      return {GuideStatus::budget_exhausted};
    }
    const int x = node.id % width, y = node.id / width;
    // The blocked map border makes every immediate neighbor safe to index.
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0) {
          continue;
        }
        const int id = node.id + dy * width + dx;
        const bool corner = dx != 0 && dy != 0;
        if (!grid.clear(id) || (corner &&
          (!grid.clear(node.id + dx) || !grid.clear(node.id + dy * width))))
        {
          continue;
        }
        auto & proximity = proximity_costs[id];
        if (proximity == GuideGrid::unvisited) {
          proximity = grid.proximity(id);
        }
        const float terrain = grid.costs[id] * (0.15f / 252.0f);
        const bool cross_side = prefer_side &&
          (grid.center(id) - blockage.point).dot(preferred_side) < side_threshold;
        const float cost = node.cost + (corner ? diagonal : 1.0f) *
          (1.0f + terrain + 0.14f * proximity + side_penalty * cross_side);
        if (cost < costs[id]) {
          costs[id] = cost;
          parent[id] = node.id;
          open.push({id, cost, cost + heuristic(x + dx, y + dy)});
        }
      }
    }
  }
  if (!reached) {
    return {GuideStatus::no_path};
  }

  std::vector<Point> points{goal};
  for (int id = destination; id != start; id = parent[id]) {
    points.push_back(grid.center(id));
  }
  points.push_back(grid.center(start));
  points.push_back(robot);
  std::reverse(points.begin(), points.end());
  // Preserve the clearance selected by A* when straightening the grid path.
  std::vector<float> exposure(points.size(), 0.0f);
  for (size_t i = 1; i < points.size(); ++i) {
    const int a = grid.cell(points[i - 1]), b = grid.cell(points[i]);
    const float start_cost = grid.clear(a) ? proximity_costs[a] : 2;
    exposure[i] = exposure[i - 1] +
      0.5f * (start_cost + proximity_costs[b]) * (points[i] - points[i - 1]).norm();
  }
  // A shortcut can traverse cells that were never scored in the search.
  std::vector<Point> guide{robot};
  float length = 0.0f;
  int sample_budget = 4096;
  for (size_t i = 0; i + 1 < points.size(); ) {
    size_t j = points.size() - 1;
    while (j > i + 1 && !grid.clearLine(
        points[i], points[j], proximity_costs, exposure[j] - exposure[i] + 0.5f * grid.resolution,
        sample_budget))
    {
      j = i + (j - i) / 2;
    }
    length += (points[j] - points[i]).norm();
    if (length > maximum_distance) {
      return {GuideStatus::no_path};
    }
    // Adjacent shortcuts can end up collinear with the next grid step.
    if (guide.size() >= 2) {
      const Point a = guide.back() - guide[guide.size() - 2];
      const Point b = points[j] - guide.back();
      if (std::abs(a.x() * b.y() - a.y() * b.x()) < 1e-6f && a.dot(b) >= 0.0f) {
        guide.pop_back();
      }
    }
    guide.push_back(points[j]);
    i = j;
  }
  return {GuideStatus::found, std::move(guide)};
}

template<typename Search>
GuidePlan planGuide(
  const models::Path & path, const Point & robot, const RouteBlockage & blockage,
  const nav2_costmap_2d::Costmap2D & map, float lookahead, float radius, bool track_unknown,
  const Point & preferred_side, float side_penalty, const Search & search)
{
  const float maximum_distance = 3.5f * lookahead;
  const auto attempt = [&](
    float minimum_resolution, int expansion_limit, float heuristic_weight) -> GuidePlan {
      const GuideGrid grid(map, radius, track_unknown, minimum_resolution);
      const int start = grid.startCell(robot, map, radius, track_unknown);
      if (start == GuideGrid::unreachable) {
        return {GuideStatus::blocked_start};
      }
      const auto goal =
        guideGoal(path, blockage, grid, map, maximum_distance, radius, track_unknown);
      if (!goal) {
        return {GuideStatus::no_rejoin};
      }
      return search(grid, robot, start, *goal, blockage, preferred_side, side_penalty,
               maximum_distance, expansion_limit, heuristic_weight);
    };
  auto plan = attempt(0.095f, 384, 1.0f);
  if (plan.status == GuideStatus::budget_exhausted) {
    // A coarser grid covers wider obstacles within the remaining expansion budget.
    return attempt(0.195f, 2200, 1.2f);
  }
  return plan;
}

Point guideSide(
  const std::vector<Point> & guide, const RouteBlockage & blockage, float radius)
{
  const Point normal{-blockage.direction.y(), blockage.direction.x()};
  float lateral = 0.0f;
  for (size_t i = 1; i < guide.size(); ++i) {
    const Point a = guide[i - 1] - blockage.point;
    const Point b = guide[i] - blockage.point;
    const float along_a = a.dot(blockage.direction), along_b = b.dot(blockage.direction);
    if (along_a * along_b <= 0.0f && std::abs(along_a - along_b) > 1e-6f) {
      const float side = (a + (b - a) * (along_a / (along_a - along_b))).dot(normal);
      if (std::abs(side) > std::abs(lateral)) {
        lateral = side;
      }
    }
  }
  if (std::abs(lateral) <= radius * 0.5f) {
    return Point::Zero();
  }
  return lateral > 0.0f ? normal : -normal;
}

using Batch = xsimd::batch<float>;
using IndexBatch = xsimd::batch<int, Batch::arch_type>;

template<typename T, typename Segment>
struct Projection
{
  T fraction, distance_sq;
};

template<typename T, typename Segment>
Projection<T, Segment> project(
  const T & x, const T & y, const Segment & segment, float lower = 0.0f, float upper = 1.0f)
{
  const T dx = x - T(segment.x);
  const T dy = y - T(segment.y);
  const T along = (dx * T(segment.dx) + dy * T(segment.dy)) * T(segment.inverse_length_sq);
  T fraction;
  if constexpr (std::is_same_v<T, float>) {
    fraction = std::clamp(along, lower, upper);
  } else {
    fraction = xsimd::min(xsimd::max(along, T(lower)), T(upper));
  }
  const T ex = dx - fraction * T(segment.dx);
  const T ey = dy - fraction * T(segment.dy);
  return {fraction, ex * ex + ey * ey};
}

template<typename ReferencePath>
void scoreReference(
  const CriticData & data, size_t active_count, float * out,
  const ReferencePath & reference, const Point & target,
  float progress_scale, int trajectory_point_step, float backward_penalty,
  float vx_max, float path_align_weight)
{
  const auto & traj = data.trajectories;
  const size_t steps = traj.x.shape(1);
  if (active_count == 0 || steps == 0) {
    return;
  }
  const size_t last_step = steps - 1;
  const size_t step = std::max(trajectory_point_step, 1);
  const size_t sample_count = last_step / step + 1;
  const float inv_sample_count = 1.0f / static_cast<float>(sample_count);
  const float inv_steps = 1.0f / static_cast<float>(steps);
  const float backward_scale = backward_penalty / std::max(vx_max, 0.5f) * inv_steps;
  const float * __restrict__ vx_data = data.state.vx.data();

  std::vector<IndexBatch> sample_offsets;
  sample_offsets.reserve((sample_count + Batch::size - 1) / Batch::size);
  for (size_t first = 0; first < sample_count; first += Batch::size) {
    std::array<int, Batch::size> offsets;
    for (size_t lane = 0; lane < Batch::size; ++lane) {
      offsets[lane] = std::min(first + lane, sample_count - 1) * step * traj.x.strides()[1];
    }
    sample_offsets.push_back(IndexBatch::load_unaligned(offsets.data()));
  }

  for (size_t i = 0; i < active_count; ++i) {
    const float * __restrict__ vx_row = vx_data + i * steps;
    float backward_sum = 0.0f;
    for (size_t j = 0; j < steps; ++j) {
      backward_sum += std::max(-vx_row[j], 0.0f);
    }
    float remaining = 0.0f, alignment = 0.0f;
    for (size_t batch = 0; batch < sample_offsets.size(); ++batch) {
      const Batch x = Batch::gather(&traj.x(i, 0), sample_offsets[batch]);
      const Batch y = Batch::gather(&traj.y(i, 0), sample_offsets[batch]);
      Batch arc(0.0f);
      const Batch dx = x - Batch(target.x()), dy = y - Batch(target.y());
      Batch minimum = reference.segments.empty() ?
        dx * dx + dy * dy : Batch(std::numeric_limits<float>::max());
      for (const auto & segment : reference.segments) {
        const auto projection = project(x, y, segment);
        arc = xsimd::select(projection.distance_sq < minimum,
            Batch(segment.arc_start) + projection.fraction * Batch(segment.length), arc);
        minimum = xsimd::min(minimum, projection.distance_sq);
      }
      std::array<float, Batch::size> distances;
      xsimd::sqrt(minimum).store_unaligned(distances.data());
      const size_t valid = std::min(Batch::size, sample_count - batch * Batch::size);
      for (size_t lane = 0; lane < valid; ++lane) {
        alignment += distances[lane];
      }
      std::array<float, Batch::size> arcs;
      arc.store_unaligned(arcs.data());
      for (size_t lane = 0; lane < valid; ++lane) {
        remaining += reference.length - arcs[lane];
      }
    }
    remaining *= inv_sample_count;
    out[i] = backward_sum * backward_scale +
      remaining / progress_scale +
      path_align_weight * alignment * inv_sample_count;
  }
}

}  // namespace

void RouteProgressCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);
  getParam(weight_, "cost_weight", 10.0f);
  float lookahead_distance;
  getParam(lookahead_distance, "lookahead_distance", 5.5f, ParameterType::Static);
  getParam(path_align_weight_, "path_align_weight", 0.35f);
  getParam(route_mean_progress_weight_, "route_mean_progress_weight", 0.5f);
  getParam(route_heading_weight_, "route_heading_weight", 0.0f);
  getParam(route_heading_deadband_, "route_heading_deadband", 0.78539816f);
  getParam(goal_approach_distance_, "goal_approach_distance", 1.4f);
  getParam(goal_angle_weight_, "goal_angle_weight", 0.25f);
  getParam(backward_penalty_, "backward_penalty", 1.5f);
  getParam(terminal_stop_weight_, "terminal_stop_weight", 2.0f);
  getParam(terminal_stop_braking_, "terminal_stop_braking", 1.2f);
  getParam(terminal_stop_lag_, "terminal_stop_lag", 0.15f);
  getParam(trajectory_point_step_, "trajectory_point_step", 4);
  getParam(power_, "cost_power", 1);
  getParam(blockage_distance_, "blockage_distance", 3.0, ParameterType::Static);

  auto getParentParam = parameters_handler_->getParamGetter(parent_name_);
  getParentParam(vx_max_, "vx_max", 2.2f);
  getParentParam(max_vertical_distance_, "max_vertical_distance", 1.2,
      ParameterType::DynamicShared);
  int time_steps;
  float model_dt;
  getParentParam(time_steps, "time_steps", 50, ParameterType::Static);
  getParentParam(model_dt, "model_dt", 0.05f, ParameterType::Static);
  model_dt_ = model_dt;
  if (!(blockage_distance_ > 0.0 && blockage_distance_ <= std::numeric_limits<float>::max())) {
    throw std::invalid_argument("Invalid RouteProgressCritic blockage distance");
  }
  guide_input_ = nullptr;
  cached_route_input_ = nullptr;
  cached_route_sequence_ = 0;
  cached_route_progress_scale_ = 0.0f;
  guide_.clear();
  const float horizon_distance = vx_max_ * time_steps * model_dt;
  lookahead_distance_ = lookahead_distance <= 0.0f ? horizon_distance : lookahead_distance;
  parameters_handler_->addDynamicParamCallback(
    name_ + ".lookahead_distance",
    [this, horizon_distance](const rclcpp::Parameter & param) {
      const float distance = param.as_double();
      lookahead_distance_ = distance <= 0.0f ? horizon_distance : distance;
    });
}

namespace
{
void addTerminalStopCost(
  const CriticData & data, size_t active_count, float * out,
  float weight, float vmax, float braking, float lag, float model_dt)
{
  const auto steps = data.trajectories.x.shape(1);
  const auto path_size = data.path.x.shape(0);
  if (active_count == 0 || weight <= 0.0f || steps < 2 || path_size < 2 ||
    model_dt <= 0.0f || braking <= 0.0f || vmax <= 0.0f)
  {
    return;
  }

  // data.path is pruned to a sliding window; only brake when its end is the real goal.
  const float end_dx = data.path.x(path_size - 1) - static_cast<float>(data.goal.position.x);
  const float end_dy = data.path.y(path_size - 1) - static_cast<float>(data.goal.position.y);
  if (std::hypot(end_dx, end_dy) > 0.25f) {
    return;
  }

  std::vector<float> cumulative(path_size, 0.0f);
  for (size_t i = 1; i < path_size; ++i) {
    cumulative[i] = cumulative[i - 1] + std::hypot(
      data.path.x(i) - data.path.x(i - 1), data.path.y(i) - data.path.y(i - 1));
  }
  const float total_len = cumulative.back();
  const float horizon = static_cast<float>(steps - 1) * model_dt;
  const float stop_dist = vmax * lag + (vmax * vmax) / (2.0f * braking);
  if (total_len > stop_dist + vmax * horizon) {
    return;
  }

  const float b_lag = braking * lag;
  const float b_lag_sq = b_lag * b_lag;
  const float inv_dt = 1.0f / model_dt;
  const float norm = weight / (static_cast<float>(steps - 1) * std::max(vmax * vmax, 1e-6f));
  const size_t max_seg = path_size - 1;
  const float * __restrict__ path_x = data.path.x.data();
  const float * __restrict__ path_y = data.path.y.data();
  const float * __restrict__ traj_x = data.trajectories.x.data();
  const float * __restrict__ traj_y = data.trajectories.y.data();

  for (size_t rollout = 0; rollout < active_count; ++rollout) {
    const float * __restrict__ x_row = traj_x + rollout * steps;
    const float * __restrict__ y_row = traj_y + rollout * steps;
    float total = 0.0f;
    size_t seg = 0;
    for (size_t step = 1; step < steps; ++step) {
      const float x = x_row[step];
      const float y = y_row[step];
      const size_t win_end = std::min(max_seg, seg + 8);
      float best_sq = std::numeric_limits<float>::max();
      size_t best_seg = seg;
      float best_frac = 0.0f;
      float best_len = 0.0f;
      for (size_t s = seg; s < win_end; ++s) {
        const float ax = path_x[s], ay = path_y[s];
        const float dx = path_x[s + 1] - ax, dy = path_y[s + 1] - ay;
        const float len_sq = dx * dx + dy * dy;
        if (len_sq <= 1e-12f) {
          continue;
        }
        const float frac = std::clamp(((x - ax) * dx + (y - ay) * dy) / len_sq, 0.0f, 1.0f);
        const float px = ax + frac * dx, py = ay + frac * dy;
        const float d_sq = (x - px) * (x - px) + (y - py) * (y - py);
        if (d_sq < best_sq) {
          best_sq = d_sq;
          best_seg = s;
          best_frac = frac;
          best_len = std::sqrt(len_sq);
        }
      }
      seg = best_seg;
      const float remaining = std::max(0.0f, total_len - (cumulative[seg] + best_frac * best_len));
      const float cap = std::max(0.0f, -b_lag + std::sqrt(b_lag_sq + 2.0f * braking * remaining));
      const float speed = std::hypot(x - x_row[step - 1], y - y_row[step - 1]) * inv_dt;
      const float excess = std::max(0.0f, speed - cap);
      total += excess * excess;
    }
    out[rollout] += total * norm;
  }
}
}  // namespace

void RouteProgressCritic::score(CriticData & data)
{
  if (!enabled_ || data.fail_flag) {
    return;
  }

  const size_t total_count = data.trajectories.x.shape(0);
  const size_t steps = data.trajectories.x.shape(1);
  if (total_count == 0 || steps == 0) {
    return;
  }
  const size_t active_count =
    (data.active_batch_size > 0 && data.active_batch_size < total_count) ?
    data.active_batch_size : total_count;

  const auto path_size = data.path.x.shape(0);
  const auto & pose = data.state.pose.pose;
  const bool near_goal = utils::withinPositionGoalTolerance(
    goal_approach_distance_, pose, data.goal, max_vertical_distance_);
  if (path_size == 0 || (path_size < 2 && !near_goal)) {
    return;
  }

  cost_buffer_.resize(active_count);
  float * __restrict__ out = cost_buffer_.data();
  if (path_size >= 2 && updateGuide(data)) {
    scoreGuide(data, active_count, out);
  } else if (near_goal) {
    scoreGoal(data, active_count, out);
  } else {
    updateCachedRoute(data, std::max(lookahead_distance_, 0.5f));
    scoreRoute(data, active_count, out);
  }

  float * __restrict__ dst = data.costs.data();
  if (power_ > 1u) {
    const float power = static_cast<float>(power_);
    for (size_t i = 0; i < active_count; ++i) {
      dst[i] += std::pow(out[i] * weight_, power);
    }
  } else {
    for (size_t i = 0; i < active_count; ++i) {
      dst[i] += out[i] * weight_;
    }
  }
}

bool RouteProgressCritic::updateGuide(CriticData & data)
{
  const bool same_input = guide_input_ == &data;
  if (same_input && guide_sequence_ == data.solve_sequence) {
    return !guide_.empty();
  }
  if (data.iteration != 0) {
    return false;
  }
  const bool consecutive = same_input && data.solve_sequence - guide_sequence_ == 1;
  guide_input_ = &data;
  guide_sequence_ = data.solve_sequence;
  auto * layered = costmap_ros_->getLayeredCostmap();
  if (!layered || layered->getCostmap()->getResolution() <= 0.0) {
    guide_.clear();
    return false;
  }
  const auto & pose = data.state.pose;
  const Point robot{static_cast<float>(pose.pose.position.x),
    static_cast<float>(pose.pose.position.y)};
  const auto & map = *layered->getCostmap();
  const bool track_unknown = layered->isTrackingUnknown();
  const float radius = layered->getInscribedRadius();
  const auto blockage = firstRouteBlockage(
    data.path, robot, map, std::min(static_cast<float>(blockage_distance_), lookahead_distance_),
    radius, track_unknown);
  if (!blockage) {
    guide_.clear();
    return false;
  }

  Point preferred_side = Point::Zero();
  const bool same_blockage = consecutive && !guide_.empty() &&
    pose.header.frame_id == guide_pose_.header.frame_id &&
    (robot - guide_.front()).squaredNorm() < 0.6f * 0.6f &&
    std::abs(pose.pose.position.z - guide_pose_.pose.position.z) < 0.3 &&
    (blockage->point - blockage_).squaredNorm() < 0.75f * 0.75f;
  if (same_blockage && std::abs(guide_side_.dot(blockage->direction)) < 0.5f) {
    preferred_side = guide_side_;
  }

  const Point normal{-blockage->direction.y(), blockage->direction.x()};
  if (!same_blockage) {
    obstacle_window_ = blockage->point;
    obstacle_center_.reset();
  }
  const auto center = compactObstacleCenter(map, obstacle_window_, radius, track_unknown);
  lateral_motion_ = center && obstacle_center_ ?
    0.65f * lateral_motion_ + (*center - *obstacle_center_).dot(normal) : 0.0f;
  obstacle_center_ = center;
  float side_penalty = 0.12f;
  if (std::abs(lateral_motion_) > std::max(0.035, map.getResolution())) {
    // Prefer passing behind a crossing obstacle. This remains a soft search cost.
    preferred_side = lateral_motion_ > 0.0f ? -normal : normal;
    side_penalty = 1.2f;
  }

  guide_ = planGuide(
    data.path, robot, *blockage, map, lookahead_distance_, radius, track_unknown,
    preferred_side, side_penalty, searchGuide).points;
  if (guide_.empty()) {
    return false;
  }
  blockage_ = blockage->point;
  guide_side_ = guideSide(guide_, *blockage, radius);
  guide_pose_ = pose;
  return true;
}

void RouteProgressCritic::updateCachedRoute(const CriticData & data, float progress_scale)
{
  if (data.iteration > 0 &&
    cached_route_input_ == &data &&
    cached_route_sequence_ == data.solve_sequence &&
    cached_route_progress_scale_ == progress_scale)
  {
    return;
  }

  const auto & path = data.path;
  const size_t last_idx = path.x.size() - 1;
  cached_route_start_ = Point(path.x(0), path.y(0));
  cached_route_.reset(last_idx);
  for (size_t i = 0; i < last_idx && cached_route_.length < 2.0f * progress_scale; ++i) {
    cached_route_.append(
      Point(path.x(i), path.y(i)), Point(path.x(i + 1), path.y(i + 1)), true);
  }
  cached_route_.buildChordHeadings();
  cached_route_input_ = &data;
  cached_route_sequence_ = data.solve_sequence;
  cached_route_progress_scale_ = progress_scale;
}

void RouteProgressCritic::scoreRoute(CriticData & data, size_t active_count, float * out) const
{
  if (!data.furthest_reached_path_point) {
    data.furthest_reached_path_point = 0;
  }
  utils::setPathCostsIfNotSet(data, costmap_ros_);

  const float progress_scale = std::max(lookahead_distance_, 0.5f);
  const auto & reference = cached_route_;
  const Point start = cached_route_start_;

  struct RouteProjection
  {
    float distance_sq, arc, heading;
  };
  const auto project_in_window = [&](float x, float y, float lower, float upper) {
      if (reference.segments.empty()) {
        return RouteProjection{(Point(x, y) - start).squaredNorm(), 0.0f, 0.0f};
      }

      const auto search = [&](float from, float to) {
          RouteProjection best{std::numeric_limits<float>::max(), 0.0f, 0.0f};
          for (auto it = reference.segmentAtArc(from);
            it != reference.segments.end() && it->arc_start <= to; ++it)
          {
            const auto & segment = *it;
            const auto projection = project(
              x, y, segment,
              std::clamp((from - segment.arc_start) / segment.length, 0.0f, 1.0f),
              std::clamp((to - segment.arc_start) / segment.length, 0.0f, 1.0f));
            if (projection.distance_sq < best.distance_sq) {
              const float arc = segment.arc_start + projection.fraction * segment.length;
              best = {projection.distance_sq, arc, segment.heading};
            }
          }
          return best;
        };

      const auto best = search(lower, upper);
      return best.distance_sq < std::numeric_limits<float>::max() ?
             best : search(0.0f, reference.length);
    };

  const auto & traj = data.trajectories;
  const size_t steps = traj.x.shape(1);
  const size_t last_step = steps - 1;
  const size_t step = std::max(trajectory_point_step_, 1);
  const size_t sample_count = last_step / step + 1;
  const float inv_sample_count = 1.0f / static_cast<float>(sample_count);
  const float inv_steps = 1.0f / static_cast<float>(steps);
  const float backward_scale = backward_penalty_ / std::max(vx_max_, 0.5f) * inv_steps;
  const float deadband = std::clamp(route_heading_deadband_, 0.0f, M_PIF - 0.1f);
  const float heading_norm = route_heading_weight_ / (M_PIF - deadband);
  const bool score_heading = route_heading_weight_ > 0.0f && !reference.segments.empty();
  const float * __restrict__ traj_x = traj.x.data();
  const float * __restrict__ traj_y = traj.y.data();
  const float * __restrict__ traj_yaw = traj.yaws.data();
  const float * __restrict__ vx_data = data.state.vx.data();

  for (size_t i = 0; i < active_count; ++i) {
    const float * __restrict__ x_row = traj_x + i * steps;
    const float * __restrict__ y_row = traj_y + i * steps;
    const float * __restrict__ yaw_row = traj_yaw + i * steps;
    const float * __restrict__ vx_row = vx_data + i * steps;

    float backward_sum = 0.0f;
    for (size_t j = 0; j < steps; ++j) {
      backward_sum += std::max(-vx_row[j], 0.0f);
    }

    float alignment = 0.0f, sum_arc = 0.0f, base_arc = 0.0f, heading_sum = 0.0f;
    float prev_x = x_row[0], prev_y = y_row[0];
    size_t heading_count = 0;
    const auto heading_error = [&](float yaw, float arc, float fallback_heading) {
        const float heading = reference.chordHeadingAtArc(arc, fallback_heading);
        return std::abs(angles::shortest_angular_distance(yaw, heading));
      };
    for (size_t j = 0; j <= last_step; j += step) {
      const float x = x_row[j], y = y_row[j];
      const float lower = j == 0 ? 0.0f : std::max(0.0f, base_arc - 0.35f);
      const float upper = j == 0 ? 1.0f : base_arc + std::hypot(x - prev_x, y - prev_y) + 0.50f;
      const auto projection = project_in_window(x, y, lower, upper);
      alignment += std::sqrt(projection.distance_sq);
      sum_arc += projection.arc;
      base_arc = projection.arc;
      if (score_heading) {
        heading_sum += heading_error(yaw_row[j], projection.arc, projection.heading);
        ++heading_count;
      }
      prev_x = x;
      prev_y = y;
    }

    const float tx = x_row[last_step], ty = y_row[last_step];
    const float last_moved = std::hypot(tx - prev_x, ty - prev_y);
    const auto terminal = project_in_window(
      tx, ty, std::max(0.0f, base_arc - 0.35f), base_arc + last_moved + 0.50f);
    if (last_step % step != 0 && score_heading) {
      heading_sum += heading_error(yaw_row[last_step], terminal.arc, terminal.heading);
      ++heading_count;
    }
    const float mean_remaining = reference.length - sum_arc * inv_sample_count;
    const float remaining = reference.length - terminal.arc +
      route_mean_progress_weight_ * mean_remaining;
    float row_cost = backward_sum * backward_scale +
      remaining / progress_scale +
      path_align_weight_ * alignment * inv_sample_count;

    if (score_heading) {
      const float terminal_error = heading_error(
        yaw_row[last_step], terminal.arc, terminal.heading);
      const float error = 0.5f * (heading_sum / heading_count + terminal_error);
      row_cost += heading_norm * std::max(error - deadband, 0.0f);
    }
    out[i] = row_cost;
  }
  addTerminalStopCost(
    data, active_count, out,
    terminal_stop_weight_, vx_max_, terminal_stop_braking_, terminal_stop_lag_, model_dt_);
}

void RouteProgressCritic::scoreGuide(
  const CriticData & data, size_t active_count,
  float * out) const
{
  ReferencePath reference(guide_.size() - 1);
  for (size_t i = 1; i < guide_.size(); ++i) {
    reference.append(guide_[i - 1], guide_[i]);
  }
  scoreReference(
    data, active_count, out, reference, guide_.back(), std::clamp(reference.length, 0.5f, 1.5f),
    trajectory_point_step_, backward_penalty_, vx_max_, path_align_weight_);
}

void RouteProgressCritic::scoreGoal(const CriticData & data, size_t active_count, float * out) const
{
  const auto & traj = data.trajectories;
  const size_t steps = traj.x.shape(1);
  const float inv_steps = 1.0f / static_cast<float>(steps);
  const float inv_approach = 1.0f / std::max(goal_approach_distance_, 0.5f);
  const float goal_x = data.goal.position.x;
  const float goal_y = data.goal.position.y;
  const float * __restrict__ traj_x = traj.x.data();
  const float * __restrict__ traj_y = traj.y.data();

  // The position-only arrival checker advertises a full half-turn yaw tolerance.
  geometry_msgs::msg::Pose pose_tolerance;
  geometry_msgs::msg::Twist velocity_tolerance;
  const bool skip_yaw = data.goal_checker &&
    data.goal_checker->getTolerances(pose_tolerance, velocity_tolerance) &&
    std::abs(tf2::getYaw(pose_tolerance.orientation)) >= M_PI;
  const float goal_yaw = skip_yaw ? 0.0f : static_cast<float>(tf2::getYaw(data.goal.orientation));
  const float angle_scale = 0.5f * (goal_angle_weight_ / static_cast<float>(M_PI));
  const float * __restrict__ traj_yaw = skip_yaw ? nullptr : traj.yaws.data();

  for (size_t i = 0; i < active_count; ++i) {
    const float * __restrict__ x_row = traj_x + i * steps;
    const float * __restrict__ y_row = traj_y + i * steps;
    float dist_sum = 0.0f;
    for (size_t j = 0; j < steps; ++j) {
      dist_sum += std::hypot(x_row[j] - goal_x, y_row[j] - goal_y);
    }
    float row_cost = (dist_sum * inv_steps) * inv_approach;
    if (!skip_yaw) {
      const float * __restrict__ yaw_row = traj_yaw + i * steps;
      float yaw_sum = 0.0f;
      for (size_t j = 0; j < steps; ++j) {
        yaw_sum += std::abs(angles::shortest_angular_distance(yaw_row[j], goal_yaw));
      }
      const float terminal_yaw =
        std::abs(angles::shortest_angular_distance(yaw_row[steps - 1], goal_yaw));
      row_cost += (yaw_sum * inv_steps + terminal_yaw) * angle_scale;
    }
    out[i] = row_cost;
  }
  addTerminalStopCost(
    data, active_count, out,
    terminal_stop_weight_, vx_max_, terminal_stop_braking_, terminal_stop_lag_, model_dt_);
}

}  // namespace gmppi_local_planner::critics

PLUGINLIB_EXPORT_CLASS(
  gmppi_local_planner::critics::RouteProgressCritic,
  gmppi_local_planner::CriticFunction)
