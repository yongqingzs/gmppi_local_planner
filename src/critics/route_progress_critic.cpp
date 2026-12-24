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
#include <utility>
#include <vector>

#include "Eigen/Core"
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
  // Sample slightly outside the inscribed disc to account for cell resolution.
  const float trigger_radius = radius + 1.25f * map.getResolution();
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
      const Point candidate = previous + (extent * step / (std::max(length, 1e-6f) * steps)) * delta;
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
      const auto goal = guideGoal(path, blockage, grid, map, maximum_distance, radius, track_unknown);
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

struct Segment
{
  float x, y, dx, dy, inverse_length_sq;
};

using Batch = xsimd::batch<float>;

struct SegmentBatch
{
  Batch x, y, dx, dy, inverse_length_sq;

  explicit SegmentBatch(const Segment * segments)
  {
    std::array<float, Batch::size> xs, ys, dxs, dys, inverses;
    for (size_t i = 0; i < Batch::size; ++i) {
      xs[i] = segments[i].x;
      ys[i] = segments[i].y;
      dxs[i] = segments[i].dx;
      dys[i] = segments[i].dy;
      inverses[i] = segments[i].inverse_length_sq;
    }
    x = Batch::load_unaligned(xs.data());
    y = Batch::load_unaligned(ys.data());
    dx = Batch::load_unaligned(dxs.data());
    dy = Batch::load_unaligned(dys.data());
    inverse_length_sq = Batch::load_unaligned(inverses.data());
  }
};

xt::xtensor<float, 1> scoreReference(
  const CriticData & data, const std::vector<Segment> & segments,
  float target_x, float target_y, float progress_scale, int trajectory_point_step,
  float backward_penalty, float vx_max, float path_align_weight)
{
  const auto & traj = data.trajectories;
  const size_t last_step = traj.x.shape(1) - 1;
  const size_t step = std::max(trajectory_point_step, 1);
  const size_t sample_count = last_step / step + 1;
  xt::xtensor<float, 1> cost = xt::mean(xt::maximum(-data.state.vx, 0.0f), {1});
  cost *= backward_penalty / std::max(vx_max, 0.5f);
  // Evaluate the same segment projections in parallel for densely sampled routes.
  std::vector<SegmentBatch> batches;
  batches.reserve(segments.size() / Batch::size);
  for (size_t k = 0; k + Batch::size <= segments.size(); k += Batch::size) {
    batches.emplace_back(segments.data() + k);
  }
  const size_t tail = batches.size() * Batch::size;
  const auto count = traj.x.shape(0);
  for (size_t i = 0; i < count; ++i) {
    const float progress = std::hypot(
      traj.x(i, last_step) - target_x, traj.y(i, last_step) - target_y) / progress_scale;
    float alignment = 0.0f;
    for (size_t j = 0; j <= last_step; j += step) {
      const float x = traj.x(i, j);
      const float y = traj.y(i, j);
      float min_distance_sq = std::numeric_limits<float>::max();
      if (!batches.empty()) {
        Batch minimum(min_distance_sq);
        for (const auto & segment : batches) {
          const Batch dx = Batch(x) - segment.x;
          const Batch dy = Batch(y) - segment.y;
          const Batch fraction = xsimd::min(
            xsimd::max((dx * segment.dx + dy * segment.dy) * segment.inverse_length_sq, Batch(0)),
            Batch(1));
          const Batch ex = dx - fraction * segment.dx;
          const Batch ey = dy - fraction * segment.dy;
          minimum = xsimd::min(minimum, ex * ex + ey * ey);
        }
        min_distance_sq = xsimd::reduce_min(minimum);
      }
      for (size_t k = tail; k < segments.size(); ++k) {
        const auto & segment = segments[k];
        const float dx = x - segment.x;
        const float dy = y - segment.y;
        const float fraction = std::clamp(
          (dx * segment.dx + dy * segment.dy) * segment.inverse_length_sq, 0.0f, 1.0f);
        const float ex = dx - fraction * segment.dx;
        const float ey = dy - fraction * segment.dy;
        const float distance_sq = ex * ex + ey * ey;
        min_distance_sq = std::min(min_distance_sq, distance_sq);
      }
      alignment += std::sqrt(min_distance_sq);
    }
    cost(i) += progress + path_align_weight * alignment / sample_count;
  }
  return cost;
}

}  // namespace

void RouteProgressCritic::initialize()
{
  auto getParam = parameters_handler_->getParamGetter(name_);
  getParam(weight_, "cost_weight", 10.0f);
  float lookahead_distance;
  getParam(lookahead_distance, "lookahead_distance", 5.5f, ParameterType::Static);
  getParam(path_align_weight_, "path_align_weight", 0.35f);
  getParam(route_heading_weight_, "route_heading_weight", 0.0f);
  getParam(route_heading_deadband_, "route_heading_deadband", 0.78539816f);
  getParam(goal_approach_distance_, "goal_approach_distance", 1.4f);
  getParam(goal_angle_weight_, "goal_angle_weight", 0.25f);
  getParam(backward_penalty_, "backward_penalty", 1.5f);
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
  if (!(blockage_distance_ > 0.0 && blockage_distance_ <= std::numeric_limits<float>::max())) {
    throw std::invalid_argument("Invalid RouteProgressCritic blockage distance");
  }
  guide_input_ = nullptr;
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

void RouteProgressCritic::score(CriticData & data)
{
  if (!enabled_ || data.path.x.shape(0) < 2 || data.fail_flag) {
    return;
  }

  const auto & pose = data.state.pose.pose;
  const bool near_goal = utils::withinPositionGoalTolerance(
    goal_approach_distance_, pose, data.goal, max_vertical_distance_);
  auto cost = updateGuide(data) ? scoreGuide(data) :
    (near_goal ? scoreGoal(data) : scoreRoute(data));
  cost *= weight_;
  if (power_ > 1u) {
    data.costs += xt::pow(cost, power_);
  } else {
    data.costs += cost;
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

xt::xtensor<float, 1> RouteProgressCritic::scoreRoute(CriticData & data) const
{
  utils::setPathFurthestPointIfNotSet(data);
  utils::setPathCostsIfNotSet(data, costmap_ros_);

  const auto & path = data.path;
  const size_t last_idx = path.x.shape(0) - 1;
  const size_t furthest_idx = *data.furthest_reached_path_point;
  size_t target_idx = furthest_idx;
  float arc_length = 0.0f;
  while (target_idx < last_idx && arc_length < lookahead_distance_) {
    arc_length += std::hypot(
      path.x(target_idx + 1) - path.x(target_idx), path.y(target_idx + 1) - path.y(target_idx));
    ++target_idx;
  }
  // The path validity cache excludes the final pose.
  while (target_idx < last_idx && !(*data.path_pts_valid)[target_idx]) {
    ++target_idx;
  }

  std::vector<Segment> segments;
  segments.reserve(std::max<size_t>(target_idx - furthest_idx, 1));
  for (size_t i = furthest_idx; i < target_idx; ++i) {
    const float dx = path.x(i + 1) - path.x(i);
    const float dy = path.y(i + 1) - path.y(i);
    const float length_sq = dx * dx + dy * dy;
    segments.push_back({path.x(i), path.y(i), dx, dy, length_sq > 0.0f ? 1.0f / length_sq : 0.0f});
  }
  if (segments.empty()) {
    segments.push_back({path.x(target_idx), path.y(target_idx), 0.0f, 0.0f, 0.0f});
  }

  const float target_x = path.x(target_idx);
  const float target_y = path.y(target_idx);
  auto cost = scoreReference(
    data, segments, target_x, target_y,
    std::max(lookahead_distance_, 0.5f), trajectory_point_step_,
    backward_penalty_, vx_max_, path_align_weight_);
  if (route_heading_weight_ > 0.0f) {
    const auto & traj = data.trajectories;
    const auto dx = target_x - xt::view(traj.x, xt::all(), -1);
    const auto dy = target_y - xt::view(traj.y, xt::all(), -1);
    const auto terminal_yaw = xt::view(traj.yaws, xt::all(), -1);
    const auto target_yaw = xt::atan2(dy, dx);
    const auto heading_error = xt::abs(utils::shortest_angular_distance(terminal_yaw, target_yaw));
    const float deadband = std::clamp(route_heading_deadband_, 0.0f, M_PIF - 0.1f);
    const auto excess = xt::maximum(heading_error - deadband, 0.0f);
    cost += xt::where(
      xt::hypot(dx, dy) > 0.1f, excess * (route_heading_weight_ / (M_PIF - deadband)), 0.0f);
  }
  return cost;
}

xt::xtensor<float, 1> RouteProgressCritic::scoreGuide(const CriticData & data) const
{
  struct GuideSegment
  {
    Segment projection;
    float arc_start, length;
  };

  std::vector<GuideSegment> segments;
  segments.reserve(guide_.size() - 1);
  float length = 0.0f;
  for (size_t i = 1; i < guide_.size(); ++i) {
    const Point & start = guide_[i - 1];
    const Point delta = guide_[i] - start;
    const float length_sq = delta.squaredNorm();
    if (length_sq <= 1e-8f) {
      continue;
    }
    const float segment_length = std::sqrt(length_sq);
    segments.push_back({
      {start.x(), start.y(), delta.x(), delta.y(), 1.0f / length_sq}, length, segment_length});
    length += segment_length;
  }
  if (segments.empty()) {
    const Point & rejoin = guide_.back();
    segments.push_back({{rejoin.x(), rejoin.y(), 0.0f, 0.0f, 0.0f}, 0.0f, 0.0f});
  }

  const auto & traj = data.trajectories;
  const size_t step = std::max(trajectory_point_step_, 1);
  const size_t sample_count = (traj.x.shape(1) - 1) / step + 1;
  const float progress_scale = std::clamp(length, 0.5f, 1.5f) * sample_count;
  xt::xtensor<float, 1> cost = xt::mean(xt::maximum(-data.state.vx, 0.0f), {1});
  cost *= backward_penalty_ / std::max(vx_max_, 0.5f);

  // The guide has few segments. Batch rollout samples and keep the arc of the
  // closest segment in each lane, with ties going to the earlier segment.
  using IndexBatch = xsimd::batch<int, Batch::arch_type>;
  std::vector<IndexBatch> sample_offsets;
  sample_offsets.reserve((sample_count + Batch::size - 1) / Batch::size);
  for (size_t first = 0; first < sample_count; first += Batch::size) {
    std::array<int, Batch::size> offsets;
    for (size_t lane = 0; lane < Batch::size; ++lane) {
      offsets[lane] = std::min(first + lane, sample_count - 1) * step * traj.x.strides()[1];
    }
    sample_offsets.push_back(IndexBatch::load_unaligned(offsets.data()));
  }

  for (size_t i = 0; i < traj.x.shape(0); ++i) {
    float progress = 0.0f, alignment = 0.0f;
    for (size_t batch = 0; batch < sample_offsets.size(); ++batch) {
      const Batch x = Batch::gather(&traj.x(i, 0), sample_offsets[batch]);
      const Batch y = Batch::gather(&traj.y(i, 0), sample_offsets[batch]);
      Batch minimum(std::numeric_limits<float>::max());
      Batch arc(0.0f);
      for (const auto & segment : segments) {
        const auto & projection = segment.projection;
        const Batch dx = x - Batch(projection.x);
        const Batch dy = y - Batch(projection.y);
        const Batch fraction = xsimd::min(xsimd::max(
            (dx * Batch(projection.dx) + dy * Batch(projection.dy)) *
            Batch(projection.inverse_length_sq), Batch(0.0f)), Batch(1.0f));
        const Batch ex = dx - fraction * Batch(projection.dx);
        const Batch ey = dy - fraction * Batch(projection.dy);
        const Batch distance_sq = ex * ex + ey * ey;
        arc = xsimd::select(distance_sq < minimum,
            Batch(segment.arc_start) + fraction * Batch(segment.length), arc);
        minimum = xsimd::min(minimum, distance_sq);
      }
      std::array<float, Batch::size> remaining, distance;
      (Batch(length) - arc).store_unaligned(remaining.data());
      xsimd::sqrt(minimum).store_unaligned(distance.data());
      const size_t valid = std::min(Batch::size, sample_count - batch * Batch::size);
      for (size_t lane = 0; lane < valid; ++lane) {
        progress += remaining[lane];
        alignment += distance[lane];
      }
    }
    cost(i) += progress / progress_scale + path_align_weight_ * alignment / sample_count;
  }
  return cost;
}

xt::xtensor<float, 1> RouteProgressCritic::scoreGoal(const CriticData & data) const
{
  const auto & traj = data.trajectories;
  const float goal_x = data.goal.position.x;
  const float goal_y = data.goal.position.y;
  xt::xtensor<float, 1> cost = xt::mean(xt::hypot(traj.x - goal_x, traj.y - goal_y), {1});
  cost /= std::max(goal_approach_distance_, 0.5f);

  // The position-only arrival checker advertises a full half-turn yaw tolerance.
  geometry_msgs::msg::Pose pose_tolerance;
  geometry_msgs::msg::Twist velocity_tolerance;
  if (data.goal_checker && data.goal_checker->getTolerances(pose_tolerance, velocity_tolerance) &&
    std::abs(tf2::getYaw(pose_tolerance.orientation)) >= M_PI)
  {
    return cost;
  }

  const float goal_yaw = tf2::getYaw(data.goal.orientation);
  const auto terminal_yaw = xt::view(traj.yaws, xt::all(), -1);
  cost += xt::abs(utils::shortest_angular_distance(terminal_yaw, goal_yaw)) *
    (goal_angle_weight_ / static_cast<float>(M_PI));
  return cost;
}

}  // namespace gmppi_local_planner::critics

PLUGINLIB_EXPORT_CLASS(
  gmppi_local_planner::critics::RouteProgressCritic,
  gmppi_local_planner::CriticFunction)
