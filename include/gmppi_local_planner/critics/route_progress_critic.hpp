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

#ifndef GMPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_
#define GMPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

#include "Eigen/Core"
#include "gmppi_local_planner/critic_function.hpp"

namespace gmppi_local_planner::critics
{

class RouteProgressCritic : public CriticFunction
{
public:
  void initialize() override;
  void score(CriticData & data) override;

private:
  struct RouteSegment
  {
    float x, y, dx, dy, inverse_length_sq;
    float arc_start, length, heading;
  };

  struct ReferencePath
  {
    static constexpr float kChordStep = 0.05f;
    static constexpr float kInvChordStep = 1.0f / kChordStep;
    static constexpr float kChordLength = 0.8f;
    // Value outside [-pi, pi] avoids NaN checks under -ffast-math.
    static constexpr float kInvalidHeading = 100.0f;

    explicit ReferencePath(size_t size = 0) {segments.reserve(size);}

    void reset(size_t size)
    {
      segments.clear();
      segments.reserve(size);
      chord_headings.clear();
      length = 0.0f;
    }

    void append(
      const Eigen::Vector2f & start, const Eigen::Vector2f & end, bool merge_collinear = false)
    {
      Eigen::Vector2f origin = start;
      Eigen::Vector2f delta = end - origin;
      if (delta.squaredNorm() <= 1e-8f) {
        return;
      }
      if (merge_collinear && !segments.empty()) {
        const auto & previous = segments.back();
        const float cross = previous.dx * delta.y() - previous.dy * delta.x();
        const float dot = previous.dx * delta.x() + previous.dy * delta.y();
        if (dot > 0.0f && std::abs(cross) <= 1e-5f * previous.length) {
          origin = Eigen::Vector2f(previous.x, previous.y);
          delta = end - origin;
          length = previous.arc_start;
          segments.pop_back();
        }
      }
      const float length_sq = delta.squaredNorm();
      const float segment_length = std::sqrt(length_sq);
      segments.push_back({origin.x(), origin.y(), delta.x(), delta.y(), 1.0f / length_sq,
          length, segment_length, std::atan2(delta.y(), delta.x())});
      length += segment_length;
    }

    std::vector<RouteSegment>::const_iterator segmentAtArc(float arc) const
    {
      return std::lower_bound(
        segments.begin(), segments.end(), arc, [](const RouteSegment & segment, float value) {
          return segment.arc_start + segment.length < value;
        });
    }

    Eigen::Vector2f pointAtArc(float arc) const
    {
      const auto it = segmentAtArc(arc);
      const auto & segment = it == segments.end() ? segments.back() : *it;
      const float fraction = std::clamp((arc - segment.arc_start) / segment.length, 0.0f, 1.0f);
      return Eigen::Vector2f(segment.x + fraction * segment.dx, segment.y + fraction * segment.dy);
    }

    void buildChordHeadings()
    {
      chord_headings.clear();
      if (segments.empty() || length <= 0.0f) {
        return;
      }
      const size_t count = static_cast<size_t>(std::ceil(length * kInvChordStep)) + 1;
      chord_headings.resize(count);
      for (size_t idx = 0; idx < count; ++idx) {
        const float arc = std::min(length, static_cast<float>(idx) * kChordStep);
        const Eigen::Vector2f chord =
          pointAtArc(std::min(length, arc + kChordLength)) - pointAtArc(arc);
        chord_headings[idx] = chord.squaredNorm() > 1e-4f ?
          std::atan2(chord.y(), chord.x()) : kInvalidHeading;
      }
    }

    float chordHeadingAtArc(float arc, float fallback_heading) const noexcept
    {
      if (chord_headings.empty()) {
        return fallback_heading;
      }
      const float clamped = std::clamp(arc, 0.0f, length);
      const size_t idx = std::min(
        chord_headings.size() - 1,
        static_cast<size_t>(clamped * kInvChordStep + 0.5f));
      const float heading = chord_headings[idx];
      return heading <= 10.0f ? heading : fallback_heading;
    }

    std::vector<RouteSegment> segments;
    std::vector<float> chord_headings;
    float length{0.0f};
  };

  bool updateGuide(CriticData & data);
  void updateCachedRoute(const CriticData & data, float progress_scale);
  void scoreRoute(CriticData & data, size_t active_count, float * out) const;
  void scoreGuide(const CriticData & data, size_t active_count, float * out) const;
  void scoreGoal(const CriticData & data, size_t active_count, float * out) const;

  const CriticData * guide_input_{nullptr};
  size_t guide_sequence_{0};
  const CriticData * cached_route_input_{nullptr};
  size_t cached_route_sequence_{0};
  float cached_route_progress_scale_{0.0f};
  ReferencePath cached_route_;
  Eigen::Vector2f cached_route_start_{0.0f, 0.0f};
  std::vector<float> cost_buffer_;
  std::vector<Eigen::Vector2f> guide_;
  Eigen::Vector2f blockage_, guide_side_, obstacle_window_;
  std::optional<Eigen::Vector2f> obstacle_center_;
  float lateral_motion_{0.0f};
  geometry_msgs::msg::PoseStamped guide_pose_;
  double blockage_distance_;
  float weight_, lookahead_distance_, path_align_weight_, goal_approach_distance_;
  float route_mean_progress_weight_;
  float route_heading_weight_, route_heading_deadband_;
  float goal_angle_weight_, backward_penalty_, vx_max_;
  float terminal_stop_weight_, terminal_stop_braking_, terminal_stop_lag_;
  float model_dt_;
  double max_vertical_distance_;
  int trajectory_point_step_;
  unsigned int power_;
};

}  // namespace gmppi_local_planner::critics

#endif  // GMPPI_LOCAL_PLANNER__CRITICS__ROUTE_PROGRESS_CRITIC_HPP_
