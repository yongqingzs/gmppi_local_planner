// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <set>
#include <string>

#include "diagnostic_msgs/msg/diagnostic_array.hpp"
#include "geometry_msgs/msg/pose.hpp"
#include "tf2/utils.hpp"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace gmppi_local_planner::adapter
{

using Clock = std::chrono::steady_clock;
using Status = diagnostic_msgs::msg::DiagnosticStatus;

inline double elapsed(Clock::time_point now, Clock::time_point since)
{
  return std::chrono::duration<double>(now - since).count();
}

template<typename Integer>
bool parseInteger(const std::string & text, Integer & value)
{
  const auto end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  return result.ec == std::errc{} && result.ptr == end;
}

inline double distance(
  const geometry_msgs::msg::Point & first, const geometry_msgs::msg::Point & second)
{
  return std::hypot(first.x - second.x, first.y - second.y);
}

inline double yawError(double target, double current)
{
  return std::remainder(target - current, 2.0 * M_PI);
}

struct LocalizationHealth
{
  void observe(
    const diagnostic_msgs::msg::DiagnosticArray & message, double stamp_age,
    double timeout, Clock::time_point received)
  {
    const Status * health = nullptr;
    for (const auto & status : message.status) {
      if (status.name != "localization/navigation_health") {
        continue;
      }
      if (health) {
        allowed = false;
        return;
      }
      health = &status;
    }

    std::map<std::string, std::string> fields;
    if (health) {
      for (const auto & field : health->values) {
        if (!fields.emplace(field.key, field.value).second) {
          allowed = false;
          return;
        }
      }
    }
    unsigned mode;
    uint64_t sequence, state_id;
    const auto & instance = fields["source_instance"];
    if (fields["schema_version"] != "1" || fields["reason"].empty() || instance.empty() ||
      !parseInteger(fields["mode"], mode) || mode > 3 ||
      !parseInteger(fields["sequence"], sequence) || sequence == 0 ||
      !parseInteger(fields["state_id"], state_id) || stamp_age<-0.05 ||
      stamp_age> timeout)
    {
      allowed = false;
      return;
    }
    if (retired.count(instance) || (source == instance && sequence <= last_sequence)) {
      return;
    }
    if (!source.empty() && source != instance) {
      retired.insert(source);
    }
    source = instance;
    last_sequence = sequence;
    last_received = received;
    allowed = mode == 1 || mode == 2;
  }

  std::string source;
  std::set<std::string> retired;
  uint64_t last_sequence{0};
  Clock::time_point last_received{};
  bool allowed{false};
};

struct EventSession
{
  std::string id;
  int64_t revision{0}, accepted_revision{0}, applied_blockage{0}, observation_stamp{0};
  bool tracking{false}, waiting{true}, periodic{false};
  Clock::time_point received{}, accepted_received{}, wait_since{}, request_sent{};
  double timeout{0.0}, deviation_distance{0.0}, deviation_time{0.0};
  double blockage_confirm{0.0}, blockage_max_wait{0.0};
  std::string reason;

  bool fresh(Clock::time_point now) const {return elapsed(now, received) <= 1.0;}

  bool usable(Clock::time_point now) const
  {
    return tracking && !waiting && fresh(now) && accepted_revision > 0 &&
           (revision == accepted_revision || (periodic && elapsed(now, accepted_received) <= 1.0));
  }
};

class MotionMonitor
{
public:
  const char * update(
    Clock::time_point now, const geometry_msgs::msg::Pose & pose, bool has_control)
  {
    if (samples_.empty()) {
      started_ = now;
    }
    if (has_control) {
      no_control_since_ = {};
    } else if (no_control_since_ == Clock::time_point{}) {
      no_control_since_ = now;
    }
    const double yaw = tf2::getYaw(pose.orientation);
    const double travel = samples_.empty() ? 0.0 :
      samples_.back().travel + distance(samples_.back().position, pose.position);
    const double turn = samples_.empty() ? 0.0 :
      samples_.back().turn + std::abs(yawError(yaw, samples_.back().yaw));
    samples_.push_back({now, pose.position, yaw, travel, turn});
    while (samples_.size() > 1 && elapsed(now, samples_[1].time) >= 10.0) {
      samples_.pop_front();
    }
    if (elapsed(now, started_) < 2.0) {
      return nullptr;
    }
    if (!has_control && elapsed(now, no_control_since_) >= 3.0) {
      return "no_control";
    }
    const auto & first = samples_.front();
    if (elapsed(now, first.time) >= 10.0 &&
      ((travel - first.travel >= 1.0 && distance(first.position, pose.position) <= 0.30) ||
      (turn - first.turn >= 1.0 && std::abs(yawError(yaw, first.yaw)) <= 0.30)))
    {
      const auto in_area = [&first](const Sample & sample) {
          return distance(first.position, sample.position) <= 1.0;
        };
      if (std::all_of(samples_.begin(), samples_.end(), in_area)) {
        return "oscillation";
      }
    }
    const auto short_window = std::find_if(
      samples_.rbegin(), samples_.rend(), [now](const Sample & sample) {
        return elapsed(now, sample.time) >= 4.0;
      });
    if (short_window != samples_.rend() &&
      distance(short_window->position, pose.position) < 0.12 &&
      std::abs(yawError(yaw, short_window->yaw)) < 0.30)
    {
      return "no_progress";
    }
    return nullptr;
  }

private:
  struct Sample
  {
    Clock::time_point time;
    geometry_msgs::msg::Point position;
    double yaw, travel, turn;
  };
  Clock::time_point started_{}, no_control_since_{};
  std::deque<Sample> samples_;
};

}  // namespace gmppi_local_planner::adapter
