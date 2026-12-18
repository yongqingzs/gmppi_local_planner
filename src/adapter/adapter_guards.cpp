// Copyright 2026 mppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

#include "adapter_node.hpp"
#include "mppi_local_planner/tools/utils.hpp"

namespace mppi_local_planner::adapter
{

namespace
{
using Json = nlohmann::json;
constexpr double max_tf_fallback_age = 0.25;
}  // namespace

bool AdapterNode::validPose(const geometry_msgs::msg::Pose & pose)
{
  const auto & p = pose.position;
  const auto & q = pose.orientation;
  const double norm = std::hypot(std::hypot(q.x, q.y), std::hypot(q.z, q.w));
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
         std::isfinite(norm) && std::abs(norm - 1.0) < 0.01;
}

bool AdapterNode::validTwist(const Twist & twist)
{
  return std::isfinite(twist.linear.x) && std::isfinite(twist.linear.y) &&
         std::isfinite(twist.angular.z);
}

int64_t AdapterNode::stampNs(const builtin_interfaces::msg::Time & stamp)
{
  if (stamp.sec < 0 || stamp.nanosec >= 1000000000) {
    return 0;
  }
  return static_cast<int64_t>(stamp.sec) * 1000000000 + stamp.nanosec;
}

double AdapterNode::speedCap()
{
  double cap = get_parameter("FollowPath.vx_max").as_double();
  if (stairs_) {
    const auto forward =
      get_parameter("FollowPath.D1MTurnFeasible.stair_max_forward_speed").as_double();
    const auto lateral =
      get_parameter("FollowPath.D1MTurnFeasible.stair_max_lateral_speed").as_double();
    const auto lateral_cap = std::min(lateral, get_parameter("FollowPath.vy_max").as_double());
    cap = std::min(cap, std::hypot(forward, lateral_cap));
  }
  return speed_limit_ > 0.0 ? std::min(speed_limit_, cap) : cap;
}

void AdapterNode::applySpeedLimit(const std::string & id)
{
  speed_command_id_ = id;
  const auto base_limit = get_parameter("FollowPath.vx_max").as_double();
  controller_.setSpeedLimit(speed_limit_ > 0.0 ? std::min(speed_limit_, base_limit) : 0.0, false);
  if (speed_state_) {
    speed_state_->publish(std_msgs::msg::String().set__data(
      Json{{"schema_version", 1}, {"command_id", id}, {"speed_limit_mps", speed_limit_},
          {"effective_limit_mps", speedCap()}}.dump()));
  }
}

void AdapterNode::configureEvent(const ParameterMap & params)
{
  const auto task = params.at("task_id").as_int();
  const auto segment = params.at("segment_id").as_int();
  if (!active_ || !owns_motion_ || state_ != IDLE || task <= 0 || segment <= 0 ||
    static_cast<uint64_t>(task) != task_id_ || static_cast<uint64_t>(segment) != segment_id_)
  {
    throw std::invalid_argument("stale, inactive or already running segment");
  }
  const bool blockage = params.count("blockage_confirm_sec");
  const bool bounded = params.count("blockage_max_wait_sec");
  if (params.size() != (blockage ? (bounded ? 9u : 8u) : 6u) || (bounded && !blockage)) {
    throw std::invalid_argument("invalid event configuration fields");
  }
  EventSession session;
  session.id = params.at("session_id").as_string();
  session.timeout = params.at("wait_timeout").as_double();
  session.deviation_distance = params.at("deviation_distance").as_double();
  session.deviation_time = params.at("deviation_confirm_time").as_double();
  for (const auto value : {session.timeout, session.deviation_distance, session.deviation_time}) {
    if (!std::isfinite(value) || value <= 0.0) {
      throw std::invalid_argument("invalid event threshold");
    }
  }
  if (session.id.empty()) {
    throw std::invalid_argument("session_id must be nonempty");
  }
  if (blockage) {
    session.blockage_confirm = params.at("blockage_confirm_sec").as_double();
    session.blockage_max_wait = bounded ? params.at("blockage_max_wait_sec").as_double() :
      std::max(60.0, session.blockage_confirm + 10.0);
    session.periodic = params.at("periodic").as_bool();
    if (!std::isfinite(session.blockage_confirm) || session.blockage_confirm <= 0.0 ||
      !std::isfinite(session.blockage_max_wait) ||
      session.blockage_max_wait <= session.blockage_confirm)
    {
      throw std::invalid_argument("invalid blockage confirmation budget");
    }
  }
  session.wait_since = Clock::now();
  event_ = std::move(session);
  pending_event_path_.reset();
}

void AdapterNode::observeLease(const Status & lease)
{
  if (!event_ || !owns_motion_ || lease.name != "event_replanning") {
    return;
  }
  std::map<std::string, std::string> fields;
  for (const auto & item : lease.values) {
    if (!fields.emplace(item.key, item.value).second) {
      return;
    }
  }
  int64_t revision, applied = 0;
  const auto & state = lease.message;
  if (fields["task_id"] != std::to_string(task_id_) ||
    fields["segment_id"] != std::to_string(segment_id_) || fields["session_id"] != event_->id ||
    !parseInteger(fields["revision"], revision) || revision < event_->revision ||
    (fields.count("blockage_stamp_ns") &&
    (!parseInteger(fields["blockage_stamp_ns"], applied) || applied < 0)) ||
    (state != "tracking" && state != "waiting" && state != "planning" && state != "stopped"))
  {
    return;
  }

  const auto time = Clock::now();
  event_->revision = revision;
  event_->applied_blockage = applied;
  event_->tracking = state == "tracking";
  event_->received = time;
  if (!event_->tracking) {
    event_->accepted_received = {};
  } else if (event_->accepted_revision == revision) {
    event_->accepted_received = time;
  }
  if (pending_event_path_ && stampNs(pending_event_path_->header.stamp) <= revision) {
    offerEventPath(std::exchange(pending_event_path_, nullptr));
  }
  if (!event_->usable(time) && state_ == RUNNING) {
    suspend("lease_unusable");
  }
}

void AdapterNode::offerEventPath(Path::ConstSharedPtr path)
{
  if (!active_ || !owns_motion_ || !event_ || path->poses.empty()) {
    return;
  }
  const auto revision = stampNs(path->header.stamp);
  const auto time = Clock::now();
  if (event_->tracking && event_->fresh(time) && revision > event_->accepted_revision &&
    revision == event_->revision &&
    (event_->observation_stamp == 0 || event_->observation_stamp == event_->applied_blockage))
  {
    if (acceptPlan(*path)) {
      const bool reset_monitor = event_->waiting || !event_->periodic;
      event_->accepted_revision = revision;
      event_->accepted_received = event_->received;
      event_->waiting = false;
      event_->reason.clear();
      event_->observation_stamp = 0;
      event_->wait_since = {};
      if (reset_monitor) {
        monitor_ = {};
        blockage_since_ = deviation_since_ = {};
      }
    }
    return;
  }
  if (revision >= event_->revision && revision > event_->accepted_revision &&
    (!pending_event_path_ || revision >= stampNs(pending_event_path_->header.stamp)))
  {
    pending_event_path_ = std::move(path);
  }
}

void AdapterNode::publishReplan(const std::string & reason)
{
  Status status;
  status.name = "local_planner_replanning";
  status.message = reason;
  field(status, "task_id", std::to_string(task_id_));
  field(status, "segment_id", std::to_string(segment_id_));
  field(status, "session_id", event_ ? event_->id : "");
  field(status, "revision", std::to_string(event_ ? event_->accepted_revision : 0));
  field(status, "observation_stamp_ns", std::to_string(event_ ? event_->observation_stamp : 0));
  replan_->publish(status);
  if (event_) {
    event_->request_sent = Clock::now();
  }
}

void AdapterNode::waitForReplan(const std::string & reason, int64_t observation)
{
  event_->waiting = true;
  event_->wait_since = Clock::now();
  event_->reason = reason;
  event_->observation_stamp = observation;
  pending_event_path_.reset();
  publishReplan(reason);
}

bool AdapterNode::usableEvent(Clock::time_point time)
{
  if (!event_) {
    return true;
  }
  if (event_->usable(time)) {
    event_->wait_since = {};
    return true;
  }
  if (event_->wait_since == Clock::time_point{}) {
    event_->wait_since = time;
  }
  if (!event_->reason.empty() && elapsed(time, event_->request_sent) >= 0.2) {
    publishReplan(event_->reason);
  }
  if (elapsed(time, event_->wait_since) > event_->timeout) {
    finishMotion();
    abortNavigation();
  }
  return false;
}

bool AdapterNode::acceptPlan(const Path & path)
{
  if (state_ == FINISHED || path.poses.empty() || path.header.frame_id.empty()) {
    return false;
  }
  if (!std::all_of(path.poses.begin(), path.poses.end(), [](const Pose & pose) {
      return validPose(pose.pose);
    }))
  {
    return false;
  }
  const auto same_geometry = [](const Pose & first, const Pose & second) {
      return first.pose == second.pose;
    };
  if (plan_.header.frame_id != path.header.frame_id ||
    !std::equal(plan_.poses.begin(), plan_.poses.end(), path.poses.begin(), path.poses.end(),
      same_geometry))
  {
    plan_ = path;
    plan_anchor_ = 0;
  }
  plan_received_ = Clock::now();
  if (state_ != RUNNING) {
    state_ = RUNNING;
    publishState();
  }
  return true;
}

void AdapterNode::observeOdometry(nav_msgs::msg::Odometry::ConstSharedPtr message)
{
  const auto stamp = stampNs(message->header.stamp);
  if (!validPose(message->pose.pose) || !validTwist(message->twist.twist) ||
    message->header.frame_id.empty())
  {
    odom_.reset();
    if (active_) {
      suspend("invalid_odom");
    }
    return;
  }
  if (stamp > odom_stamp_ && stamp > reset_stamp_ && freshStamp(stamp, odom_timeout_)) {
    odom_stamp_ = stamp;
    odom_ = std::move(message);
    odom_received_ = Clock::now();
  }
}

void AdapterNode::invalidateInputs(int64_t barrier)
{
  reset_stamp_ = std::max(reset_stamp_, barrier);
  odom_.reset();
  if (active_) {
    suspend("inputs_invalidated");
  }
}

bool AdapterNode::transformPose(Pose & pose, const std::string & frame)
{
  if (pose.header.frame_id == frame) {
    return true;
  }
  const auto orig_stamp = pose.header.stamp;
  try {
    try {
      pose = tf_->transform(pose, frame);
    } catch (const tf2::ExtrapolationException &) {
      const auto transform = tf_->lookupTransform(frame, pose.header.frame_id, tf2::TimePointZero);
      const double age = (rclcpp::Time(orig_stamp) -
        rclcpp::Time(transform.header.stamp)).seconds();
      if (std::abs(age) > max_tf_fallback_age) {
        throw;
      }
      tf2::doTransform(pose, pose, transform);
      pose.header.stamp = orig_stamp;
    }
    return true;
  } catch (const tf2::TransformException & error) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
    return false;
  }
}

bool AdapterNode::transformPlan(const Pose & pose, Path & result)
{
  result = plan_;
  result.header = pose.header;
  if (frame_ != plan_.header.frame_id) {
    const rclcpp::Time stamp(pose.header.stamp);
    try {
      geometry_msgs::msg::TransformStamped transform;
      try {
        transform = tf_->lookupTransform(frame_, plan_.header.frame_id, stamp);
      } catch (const tf2::ExtrapolationException &) {
        transform = tf_->lookupTransform(frame_, plan_.header.frame_id, tf2::TimePointZero);
        const double age = (stamp - rclcpp::Time(transform.header.stamp)).seconds();
        if (std::abs(age) > max_tf_fallback_age) {
          throw;
        }
      }
      for (auto & point : result.poses) {
        tf2::doTransform(point, point, transform);
      }
    } catch (const tf2::TransformException & error) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
      return false;
    }
  }
  for (auto & point : result.poses) {
    point.header = result.header;
  }
  return true;
}

void AdapterNode::trimPlan(const Pose & pose, Path & plan)
{
  // Keep an anchor as the robot advances so later cycles do not search an
  // already traversed branch of a crossing or looping route.
  auto & points = plan.poses;
  const double max_vertical_distance =
    get_parameter("FollowPath.max_vertical_distance").as_double();
  const auto rank = [&](const Pose & point) {
      return utils::pathPointDistance(point.pose.position, pose.pose.position,
        max_vertical_distance);
    };
  std::size_t closest = plan_anchor_;
  auto closest_distance = rank(points[closest]);
  double searched = 0.0;
  for (auto i = plan_anchor_ + 1; i < points.size() && searched < 4.0; ++i) {
    searched += distance(points[i - 1].pose.position, points[i].pose.position);
    const auto candidate = rank(points[i]);
    if (candidate < closest_distance) {
      closest = i;
      closest_distance = candidate;
    }
  }
  plan_anchor_ = closest > 0 ? closest - 1 : 0;
  points.erase(points.begin(), points.begin() + plan_anchor_);
}

double AdapterNode::stampAge(int64_t stamp)
{
  return (now().nanoseconds() - stamp) * 1e-9;
}

bool AdapterNode::freshStamp(int64_t stamp, double timeout)
{
  const auto age = stampAge(stamp);
  return stamp > 0 && age >= -0.05 && age <= timeout;
}

void AdapterNode::observeHealth(const diagnostic_msgs::msg::DiagnosticArray & message)
{
  const auto allowed = health_.allowed;
  const auto source = health_.source;
  health_.observe(message, stampAge(stampNs(message.header.stamp)), health_timeout_,
    Clock::now());
  if (allowed != health_.allowed || (!source.empty() && source != health_.source)) {
    invalidateInputs(now().nanoseconds());
  }
}

void AdapterNode::observeGuard(bool stop_requested)
{
  guard_stop_ = stop_requested;
  guard_received_ = Clock::now();
  if (active_ && guard_enabled_ && guard_stop_) {
    suspend("guard_stop");
  }
}

bool AdapterNode::blockedByInputGuard(Clock::time_point time)
{
  return !usableEvent(time) || !owns_motion_ || state_ != RUNNING || !odom_ ||
         (!event_ && elapsed(time, plan_received_) > plan_timeout_) ||
         !freshStamp(odom_stamp_, odom_timeout_) || elapsed(time, odom_received_) > odom_timeout_ ||
         (require_health_ && (!health_.allowed || elapsed(time,
      health_.last_received) > health_timeout_)) ||
         (guard_enabled_ &&
         (guard_stop_ || (guard_fail_closed_ && elapsed(time, guard_received_) > guard_timeout_)));
}

}  // namespace mppi_local_planner::adapter
