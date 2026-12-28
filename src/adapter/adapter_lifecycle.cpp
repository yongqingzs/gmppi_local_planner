// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <stdexcept>
#include <utility>

#include <nlohmann/json.hpp>

#include "adapter_node.hpp"
#include "gmppi_local_planner/tools/utils.hpp"
#include "lifecycle_msgs/msg/state.hpp"

namespace gmppi_local_planner::adapter
{

namespace
{
using Json = nlohmann::json;
}  // namespace

bool AdapterNode::ArrivalChecker::isGoalReached(
  const geometry_msgs::msg::Pose & pose, const geometry_msgs::msg::Pose & goal,
  const Twist &)
{
  return distance(pose.position, goal.position) <= xy &&
         !utils::exceedsVerticalGoalTolerance(
           goal.position.z - pose.position.z, max_vertical_distance) &&
         (position_only ||
         std::abs(yawError(tf2::getYaw(goal.orientation), tf2::getYaw(pose.orientation))) <= yaw);
}

bool AdapterNode::ArrivalChecker::getTolerances(geometry_msgs::msg::Pose & pose, Twist & velocity)
{
  const auto unused = std::numeric_limits<double>::lowest();
  pose.position.x = pose.position.y = xy;
  pose.position.z = unused;
  tf2::Quaternion q;
  q.setRPY(0, 0, position_only ? M_PI : yaw);
  pose.orientation = tf2::toMsg(q);
  velocity.linear.x = velocity.linear.y = velocity.linear.z = unused;
  velocity.angular.x = velocity.angular.y = velocity.angular.z = unused;
  return true;
}

void AdapterNode::start()
{
  if (configure().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
    throw std::runtime_error("MPPI adapter configuration failed");
  }
  if (activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
    throw std::runtime_error("MPPI adapter activation failed");
  }
}

AdapterNode::CallbackReturn AdapterNode::on_activate(const rclcpp_lifecycle::State & state)
{
  if (costmap_->activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
    return CallbackReturn::FAILURE;
  }
  controller_.activate();
  LifecycleNode::on_activate(state);
  active_ = true;
  last_cmd_attempt_odom_stamp_ns_.reset();
  publishState();
  publishPolicy("");
  applySpeedLimit("");
  publishMotionProfileState();
  if (gait_) {
    observeGait(*gait_);
  }
  stop();
  if (executive_group_) {
    executive_timer_ = create_wall_timer(CmdVelExecutive::period, [this, publisher = cmd_]() {
          executive_.tick([&](const Twist & twist) {publisher->publish(twist);});
    }, executive_group_);
  }
  control_ = create_wall_timer(std::chrono::duration<double>(1.0 / frequency_), [this]() {
        tick();
  });
  return CallbackReturn::SUCCESS;
}

AdapterNode::CallbackReturn AdapterNode::on_deactivate(const rclcpp_lifecycle::State & state)
{
  control_->cancel();
  stop();
  if (executive_timer_) {
    executive_timer_->cancel();
    executive_.stop([this](const Twist & twist) {cmd_->publish(twist);}, true);
  }
  active_ = false;
  controller_.deactivate();
  costmap_->deactivate();
  return LifecycleNode::on_deactivate(state);
}

AdapterNode::ParameterMap AdapterNode::unpack(
  const std::vector<rcl_interfaces::msg::Parameter> & values)
{
  ParameterMap parameters;
  for (const auto & value : values) {
    if (!parameters.emplace(value.name, rclcpp::Parameter::from_parameter_msg(value)).second) {
      throw std::invalid_argument("duplicate parameter " + value.name);
    }
  }
  return parameters;
}

void AdapterNode::configureSegment(
  const Configure::Request & req, Configure::Response & res, bool follower)
{
  const auto identity = std::pair{req.task_id, req.segment_id};
  const auto current = std::pair{task_id_, segment_id_};
  const auto valid_limit = [](double value) {return std::isfinite(value) && value >= 0.0;};
  if (!active_ || identity < current) {
    res.message = "inactive adapter or stale segment";
    return;
  }
  if ((req.arrival_mode != "precise" && req.arrival_mode != "coarse" &&
    req.arrival_mode != "position_only") || !valid_limit(req.terminal_xy_tolerance) ||
    !valid_limit(req.terminal_yaw_tolerance) || !valid_limit(req.speed_limit_mps) ||
    (!req.terminal_pose.header.frame_id.empty() && !validPose(req.terminal_pose.pose)) ||
    (follower && (req.terminal_xy_tolerance == 0.0 || req.terminal_yaw_tolerance == 0.0 ||
    !validPose(req.terminal_pose.pose))))
  {
    res.message = "invalid segment navigation policy";
    return;
  }
  if (req.task_id != task_id_ && !req.reset_task_state) {
    res.message = "new task requires reset_task_state=true";
    return;
  }
  if (follower && identity != current) {
    if (staged_policy_) {
      const auto staged = std::pair{staged_policy_->task_id, staged_policy_->segment_id};
      if (identity < staged || (identity == staged && req != *staged_policy_)) {
        res.message = "stale or conflicting follower configuration";
        return;
      }
    }
    staged_policy_ = req;
    res.success = true;
    res.message = "segment navigation policy staged";
    return;
  }

  auto & previous = follower ? follower_policy_ : planner_policy_;
  if (identity == current && previous) {
    res.success = req == *previous;
    res.message = res.success ? "already configured" : "conflicting segment policy";
    return;
  }
  if (identity != current) {
    suspend("segment_changed");
    task_id_ = req.task_id;
    segment_id_ = req.segment_id;
    planner_policy_.reset();
    follower_policy_.reset();
    event_.reset();
    pending_event_path_.reset();
    recovery_start_.reset();
    plan_ = Path{};
    state_ = IDLE;
    publishState();
    stop_since_ = clear_since_ = blockage_episode_ = {};
    abort_pending_ = false;
    if (abort_request_) {
      abort_client_->remove_pending_request(abort_request_->request_id);
      abort_request_.reset();
    }
    if (staged_policy_ && identity == std::pair{staged_policy_->task_id,
        staged_policy_->segment_id})
    {
      follower_policy_ = staged_policy_;
    }
    if (staged_policy_ && identity >= std::pair{staged_policy_->task_id,
        staged_policy_->segment_id})
    {
      staged_policy_.reset();
    }
  }
  previous = req;
  force_replan_tick_ = true;
  if (!follower) {
    owns_motion_ = normal_completion_ = true;
  }
  const auto & merged = follower_policy_ ? *follower_policy_ : req;
  if (merged.terminal_xy_tolerance > 0.0) {
    goal_checker_.xy = merged.terminal_xy_tolerance;
  } else {
    goal_checker_.xy = get_parameter("terminal_xy_tolerance").as_double();
  }
  if (merged.terminal_yaw_tolerance > 0.0) {
    goal_checker_.yaw = merged.terminal_yaw_tolerance;
  } else {
    goal_checker_.yaw = get_parameter("terminal_yaw_tolerance").as_double();
  }
  goal_checker_.position_only = merged.arrival_mode == "position_only";
  speed_limit_ = merged.speed_limit_mps;
  applySpeedLimit("");
  res.success = true;
  res.message = "segment navigation policy configured";
}

void AdapterNode::modeCommand(
  const AtomicParameters::Request & request, AtomicParameters::Response & response, bool speed)
{
  try {
    if (!active_) {
      throw std::invalid_argument("adapter is inactive");
    }
    const auto parameters = unpack(request.parameters);
    const auto id = parameters.at("command_id").as_string();
    if (id.empty()) {
      throw std::invalid_argument("command_id must be nonempty");
    }
    if (speed) {
      const auto reset = parameters.at("reset").as_bool();
      const auto limit = parameters.at("speed_limit_mps").as_double();
      if (parameters.size() != 3 || !std::isfinite(limit) ||
        (reset ? limit != 0.0 : limit <= 0.0))
      {
        throw std::invalid_argument("require reset, speed_limit_mps and command_id");
      }
      if (reset && state_ == RUNNING) {
        throw std::invalid_argument("cannot clear the speed cap while navigation is running");
      }
      speed_limit_ = limit;
      applySpeedLimit(id);
    } else {
      const auto policy = parameters.at("policy").as_string();
      if (parameters.size() != 2 || (policy != "avoid" && policy != "stop")) {
        throw std::invalid_argument("require policy (avoid or stop) and command_id");
      }
      if (owns_motion_ && state_ == RUNNING) {
        throw std::invalid_argument("quiesce navigation before changing obstacle policy");
      }
      policy_ = policy;
      stop_since_ = clear_since_ = {};
      publishPolicy(id);
    }
    response.result.successful = true;
  } catch (const std::exception & error) {
    response.result.reason = error.what();
  }
}

void AdapterNode::motionProfileCommand(
  const AtomicParameters::Request & request, AtomicParameters::Response & response)
{
  try {
    if (!active_) {
      throw std::invalid_argument("adapter is inactive");
    }
    const auto parameters = unpack(request.parameters);
    const auto id = parameters.at("command_id").as_string();
    const auto profile = parameters.at("profile").as_string();
    if (parameters.size() != 2 || id.empty() || profile.empty()) {
      throw std::invalid_argument("require nonempty profile and command_id");
    }
    if (!selectMotionProfile(profile, "command", id)) {
      throw std::invalid_argument("unknown motion profile: " + profile);
    }
    response.result.successful = true;
  } catch (const std::exception & error) {
    response.result.reason = error.what();
  }
}

void AdapterNode::handoff(
  rclcpp::Service<Task>::SharedPtr service, std::shared_ptr<rmw_request_id_t> header,
  const Task::Request & request, bool finish)
{
  Task::Response response;
  if (!active_ || (finish && (request.task_id != task_id_ || !normal_completion_))) {
    response.message = "normal completion is stale or adapter is inactive";
    service->send_response(*header, response);
    return;
  }
  if (request.task_id < task_id_) {
    response.success = true;
    response.message = "old task no longer owns the adapter";
    service->send_response(*header, response);
    return;
  }
  if (!finish) {
    normal_completion_ = false;
  }
  abort_pending_ = false;
  if (abort_request_) {
    abort_client_->remove_pending_request(abort_request_->request_id);
    abort_request_.reset();
  }
  owns_motion_ = false;
  finishMotion();
  response.success = true;
  response.message = "navigation handoff complete";
  service->send_response(*header, response);
}

void AdapterNode::finishMotion(const char * reason)
{
  suspend(reason);
  state_ = FINISHED;
  publishState();
  plan_ = Path{};
  pending_event_path_.reset();
  event_.reset();
  recovery_start_.reset();
}

void AdapterNode::abortNavigation()
{
  if (task_id_ == 0) {
    return;
  }
  abort_pending_ = true;
  const auto time = Clock::now();
  if (abort_request_) {
    if (abort_request_->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      try {
        abort_pending_ = !abort_request_->get()->success;
      } catch (const std::exception & error) {
        RCLCPP_WARN(get_logger(), "Abort response failed: %s", error.what());
      }
      abort_request_.reset();
    } else if (elapsed(time, abort_sent_) >= 2.0) {
      abort_client_->remove_pending_request(abort_request_->request_id);
      abort_request_.reset();
    }
  }
  if (abort_pending_ && !abort_request_ && elapsed(time, abort_sent_) >= 1.0 &&
    abort_client_->service_is_ready())
  {
    auto request = std::make_shared<Task::Request>();
    request->task_id = task_id_;
    abort_sent_ = time;
    try {
      abort_request_.emplace(abort_client_->async_send_request(request));
    } catch (const std::exception & error) {
      RCLCPP_WARN(get_logger(), "Abort request failed: %s", error.what());
    }
  }
}

void AdapterNode::publishState()
{
  nav_state_->publish(std_msgs::msg::UInt8().set__data(state_));
}

void AdapterNode::publishGoal(const Pose & goal, bool final_approach)
{
  const auto & p = goal.pose.position;
  const auto & q = goal.pose.orientation;
  const auto & h = goal.header;
  goal_state_->publish(std_msgs::msg::String().set__data(
    Json{{"schema_version", 1}, {"task_id", task_id_}, {"segment_id", segment_id_},
        {"final_approach", final_approach}, {"terminal_pose", {
            {"frame_id", h.frame_id},
            {"stamp", {{"sec", h.stamp.sec}, {"nanosec", h.stamp.nanosec}}},
            {"position", {p.x, p.y, p.z}}, {"orientation", {q.x, q.y, q.z, q.w}}}}}.dump()));
}

void AdapterNode::publishPolicy(const std::string & id)
{
  obstacle_state_->publish(std_msgs::msg::String().set__data(
    Json{{"schema_version", 1}, {"command_id", id}, {"policy", policy_}}.dump()));
}

void AdapterNode::publishMotionProfileState()
{
  if (!motion_profile_state_) {
    return;
  }
  motion_profile_state_->publish(std_msgs::msg::String().set__data(
    Json{{"schema_version", 1}, {"command_id", profile_command_id_},
        {"profile", controller_.getActiveMotionProfileName()},
        {"source", profile_source_}}.dump()));
}

}  // namespace gmppi_local_planner::adapter
