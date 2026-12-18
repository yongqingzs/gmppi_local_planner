// Copyright 2026 mppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <chrono>
#include <exception>
#include <future>

#include "adapter_node.hpp"

namespace mppi_local_planner::adapter
{

namespace
{
constexpr auto stair_parameter = "FollowPath.D1MTurnFeasible.stair_mode_enabled";
}  // namespace

void AdapterNode::observeGait(int gait)
{
  gait_ = gait;
  gait_received_ = Clock::now();
  if (!active_) {
    return;
  }
  const bool stairs = std::find(stair_gaits_.begin(), stair_gaits_.end(),
      gait) != stair_gaits_.end();
  if (has_parameter(stair_parameter) && stairs != get_parameter(stair_parameter).as_bool()) {
    const auto result = set_parameter(rclcpp::Parameter(stair_parameter, stairs));
    if (!result.successful) {
      RCLCPP_ERROR(get_logger(), "Failed to set stair mode: %s", result.reason.c_str());
      return;
    }
  }
  const bool enabled = stairs && has_parameter(stair_parameter);
  if (stairs_ != enabled) {
    stairs_ = enabled;
    applySpeedLimit(speed_command_id_);
  }
}

bool AdapterNode::requestGait(int gait)
{
  if (pending_gait_ || !gait_client_->service_is_ready()) {
    return false;
  }
  auto request = std::make_shared<Parameters::Request>();
  request->parameters.push_back(rclcpp::Parameter("gait", gait).to_parameter_msg());
  gait_requested_ = Clock::now();
  try {
    pending_gait_.emplace(PendingGait{gait, gait_client_->async_send_request(request),
        gait_requested_});
    return true;
  } catch (const std::exception & error) {
    RCLCPP_WARN(get_logger(), "Gait request failed: %s", error.what());
    return false;
  }
}

void AdapterNode::pollGait(Clock::time_point time)
{
  if (!pending_gait_) {
    return;
  }
  auto & pending = *pending_gait_;
  if (!pending.accepted &&
    pending.result.wait_for(std::chrono::seconds(0)) == std::future_status::ready)
  {
    try {
      const auto response = pending.result.get();
      pending.accepted = response->results.size() == 1 && response->results.front().successful;
    } catch (const std::exception & error) {
      RCLCPP_WARN(get_logger(), "Gait response failed: %s", error.what());
    }
    if (!pending.accepted) {
      pending_gait_.reset();
      return;
    }
  }
  if (pending.accepted && gait_ == pending.target && gait_received_ >= pending.sent) {
    pending_gait_.reset();
  } else if (elapsed(time, pending.sent) > gait_timeout_) {
    gait_client_->remove_pending_request(pending.result.request_id);
    pending_gait_.reset();
    RCLCPP_WARN(get_logger(), "Timed out waiting for gait confirmation");
  }
}

bool AdapterNode::gaitHold(double goal_distance)
{
  if (pending_gait_) {
    return true;
  }
  const auto time = Clock::now();
  if (!gait_switch_ || !gait_ || stairs_ || elapsed(time, gait_received_) > gait_timeout_) {
    return false;
  }
  const bool wants_precision = !goal_checker_.position_only &&
    goal_distance <= (final_phase_ ? final_exit_ : final_enter_);
  final_phase_ = wants_precision;
  if (elapsed(time, gait_requested_) < gait_cooldown_) {
    return false;
  }

  const auto target = wants_precision ? std::optional<int>(final_gait_) :
    (return_gait_ ? return_gait_ :
    (cruise_switch_ ? std::optional<int>(cruise_gait_) : std::nullopt));
  if (!target || *target == *gait_ || !requestGait(*target)) {
    return false;
  }
  if (wants_precision && !return_gait_) {
    return_gait_ = gait_;
  }
  return true;
}

}  // namespace mppi_local_planner::adapter
