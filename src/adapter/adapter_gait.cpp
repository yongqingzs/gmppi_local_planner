// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <algorithm>

#include "adapter_node.hpp"

namespace gmppi_local_planner::adapter
{

namespace
{
constexpr auto stair_parameter = "FollowPath.OmniEnvelope.stair_mode_enabled";
}  // namespace

void AdapterNode::observeGait(int gait)
{
  gait_ = gait;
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

}  // namespace gmppi_local_planner::adapter
