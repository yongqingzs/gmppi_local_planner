// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "adapter_node.hpp"

namespace gmppi_local_planner::adapter
{

void AdapterNode::buildGaitProfileMap()
{
  const auto available = controller_.getAvailableMotionProfiles();
  const auto overrides = get_node_parameters_interface()->get_parameter_overrides();
  if (overrides.count("default_profile") == 0) {
    default_profile_ = controller_.getDefaultMotionProfileName();
  }
  if (std::find(available.begin(), available.end(), default_profile_) == available.end()) {
    throw std::invalid_argument("unknown default_profile: " + default_profile_);
  }

  gait_to_profile_.clear();
  std::vector<int64_t> explicit_stair_gaits;
  for (const auto & profile : available) {
    const std::string param_name = "gait_profile_map." + profile;
    const auto gaits = declare_parameter<std::vector<int64_t>>(
      param_name, std::vector<int64_t>{});
    if (profile == "stair") {
      explicit_stair_gaits = gaits;
    }
    for (const auto gait : gaits) {
      const auto [it, inserted] = gait_to_profile_.emplace(gait, profile);
      if (!inserted && it->second != profile) {
        throw std::invalid_argument(
                "gait " + std::to_string(gait) + " mapped to multiple profiles: " +
                it->second + " and " + profile);
      }
    }
  }

  // Backward compatibility: fall back to stair_gaits when gait_profile_map.stair is empty.
  const bool has_stair = std::find(available.begin(), available.end(), "stair") != available.end();
  if (has_stair && explicit_stair_gaits.empty()) {
    for (const auto gait : stair_gaits_) {
      gait_to_profile_.emplace(gait, "stair");
    }
  }
}

bool AdapterNode::selectMotionProfile(
  const std::string & name, const std::string & source, const std::string & command_id)
{
  if (!controller_.setMotionProfile(name)) {
    RCLCPP_WARN(get_logger(), "Unknown motion profile: %s", name.c_str());
    return false;
  }
  profile_source_ = source;
  profile_command_id_ = command_id;
  applySpeedLimit(speed_command_id_);
  publishMotionProfileState();
  return true;
}

void AdapterNode::observeGait(int gait)
{
  gait_ = gait;
  if (!active_) {
    return;
  }
  const auto it = gait_to_profile_.find(gait);
  const std::string & target = it != gait_to_profile_.end() ? it->second : default_profile_;
  if (controller_.getActiveMotionProfileName() == target && profile_source_ == "gait") {
    return;
  }
  selectMotionProfile(target, "gait", "");
}

}  // namespace gmppi_local_planner::adapter
