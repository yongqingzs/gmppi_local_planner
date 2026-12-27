// Copyright (c) 2022 Samsung Research America, @artofnothingness Alexey Budyakov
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

#ifndef GMPPI_LOCAL_PLANNER__CONTROLLER_HPP_
#define GMPPI_LOCAL_PLANNER__CONTROLLER_HPP_

#include <memory>
#include <string>
#include <vector>

#include "gmppi_local_planner/tools/path_handler.hpp"
#include "gmppi_local_planner/optimizer.hpp"
#include "gmppi_local_planner/tools/trajectory_visualizer.hpp"
#include "gmppi_local_planner/models/constraints.hpp"
#include "gmppi_local_planner/tools/utils.hpp"

#include "nav2_core/controller.hpp"
#include "nav2_core/goal_checker.hpp"
#include "rclcpp/rclcpp.hpp"

namespace gmppi_local_planner
{

/**
 * @class gmppi_local_planner::MPPIController
 * @brief Main plugin controller for MPPI Controller
 */
class MPPIController : public nav2_core::Controller
{
public:
  /**
    * @brief Constructor for gmppi_local_planner::MPPIController
    */
  MPPIController() = default;

  /**
    * @brief Configure controller on bringup
    * @param parent WeakPtr to node
    * @param name Name of plugin
    * @param tf TF buffer to use
    * @param costmap_ros Costmap2DROS object of environment
    */
  void configure(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent,
    std::string name, const std::shared_ptr<tf2_ros::Buffer> tf,
    const std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;

  /**
    * @brief Cleanup resources
    */
  void cleanup() override;

  /**
    * @brief Activate controller
    */
  void activate() override;

  /**
    * @brief Deactivate controller
    */
  void deactivate() override;

  /**
    * @brief Reset the controller state between tasks
    */
  void reset() override;

  /**
    * @brief Main method to compute velocities using the optimizer
    * @param robot_pose Robot pose
    * @param robot_speed Robot speed
    * @param goal_checker Pointer to the goal checker for awareness if completed task
    */
  geometry_msgs::msg::TwistStamped computeVelocityCommands(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    const geometry_msgs::msg::Twist & robot_speed,
    nav2_core::GoalChecker * goal_checker) override;

  /**
    * @brief Set new reference path to track
    * @param path Path to track
    */
  void setPlan(const nav_msgs::msg::Path & path) override;

  /**
    * @brief Set new speed limit from callback
    * @param speed_limit Speed limit to use
    * @param percentage Bool if the speed limit is absolute or relative
    */
  void setSpeedLimit(const double & speed_limit, const bool & percentage) override;

  const xt::xtensor<float, 2> & getLastOptimalTrajectory() const
  {
    return optimizer_.getLastOptimalTrajectory();
  }

  const models::ControlSequence & getLastOptimalControlSequence() const
  {
    return optimizer_.getLastOptimalControlSequence();
  }

  models::EffectiveSpeedLimits getEffectiveSpeedLimits() const
  {
    return optimizer_.getEffectiveSpeedLimits();
  }

  double getModelDt() const {return optimizer_.getModelDt();}
  models::ControlConstraints getActiveConstraints() const
  {
    return optimizer_.getActiveConstraints();
  }

  std::shared_ptr<const OmniEnvelopeMotionModel> getOmniEnvelopeModel() const
  {
    return optimizer_.getOmniEnvelopeModel();
  }

  bool setMotionProfile(const std::string & profile_name);
  std::string getActiveMotionProfileName() const
  {
    return optimizer_.getActiveMotionProfileName();
  }
  std::string getDefaultMotionProfileName() const
  {
    return optimizer_.getDefaultMotionProfileName();
  }
  std::shared_ptr<const models::MotionProfile> getActiveMotionProfile() const
  {
    return optimizer_.getActiveMotionProfile();
  }
  std::vector<std::string> getAvailableMotionProfiles() const
  {
    return optimizer_.getAvailableMotionProfiles();
  }

protected:
  /**
    * @brief Visualize trajectories
    * @param transformed_plan Transformed input plan
    */
  void visualize(
    nav_msgs::msg::Path transformed_plan,
    const builtin_interfaces::msg::Time & cmd_stamp);

  std::string name_;
  rclcpp_lifecycle::LifecycleNode::WeakPtr parent_;
  rclcpp::Logger logger_{rclcpp::get_logger("MPPIController")};
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;

  std::unique_ptr<ParametersHandler> parameters_handler_;
  Optimizer optimizer_;
  PathHandler path_handler_;
  TrajectoryVisualizer trajectory_visualizer_;

  bool visualize_;
};

}  // namespace gmppi_local_planner

#endif  // GMPPI_LOCAL_PLANNER__CONTROLLER_HPP_
