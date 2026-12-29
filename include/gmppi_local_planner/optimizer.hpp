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

#ifndef GMPPI_LOCAL_PLANNER__OPTIMIZER_HPP_
#define GMPPI_LOCAL_PLANNER__OPTIMIZER_HPP_

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

// xtensor creates warnings that needs to be ignored as we are building with -Werror
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
#include <xtensor/xtensor.hpp>
#include <xtensor/xview.hpp>
#pragma GCC diagnostic pop

#include "rclcpp_lifecycle/lifecycle_node.hpp"

#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav2_core/goal_checker.hpp"
#include "nav2_core/controller_exceptions.hpp"

#include "geometry_msgs/msg/twist.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/path.hpp"

#include "gmppi_local_planner/models/motion_profile.hpp"
#include "gmppi_local_planner/models/optimizer_settings.hpp"
#include "gmppi_local_planner/motion_models.hpp"
#include "gmppi_local_planner/critic_manager.hpp"
#include "gmppi_local_planner/models/state.hpp"
#include "gmppi_local_planner/models/trajectories.hpp"
#include "gmppi_local_planner/models/path.hpp"
#include "gmppi_local_planner/tools/noise_generator.hpp"
#include "gmppi_local_planner/tools/parameters_handler.hpp"
#include "gmppi_local_planner/tools/utils.hpp"

#ifdef __APPLE__
  #include "gmppi_local_planner/tools/apple_utils.hpp"
#endif

namespace gmppi_local_planner
{

/**
 * @class gmppi_local_planner::Optimizer
 * @brief Main algorithm optimizer of the MPPI Controller
 */
class OmniEnvelopeMotionModel;

class Optimizer
{
public:
  /**
    * @brief Constructor for gmppi_local_planner::Optimizer
    */
  Optimizer() = default;

  /**
   * @brief Destructor for gmppi_local_planner::Optimizer
   */
  ~Optimizer() {shutdown();}


  /**
   * @brief Initializes optimizer on startup
   * @param parent WeakPtr to node
   * @param name Name of plugin
   * @param costmap_ros Costmap2DROS object of environment
   * @param dynamic_parameter_handler Parameter handler object
   */
  void initialize(
    rclcpp_lifecycle::LifecycleNode::WeakPtr parent, const std::string & name,
    std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros,
    ParametersHandler * dynamic_parameters_handler);

  /**
   * @brief Shutdown for optimizer at process end
   */
  void shutdown();

  /**
   * @brief Compute control using MPPI algorithm
   * @param robot_pose Pose of the robot at given time
   * @param robot_speed Speed of the robot at given time
   * @param plan Path plan to track
   * @param goal_checker Object to check if goal is completed
   * @return TwistStamped of the MPPI control
   */
  geometry_msgs::msg::TwistStamped evalControl(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    const geometry_msgs::msg::Twist & robot_speed, const nav_msgs::msg::Path & plan,
    const geometry_msgs::msg::Pose & goal, nav2_core::GoalChecker * goal_checker);

  /**
   * @brief Get the trajectories generated in a cycle for visualization
   * @return Set of trajectories evaluated in cycle
   */
  models::Trajectories & getGeneratedTrajectories();

  /**
   * @brief Get the optimal trajectory for a cycle for visualization
   * @return Optimal trajectory
   */
  xt::xtensor<float, 2> getOptimizedTrajectory();

  // The rollout used for the last command, before shifting the warm start.
  const xt::xtensor<float, 2> & getLastOptimalTrajectory() const {return last_trajectory_;}
  const models::ControlSequence & getLastOptimalControlSequence() const {return last_controls_;}
  models::EffectiveSpeedLimits getEffectiveSpeedLimits() const
  {
    return settings_.effective_speed;
  }

  struct FrenetDiagnostics
  {
    struct Group
    {
      float min_critic_cost;
      float gamma_at_min_critic;
      float min_total_cost;
      float gamma_at_min_total;
      float best_vx;
      float best_wz;
      float softmax_mass;
    };
    Group frenet{};
    Group other{};
    float reference_us{0.0f};
    float sampling_us{0.0f};
    float ess{0.0f};
    bool scored{false};
  };

  const FrenetDiagnostics & getFrenetDiagnostics() const {return frenet_diagnostics_;}

  double getModelDt() const {return settings_.model_dt;}
  models::ControlConstraints getActiveConstraints() const {return settings_.constraints;}
  std::shared_ptr<const OmniEnvelopeMotionModel> getOmniEnvelopeModel() const;

  bool setMotionProfile(const std::string & profile_name);
  std::string getActiveMotionProfileName() const {return active_profile_name_;}
  std::string getDefaultMotionProfileName() const {return default_profile_name_;}
  std::shared_ptr<const models::MotionProfile> getActiveMotionProfile() const
  {
    return active_profile_;
  }
  std::vector<std::string> getAvailableMotionProfiles() const;


  /**
   * @brief Set the maximum speed based on the speed limits callback
   * @param speed_limit Limit of the speed for use
   * @param percentage Whether the speed limit is absolute or relative
   */
  void setSpeedLimit(double speed_limit, bool percentage);

  /**
   * @brief Reset the optimization problem to initial conditions
   * @param Whether to reset the constraints to its base values
   */
  void reset(bool reset_dynamic_speed_limits = true);

protected:
  /**
   * @brief Main function to generate, score, and return trajectories
   */
  void optimize();

  /**
   * @brief Prepare state information on new request for trajectory rollouts
   * @param robot_pose Pose of the robot at given time
   * @param robot_speed Speed of the robot at given time
   * @param plan Path plan to track
   * @param goal_checker Object to check if goal is completed
   */
  void prepare(
    const geometry_msgs::msg::PoseStamped & robot_pose,
    const geometry_msgs::msg::Twist & robot_speed,
    const nav_msgs::msg::Path & plan,
    const geometry_msgs::msg::Pose & goal, nav2_core::GoalChecker * goal_checker);

  /**
   * @brief Obtain the main controller's parameters
   */
  void getParams();

  void buildMotionProfiles();
  void applyActiveSpeedLimit(bool cap_to_profile);
  void syncMotionModelProfile();

  /**
   * @brief Set the motion model of the vehicle platform
   * @param model Model string to use
   */
  void setMotionModel(const std::string & model);

  /**
   * @brief Shift the optimal control sequence after processing for
   * next iterations initial conditions after execution
   */
  void shiftControlSequence();

  /**
   * @brief updates generated trajectories with noised trajectories
   * from the last cycle's optimal control
   */
  void generateNoisedTrajectories();

  void prepareFrenetReference();
  void sampleFrenet(unsigned int first_row, unsigned int count);
  unsigned int sampleEscapePrimitives(unsigned int first_row, unsigned int max_count);

  /**
   * @brief Apply hard vehicle constraints on control sequence
   */
  void applyControlSequenceConstraints();

  /**
   * @brief  Update velocities in state
   * @param state fill state with velocities on each step
   */
  void updateStateVelocities(models::State & state) const;

  /**
   * @brief  Update initial velocity in state
   * @param state fill state
   */
  void updateInitialStateVelocities(models::State & state) const;

  /**
   * @brief predict velocities in state using model
   * for time horizon equal to timesteps
   * @param state fill state
   */
  void propagateStateVelocitiesFromInitials(models::State & state) const;

  /**
   * @brief Rollout velocities in state to poses
   * @param trajectories to rollout
   * @param state fill state
   */
  void integrateStateVelocities(
    models::Trajectories & trajectories,
    const models::State & state) const;

  /**
   * @brief Rollout the first row_count rows of velocities in state to poses
   * @param trajectories to rollout
   * @param state fill state
   * @param row_count number of batch rows to integrate
   */
  void integrateStateVelocities(
    models::Trajectories & trajectories,
    const models::State & state,
    std::size_t row_count) const;

  /**
   * @brief Rollout velocities in state to poses
   * @param trajectories to rollout
   * @param state fill state
   */
  void integrateStateVelocities(
    xt::xtensor<float, 2> & trajectories,
    const xt::xtensor<float, 2> & state) const;

  /**
   * @brief Update control sequence with state controls weighted by costs
   * using softmax function
   */
  void updateControlSequence();

  /**
   * @brief Convert control sequence to a twist commant
   * @param stamp Timestamp to use
   * @return TwistStamped of command to send to robot base
   */
  geometry_msgs::msg::TwistStamped
  getControlFromSequenceAsTwist(const builtin_interfaces::msg::Time & stamp);

  /**
   * @brief Whether the motion model is holonomic
   * @return Bool if holonomic to populate `y` axis of state
   */
  bool isHolonomic() const;

  /**
   * @brief Using control frequence and time step size, determine if trajectory
   * offset should be used to populate initial state of the next cycle
   */
  void setOffset(double controller_frequency);

  /**
   * @brief Perform fallback behavior to try to recover from a set of trajectories in collision
   * @param fail Whether the system failed to recover from
   */
  bool fallback(bool fail);

protected:
  rclcpp_lifecycle::LifecycleNode::WeakPtr parent_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  nav2_costmap_2d::Costmap2D * costmap_;
  std::string name_;

  std::shared_ptr<MotionModel> motion_model_;

  ParametersHandler * parameters_handler_;
  CriticManager critic_manager_;
  NoiseGenerator noise_generator_;

  models::OptimizerSettings settings_;
  models::SamplingStd configured_sampling_std_{};
  std::string default_profile_name_{"normal"};
  std::string active_profile_name_{"normal"};
  std::unordered_map<std::string, std::shared_ptr<const models::MotionProfile>> profiles_;
  std::shared_ptr<const models::MotionProfile> active_profile_;
  double speed_limit_{0.0};
  bool speed_limit_percentage_{false};
  size_t fallback_count_{0};

  models::State state_;
  models::ControlSequence control_sequence_;
  std::array<gmppi_local_planner::models::Control, 4> control_history_;
  xt::xtensor<float, 2> last_trajectory_;
  models::ControlSequence last_controls_;
  models::Trajectories generated_trajectories_;
  models::Path path_;
  static constexpr float frenet_spacing_ = 0.05f;
  struct FrenetPoint
  {
    float x, y, yaw, curvature, speed_limit;
  };
  std::array<FrenetPoint, 101> frenet_reference_{};
  unsigned int frenet_size_{0};
  unsigned int frenet_first_row_{0};
  unsigned int frenet_row_count_{0};
  std::size_t noisy_row_count_{0};
  std::vector<float> cached_deterministic_costs_;
  bool has_cached_deterministic_{false};
  bool collect_frenet_diagnostics_{false};
  FrenetDiagnostics frenet_diagnostics_;
  xt::xtensor<float, 1> critic_costs_;
  geometry_msgs::msg::Pose goal_;
  xt::xtensor<float, 1> costs_;
  std::vector<float> softmax_weights_;

  CriticData critics_data_ = {
    state_, generated_trajectories_, path_, goal_,
    costs_, settings_.model_dt, false, nullptr, nullptr,
    std::nullopt, std::nullopt};  /// Caution, keep references

  rclcpp::Logger logger_{rclcpp::get_logger("MPPIController")};

  geometry_msgs::msg::Twist last_command_vel_;
};

template<typename E>
inline auto cumsum_1d(const E & expression)
{
  #ifdef __APPLE__
  return utils::manual_cumsum_1d(expression);
  #else
  return xt::cumsum(expression, 0);
  #endif
}

template<typename E>
inline auto cumsum_2d(const E & expression, int axis)
{
 #ifdef __APPLE__
  return utils::manual_cumsum_2d(expression, axis);
 #else
  return xt::cumsum(expression, axis);
 #endif
}

}  // namespace gmppi_local_planner

#endif  // GMPPI_LOCAL_PLANNER__OPTIMIZER_HPP_
