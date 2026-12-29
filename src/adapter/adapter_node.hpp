// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#ifndef ADAPTER__ADAPTER_NODE_HPP_
#define ADAPTER__ADAPTER_NODE_HPP_

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "adapter_state.hpp"
#include "builtin_interfaces/msg/time.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "inspection_interfaces/srv/local_planner_configure.hpp"
#include "inspection_interfaces/srv/navigation_task.hpp"
#include "gmppi_local_planner/controller.hpp"
#include "nav2_core/goal_checker.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "cmd_vel_executive.hpp"
#include "path_post_processor.hpp"
#include "rcl_interfaces/srv/set_parameters.hpp"
#include "rcl_interfaces/srv/set_parameters_atomically.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_lifecycle/lifecycle_node.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "std_msgs/msg/header.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/u_int8.hpp"
#include "turn_guide.hpp"

namespace nav2_util
{
class NodeThread;
}  // namespace nav2_util

namespace gmppi_local_planner
{
class TerrainLocalCostmapLayer;
}  // namespace gmppi_local_planner

namespace gmppi_local_planner::adapter
{

class SynchronousCostmap2DROS : public nav2_costmap_2d::Costmap2DROS
{
public:
  using nav2_costmap_2d::Costmap2DROS::Costmap2DROS;

  void syncAndPublish();

protected:
  nav2_util::CallbackReturn on_configure(const rclcpp_lifecycle::State & state) override;
  nav2_util::CallbackReturn on_activate(const rclcpp_lifecycle::State & state) override;
  nav2_util::CallbackReturn on_deactivate(const rclcpp_lifecycle::State & state) override;
};

class AdapterNode final : public rclcpp_lifecycle::LifecycleNode
{
public:
  AdapterNode();
  ~AdapterNode() override;

  void start();
  rclcpp::CallbackGroup::SharedPtr executiveGroup() const {return executive_group_;}

private:
  using Configure = inspection_interfaces::srv::LocalPlannerConfigure;
  using Task = inspection_interfaces::srv::NavigationTask;
  using Parameters = rcl_interfaces::srv::SetParameters;
  using AtomicParameters = rcl_interfaces::srv::SetParametersAtomically;
  using Path = nav_msgs::msg::Path;
  using Pose = geometry_msgs::msg::PoseStamped;
  using Twist = geometry_msgs::msg::Twist;
  using Cloud = sensor_msgs::msg::PointCloud2;
  using Header = std_msgs::msg::Header;
  using ParameterMap = std::map<std::string, rclcpp::Parameter>;

  enum State : uint8_t {IDLE = 0, RUNNING = 1, FINISHED = 2};

  struct ArrivalChecker final : nav2_core::GoalChecker
  {
    double xy{0.1}, yaw{0.08726646};
    double max_vertical_distance{1.2};
    bool position_only{false};

    void initialize(
      const rclcpp_lifecycle::LifecycleNode::WeakPtr &, const std::string &,
      const std::shared_ptr<nav2_costmap_2d::Costmap2DROS>) override {}
    void reset() override {}

    bool isGoalReached(
      const geometry_msgs::msg::Pose & pose, const geometry_msgs::msg::Pose & goal,
      const Twist &) override;
    bool getTolerances(geometry_msgs::msg::Pose & pose, Twist & velocity) override;
  };

  template<typename Message>
  using Publisher = typename rclcpp_lifecycle::LifecyclePublisher<Message>::SharedPtr;

  double positive(
    const std::string & name, double fallback, bool zero_ok = false, bool read_only = false);
  CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  CallbackReturn on_activate(const rclcpp_lifecycle::State & state) override;
  CallbackReturn on_deactivate(const rclcpp_lifecycle::State & state) override;
  template<typename Message, typename Callback>
  void subscribe(const std::string & topic, const rclcpp::QoS & qos, Callback callback);
  void createInterfaces();

  void configureSegment(const Configure::Request & req, Configure::Response & res, bool follower);
  void modeCommand(
    const AtomicParameters::Request & request, AtomicParameters::Response & response, bool speed);
  void motionProfileCommand(
    const AtomicParameters::Request & request, AtomicParameters::Response & response);
  void handoff(
    rclcpp::Service<Task>::SharedPtr service, std::shared_ptr<rmw_request_id_t> header,
    const Task::Request & request, bool finish);
  void finishMotion(const char * reason = "motion_finished");
  void abortNavigation();
  void publishState();
  void publishGoal(const Pose & goal, bool final_approach);
  void publishPolicy(const std::string & id);
  void publishMotionProfileState();
  static ParameterMap unpack(const std::vector<rcl_interfaces::msg::Parameter> & values);

  double speedCap();
  void applySpeedLimit(const std::string & id);
  void configureEvent(const ParameterMap & parameters);
  void observeLease(const Status & lease);
  void offerEventPath(Path::ConstSharedPtr path);
  void publishReplan(const std::string & reason);
  void waitForReplan(const std::string & reason, int64_t observation = 0);
  bool usableEvent(Clock::time_point time);
  bool acceptPlan(const Path & path);
  void observeOdometry(nav_msgs::msg::Odometry::ConstSharedPtr message);
  void invalidateInputs(int64_t barrier);
  bool transformPose(Pose & pose, const std::string & frame);
  bool transformPlan(const Pose & pose, Path & result);
  std::size_t trimPlan(const Pose & pose, Path & plan);
  void observeHealth(const diagnostic_msgs::msg::DiagnosticArray & message);
  void observeGuard(bool stop_requested);
  bool blockedByInputGuard(Clock::time_point time);
  double stampAge(int64_t stamp);
  bool freshStamp(int64_t stamp, double timeout);
  static int64_t stampNs(const builtin_interfaces::msg::Time & stamp);
  static bool validPose(const geometry_msgs::msg::Pose & pose);
  static bool validTwist(const Twist & twist);

  void buildGaitProfileMap();
  bool selectMotionProfile(
    const std::string & name, const std::string & source, const std::string & command_id);
  void observeGait(int gait);

  struct RouteObservation
  {
    std::vector<geometry_msgs::msg::Point> obstacles;
    double deviation{0.0}, path_distance{0.0}, yaw{0.0};
  };
  RouteObservation observeRoute(const Pose & pose, const Path & plan);
  void trackObstacle(const RouteObservation & observation, const std::string & state);
  void publishObstacleSnapshot(const std::string & state);
  int64_t publishBlockage(const RouteObservation & observation, const Pose & pose);
  void monitorMotion(
    const Pose & pose, const RouteObservation & route, bool has_control, Clock::time_point time);
  static void field(Status & status, const std::string & key, const std::string & value);

  void tick(bool from_odom = false);
  void runControl(
    const Pose & pose, const Path & plan, const Pose & goal, const RouteObservation & route,
    Clock::time_point time, std::size_t closest, bool position_reached, bool final_approach,
    bool clear_preview);
  bool alignHeading(
    Path & preview, const Pose & pose, const Path & plan, const Pose & goal, std::size_t closest,
    bool position_reached);
  bool rotationClear(const Pose & pose, double yaw, double error);
  bool publishFallbackPath(const Pose & robot, const Pose & goal, Clock::time_point time);
  void transformRolloutToBody(
    Path & path, const Pose & robot, const Pose & goal, bool turn_guide);
  void publishLocalPath(Path & path, bool clear_preview);
  void updateExecutiveLimits();
  void stop();
  void suspend(const char * reason = nullptr);

  MPPIController controller_;
  ArrivalChecker goal_checker_;
  std::shared_ptr<SynchronousCostmap2DROS> costmap_;
  std::unique_ptr<nav2_util::NodeThread> costmap_thread_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<TerrainLocalCostmapLayer> terrain_layer_;
  rclcpp::TimerBase::SharedPtr control_, executive_timer_;
  rclcpp::CallbackGroup::SharedPtr executive_group_;
  CmdVelExecutive executive_;
  enum class HeadingAlignment {None, Path, Goal};
  HeadingAlignment heading_alignment_{HeadingAlignment::None};

  double frequency_, odom_timeout_, terrain_timeout_, plan_timeout_, health_timeout_,
    guard_timeout_;
  double deadzone_x_, deadzone_y_;
  double cmd_min_effective_speed_;
  double cmd_jx_max_, cmd_jy_max_, cmd_jz_max_;
  std::optional<int64_t> last_cmd_attempt_odom_stamp_ns_;
  double stop_range_, stop_clearance_, stop_clear_time_, stop_abort_timeout_;
  double final_approach_distance_;
  double footprint_radius_{0.0}, speed_limit_{0.0};
  bool require_health_, guard_enabled_, guard_fail_closed_, snapshots_;
  bool path_output_{false}, controller_configured_{false};
  TurnGuide turn_guide_;
  int64_t last_path_stamp_{0};
  std::optional<int64_t> last_planned_odom_stamp_ns_;
  PathPostProcessor path_post_processor_;
  bool force_replan_tick_{true};
  bool active_{false}, owns_motion_{true}, normal_completion_{true}, suspended_{true};
  bool guard_stop_{false};
  std::vector<int64_t> stair_gaits_;
  std::string default_profile_{"normal"}, profile_source_{"default"}, profile_command_id_;
  std::unordered_map<int64_t, std::string> gait_to_profile_;
  std::optional<int> gait_;
  Clock::time_point guard_received_{};

  std::string frame_, base_, guard_topic_, policy_{"avoid"}, speed_command_id_;
  State state_{IDLE};
  uint64_t task_id_{0}, segment_id_{0};
  std::optional<Configure::Request> planner_policy_, follower_policy_, staged_policy_;
  std::optional<EventSession> event_;
  Path::ConstSharedPtr pending_event_path_;
  Path plan_;
  std::size_t plan_anchor_{0};
  Clock::time_point plan_received_{}, deviation_since_{}, blockage_since_{}, stop_since_{},
    clear_since_{};
  Clock::time_point motion_report_{}, blockage_episode_{};
  std::optional<geometry_msgs::msg::Point> recovery_start_;
  std::optional<Pose> snapshot_obstacle_;
  double snapshot_distance_{0.0};
  std::string snapshot_id_;
  std::optional<rclcpp::Client<Task>::FutureAndRequestId> abort_request_;
  Clock::time_point abort_sent_{};
  bool abort_pending_{false};

  nav_msgs::msg::Odometry::ConstSharedPtr odom_;
  LocalizationHealth health_;
  MotionMonitor monitor_;
  Clock::time_point odom_received_{}, last_odom_triggered_tick_{};
  int64_t odom_stamp_{0}, projected_stamp_{0}, reset_stamp_{0};

  std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;
  Publisher<Twist> cmd_;
  Publisher<Path> local_path_;
  Publisher<Header> turn_preview_;
  rclcpp::Publisher<std_msgs::msg::Header>::SharedPtr clear_preview_;
  Publisher<std_msgs::msg::UInt8> nav_state_;
  Publisher<std_msgs::msg::String> goal_state_, obstacle_state_, speed_state_,
    motion_profile_state_;
  Publisher<Status> motion_block_, replan_;
  Publisher<Cloud> blockage_;
  Publisher<diagnostic_msgs::msg::DiagnosticArray> obstacle_event_;
  Publisher<geometry_msgs::msg::PolygonStamped> footprint_;
  rclcpp::Service<Configure>::SharedPtr planner_configure_, follower_configure_;
  rclcpp::Service<Task>::SharedPtr quiesce_, finish_;
  rclcpp::Service<Parameters>::SharedPtr event_configure_;
  rclcpp::Service<AtomicParameters>::SharedPtr obstacle_command_, speed_command_,
    motion_profile_command_;
  rclcpp::Client<Task>::SharedPtr abort_client_;
};

}  // namespace gmppi_local_planner::adapter

#endif  // ADAPTER__ADAPTER_NODE_HPP_
