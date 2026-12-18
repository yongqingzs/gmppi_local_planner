// Copyright 2026 mppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "adapter_state.hpp"
#include "builtin_interfaces/msg/time.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "inspection_interfaces/srv/local_planner_configure.hpp"
#include "inspection_interfaces/srv/navigation_task.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "mppi_local_planner/controller.hpp"
#include "mppi_local_planner/terrain_local_costmap_layer.hpp"
#include "mppi_local_planner/tools/utils.hpp"
#include "nav2_util/node_thread.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rcl_interfaces/srv/set_parameters.hpp"
#include "rcl_interfaces/srv/set_parameters_atomically.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/header.hpp"
#include "std_msgs/msg/int32.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/u_int8.hpp"

namespace mppi_local_planner::adapter
{
namespace
{
using Configure = inspection_interfaces::srv::LocalPlannerConfigure;
using Task = inspection_interfaces::srv::NavigationTask;
using Parameters = rcl_interfaces::srv::SetParameters;
using AtomicParameters = rcl_interfaces::srv::SetParametersAtomically;
using Path = nav_msgs::msg::Path;
using Pose = geometry_msgs::msg::PoseStamped;
using Twist = geometry_msgs::msg::Twist;
using Cloud = sensor_msgs::msg::PointCloud2;
using Header = std_msgs::msg::Header;
using Json = nlohmann::json;

enum State : uint8_t {IDLE = 0, RUNNING = 1, FINISHED = 2};

constexpr auto body_frame = "horizon";
constexpr double no_final_yaw_path_marker = 98.0;  // pathFollower position-only marker
constexpr auto stair_parameter = "FollowPath.D1MTurnFeasible.stair_mode_enabled";
constexpr std::string_view prefix = "local_costmap.";
constexpr double max_tf_fallback_age = 0.25;

bool validPose(const geometry_msgs::msg::Pose & pose)
{
  const auto & p = pose.position;
  const auto & q = pose.orientation;
  const double norm = std::hypot(std::hypot(q.x, q.y), std::hypot(q.z, q.w));
  return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
         std::isfinite(norm) && std::abs(norm - 1.0) < 0.01;
}

bool validTwist(const Twist & twist)
{
  return std::isfinite(twist.linear.x) && std::isfinite(twist.linear.y) &&
         std::isfinite(twist.angular.z);
}

int64_t stampNs(const builtin_interfaces::msg::Time & stamp)
{
  if (stamp.sec < 0 || stamp.nanosec >= 1000000000) {
    return 0;
  }
  return static_cast<int64_t>(stamp.sec) * 1000000000 + stamp.nanosec;
}

void field(Status & status, const std::string & key, const std::string & value)
{
  status.values.emplace_back().set__key(key).set__value(value);
}

using ParameterMap = std::map<std::string, rclcpp::Parameter>;

ParameterMap unpack(const std::vector<rcl_interfaces::msg::Parameter> & values)
{
  ParameterMap parameters;
  for (const auto & value : values) {
    if (!parameters.emplace(value.name, rclcpp::Parameter::from_parameter_msg(value)).second) {
      throw std::invalid_argument("duplicate parameter " + value.name);
    }
  }
  return parameters;
}

struct ArrivalChecker final : nav2_core::GoalChecker
{
  double xy{0.1}, yaw{0.08726646};
  bool position_only{false};

  void initialize(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr &, const std::string &,
    const std::shared_ptr<nav2_costmap_2d::Costmap2DROS>) override {}
  void reset() override {}

  bool isGoalReached(
    const geometry_msgs::msg::Pose & pose, const geometry_msgs::msg::Pose & goal,
    const Twist &) override
  {
    return distance(pose.position, goal.position) <= xy &&
           (position_only ||
           std::abs(yawError(tf2::getYaw(goal.orientation), tf2::getYaw(pose.orientation))) <= yaw);
  }

  bool getTolerances(geometry_msgs::msg::Pose & pose, Twist & velocity) override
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
};
}  // namespace

class AdapterNode final : public rclcpp_lifecycle::LifecycleNode
{
public:
  AdapterNode()
  : LifecycleNode("mppi_local_planner_node", rclcpp::NodeOptions(), false)
  {
    rcl_interfaces::msg::ParameterDescriptor output_descriptor;
    output_descriptor.read_only = true;
    const auto output_mode = declare_parameter<std::string>(
      "output_mode", "cmd_vel", output_descriptor);
    if (output_mode != "cmd_vel" && output_mode != "path") {
      throw std::invalid_argument("output_mode must be cmd_vel or path");
    }
    path_output_ = output_mode == "path";
    frequency_ = positive("controller_frequency", 20.0);
    odom_timeout_ = positive("odom_timeout", 0.5);
    terrain_timeout_ = positive("terrain_timeout", 0.4);
    plan_timeout_ = positive("plan_timeout", 3.0);
    require_health_ = declare_parameter("localization_health_required", true);
    health_timeout_ = positive("localization_health_timeout", 0.2);
    guard_enabled_ = declare_parameter("dynamic_safety_guard_enabled", true);
    guard_fail_closed_ = declare_parameter("dynamic_safety_guard_fail_closed", false);
    guard_timeout_ = positive("dynamic_safety_guard_timeout", 0.5);
    guard_topic_ = declare_parameter("dynamic_safety_guard_topic",
        "/intent_safety_guard/stop_request");
    deadzone_x_ = positive("cmd_deadzone_x", 0.05, true);
    deadzone_y_ = positive("cmd_deadzone_y", 0.05, true);
    cmd_smoothing_alpha_ = positive("cmd_smoothing_alpha", 0.5);
    if (cmd_smoothing_alpha_ > 1.0) {
      throw std::invalid_argument("invalid parameter cmd_smoothing_alpha");
    }
    cmd_min_effective_speed_ = positive("cmd_min_effective_speed", 0.0, true, true);
    goal_checker_.xy = positive("terminal_xy_tolerance", 0.1);
    goal_checker_.yaw = positive("terminal_yaw_tolerance", 0.08726646);
    stop_range_ = positive("obstacle_stop_detection_range", 2.5);
    stop_clearance_ = positive("obstacle_stop_clearance", 0.4, true);
    stop_clear_time_ = positive("obstacle_stop_clear_time", 0.5, true);
    stop_abort_timeout_ = positive("obstacle_stop_abort_timeout", 10.0);
    snapshots_ = declare_parameter("obstacle_snapshot_enabled", false);
    stair_gaits_ = declare_parameter("stair_gaits", std::vector<int64_t>{6, 7, 8, 36});
    gait_switch_ = declare_parameter("gait_switch_enabled", false);
    cruise_switch_ = declare_parameter("cruise_gait_switch_enabled", false);
    cruise_gait_ = declare_parameter("cruise_gait", 33);
    final_gait_ = declare_parameter("final_goal_gait", 32);
    final_enter_ = positive("final_gait_enter_distance", 1.2);
    final_exit_ = positive("final_gait_exit_distance", 1.6);
    gait_cooldown_ = positive("gait_request_cooldown", 4.0);
    gait_timeout_ = positive("gait_confirm_timeout", 2.0);
    declare_parameter("FollowPath.motion_model", "D1MTurnFeasible");
    positive("FollowPath.vx_max", 2.2);
  }

  ~AdapterNode() override
  {
    if (controller_configured_) {
      controller_.cleanup();
    }
  }

  void start()
  {
    if (configure().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
      throw std::runtime_error("MPPI adapter configuration failed");
    }
    startup_ = create_wall_timer(std::chrono::milliseconds(50), [this]() {
          std::string error;
          if (!tf_->canTransform(frame_, base_, tf2::TimePointZero, &error)) {
            RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 5000, "Waiting for TF %s -> %s",
          frame_.c_str(), base_.c_str());
            return;
          }
          startup_->cancel();
          if (activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
            throw std::runtime_error("MPPI adapter activation failed");
          }
    });
  }

private:
  template<typename Message>
  using Publisher = typename rclcpp_lifecycle::LifecyclePublisher<Message>::SharedPtr;

  double positive(
    const std::string & name, double fallback, bool zero_ok = false, bool read_only = false)
  {
    rcl_interfaces::msg::ParameterDescriptor descriptor;
    descriptor.read_only = read_only;
    const double value = declare_parameter(name, fallback, descriptor);
    if (!std::isfinite(value) || value < 0 || (!zero_ok && value == 0)) {
      throw std::invalid_argument("invalid parameter " + name);
    }
    return value;
  }

  CallbackReturn on_configure(const rclcpp_lifecycle::State &) override
  {
    const auto name = std::string(get_fully_qualified_name());
    rclcpp::NodeOptions options;
    options.use_global_arguments(false).arguments(
      {"--ros-args", "-r", "__node:=local_costmap", "-r", "__ns:=" + name});
    options.parameter_overrides({
        rclcpp::Parameter("use_sim_time", get_parameter("use_sim_time").as_bool()),
        rclcpp::Parameter("global_frame", "map"),
        rclcpp::Parameter("robot_base_frame", "horizon"),
        rclcpp::Parameter("rolling_window", true),
        rclcpp::Parameter("width", 8), rclcpp::Parameter("height", 8),
        rclcpp::Parameter("resolution", 0.1),
        rclcpp::Parameter("update_frequency", frequency_),
        rclcpp::Parameter("footprint",
          "[[0.5, 0.235], [0.5, -0.235], [-0.5, -0.235], [-0.5, 0.235]]"),
        rclcpp::Parameter("footprint_padding", 0.0),
        rclcpp::Parameter("plugins", std::vector<std::string>{"terrain_layer", "inflation_layer"}),
        rclcpp::Parameter("terrain_layer.plugin", "mppi_local_planner::TerrainLocalCostmapLayer"),
        rclcpp::Parameter("terrain_layer.observation_timeout", terrain_timeout_),
        rclcpp::Parameter("inflation_layer.plugin", "nav2_costmap_2d::InflationLayer"),
        rclcpp::Parameter("inflation_layer.inflation_radius", 0.6),
        rclcpp::Parameter("inflation_layer.cost_scaling_factor", 3.0)});
    for (const auto & [key, value] : get_node_parameters_interface()->get_parameter_overrides()) {
      if (key.compare(0, prefix.size(), prefix) == 0) {
        options.append_parameter_override(key.substr(prefix.size()),
            value);
      }
    }
    costmap_ = std::make_shared<nav2_costmap_2d::Costmap2DROS>(options);
    costmap_thread_ = std::make_unique<nav2_util::NodeThread>(costmap_);
    if (costmap_->configure().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_INACTIVE) {
      return CallbackReturn::FAILURE;
    }
    for (const auto & layer : *costmap_->getLayeredCostmap()->getPlugins()) {
      terrain_layer_ = std::dynamic_pointer_cast<TerrainLocalCostmapLayer>(layer);
      if (terrain_layer_) {
        break;
      }
    }
    if (!terrain_layer_) {
      throw std::invalid_argument("local_costmap requires a TerrainLocalCostmapLayer");
    }
    tf_ = costmap_->getTfBuffer();
    frame_ = costmap_->getGlobalFrameID();
    base_ = costmap_->getBaseFrameID();
    for (const auto & point : costmap_->getRobotFootprint()) {
      footprint_radius_ = std::max(footprint_radius_, std::hypot(point.x, point.y));
    }
    controller_configured_ = true;
    controller_.configure(shared_from_this(), "FollowPath", tf_, costmap_);
    createInterfaces();
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_activate(const rclcpp_lifecycle::State & state) override
  {
    if (costmap_->activate().id() != lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
      return CallbackReturn::FAILURE;
    }
    controller_.activate();
    LifecycleNode::on_activate(state);
    active_ = true;
    publishState();
    publishPolicy("");
    applySpeedLimit("");
    if (gait_) {
      observeGait(*gait_);
    }
    stop();
    control_ = create_wall_timer(std::chrono::duration<double>(1.0 / frequency_), [this]() {
          tick();
    });
    return CallbackReturn::SUCCESS;
  }

  CallbackReturn on_deactivate(const rclcpp_lifecycle::State & state) override
  {
    control_->cancel();
    stop();
    active_ = false;
    controller_.deactivate();
    costmap_->deactivate();
    return LifecycleNode::on_deactivate(state);
  }

  template<typename Message, typename Callback>
  void subscribe(const std::string & topic, const rclcpp::QoS & qos, Callback callback)
  {
    subscriptions_.push_back(create_subscription<Message>(topic, qos, std::move(callback)));
  }

  void createInterfaces()
  {
    const auto latched = rclcpp::QoS(1).reliable().transient_local();
    const auto sensor = rclcpp::SensorDataQoS().keep_last(1);
    if (path_output_) {
      turn_preview_ = create_publisher<Header>("/local_planner/turn_path_preview", 5);
      clear_preview_ = create_publisher<Header>("/local_planner/clear_path_preview", 5);
    } else {
      cmd_ = create_publisher<Twist>("/cmd_vel_nav", 1);
      speed_state_ = create_publisher<std_msgs::msg::String>(
        "/navigation/speed_limit_state", latched);
    }
    local_path_ = create_publisher<Path>("/local_path", 5);
    nav_state_ = create_publisher<std_msgs::msg::UInt8>("/local_planner/navigation_state", latched);
    goal_state_ = create_publisher<std_msgs::msg::String>("/local_planner/goal_state", latched);
    motion_block_ = create_publisher<Status>("/local_planner/motion_block_state", 10);
    replan_ = create_publisher<Status>("/local_planner/replan_request", 10);
    blockage_ = create_publisher<Cloud>("/local_planner/global_blockage", 5);
    obstacle_event_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
      "/local_planner/obstacle_event", 10);
    obstacle_state_ = create_publisher<std_msgs::msg::String>("/navigation/obstacle_policy_state",
        latched);
    footprint_ = create_publisher<geometry_msgs::msg::PolygonStamped>("/footprint",
        rclcpp::SensorDataQoS());

    subscribe<nav_msgs::msg::Odometry>("/odometry_horizon", sensor,
      [this](nav_msgs::msg::Odometry::ConstSharedPtr message) {
        observeOdometry(std::move(message));
        });
    subscribe<Path>("/plan", rclcpp::QoS(5), [this](const Path & path) {
        if (active_ && owns_motion_ && !event_) {
          acceptPlan(path);
        }
    });
    subscribe<Path>("/multi_map_nav/event_plan", rclcpp::QoS(5), [this](Path::ConstSharedPtr path) {
        offerEventPath(std::move(path));
    });
    subscribe<Status>("/multi_map_nav/event_path_lease", rclcpp::QoS(5),
      [this](const Status & lease) {
        observeLease(lease);
    });
    subscribe<diagnostic_msgs::msg::DiagnosticArray>("/localization_health", rclcpp::QoS(1),
      [this](const diagnostic_msgs::msg::DiagnosticArray & message) {
        const auto allowed = health_.allowed;
        const auto source = health_.source;
        health_.observe(message, stampAge(stampNs(message.header.stamp)), health_timeout_,
          Clock::now());
        if (allowed != health_.allowed || (!source.empty() && source != health_.source)) {
          invalidateInputs(now().nanoseconds());
        }
      });
    subscribe<Header>("/localization_reset", latched, [this](const Header & reset) {
        invalidateInputs(std::max(now().nanoseconds(), stampNs(reset.stamp)));
    });
    subscribe<std_msgs::msg::Int32>("/robot_gait_state", rclcpp::QoS(1),
      [this](const std_msgs::msg::Int32 & message) {observeGait(message.data);});
    subscribe<std_msgs::msg::Bool>(guard_topic_, rclcpp::QoS(1),
      [this](const std_msgs::msg::Bool & message) {
        guard_stop_ = message.data;
        guard_received_ = Clock::now();
        if (active_ && guard_enabled_ && guard_stop_) {
          suspend("guard_stop");
        }
    });

    planner_configure_ = create_service<Configure>("/local_planner/configure",
        [this](const Configure::Request::SharedPtr request,
        Configure::Response::SharedPtr response) {
          configureSegment(*request, *response, false);
      });
    quiesce_ = create_service<Task>("/local_planner/quiesce",
        [this](rclcpp::Service<Task>::SharedPtr service,
        const std::shared_ptr<rmw_request_id_t> header,
        const Task::Request::SharedPtr request) {handoff(service, header, *request, false);});
    finish_ = create_service<Task>("/local_planner/finish",
        [this](rclcpp::Service<Task>::SharedPtr service,
        const std::shared_ptr<rmw_request_id_t> header,
        const Task::Request::SharedPtr request) {handoff(service, header, *request, true);});
    event_configure_ = create_service<Parameters>("/local_planner/enable_event_replanning",
        [this](const Parameters::Request::SharedPtr request,
        Parameters::Response::SharedPtr response) {
          rcl_interfaces::msg::SetParametersResult result;
          try {
            configureEvent(unpack(request->parameters));
            result.successful = true;
          } catch (const std::exception & error) {
            result.reason = error.what();
          }
          response->results.push_back(result);
      });
    obstacle_command_ = create_service<AtomicParameters>("/navigation/set_obstacle_policy",
        [this](const AtomicParameters::Request::SharedPtr request,
        AtomicParameters::Response::SharedPtr response) {
          modeCommand(*request, *response, false);
      });
    if (!path_output_) {
      follower_configure_ = create_service<Configure>("/path_follower/configure",
          [this](const Configure::Request::SharedPtr request,
          Configure::Response::SharedPtr response) {
            configureSegment(*request, *response, true);
        });
      speed_command_ = create_service<AtomicParameters>("/navigation/set_speed_limit",
          [this](const AtomicParameters::Request::SharedPtr request,
          AtomicParameters::Response::SharedPtr response) {
            modeCommand(*request, *response, true);
        });
      gait_client_ = create_client<Parameters>("/nav_bridge_node/set_gait");
    }
    abort_client_ = create_client<Task>("/multi_map_nav/abort_navigation");
  }

  void configureSegment(const Configure::Request & req, Configure::Response & res, bool follower);
  void modeCommand(
    const AtomicParameters::Request & request, AtomicParameters::Response & response, bool speed);
  void configureEvent(const ParameterMap & parameters);
  void observeLease(const Status & lease);
  void offerEventPath(Path::ConstSharedPtr path);
  void publishReplan(const std::string & reason);
  void waitForReplan(const std::string & reason, int64_t observation = 0);
  bool usableEvent(Clock::time_point time);
  bool acceptPlan(const Path & path);
  void observeOdometry(nav_msgs::msg::Odometry::ConstSharedPtr message);
  void invalidateInputs(int64_t barrier);
  void tick();
  void runControl(const Pose & pose, Clock::time_point time);
  void publishCommand(Twist twist, double goal_distance);
  void transformRolloutToBody(Path & path, const Pose & robot, const Pose & goal);
  void observeGait(int gait);
  bool requestGait(int gait);
  void pollGait(Clock::time_point time);
  bool gaitHold(double goal_distance);
  void handoff(
    rclcpp::Service<Task>::SharedPtr service, std::shared_ptr<rmw_request_id_t> header,
    const Task::Request & request, bool restore);
  void completeHandoffs(Clock::time_point time);
  void finishMotion();
  void abortNavigation();
  bool transformPose(Pose & pose, const std::string & frame);
  bool transformPlan(const Pose & pose, Path & result);
  void trimPlan(const Pose & pose, Path & plan);
  double stampAge(int64_t stamp) {return (now().nanoseconds() - stamp) * 1e-9;}
  bool freshStamp(int64_t stamp, double timeout)
  {
    const auto age = stampAge(stamp);
    return stamp > 0 && age >= -0.05 && age <= timeout;
  }
  struct RouteObservation
  {
    std::vector<geometry_msgs::msg::Point> obstacles;
    double deviation{0.0}, path_distance{0.0}, yaw{0.0};
  };
  RouteObservation observeRoute(const Pose & pose, const Path & plan);
  void trackObstacle(const RouteObservation & observation, const std::string & state);
  int64_t publishBlockage(const RouteObservation & observation, const Pose & pose);
  void monitorMotion(
    const Pose & pose, const RouteObservation & route, bool has_control, Clock::time_point time);

  void publishState() {nav_state_->publish(std_msgs::msg::UInt8().set__data(state_));}
  void publishGoal(const Pose & goal, bool final_approach);
  void publishPolicy(const std::string & id)
  {
    obstacle_state_->publish(std_msgs::msg::String().set__data(
      Json{{"schema_version", 1}, {"command_id", id}, {"policy", policy_}}.dump()));
  }
  double speedCap();
  void applySpeedLimit(const std::string & id);
  void stop()
  {
    if (cmd_) {
      has_smoothed_cmd_ = false;
      cmd_->publish(Twist{});
    }
    Path path;
    path.header.frame_id = path_output_ ? body_frame : frame_;
    path.header.stamp = now();
    local_path_->publish(path);
  }
  void suspend(const char * reason = nullptr)
  {
    if (!suspended_) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 1000,
        "Suspending MPPI controller (%s)", reason ? reason : "unspecified");
      controller_.reset();
      suspended_ = true;
    }
    monitor_ = {};
    deviation_since_ = blockage_since_ = {};
    trackObstacle({}, "interrupted");
    stop();
  }

  MPPIController controller_;
  ArrivalChecker goal_checker_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_;
  std::unique_ptr<nav2_util::NodeThread> costmap_thread_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<TerrainLocalCostmapLayer> terrain_layer_;
  rclcpp::TimerBase::SharedPtr startup_, control_;

  double frequency_, odom_timeout_, terrain_timeout_, plan_timeout_, health_timeout_,
    guard_timeout_;
  double deadzone_x_, deadzone_y_, cmd_smoothing_alpha_;
  double cmd_min_effective_speed_;
  Twist smoothed_cmd_;
  bool has_smoothed_cmd_{false};
  double stop_range_, stop_clearance_, stop_clear_time_, stop_abort_timeout_;
  double final_enter_, final_exit_, gait_cooldown_, gait_timeout_;
  double footprint_radius_{0.0}, speed_limit_{0.0};
  bool require_health_, guard_enabled_, guard_fail_closed_, snapshots_, gait_switch_,
    cruise_switch_;
  bool path_output_{false}, controller_configured_{false};
  int64_t last_path_stamp_{0};
  bool active_{false}, owns_motion_{true}, normal_completion_{true}, suspended_{true};
  bool guard_stop_{false}, stairs_{false}, final_phase_{false}, restoring_{false};
  int cruise_gait_, final_gait_;
  std::vector<int64_t> stair_gaits_;
  std::optional<int> gait_, return_gait_;
  Clock::time_point gait_received_{}, gait_requested_{}, guard_received_{};
  struct PendingGait
  {
    int target;
    rclcpp::Client<Parameters>::FutureAndRequestId result;
    Clock::time_point sent;
    bool accepted{false};
  };
  std::optional<PendingGait> pending_gait_;
  struct Handoff
  {
    rclcpp::Service<Task>::SharedPtr service;
    std::shared_ptr<rmw_request_id_t> header;
    bool restore;
  };
  std::vector<Handoff> handoffs_;
  Clock::time_point restore_started_{};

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
  Clock::time_point odom_received_{};
  int64_t odom_stamp_{0}, projected_stamp_{0}, reset_stamp_{0};

  std::vector<rclcpp::SubscriptionBase::SharedPtr> subscriptions_;
  Publisher<Twist> cmd_;
  Publisher<Path> local_path_;
  Publisher<Header> turn_preview_;
  rclcpp::Publisher<std_msgs::msg::Header>::SharedPtr clear_preview_;
  Publisher<std_msgs::msg::UInt8> nav_state_;
  Publisher<std_msgs::msg::String> goal_state_, obstacle_state_, speed_state_;
  Publisher<Status> motion_block_, replan_;
  Publisher<Cloud> blockage_;
  Publisher<diagnostic_msgs::msg::DiagnosticArray> obstacle_event_;
  Publisher<geometry_msgs::msg::PolygonStamped> footprint_;
  rclcpp::Service<Configure>::SharedPtr planner_configure_, follower_configure_;
  rclcpp::Service<Task>::SharedPtr quiesce_, finish_;
  rclcpp::Service<Parameters>::SharedPtr event_configure_;
  rclcpp::Service<AtomicParameters>::SharedPtr obstacle_command_, speed_command_;
  rclcpp::Client<Parameters>::SharedPtr gait_client_;
  rclcpp::Client<Task>::SharedPtr abort_client_;
};

void AdapterNode::configureSegment(
  const Configure::Request & req, Configure::Response & res, bool follower)
{
  const auto identity = std::pair{req.task_id, req.segment_id};
  const auto current = std::pair{task_id_, segment_id_};
  const auto valid_limit = [](double value) {return std::isfinite(value) && value >= 0.0;};
  if (!active_ || identity < current || !handoffs_.empty() || pending_gait_) {
    res.message = "inactive adapter, stale segment or unsettled gait handoff";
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
    final_phase_ = false;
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

AdapterNode::RouteObservation AdapterNode::observeRoute(const Pose & pose, const Path & plan)
{
  const auto & robot = pose.pose.position;
  auto closest = plan.poses.front().pose.position;
  std::size_t next = 0;
  for (std::size_t i = 1; i < plan.poses.size(); ++i) {
    const auto & a = plan.poses[i - 1].pose.position;
    const auto & b = plan.poses[i].pose.position;
    const double dx = b.x - a.x, dy = b.y - a.y;
    const double squared_length = dx * dx + dy * dy;
    if (squared_length <= 1e-12) {
      continue;
    }
    const double t = std::clamp(
      ((robot.x - a.x) * dx + (robot.y - a.y) * dy) / squared_length, 0.0, 1.0);
    auto projected = a;
    projected.x += t * dx;
    projected.y += t * dy;
    if (distance(projected, robot) < distance(closest, robot)) {
      closest = projected;
      next = i;
    }
  }
  RouteObservation result;
  result.deviation = distance(robot, closest);
  if (policy_ != "stop" && !snapshots_ && !(event_ && event_->blockage_confirm > 0.0)) {
    return result;
  }

  auto * map = costmap_->getCostmap();
  std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
  const double resolution = map->getResolution();
  const double radius = footprint_radius_ + (policy_ == "stop" ? stop_clearance_ : 0.0);
  const int cells = static_cast<int>(std::ceil(radius / resolution));
  std::set<std::pair<int, int>> marked;
  const auto inspect = [&](double x, double y, double along, double yaw) {
      unsigned int mx, my;
      if (!map->worldToMap(x, y, mx, my)) {
        return;
      }
      const int map_x = static_cast<int>(mx), map_y = static_cast<int>(my);
      for (int row = std::max(0, map_y - cells);
        row <= std::min(static_cast<int>(map->getSizeInCellsY()) - 1, map_y + cells); ++row)
      {
        for (int col = std::max(0, map_x - cells);
          col <= std::min(static_cast<int>(map->getSizeInCellsX()) - 1, map_x + cells); ++col)
        {
          if (map->getCost(col, row) != nav2_costmap_2d::LETHAL_OBSTACLE) {
            continue;
          }
          geometry_msgs::msg::Point point;
          map->mapToWorld(col, row, point.x, point.y);
          if (std::hypot(x - point.x, y - point.y) > radius ||
            !marked.emplace(col, row).second)
          {
            continue;
          }
          if (result.obstacles.empty()) {
            result.path_distance = along;
            result.yaw = yaw;
          }
          point.z = robot.z;
          result.obstacles.push_back(point);
        }
      }
    };

  auto previous = robot;
  double along = 0.0;
  // Include the connector from the robot to the nearest point on the route.
  for (auto i = next; i <= plan.poses.size() && along <= stop_range_; ++i) {
    const auto & end = i == next ? closest : plan.poses[i - 1].pose.position;
    const double length = distance(previous, end);
    const double heading = length > 1e-6 ?
      std::atan2(end.y - previous.y, end.x - previous.x) : tf2::getYaw(pose.pose.orientation);
    const double limit = std::min(length, stop_range_ - along);
    const int steps = std::max(1, static_cast<int>(std::ceil(limit / (0.5 * resolution))));
    for (int step = 0; step <= steps; ++step) {
      const double offset = limit * step / steps;
      const double t = length > 0.0 ? offset / length : 0.0;
      inspect(previous.x + t * (end.x - previous.x),
        previous.y + t * (end.y - previous.y), along + offset, heading);
    }
    along += length;
    previous = end;
  }
  return result;
}

void AdapterNode::trackObstacle(const RouteObservation & observation, const std::string & state)
{
  if (!snapshots_) {
    return;
  }
  if (state == "started") {
    if (snapshot_obstacle_ || observation.obstacles.empty()) {
      return;
    }
    Pose obstacle;
    obstacle.header.frame_id = frame_;
    obstacle.header.stamp = now();
    obstacle.pose.position = observation.obstacles.front();
    snapshot_obstacle_ = obstacle;
    snapshot_distance_ = observation.path_distance;
    snapshot_id_ = std::to_string(task_id_) + "-" + std::to_string(segment_id_) +
      "-" + std::to_string(stampNs(obstacle.header.stamp));
  }
  if (!snapshot_obstacle_) {
    return;
  }
  diagnostic_msgs::msg::DiagnosticArray message;
  message.header = snapshot_obstacle_->header;
  auto & status = message.status.emplace_back();
  status.name = "local_planner/obstacle_event";
  status.message = state == "started" ? "开始避障" :
    (state == "cleared" ? "前方路径恢复畅通" : "避障中断");
  field(status, "event_id", snapshot_id_);
  field(status, "navigation_task_id", std::to_string(task_id_));
  field(status, "segment_id", std::to_string(segment_id_));
  field(status, "state", state);
  const auto & point = snapshot_obstacle_->pose.position;
  field(status, "obstacle_x", std::to_string(point.x));
  field(status, "obstacle_y", std::to_string(point.y));
  field(status, "obstacle_z", std::to_string(point.z));
  field(status, "path_distance", std::to_string(snapshot_distance_));
  obstacle_event_->publish(message);
  if (state != "started") {
    snapshot_obstacle_.reset();
  }
}

int64_t AdapterNode::publishBlockage(const RouteObservation & observation, const Pose & pose)
{
  Cloud cloud;
  cloud.header = pose.header;
  cloud.header.stamp = rclcpp::Time(projected_stamp_);
  sensor_msgs::PointCloud2Modifier modifier(cloud);
  modifier.setPointCloud2Fields(5,
    "x", 1, sensor_msgs::msg::PointField::FLOAT32,
    "y", 1, sensor_msgs::msg::PointField::FLOAT32,
    "z", 1, sensor_msgs::msg::PointField::FLOAT32,
    "intensity", 1, sensor_msgs::msg::PointField::FLOAT32,
    "blockage_path_yaw", 1, sensor_msgs::msg::PointField::FLOAT32);
  modifier.resize(observation.obstacles.size());
  cloud.is_dense = true;
  sensor_msgs::PointCloud2Iterator<float> x(cloud, "x"), y(cloud, "y"), z(cloud, "z");
  sensor_msgs::PointCloud2Iterator<float> intensity(cloud, "intensity"),
  yaw(cloud, "blockage_path_yaw");
  for (const auto & point : observation.obstacles) {
    *x = point.x;
    *y = point.y;
    *z = point.z;
    *intensity = 0.0F;
    *yaw = observation.yaw;
    ++x;
    ++y;
    ++z;
    ++intensity;
    ++yaw;
  }
  blockage_->publish(cloud);
  return projected_stamp_;
}

void AdapterNode::monitorMotion(
  const Pose & pose, const RouteObservation & route, bool has_control, Clock::time_point time)
{
  if (event_ && recovery_start_ && distance(*recovery_start_, pose.pose.position) >= 0.25) {
    publishReplan("progress");
    recovery_start_.reset();
  }

  if (route.obstacles.empty()) {
    blockage_episode_ = {};
  }
  if (event_ && event_->blockage_max_wait > 0.0 &&
    blockage_episode_ != Clock::time_point{} &&
    elapsed(time, blockage_episode_) >= event_->blockage_max_wait)
  {
    finishMotion();
    abortNavigation();
    return;
  }

  const char * reason = monitor_.update(time, pose.pose, has_control);
  if (!reason) {
    blockage_since_ = {};
    return;
  }
  if (event_ && event_->blockage_confirm > 0.0 && !route.obstacles.empty()) {
    if (blockage_since_ == Clock::time_point{}) {
      blockage_since_ = time;
    }
    if (blockage_episode_ == Clock::time_point{}) {
      blockage_episode_ = time;
    }
    if (elapsed(time, blockage_since_) < event_->blockage_confirm) {
      return;
    }
  }
  if (elapsed(time, motion_report_) < 1.0) {
    return;
  }
  motion_report_ = time;
  Status status;
  status.name = "local_planner/motion_block_state";
  status.level = Status::WARN;
  status.message = event_ ? "replanning" : "low_motion";
  field(status, "task_id", std::to_string(task_id_));
  field(status, "segment_id", std::to_string(segment_id_));
  field(status, "reason", reason);
  motion_block_->publish(status);
  if (!event_) {
    publishReplan("blocked");
    finishMotion();
    return;
  }

  recovery_start_ = pose.pose.position;
  if (event_->blockage_confirm > 0.0 && !route.obstacles.empty()) {
    waitForReplan("blocked", publishBlockage(route, pose));
  } else {
    // The event tree requires a matching terrain observation for "blocked"
    // when global blockage integration is enabled.
    waitForReplan(event_->blockage_confirm > 0.0 ? "deviation" : "blocked");
  }
}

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

void AdapterNode::handoff(
  rclcpp::Service<Task>::SharedPtr service, std::shared_ptr<rmw_request_id_t> header,
  const Task::Request & request, bool restore)
{
  Task::Response response;
  if (!active_ || (restore && (request.task_id != task_id_ || !normal_completion_))) {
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
  if (!restore) {
    normal_completion_ = false;
    return_gait_.reset();
  }
  abort_pending_ = false;
  if (abort_request_) {
    abort_client_->remove_pending_request(abort_request_->request_id);
    abort_request_.reset();
  }
  owns_motion_ = false;
  finishMotion();
  handoffs_.push_back({service, std::move(header), restore});
  completeHandoffs(Clock::now());
}

void AdapterNode::completeHandoffs(Clock::time_point time)
{
  if (handoffs_.empty() || pending_gait_) {
    return;
  }
  if (return_gait_ && !stairs_ && gait_ != return_gait_ && !restoring_) {
    if (restore_started_ == Clock::time_point{}) {
      restore_started_ = time;
    }
    restoring_ = requestGait(*return_gait_);
    if (restoring_ || elapsed(time, restore_started_) < gait_timeout_) {
      return;
    }
  }
  for (const auto & handoff : handoffs_) {
    Task::Response response;
    response.success = !handoff.restore ||
      (normal_completion_ && (!return_gait_ || stairs_ || gait_ == return_gait_));
    response.message = response.success ? "navigation handoff complete" :
      "normal completion superseded or return gait unconfirmed";
    handoff.service->send_response(*handoff.header, response);
  }
  handoffs_.clear();
  return_gait_.reset();
  restoring_ = false;
  restore_started_ = {};
}

void AdapterNode::finishMotion()
{
  suspend("motion_finished");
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

void AdapterNode::tick()
{
  const auto time = Clock::now();
  if (!path_output_) {
    pollGait(time);
  }
  completeHandoffs(time);
  if (abort_pending_) {
    abortNavigation();
  }
  if (!usableEvent(time) || !owns_motion_ || state_ != RUNNING || !odom_ ||
    (!event_ && elapsed(time, plan_received_) > plan_timeout_) ||
    !freshStamp(odom_stamp_, odom_timeout_) || elapsed(time, odom_received_) > odom_timeout_ ||
    (require_health_ && (!health_.allowed || elapsed(time,
      health_.last_received) > health_timeout_)) ||
    (guard_enabled_ &&
    (guard_stop_ || (guard_fail_closed_ && elapsed(time, guard_received_) > guard_timeout_))))
  {
    suspend("event_or_input_guard");
    return;
  }

  Pose pose;
  pose.header = odom_->header;
  pose.pose = odom_->pose.pose;
  if (!transformPose(pose, frame_)) {
    suspend("pose_transform");
    return;
  }

  auto * map = costmap_->getCostmap();
  bool needs_costmap_update;
  {
    // Read layer currentness under the master mutex. updateMap() acquires it itself.
    std::lock_guard<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
    needs_costmap_update = !costmap_->isCurrent() || terrain_layer_->hasPendingObservation();
  }
  if (needs_costmap_update) {
    costmap_->updateMap();
  }

  {
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*map->getMutex());
    projected_stamp_ = terrain_layer_->projectedStamp();
    if (!costmap_->isCurrent() || projected_stamp_ <= reset_stamp_ ||
      !freshStamp(projected_stamp_, terrain_timeout_))
    {
      lock.unlock();
      suspend("terrain_costmap_stale");
      return;
    }
  }
  geometry_msgs::msg::PolygonStamped footprint;
  footprint.header = pose.header;
  nav2_costmap_2d::transformFootprint(
    pose.pose.position.x, pose.pose.position.y, tf2::getYaw(pose.pose.orientation),
    costmap_->getRobotFootprint(), footprint);
  footprint_->publish(footprint);
  runControl(pose, time);
}

void AdapterNode::runControl(const Pose & pose, Clock::time_point time)
{
  Path plan;
  if (!transformPlan(pose, plan)) {
    suspend("plan_transform");
    return;
  }
  trimPlan(pose, plan);
  Pose goal = plan.poses.back();
  const auto & policy = follower_policy_ ? follower_policy_ : planner_policy_;
  if (policy && !policy->terminal_pose.header.frame_id.empty()) {
    goal = policy->terminal_pose;
    goal.header.stamp = pose.header.stamp;
    if (!transformPose(goal, frame_)) {
      suspend("terminal_pose_transform");
      return;
    }
    if (distance(goal.pose.position, plan.poses.back().pose.position) <= 0.05) {
      plan.poses.back() = goal;
    } else {
      plan.poses.push_back(goal);
    }
  }
  const double goal_distance = distance(pose.pose.position, goal.pose.position);
  Pose follower_goal = goal;
  if (path_output_ && !transformPose(follower_goal, odom_->header.frame_id)) {
    suspend("follower_goal_transform");
    return;
  }
  const double final_approach_distance = path_output_ ?
    std::max(final_enter_, goal_checker_.xy) : final_enter_;
  publishGoal(follower_goal, goal_distance <= final_approach_distance);
  if (goal_checker_.isGoalReached(pose.pose, goal.pose, odom_->twist.twist)) {
    finishMotion();
    return;
  }
  if (!path_output_ && gaitHold(goal_distance)) {
    suspend("gait_hold");
    return;
  }

  const auto route = observeRoute(pose, plan);
  if (policy_ == "stop") {
    if (!route.obstacles.empty()) {
      if (stop_since_ == Clock::time_point{}) {
        stop_since_ = time;
      }
      clear_since_ = {};
    } else if (stop_since_ != Clock::time_point{} && clear_since_ == Clock::time_point{}) {
      clear_since_ = time;
    }
    if (stop_since_ != Clock::time_point{}) {
      if (clear_since_ != Clock::time_point{} && elapsed(time, clear_since_) >= stop_clear_time_) {
        stop_since_ = clear_since_ = {};
      } else {
        suspend("obstacle_stop");
        if (elapsed(time, stop_since_) >= stop_abort_timeout_) {
          finishMotion();
          abortNavigation();
        }
        return;
      }
    }
  } else if (snapshots_) {
    trackObstacle(route, route.obstacles.empty() ? "cleared" : "started");
  }

  if (event_ && route.deviation > event_->deviation_distance) {
    if (deviation_since_ == Clock::time_point{}) {
      deviation_since_ = time;
    }
    if (elapsed(time, deviation_since_) >= event_->deviation_time) {
      recovery_start_ = pose.pose.position;
      waitForReplan("deviation");
      suspend("path_deviation");
      return;
    }
  } else {
    deviation_since_ = {};
  }

  if (goal_checker_.position_only && goal_distance <= final_enter_) {
    plan.poses.back().pose.orientation = pose.pose.orientation;
  }
  controller_.setPlan(plan);
  suspended_ = false;
  Twist twist;
  Path optimal;
  try {
    twist = controller_.computeVelocityCommands(pose, odom_->twist.twist, &goal_checker_).twist;
    if (!path_output_ && !validTwist(twist)) {
      throw std::runtime_error("nonfinite MPPI command");
    }
    const auto & rollout = controller_.getLastOptimalTrajectory();
    optimal.header = pose.header;
    optimal.poses.reserve(rollout.shape()[0] + 1);
    optimal.poses.push_back(pose);
    for (std::size_t i = 0; i < rollout.shape()[0]; ++i) {
      auto point = pose;
      point.pose.position.x = rollout(i, 0);
      point.pose.position.y = rollout(i, 1);
      tf2::Quaternion heading;
      heading.setRPY(0, 0, rollout(i, 2));
      point.pose.orientation = tf2::toMsg(heading);
      if (!validPose(point.pose)) {
        throw std::runtime_error("nonfinite MPPI trajectory");
      }
      optimal.poses.push_back(point);
    }
    if (path_output_) {
      if (rollout.shape()[0] == 0) {
        throw std::runtime_error("empty MPPI trajectory");
      }
      transformRolloutToBody(optimal, pose, goal);
    }
  } catch (const std::exception & error) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", error.what());
    monitorMotion(pose, route, false, time);
    stop();
    return;
  }
  monitorMotion(pose, route, true, time);
  if (state_ != RUNNING || (event_ && event_->waiting)) {
    suspend("motion_monitor");
    return;
  }
  auto stamp = now();
  if (path_output_) {
    // The follower uses the first pose stamp as the preview token.
    last_path_stamp_ = std::max(stamp.nanoseconds(), last_path_stamp_ + 1);
    stamp = rclcpp::Time(last_path_stamp_, stamp.get_clock_type());
  }
  optimal.header.stamp = path_output_ ? odom_->header.stamp :
    static_cast<builtin_interfaces::msg::Time>(stamp);
  for (auto & point : optimal.poses) {
    point.header.frame_id = optimal.header.frame_id;
    point.header.stamp = stamp;
  }
  if (turn_preview_) {
    turn_preview_->publish(optimal.poses.front().header);
  }
  if (clear_preview_ && policy_ != "stop") {
    clear_preview_->publish(optimal.poses.front().header);
  }
  local_path_->publish(optimal);
  if (cmd_) {
    publishCommand(twist, goal_distance);
  }
}

void AdapterNode::transformRolloutToBody(Path & path, const Pose & robot, const Pose & goal)
{
  const double yaw = tf2::getYaw(robot.pose.orientation);
  const double cos_yaw = std::cos(yaw);
  const double sin_yaw = std::sin(yaw);
  // Without segment configuration, the follower reads terminal yaw from the path.
  const bool align_to_goal = !planner_policy_ &&
    distance(robot.pose.position, goal.pose.position) <= 0.5;
  const double goal_yaw = tf2::getYaw(goal.pose.orientation);
  path.header.frame_id = body_frame;
  for (auto & point : path.poses) {
    auto & position = point.pose.position;
    const double dx = position.x - robot.pose.position.x;
    const double dy = position.y - robot.pose.position.y;
    position.x = cos_yaw * dx + sin_yaw * dy;
    position.y = -sin_yaw * dx + cos_yaw * dy;
    position.z = 0.0;
    const double heading = align_to_goal ? goal_yaw : tf2::getYaw(point.pose.orientation);
    tf2::Quaternion orientation;
    orientation.setRPY(0, 0, yawError(heading, yaw));
    point.pose.orientation = tf2::toMsg(orientation);
    if (!validPose(point.pose)) {
      throw std::runtime_error("nonfinite body-frame MPPI trajectory");
    }
  }
  if (goal_checker_.position_only) {
    path.poses.front().pose.orientation.w = no_final_yaw_path_marker;
  }
}

void AdapterNode::publishCommand(Twist twist, double goal_distance)
{
  if (has_smoothed_cmd_) {
    const double previous_weight = 1.0 - cmd_smoothing_alpha_;
    twist.linear.x = cmd_smoothing_alpha_ * twist.linear.x +
      previous_weight * smoothed_cmd_.linear.x;
    twist.linear.y = cmd_smoothing_alpha_ * twist.linear.y +
      previous_weight * smoothed_cmd_.linear.y;
    twist.angular.z = cmd_smoothing_alpha_ * twist.angular.z +
      previous_weight * smoothed_cmd_.angular.z;
  }
  smoothed_cmd_ = twist;
  has_smoothed_cmd_ = true;
  const double speed = std::hypot(twist.linear.x, twist.linear.y);
  const double cap = speedCap();
  if (speed > cap) {
    twist.linear.x *= cap / speed;
    twist.linear.y *= cap / speed;
  }
  if (std::abs(twist.linear.x) < deadzone_x_) {
    twist.linear.x = 0.0;
  }
  if (std::abs(twist.linear.y) < deadzone_y_) {
    twist.linear.y = 0.0;
  }
  if (cmd_min_effective_speed_ > 0.0 && cmd_min_effective_speed_ <= cap &&
    goal_distance > goal_checker_.xy && std::abs(twist.angular.z) < 0.25 &&
    std::abs(twist.linear.x) >= deadzone_x_)
  {
    const double v_norm = std::hypot(twist.linear.x, twist.linear.y);
    if (v_norm > 1e-4 && v_norm < cmd_min_effective_speed_) {
      const double scale = cmd_min_effective_speed_ / v_norm;
      twist.linear.x *= scale;
      twist.linear.y *= scale;
    }
  }
  cmd_->publish(twist);
}

}  // namespace mppi_local_planner::adapter

namespace
{
std::atomic<std::sig_atomic_t> shutdown_requested{0};
static_assert(decltype(shutdown_requested)::is_always_lock_free);

void requestShutdown(int signal_number)
{
  shutdown_requested.store(signal_number, std::memory_order_relaxed);
}
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  std::signal(SIGINT, requestShutdown);
  std::signal(SIGTERM, requestShutdown);
  int result = 0;
  try {
    auto node = std::make_shared<mppi_local_planner::adapter::AdapterNode>();
    node->start();
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node->get_node_base_interface());
    while (rclcpp::ok() && !shutdown_requested.load(std::memory_order_relaxed)) {
      executor.spin_once(std::chrono::milliseconds(50));
    }
    // Finish any control callback before Nav2 deactivates and releases the costmap.
    if (node->get_current_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
      node->deactivate();
    }
    executor.remove_node(node->get_node_base_interface());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("mppi_local_planner_node"), "%s", error.what());
    result = 1;
  }
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return result;
}
