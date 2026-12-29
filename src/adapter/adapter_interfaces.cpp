// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "adapter_node.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "gmppi_local_planner/terrain_local_costmap_layer.hpp"
#include "nav2_util/node_thread.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/int32.hpp"

namespace gmppi_local_planner::adapter
{

namespace
{
constexpr std::string_view prefix = "local_costmap.";
}  // namespace

nav2_util::CallbackReturn SynchronousCostmap2DROS::on_configure(
  const rclcpp_lifecycle::State & state)
{
  const auto result = nav2_costmap_2d::Costmap2DROS::on_configure(state);
  tf_listener_.reset();
  if (tf_buffer_) {
    tf_buffer_->setUsingDedicatedThread(false);
  }
  return result;
}

nav2_util::CallbackReturn SynchronousCostmap2DROS::on_activate(const rclcpp_lifecycle::State &)
{
  footprint_pub_->on_activate();
  costmap_publisher_->on_activate();
  for (auto & publisher : layer_publishers_) {
    publisher->on_activate();
  }

  // Nav2 waits for a robot transform during activation and for a map update in start().
  // Odometry callbacks can only populate the buffer after the adapter starts spinning.
  initialized_ = true;
  start();
  initialized_ = false;
  dyn_params_handler = add_on_set_parameters_callback(
    [this](const std::vector<rclcpp::Parameter> & parameters) {
      return dynamicParametersCallback(parameters);
    });
  return nav2_util::CallbackReturn::SUCCESS;
}

nav2_util::CallbackReturn SynchronousCostmap2DROS::on_deactivate(const rclcpp_lifecycle::State &)
{
  remove_on_set_parameters_callback(dyn_params_handler.get());
  dyn_params_handler.reset();
  stop();

  footprint_pub_->on_deactivate();
  costmap_publisher_->on_deactivate();
  for (auto & publisher : layer_publishers_) {
    publisher->on_deactivate();
  }
  return nav2_util::CallbackReturn::SUCCESS;
}

void SynchronousCostmap2DROS::syncAndPublish()
{
  std::lock_guard<std::mutex> lock(_dynamic_parameter_mutex);
  updateMap();
  if (publish_cycle_.nanoseconds() <= 0 || !layered_costmap_->isInitialized()) {
    return;
  }

  unsigned int x0, y0, xn, yn;
  layered_costmap_->getBounds(&x0, &xn, &y0, &yn);
  costmap_publisher_->updateBounds(x0, xn, y0, yn);
  for (auto & publisher : layer_publishers_) {
    publisher->updateBounds(x0, xn, y0, yn);
  }

  const auto current_time = now();
  if (current_time >= last_publish_ + publish_cycle_ || current_time < last_publish_) {
    costmap_publisher_->publishCostmap();
    for (auto & publisher : layer_publishers_) {
      publisher->publishCostmap();
    }
    last_publish_ = current_time;
  }
}

AdapterNode::AdapterNode()
: LifecycleNode("gmppi_local_planner_node", rclcpp::NodeOptions(), false)
{
  rcl_interfaces::msg::ParameterDescriptor output_descriptor;
  output_descriptor.read_only = true;
  const auto output_mode = declare_parameter<std::string>(
    "output_mode", "cmd_vel", output_descriptor);
  if (output_mode != "cmd_vel" && output_mode != "path") {
    throw std::invalid_argument("output_mode must be cmd_vel or path");
  }
  rcl_interfaces::msg::ParameterDescriptor cmd_vel_topic_descriptor;
  cmd_vel_topic_descriptor.read_only = true;
  declare_parameter<std::string>("cmd_vel_topic", "/cmd_vel_nav", cmd_vel_topic_descriptor);
  path_output_ = output_mode == "path";
  if (!path_output_) {
    executive_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
  }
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
  if (positive("cmd_smoothing_alpha", 0.5) > 1.0) {
    throw std::invalid_argument("invalid parameter cmd_smoothing_alpha");
  }
  cmd_min_effective_speed_ = positive("cmd_min_effective_speed", 0.0, true, true);
  constexpr CmdVelExecutive::JerkLimits default_jerk{};
  cmd_jx_max_ = positive("cmd_jx_max", static_cast<double>(default_jerk.vx), true, true);
  cmd_jy_max_ = positive("cmd_jy_max", static_cast<double>(default_jerk.vy), true, true);
  cmd_jz_max_ = positive("cmd_jz_max", static_cast<double>(default_jerk.wz), true, true);
  goal_checker_.xy = positive("terminal_xy_tolerance", 0.1);
  goal_checker_.yaw = positive("terminal_yaw_tolerance", 0.08726646);
  stop_range_ = positive("obstacle_stop_detection_range", 2.5);
  stop_clearance_ = positive("obstacle_stop_clearance", 0.4, true);
  stop_clear_time_ = positive("obstacle_stop_clear_time", 0.5, true);
  stop_abort_timeout_ = positive("obstacle_stop_abort_timeout", 10.0);
  snapshots_ = declare_parameter("obstacle_snapshot_enabled", false);
  stair_gaits_ = declare_parameter("stair_gaits", std::vector<int64_t>{6, 7, 8, 36});
  default_profile_ = declare_parameter<std::string>("default_profile", "normal");
  final_approach_distance_ = positive("final_approach_distance", 1.2);
  declare_parameter("FollowPath.motion_model", "OmniEnvelope");
  positive("FollowPath.vx_max", 2.2);
}

AdapterNode::~AdapterNode()
{
  if (controller_configured_) {
    controller_.cleanup();
  }
}

double AdapterNode::positive(
  const std::string & name, double fallback, bool zero_ok, bool read_only)
{
  rcl_interfaces::msg::ParameterDescriptor descriptor;
  descriptor.read_only = read_only;
  const double value = declare_parameter(name, fallback, descriptor);
  if (!std::isfinite(value) || value < 0 || (!zero_ok && value == 0)) {
    throw std::invalid_argument("invalid parameter " + name);
  }
  return value;
}

AdapterNode::CallbackReturn AdapterNode::on_configure(const rclcpp_lifecycle::State &)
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
      rclcpp::Parameter("update_frequency", 0.0),
      rclcpp::Parameter("transform_tolerance", 0.0),
      rclcpp::Parameter("footprint",
        "[[0.5, 0.235], [0.5, -0.235], [-0.5, -0.235], [-0.5, 0.235]]"),
      rclcpp::Parameter("footprint_padding", 0.0),
      rclcpp::Parameter("plugins", std::vector<std::string>{"terrain_layer", "inflation_layer"}),
      rclcpp::Parameter("terrain_layer.plugin", "gmppi_local_planner::TerrainLocalCostmapLayer"),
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
  costmap_ = std::make_shared<SynchronousCostmap2DROS>(options);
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
  buildGaitProfileMap();
  if (!path_output_ && controller_.getEffectiveSpeedLimits().enabled()) {
    RCLCPP_INFO(
      get_logger(),
      "Using FollowPath effective speed limits; ignoring legacy cmd_deadzone_x, "
      "cmd_deadzone_y and cmd_min_effective_speed");
  }
  createInterfaces();
  return CallbackReturn::SUCCESS;
}

template<typename Message, typename Callback>
void AdapterNode::subscribe(const std::string & topic, const rclcpp::QoS & qos, Callback callback)
{
  subscriptions_.push_back(create_subscription<Message>(topic, qos, std::move(callback)));
}

void AdapterNode::observeOdometry(nav_msgs::msg::Odometry::ConstSharedPtr message)
{
  const auto stamp = stampNs(message->header.stamp);
  const auto & pose = message->pose.pose;
  if (!validPose(pose) || !validTwist(message->twist.twist) || message->header.frame_id.empty()) {
    odom_.reset();
    if (active_) {
      suspend("invalid_odom");
    }
    return;
  }
  if (stamp > odom_stamp_ && stamp > reset_stamp_ && freshStamp(stamp, odom_timeout_)) {
    // /odometry_horizon gives the robot pose in the planning world coordinates.
    geometry_msgs::msg::TransformStamped transform;
    transform.header.stamp = message->header.stamp;
    transform.header.frame_id = frame_;
    transform.child_frame_id = base_;
    transform.transform.translation.x = pose.position.x;
    transform.transform.translation.y = pose.position.y;
    transform.transform.translation.z = pose.position.z;
    transform.transform.rotation = pose.orientation;
    tf_->setTransform(transform, "odom", false);
    if (base_ != "horizon") {
      transform.child_frame_id = "horizon";
      tf_->setTransform(transform, "odom", false);
    }

    odom_stamp_ = stamp;
    odom_ = std::move(message);
    odom_received_ = Clock::now();
    if (active_ && state_ == RUNNING && owns_motion_ &&
      (!path_output_ || elapsed(odom_received_, last_odom_triggered_tick_) >= 0.75 / frequency_))
    {
      last_odom_triggered_tick_ = odom_received_;
      tick(true);
    }
  }
}

void AdapterNode::createInterfaces()
{
  const auto latched = rclcpp::QoS(1).reliable().transient_local();
  const auto sensor = rclcpp::SensorDataQoS().keep_last(1);
  if (path_output_) {
    turn_preview_ = create_publisher<Header>("/local_planner/turn_path_preview", 5);
    clear_preview_ = create_publisher<Header>("/local_planner/clear_path_preview", 5);
  } else {
    cmd_ = create_publisher<Twist>(get_parameter("cmd_vel_topic").as_string(), 1);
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
  motion_profile_state_ = create_publisher<std_msgs::msg::String>(
    "/navigation/motion_profile_state", latched);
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
      observeHealth(message);
    });
  subscribe<Header>("/localization_reset", latched, [this](const Header & reset) {
      invalidateInputs(std::max(now().nanoseconds(), stampNs(reset.stamp)));
  });
  subscribe<std_msgs::msg::Int32>("/robot_gait_state", rclcpp::QoS(1),
    [this](const std_msgs::msg::Int32 & message) {observeGait(message.data);});
  subscribe<std_msgs::msg::Bool>(guard_topic_, rclcpp::QoS(1),
    [this](const std_msgs::msg::Bool & message) {
      observeGuard(message.data);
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
  motion_profile_command_ = create_service<AtomicParameters>("/navigation/set_motion_profile",
      [this](const AtomicParameters::Request::SharedPtr request,
      AtomicParameters::Response::SharedPtr response) {
        motionProfileCommand(*request, *response);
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
  }
  abort_client_ = create_client<Task>("/multi_map_nav/abort_navigation");
}

}  // namespace gmppi_local_planner::adapter
