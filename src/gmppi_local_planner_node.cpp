// Copyright 2026 gmppi_local_planner contributors
// SPDX-License-Identifier: MIT

#include <atomic>
#include <chrono>
#include <csignal>
#include <exception>
#include <memory>

#include "adapter/adapter_node.hpp"
#include "lifecycle_msgs/msg/state.hpp"
#include "nav2_util/node_thread.hpp"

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
    auto node = std::make_shared<gmppi_local_planner::adapter::AdapterNode>();
    node->start();
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node->get_node_base_interface());
    std::unique_ptr<nav2_util::NodeThread> executive_thread;
    if (const auto group = node->executiveGroup()) {
      const auto executive_executor = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
      executive_executor->add_callback_group(group, node->get_node_base_interface());
      executive_thread = std::make_unique<nav2_util::NodeThread>(executive_executor);
    }
    while (rclcpp::ok() && !shutdown_requested.load(std::memory_order_relaxed)) {
      executor.spin_once(std::chrono::milliseconds(50));
    }
    executive_thread.reset();
    // Finish any control callback before Nav2 deactivates and releases the costmap.
    if (node->get_current_state().id() == lifecycle_msgs::msg::State::PRIMARY_STATE_ACTIVE) {
      node->deactivate();
    }
    executor.remove_node(node->get_node_base_interface());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("gmppi_local_planner_node"), "%s", error.what());
    result = 1;
  }
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return result;
}
