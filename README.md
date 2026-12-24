# gmppi_local_planner

**G-MPPI** (*Guided Model Predictive Path Integral*) is a ROS 2 Jazzy local
planner and Nav2 controller built on xtensor and xsimd. It extends stock MPPI
with a geometry-triggered local A\* guide, 2.5D terrain and three-circle
distance-field collision checking, unified actuator deadzone modeling, and
generic kinematic support (Omni / DiffDrive / Ackermann), with both `path` and
direct `cmd_vel` output modes.

The controller, critics, and terrain local costmap layer use their own plugin
registrations, so the package can be installed alongside the system Nav2 MPPI
controller.

## Configuration

Set the controller's `plugin` parameter to
`gmppi_local_planner::MPPIController` in your Nav2 controller server
configuration, and the terrain costmap layer plugin to
`gmppi_local_planner::TerrainLocalCostmapLayer`. The `critics` parameter takes
short names such as `Terrain25DCritic`, `RouteProgressCritic`, and
`TwirlingCritic`.

## Build & Test

From the workspace root, build and test with Jazzy sourced:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src/gmppi_local_planner --packages-select gmppi_local_planner --cmake-args -DCMAKE_BUILD_TYPE=Release
colcon test --base-paths src/gmppi_local_planner --packages-select gmppi_local_planner --event-handlers console_direct+
colcon test-result --test-result-base build/gmppi_local_planner --verbose
```
