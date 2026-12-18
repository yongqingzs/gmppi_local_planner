# mppi_local_planner

A ROS 2 Jazzy Nav2 controller based on Nav2's Model Predictive Path Integral
(MPPI) controller. It samples and scores candidate trajectories using xtensor
and xsimd. The controller and its critics use their own plugin registrations,
so the package can be installed alongside the system Nav2 MPPI controller.

Set the controller's `plugin` parameter to
`mppi_local_planner::MPPIController` in your Nav2 controller server configuration.
The `critics` parameter takes short names such as `ConstraintCritic`,
`CostCritic`, and `PathFollowCritic`.

From the workspace root, build and test with Jazzy sourced.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src/mppi_local_planner --packages-select mppi_local_planner --cmake-args -DCMAKE_BUILD_TYPE=Release
colcon test --base-paths src/mppi_local_planner --packages-select mppi_local_planner --event-handlers console_direct+
colcon test-result --test-result-base build/mppi_local_planner --verbose
```
