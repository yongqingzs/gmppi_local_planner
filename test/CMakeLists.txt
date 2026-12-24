set(TEST_NAMES
  optimizer_smoke_test
  controller_state_transition_test
  models_test
  noise_generator_test
  parameter_handler_test
  motion_model_tests
  trajectory_visualizer_tests
  utils_test
  path_handler_test
  critic_manager_test
  optimizer_unit_tests
  cmd_vel_executive_test
)

foreach(name IN LISTS TEST_NAMES)
  ament_add_gtest(${name}
    ${name}.cpp
  )

  ament_target_dependencies(${name}
    ${dependencies_pkgs}
  )

  target_link_libraries(${name}
    gmppi_local_planner_core
  )

  if(${TEST_DEBUG_INFO})
    target_compile_definitions(${name} PUBLIC -DTEST_DEBUG_INFO)
  endif()

endforeach()

# This is a special case requiring linking against the critics library
ament_add_gtest(critics_tests critics_tests.cpp)
ament_target_dependencies(critics_tests ${dependencies_pkgs})
target_link_libraries(critics_tests gmppi_local_planner_core gmppi_local_planner_critics)
if(${TEST_DEBUG_INFO})
  target_compile_definitions(critics_tests PUBLIC -DTEST_DEBUG_INFO)
endif()

ament_add_gtest(terrain_local_costmap_layer_test terrain_local_costmap_layer_test.cpp)
target_compile_options(terrain_local_costmap_layer_test PRIVATE -fno-fast-math)
ament_target_dependencies(terrain_local_costmap_layer_test ${dependencies_pkgs})
target_link_libraries(terrain_local_costmap_layer_test gmppi_local_planner_terrain_layer)
