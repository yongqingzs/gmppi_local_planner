cmake_minimum_required(VERSION 3.5)
project(mppi_local_planner)

add_definitions(-DXTENSOR_ENABLE_XSIMD)
add_definitions(-DXTENSOR_USE_XSIMD)

set(XTENSOR_USE_TBB 0)
set(XTENSOR_USE_OPENMP 0)
set(XTENSOR_USE_XSIMD 1)

find_package(ament_cmake REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(xsimd REQUIRED)
find_package(xtensor REQUIRED)
find_package(OpenMP QUIET)

include_directories(
  include
)

set(dependencies_pkgs
  rclcpp
  rclcpp_lifecycle
  nav2_common
  pluginlib
  tf2
  geometry_msgs
  visualization_msgs
  nav_msgs
  sensor_msgs
  std_msgs
  nav2_core
  nav2_costmap_2d
  nav2_util
  tf2_geometry_msgs
  tf2_eigen
  tf2_ros
)

foreach(pkg IN LISTS dependencies_pkgs)
  find_package(${pkg} REQUIRED)
endforeach()

find_package(inspection_interfaces REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(lifecycle_msgs REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(nlohmann_json REQUIRED)

nav2_package()

include(CheckCXXCompilerFlag)

# x86 SIMD flags: clang on arm64 accepts them in the check but ignores them when compiling
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|i[3-6]86)$")
  add_compile_options(-mtune=generic)
  check_cxx_compiler_flag("-mno-avx512f" COMPILER_SUPPORTS_AVX512)
  check_cxx_compiler_flag("-msse4.2" COMPILER_SUPPORTS_SSE4)
  check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
  check_cxx_compiler_flag("-mfma" COMPILER_SUPPORTS_FMA)

  if(COMPILER_SUPPORTS_AVX512)
    add_compile_options(-mno-avx512f)
  endif()

  if(COMPILER_SUPPORTS_SSE4)
    add_compile_options(-msse4.2)
  endif()

  if(COMPILER_SUPPORTS_AVX2)
    add_compile_options(-mavx2)
  endif()

  if(COMPILER_SUPPORTS_FMA)
    add_compile_options(-mfma)
  endif()
endif()

add_compile_options(-O3 -ffp-contract=fast -ffast-math)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_compile_options(-finline-limit=10000000)
endif()

add_library(mppi_local_planner_core SHARED
  src/controller.cpp
  src/optimizer.cpp
  src/critic_manager.cpp
  src/trajectory_visualizer.cpp
  src/path_handler.cpp
  src/parameters_handler.cpp
  src/noise_generator.cpp
)

add_library(mppi_local_planner_critics SHARED
  src/critics/obstacles_critic.cpp
  src/critics/cost_critic.cpp
  src/critics/terrain_25d_critic.cpp
  src/critics/route_progress_critic.cpp
  src/critics/goal_critic.cpp
  src/critics/goal_angle_critic.cpp
  src/critics/path_align_critic.cpp
  src/critics/path_follow_critic.cpp
  src/critics/path_angle_critic.cpp
  src/critics/prefer_forward_critic.cpp
  src/critics/twirling_critic.cpp
  src/critics/constraint_critic.cpp
  src/critics/velocity_deadband_critic.cpp
  src/critics/mecanum_critic.cpp
  src/critics/omni_constraint_critic.cpp
)

add_library(mppi_local_planner_terrain_layer SHARED
  src/terrain_local_costmap_layer.cpp
)
target_compile_options(mppi_local_planner_terrain_layer PRIVATE -fno-fast-math)
ament_target_dependencies(mppi_local_planner_terrain_layer
  rclcpp
  rclcpp_lifecycle
  nav2_costmap_2d
  pluginlib
  sensor_msgs
  std_msgs
  tf2
  tf2_ros
  tf2_geometry_msgs
)

set(libraries mppi_local_planner_core mppi_local_planner_critics)

foreach(lib IN LISTS libraries)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Clang: use C++20 and optimization, omit -fconcepts
    target_compile_features(${lib} PUBLIC cxx_std_20)
  else()
    target_compile_options(${lib} PUBLIC -fconcepts)
  endif()
  target_include_directories(${lib} PUBLIC ${xsimd_INCLUDE_DIRS})
  target_link_libraries(${lib} xtensor xtensor::optimize xtensor::use_xsimd)
  ament_target_dependencies(${lib} ${dependencies_pkgs})
endforeach()

if(OpenMP_CXX_FOUND)
  target_link_libraries(mppi_local_planner_critics OpenMP::OpenMP_CXX)
endif()

install(TARGETS mppi_local_planner_core mppi_local_planner_critics mppi_local_planner_terrain_layer
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

add_executable(mppi_local_planner_node
  src/mppi_local_planner_node.cpp
  src/adapter/adapter_interfaces.cpp
  src/adapter/adapter_lifecycle.cpp
  src/adapter/adapter_guards.cpp
  src/adapter/adapter_gait.cpp
  src/adapter/adapter_monitoring.cpp
  src/adapter/adapter_control.cpp
)
target_compile_options(mppi_local_planner_node PRIVATE -fno-fast-math)
target_link_libraries(mppi_local_planner_node
  mppi_local_planner_core mppi_local_planner_terrain_layer nlohmann_json::nlohmann_json)
ament_target_dependencies(mppi_local_planner_node
  ${dependencies_pkgs} builtin_interfaces inspection_interfaces diagnostic_msgs lifecycle_msgs
  rcl_interfaces)

install(TARGETS mppi_local_planner_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

install(DIRECTORY include/
  DESTINATION include/
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_test REQUIRED)
  if(NOT Python3_EXECUTABLE AND EXISTS "/usr/bin/python3")
    set(Python3_EXECUTABLE "/usr/bin/python3")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(ament_cmake_copyright_FOUND TRUE)
  # Register cppcheck explicitly so it can parse GoogleTest macros.
  list(APPEND AMENT_LINT_AUTO_EXCLUDE ament_cmake_cppcheck)
  find_package(ament_cmake_cppcheck REQUIRED)
  ament_cppcheck(LIBRARIES googletest INCLUDE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}/include")
  ament_lint_auto_find_test_dependencies()
  add_subdirectory(test)
  ament_add_test(mppi_adapter_integration
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test/test_mppi_adapter.py"
    GENERATE_RESULT_FOR_RETURN_CODE_ZERO
    ENV MPPI_ADAPTER_EXECUTABLE=$<TARGET_FILE:mppi_local_planner_node>
    TIMEOUT 90
  )
endif()

ament_export_libraries(${libraries} mppi_local_planner_terrain_layer)
ament_export_dependencies(${dependencies_pkgs})
ament_export_include_directories(include)
pluginlib_export_plugin_description_file(nav2_core mppic.xml)
pluginlib_export_plugin_description_file(mppi_local_planner critics.xml)
pluginlib_export_plugin_description_file(nav2_costmap_2d terrain_local_costmap_layer.xml)

ament_package()
