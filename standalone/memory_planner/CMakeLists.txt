cmake_minimum_required(VERSION 3.20)
project(MemoryPlanner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra)

add_library(planner graph.cpp liveness.cpp plan.cpp check.cpp tile.cpp)
target_include_directories(planner PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)

# Tests and the benchmark only when built on its own, not when forge-opt links the library.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)

enable_testing()
add_executable(graph_test graph_test.cpp)
target_link_libraries(graph_test PRIVATE planner)
add_test(NAME graph_test COMMAND graph_test ${CMAKE_CURRENT_SOURCE_DIR}/examples/worked_example.graph)


add_executable(liveness_test liveness_test.cpp)
target_link_libraries(liveness_test PRIVATE planner)
add_test(NAME liveness_test COMMAND liveness_test ${CMAKE_CURRENT_SOURCE_DIR}/examples/worked_example.graph)


add_executable(plan_test plan_test.cpp)
target_link_libraries(plan_test PRIVATE planner)
add_test(NAME plan_test COMMAND plan_test ${CMAKE_CURRENT_SOURCE_DIR}/examples/worked_example.graph)


add_executable(check_test check_test.cpp)
target_link_libraries(check_test PRIVATE planner)
add_test(NAME check_test COMMAND check_test ${CMAKE_CURRENT_SOURCE_DIR}/examples/worked_example.graph)


add_executable(bench bench.cpp)
target_link_libraries(bench PRIVATE planner)
add_test(NAME bench COMMAND bench)


add_executable(tile_test tile_test.cpp)
target_link_libraries(tile_test PRIVATE planner)
add_test(NAME tile_test COMMAND tile_test)


add_executable(tile_cover_test tile_cover_test.cpp)
target_link_libraries(tile_cover_test PRIVATE planner)
add_test(NAME tile_cover_test COMMAND tile_cover_test)

endif()
