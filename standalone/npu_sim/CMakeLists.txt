cmake_minimum_required(VERSION 3.20)
project(NpuSim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra)

add_library(npusim sim.cpp)
target_include_directories(npusim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)

# The test only when built on its own, not when forge-npu-sim links the library.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
enable_testing()
add_executable(sim_test sim_test.cpp)
target_link_libraries(sim_test PRIVATE npusim)
add_test(NAME sim_test COMMAND sim_test)
endif()
