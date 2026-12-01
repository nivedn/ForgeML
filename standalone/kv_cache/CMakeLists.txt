cmake_minimum_required(VERSION 3.20)
project(KvCache LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra)

add_library(kvcache block_allocator.cpp contiguous_allocator.cpp buddy_allocator.cpp scheduler.cpp trace.cpp)
target_include_directories(kvcache PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/..)

# Tests and the trace tool only when built on its own.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)

enable_testing()
add_executable(block_allocator_test block_allocator_test.cpp)
target_link_libraries(block_allocator_test PRIVATE kvcache)
add_test(NAME block_allocator_test COMMAND block_allocator_test)

add_executable(scheduler_test scheduler_test.cpp)
target_link_libraries(scheduler_test PRIVATE kvcache)
add_test(NAME scheduler_test COMMAND scheduler_test)

add_executable(trace_test trace_test.cpp)
target_link_libraries(trace_test PRIVATE kvcache)
add_test(NAME trace_test COMMAND trace_test)

add_executable(buddy_test buddy_test.cpp)
target_link_libraries(buddy_test PRIVATE kvcache)
add_test(NAME buddy_test COMMAND buddy_test)

# Replays operation scripts; python/tests/test_kv_allocator.py compares it with the reference model.
add_executable(kv_trace kv_trace.cpp)
target_link_libraries(kv_trace PRIVATE kvcache)

# The simulator: runs a workload trace through the allocator and scheduler.
add_executable(kv_sim kv_sim.cpp)
target_link_libraries(kv_sim PRIVATE kvcache)

endif()
