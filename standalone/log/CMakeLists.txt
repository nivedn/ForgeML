cmake_minimum_required(VERSION 3.20)
project(ForgeLog LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra)

enable_testing()
add_executable(log_test log_test.cpp)
target_include_directories(log_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/..)
add_test(NAME log_test COMMAND log_test)
