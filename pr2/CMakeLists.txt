cmake_minimum_required(VERSION 3.24)
project(CUDA_Work2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDAToolkit REQUIRED)
include(FetchContent)

FetchContent_Declare(Eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0)
FetchContent_MakeAvailable(Eigen)

FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2)
FetchContent_MakeAvailable(googletest)

set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1)
FetchContent_MakeAvailable(benchmark)

add_library(work2_core core/src/matrix.cu)
target_include_directories(work2_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/core/include)
target_link_libraries(work2_core PUBLIC CUDA::cudart)
set_target_properties(work2_core PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

add_executable(matrix_demo main.cpp)
target_link_libraries(matrix_demo PRIVATE work2_core)

enable_testing()
add_executable(matrix_tests tests/src/test_main.cpp)
target_link_libraries(matrix_tests PRIVATE work2_core Eigen3::Eigen GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(matrix_tests)

add_executable(matrix_benchmarks benchmarks/src/bench_main.cpp)
target_link_libraries(matrix_benchmarks PRIVATE work2_core Eigen3::Eigen benchmark::benchmark)
