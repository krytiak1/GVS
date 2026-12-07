cmake_minimum_required(VERSION 3.24)
project(pr5_cuda_reduction LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

find_package(CUDAToolkit REQUIRED)

include(FetchContent)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE
)
FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1
    GIT_SHALLOW TRUE
)

FetchContent_MakeAvailable(eigen googletest benchmark)

add_library(pr5_core STATIC
    src/vector.cu
)
target_include_directories(pr5_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pr5_core PUBLIC CUDA::cudart)
set_target_properties(pr5_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

add_executable(pr5_demo src/main.cpp)
target_link_libraries(pr5_demo PRIVATE pr5_core)

add_executable(pr5_tests tests/test_reduction.cpp)
target_link_libraries(pr5_tests PRIVATE pr5_core GTest::gtest_main Eigen3::Eigen)
include(GoogleTest)
gtest_discover_tests(pr5_tests)

add_executable(pr5_benchmarks benchmarks/bench_reduction.cu)
target_link_libraries(pr5_benchmarks PRIVATE pr5_core benchmark::benchmark)
set_target_properties(pr5_benchmarks PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

enable_testing()
add_test(NAME pr5_tests COMMAND pr5_tests)
