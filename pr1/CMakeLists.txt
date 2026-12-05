
cmake_minimum_required(VERSION 3.24)

project(CudaVectorAddition LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 86)

include(FetchContent)

# Eigen
FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
)

# Google Test
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
)

# Google Benchmark
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.1
)

FetchContent_MakeAvailable(
    eigen
    googletest
    googlebenchmark
)

# Основная CUDA-библиотека
add_library(vector_core
    core/src/vector.cu
)

target_include_directories(vector_core PUBLIC
    core/include
)

find_package(CUDAToolkit REQUIRED)

target_link_libraries(vector_core PUBLIC
    CUDA::cudart
)

set_target_properties(vector_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Демонстрационная программа
add_executable(vector_demo
    main.cpp
)

target_link_libraries(vector_demo PRIVATE
    vector_core
)

# Google Test
enable_testing()

add_executable(vector_tests
    tests/src/test_main.cpp
)

target_link_libraries(vector_tests PRIVATE
    vector_core
    GTest::gtest_main
    Eigen3::Eigen
)

include(GoogleTest)

gtest_discover_tests(vector_tests)

# Google Benchmark
add_executable(vector_benchmarks
    benchmarks/src/bench_main.cpp
)

target_link_libraries(vector_benchmarks PRIVATE
    vector_core
    benchmark::benchmark
    Eigen3::Eigen
)
