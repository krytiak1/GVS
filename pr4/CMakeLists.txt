cmake_minimum_required(VERSION 3.24)
project(pr4_cuda_wmma LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "RTX 3070 compute capability")

option(PR4_BUILD_TESTS "Build Google Test tests" ON)
option(PR4_BUILD_BENCHMARKS "Build Google Benchmark benchmarks" ON)

find_package(CUDAToolkit REQUIRED)
include(FetchContent)

add_library(pr4_core STATIC src/matmul.cu)
target_include_directories(pr4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(pr4_core PUBLIC CUDA::cudart)
set_target_properties(pr4_core PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_compile_options(pr4_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:/W4>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/W4>
)

add_executable(pr4_demo src/main.cpp)
target_link_libraries(pr4_demo PRIVATE pr4_core)

if(PR4_BUILD_TESTS)
    enable_testing()
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_Declare(googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip)
    FetchContent_MakeAvailable(googletest)
    FetchContent_Declare(eigen
        URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip)
    FetchContent_MakeAvailable(eigen)
    add_executable(pr4_tests tests/test_matmul.cpp)
    target_link_libraries(pr4_tests PRIVATE pr4_core GTest::gtest_main Eigen3::Eigen)
    include(GoogleTest)
    gtest_discover_tests(pr4_tests DISCOVERY_TIMEOUT 60)
endif()

if(PR4_BUILD_BENCHMARKS)
    set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(googlebenchmark
        URL https://github.com/google/benchmark/archive/refs/tags/v1.9.1.zip)
    FetchContent_MakeAvailable(googlebenchmark)
    add_executable(pr4_benchmarks benchmarks/bench_matmul.cu)
    target_link_libraries(pr4_benchmarks PRIVATE pr4_core benchmark::benchmark CUDA::cudart)
    set_target_properties(pr4_benchmarks PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
