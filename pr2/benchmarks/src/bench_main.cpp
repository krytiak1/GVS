#include "matrix.hpp"
#include <benchmark/benchmark.h>
#include <Eigen/Dense>
#include <cuda_runtime.h>
#include <cstddef>
#include <vector>

static void BM_EigenMultiplication(benchmark::State& state) {
    const int n = static_cast<int>(state.range(0));
    Eigen::MatrixXf a = Eigen::MatrixXf::Constant(n, n, 0.25f);
    Eigen::MatrixXf b = Eigen::MatrixXf::Constant(n, n, 0.5f);
    Eigen::MatrixXf c(n, n);
    for (auto _ : state) {
        c.noalias() = a * b;
        benchmark::DoNotOptimize(c.data());
        benchmark::ClobberMemory();
    }
}

static void BM_CudaMultiplication(benchmark::State& state) {
    const int n = static_cast<int>(state.range(0));
    Matrix<float> a(n, n), b(n, n), c(n, n);
    std::vector<float> host_a(static_cast<std::size_t>(n) * n, 0.25f);
    std::vector<float> host_b(static_cast<std::size_t>(n) * n, 0.5f);
    a.data().copy_from_host(host_a.data());
    b.data().copy_from_host(host_b.data());

    cudaEvent_t start{}, stop{};
    cuda_check(cudaEventCreate(&start), "cudaEventCreate start");
    cuda_check(cudaEventCreate(&stop), "cudaEventCreate stop");
    matmul_into(a, b, c);
    cuda_check(cudaDeviceSynchronize(), "CUDA warm-up synchronize");

    for (auto _ : state) {
        cuda_check(cudaEventRecord(start), "cudaEventRecord start");
        matmul_into(a, b, c);
        cuda_check(cudaEventRecord(stop), "cudaEventRecord stop");
        cuda_check(cudaEventSynchronize(stop), "cudaEventSynchronize stop");
        float milliseconds = 0.0f;
        cuda_check(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
        state.SetIterationTime(static_cast<double>(milliseconds) / 1000.0);
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

#define ADD_SIZES(FN) BENCHMARK(FN)->Arg(16)->Arg(32)->Arg(64)->Arg(128)->Arg(256)->Arg(512)->Arg(1024)
ADD_SIZES(BM_EigenMultiplication);
ADD_SIZES(BM_CudaMultiplication)->UseManualTime();
BENCHMARK_MAIN();
