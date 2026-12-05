#include "matrix.hpp"
#include <benchmark/benchmark.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

static void BM_Matmul(benchmark::State& state, MatmulStrategy strategy) {
    const std::size_t n = static_cast<std::size_t>(state.range(0));
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> host(n * n);
    for (auto& x : host) x = dist(rng);

    const Matrix<float> a(n, n, host);
    const Matrix<float> b(n, n, host);
    Matrix<float> c(n, n);
    cudaEvent_t start{}, stop{};
    cuda_check(cudaEventCreate(&start), "cudaEventCreate start");
    cuda_check(cudaEventCreate(&stop), "cudaEventCreate stop");

    matmul_into(a, b, c, strategy); // warm-up, outside the measured loop
    cuda_check(cudaDeviceSynchronize(), "warm-up synchronization");

    for (auto _ : state) {
        cuda_check(cudaEventRecord(start), "cudaEventRecord start");
        matmul_into(a, b, c, strategy);
        cuda_check(cudaEventRecord(stop), "cudaEventRecord stop");
        cuda_check(cudaEventSynchronize(stop), "cudaEventSynchronize");
        float milliseconds = 0.0f;
        cuda_check(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
        state.SetIterationTime(static_cast<double>(milliseconds) / 1000.0);
    }
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()) * 2 * static_cast<int64_t>(n) * n * n);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

BENCHMARK_CAPTURE(BM_Matmul, Naive, MatmulStrategy::Naive)
    ->Arg(16)->Arg(32)->Arg(64)->Arg(128)->Arg(256)->Arg(512)->Arg(1024)->UseManualTime();
BENCHMARK_CAPTURE(BM_Matmul, Shared, MatmulStrategy::Shared)
    ->Arg(16)->Arg(32)->Arg(64)->Arg(128)->Arg(256)->Arg(512)->Arg(1024)->UseManualTime();

BENCHMARK_MAIN();
