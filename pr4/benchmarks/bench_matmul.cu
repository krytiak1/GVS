#include "matrix.hpp"
#include <benchmark/benchmark.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

static void BM_Matmul(benchmark::State& state, MatmulStrategy strategy) {
    const int n = static_cast<int>(state.range(0));
    __half *a = nullptr, *b = nullptr;
    float* c = nullptr;
    check(cudaMalloc(&a, static_cast<std::size_t>(n) * n * sizeof(__half)));
    check(cudaMalloc(&b, static_cast<std::size_t>(n) * n * sizeof(__half)));
    check(cudaMalloc(&c, static_cast<std::size_t>(n) * n * sizeof(float)));
    check(cudaMemset(a, 0, static_cast<std::size_t>(n) * n * sizeof(__half)));
    check(cudaMemset(b, 0, static_cast<std::size_t>(n) * n * sizeof(__half)));

    // Warm-up is outside the measured loop.
    matmul_device(a, b, c, n, n, n, strategy);
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));

    for (auto _ : state) {
        check(cudaEventRecord(start));
        matmul_device(a, b, c, n, n, n, strategy);
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start, stop));
        state.SetIterationTime(ms / 1000.0);
    }
    state.SetItemsProcessed(state.iterations() * 2LL * n * n * n);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(a); cudaFree(b); cudaFree(c);
}

#define REGISTER_BENCH(name, strategy) \
static void name(benchmark::State& s) { BM_Matmul(s, strategy); } \
BENCHMARK(name)->Arg(16)->Arg(32)->Arg(64)->Arg(128)->Arg(256)->Arg(512)->Arg(1024)->UseManualTime()

REGISTER_BENCH(BM_Shared, MatmulStrategy::SharedMemory);
REGISTER_BENCH(BM_WMMA, MatmulStrategy::WMMA);

BENCHMARK_MAIN();
