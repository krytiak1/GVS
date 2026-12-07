#include "vector.hpp"

#include <benchmark/benchmark.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace {
constexpr int THREADS = 256;
constexpr int MAX_FILL_BLOCKS = 4096;

__global__ void fillOnes(float* data, std::size_t n) {
    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = first; i < n; i += stride) data[i] = 1.0f;
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

static void runBenchmark(benchmark::State& state,
                         ReductionAlgorithm algorithm) {
    const std::uint64_t n64 =
        static_cast<std::uint64_t>(state.range(0));
    const std::size_t n = static_cast<std::size_t>(n64);

    float* deviceInput = nullptr;
    float* deviceOutput = nullptr;

    cudaError_t allocation = cudaMalloc(
        reinterpret_cast<void**>(&deviceInput), n * sizeof(float));

    if (allocation != cudaSuccess) {
        state.SkipWithError(
            ("Not enough GPU memory for input vector N=" +
             std::to_string(n64)).c_str());
        return;
    }

    allocation = cudaMalloc(reinterpret_cast<void**>(&deviceOutput), sizeof(float));
    if (allocation != cudaSuccess) {
        cudaFree(deviceInput);
        state.SkipWithError("Could not allocate output scalar");
        return;
    }

    const int fillBlocks = static_cast<int>(
        std::min<std::size_t>((n + THREADS - 1) / THREADS, MAX_FILL_BLOCKS));
    fillOnes<<<std::max(1, fillBlocks), THREADS>>>(deviceInput, n);
    cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess) status = cudaDeviceSynchronize();

    if (status != cudaSuccess) {
        cudaFree(deviceInput);
        cudaFree(deviceOutput);
        state.SkipWithError(cudaGetErrorString(status));
        return;
    }

    const VectorView<const float> view{deviceInput, n};
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    status = cudaEventCreate(&start);
    if (status == cudaSuccess) status = cudaEventCreate(&stop);
    if (status != cudaSuccess) {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        cudaFree(deviceInput);
        cudaFree(deviceOutput);
        state.SkipWithError(cudaGetErrorString(status));
        return;
    }

    // Warm-up before collecting measurements.
    check(cudaMemset(deviceOutput, 0, sizeof(float)), "warm-up memset");
    launchReduction(view, deviceOutput, algorithm);
    check(cudaDeviceSynchronize(), "warm-up synchronize");

    for (auto _ : state) {
        // Reset the scalar before the start event, so memset is not timed.
        check(cudaMemsetAsync(deviceOutput, 0, sizeof(float), nullptr),
              "reset output");
        check(cudaEventRecord(start, nullptr), "record start");

        launchReduction(view, deviceOutput, algorithm, nullptr);

        check(cudaEventRecord(stop, nullptr), "record stop");
        check(cudaEventSynchronize(stop), "synchronize stop");

        float milliseconds = 0.0f;
        check(cudaEventElapsedTime(&milliseconds, start, stop),
              "elapsed time");
        state.SetIterationTime(static_cast<double>(milliseconds) / 1000.0);
    }

    state.SetItemsProcessed(
        static_cast<std::int64_t>(state.iterations()) *
        static_cast<std::int64_t>(n));

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(deviceInput);
    cudaFree(deviceOutput);
}

static void BM_NoBR(benchmark::State& state) {
    runBenchmark(state, ReductionAlgorithm::NoBR);
}

static void BM_BR(benchmark::State& state) {
    runBenchmark(state, ReductionAlgorithm::BR);
}

BENCHMARK(BM_NoBR)
    ->RangeMultiplier(2)
    ->Range(8, 8LL * (1LL << 28))
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

BENCHMARK(BM_BR)
    ->RangeMultiplier(2)
    ->Range(8, 8LL * (1LL << 28))
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);
} // namespace

BENCHMARK_MAIN();
