
#include "vector.hpp"

#include <benchmark/benchmark.h>
#include <Eigen/Dense>

#include <vector>
#include <memory>
#include <stdexcept>

// CPU: сложение векторов с использованием Eigen
static void BM_EigenAddition(benchmark::State& state) {
    const int n = static_cast<int>(state.range(0));

    // Подготовка данных вне измеряемого цикла
    Eigen::VectorXf a = Eigen::VectorXf::Ones(n);
    Eigen::VectorXf b = Eigen::VectorXf::Constant(n, 2.0f);
    Eigen::VectorXf result(n);

    for (auto _ : state) {
        result.noalias() = a + b;

        // Не позволяем компилятору удалить вычисления
        benchmark::DoNotOptimize(result.data());
        benchmark::ClobberMemory();
    }

    state.SetItemsProcessed(state.iterations() * n);
}

// GPU: сложение векторов с использованием CUDA
static void BM_CudaAddition(benchmark::State& state) {
    const int n = static_cast<int>(state.range(0));

    // Выделение памяти вне измеряемого цикла
    Vector<float> a(n);
    Vector<float> b(n);
    Vector<float> result(n);

    // Подготовка исходных данных вне измеряемого цикла
    std::vector<float> hostA(n, 1.0f);
    std::vector<float> hostB(n, 2.0f);

    a.copyFromHost(hostA);
    b.copyFromHost(hostB);

    cudaEvent_t start;
    cudaEvent_t stop;

    checkCuda(cudaEventCreate(&start));
    checkCuda(cudaEventCreate(&stop));

    for (auto _ : state) {
        checkCuda(cudaEventRecord(start));

        // Запуск CUDA-сложения
        add_into(a, b, result);

        checkCuda(cudaEventRecord(stop));
        checkCuda(cudaEventSynchronize(stop));

        float milliseconds = 0.0f;

        checkCuda(cudaEventElapsedTime(
            &milliseconds,
            start,
            stop
        ));

        // Передаём измеренное GPU-время Google Benchmark
        state.SetIterationTime(milliseconds / 1000.0);
    }

    checkCuda(cudaEventDestroy(start));
    checkCuda(cudaEventDestroy(stop));

    state.SetItemsProcessed(state.iterations() * n);
}

// CPU-бенчмарк: размеры от 8 до 16 777 216
BENCHMARK(BM_EigenAddition)
    ->RangeMultiplier(8)
    ->Range(8, 16777216)
    ->Unit(benchmark::kMicrosecond);

// GPU-бенчмарк: те же размеры
BENCHMARK(BM_CudaAddition)
    ->RangeMultiplier(8)
    ->Range(8, 16777216)
    ->UseManualTime()
    ->Unit(benchmark::kMicrosecond);

BENCHMARK_MAIN();
