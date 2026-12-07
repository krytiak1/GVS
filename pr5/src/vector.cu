#include "vector.hpp"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>

namespace {
constexpr unsigned int BLOCK_SIZE = 256;
constexpr unsigned int MAX_BLOCKS = 1024;
constexpr unsigned int ITEMS_PER_THREAD = 2;

__device__ __forceinline__
float warpReduceSum(float value) {
    constexpr unsigned int FULL_MASK = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(FULL_MASK, value, offset);
    }
    return value;
}

__global__
void kernel_vecred_nobr(VectorView<const float> input, float* output) {
    extern __shared__ float shared[];
    const unsigned int tid = threadIdx.x;

    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x * ITEMS_PER_THREAD + tid;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x * ITEMS_PER_THREAD;

    float localSum = 0.0f;
    for (std::size_t i = first; i < input.size; i += stride) {
        localSum += input[i];
        const std::size_t second = i + blockDim.x;
        if (second < input.size) localSum += input[second];
    }

    shared[tid] = localSum;
    __syncthreads();

    for (unsigned int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) atomicAdd(output, shared[0]);
}

__global__
void kernel_vecred_br(VectorView<const float> input, float* output) {
    // BLOCK_SIZE=256 gives eight complete warps.
    __shared__ float warpSums[BLOCK_SIZE / 32];

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warpId = tid >> 5;

    const std::size_t first =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x * ITEMS_PER_THREAD + tid;
    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) * blockDim.x * ITEMS_PER_THREAD;

    float localSum = 0.0f;
    for (std::size_t i = first; i < input.size; i += stride) {
        localSum += input[i];
        const std::size_t second = i + blockDim.x;
        if (second < input.size) localSum += input[second];
    }

    localSum = warpReduceSum(localSum);

    if (lane == 0) warpSums[warpId] = localSum;
    __syncthreads();

    // The first warp reduces the eight per-warp partial sums.
    if (warpId == 0) {
        constexpr unsigned int WARPS_PER_BLOCK = BLOCK_SIZE / 32;
        float value = (lane < WARPS_PER_BLOCK) ? warpSums[lane] : 0.0f;
        value = warpReduceSum(value);
        if (lane == 0) atomicAdd(output, value);
    }
}

__global__ void fillOnesKernel(float* data, std::size_t n) {
    const std::size_t i =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride =
        static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t index = i; index < n; index += stride) {
        data[index] = 1.0f;
    }
}
} // namespace

void launchReduction(
    VectorView<const float> input,
    float* deviceOutput,
    ReductionAlgorithm algorithm,
    cudaStream_t stream) {

    if (deviceOutput == nullptr) {
        throw std::invalid_argument("launchReduction: output pointer is null");
    }

    if (input.size == 0) return;
    if (input.data == nullptr) {
        throw std::invalid_argument("launchReduction: input pointer is null");
    }

    const std::size_t itemsPerBlock =
        static_cast<std::size_t>(BLOCK_SIZE) * ITEMS_PER_THREAD;

    const std::size_t requiredBlocks =
        (input.size + itemsPerBlock - 1) / itemsPerBlock;

    const unsigned int blocks = static_cast<unsigned int>(
        std::max<std::size_t>(1, std::min<std::size_t>(requiredBlocks, MAX_BLOCKS)));

    if (algorithm == ReductionAlgorithm::NoBR) {
        kernel_vecred_nobr<<<blocks, BLOCK_SIZE,
                            BLOCK_SIZE * sizeof(float), stream>>>(
            input, deviceOutput);
    } else {
        kernel_vecred_br<<<blocks, BLOCK_SIZE, 0, stream>>>(
            input, deviceOutput);
    }

    cudaCheck(cudaGetLastError(), "launch reduction kernel");
}

float reduceVector(const std::vector<float>& input,
                   ReductionAlgorithm algorithm) {
    Vector<float> deviceInput(input.size());
    Vector<float> deviceOutput(1);

    deviceInput.copyFromHost(input);
    cudaCheck(cudaMemset(deviceOutput.data(), 0, sizeof(float)),
              "cudaMemset reduction output");

    VectorView<const float> inputView{deviceInput.data(), deviceInput.size()};
    launchReduction(inputView, deviceOutput.data(), algorithm);
    cudaCheck(cudaDeviceSynchronize(), "cudaDeviceSynchronize reduction");

    return deviceOutput.copyToHost()[0];
}
