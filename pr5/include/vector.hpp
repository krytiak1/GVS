#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

inline void cudaCheck(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
struct VectorView {
    T* data = nullptr;
    std::size_t size = 0;

    __host__ __device__
    T& operator[](std::size_t index) const {
        return data[index];
    }
};

template <typename T>
class Vector {
public:
    explicit Vector(std::size_t size = 0) : size_(size) {
        if (size_ != 0) {
            cudaCheck(cudaMalloc(reinterpret_cast<void**>(&data_),
                                 size_ * sizeof(T)),
                      "cudaMalloc Vector");
        }
    }

    ~Vector() {
        if (data_) cudaFree(data_);
    }

    Vector(const Vector&) = delete;
    Vector& operator=(const Vector&) = delete;

    Vector(Vector&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    Vector& operator=(Vector&& other) noexcept {
        if (this != &other) {
            if (data_) cudaFree(data_);
            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }
        return *this;
    }

    std::size_t size() const noexcept { return size_; }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }

    VectorView<T> view() noexcept { return {data_, size_}; }
    VectorView<const T> view() const noexcept { return {data_, size_}; }

    void copyFromHost(const std::vector<T>& source) {
        if (source.size() != size_) {
            throw std::invalid_argument("Vector::copyFromHost: size mismatch");
        }
        if (size_ != 0) {
            cudaCheck(cudaMemcpy(data_, source.data(), size_ * sizeof(T),
                                 cudaMemcpyHostToDevice),
                      "cudaMemcpy host to device");
        }
    }

    std::vector<T> copyToHost() const {
        std::vector<T> result(size_);
        if (size_ != 0) {
            cudaCheck(cudaMemcpy(result.data(), data_, size_ * sizeof(T),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy device to host");
        }
        return result;
    }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

enum class ReductionAlgorithm {
    NoBR,
    BR
};

// Launches one of the two reduction kernels. The output scalar must already
// be initialized to zero on the same CUDA stream before this call.
void launchReduction(
    VectorView<const float> input,
    float* deviceOutput,
    ReductionAlgorithm algorithm,
    cudaStream_t stream = nullptr);

// Convenience host API: allocates/copies input and returns the scalar result.
float reduceVector(const std::vector<float>& input,
                   ReductionAlgorithm algorithm);
