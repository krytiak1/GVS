#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <stdexcept>
#include <string>

inline void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <class T>
class Data {
public:
    explicit Data(std::size_t count) : count_(count) {
        if (count_ != 0) cuda_check(cudaMalloc(&ptr_, count_ * sizeof(T)), "cudaMalloc");
    }
    ~Data() { if (ptr_) cudaFree(ptr_); }
    Data(const Data&) = delete;
    Data& operator=(const Data&) = delete;
    T* get() noexcept { return ptr_; }
    const T* get() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
private:
    T* ptr_{};
    std::size_t count_{};
};
