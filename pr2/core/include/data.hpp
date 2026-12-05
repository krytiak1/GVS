#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

inline void cuda_check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

template <typename T>
class Data {
public:
    explicit Data(std::size_t size = 0) : size_(size) {
        if (size_ == 0) return;
        if (size_ > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::length_error("Data allocation size overflow");
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&data_), size_ * sizeof(T)), "cudaMalloc");
    }

    Data(const Data& other) : Data(other.size_) {
        if (size_ != 0) {
            cudaError_t error = cudaMemcpy(data_, other.data_, size_ * sizeof(T), cudaMemcpyDeviceToDevice);
            if (error != cudaSuccess) {
                cudaFree(data_);
                data_ = nullptr;
                size_ = 0;
                cuda_check(error, "cudaMemcpy device-to-device");
            }
        }
    }

    Data(Data&& other) noexcept
        : size_(std::exchange(other.size_, 0)), data_(std::exchange(other.data_, nullptr)) {}

    Data& operator=(const Data& other) {
        if (this != &other) { Data temporary(other); swap(temporary); }
        return *this;
    }

    Data& operator=(Data&& other) noexcept {
        if (this != &other) {
            if (data_ != nullptr) cudaFree(data_);
            size_ = std::exchange(other.size_, 0);
            data_ = std::exchange(other.data_, nullptr);
        }
        return *this;
    }

    ~Data() { if (data_ != nullptr) cudaFree(data_); }

    void swap(Data& other) noexcept {
        std::swap(size_, other.size_);
        std::swap(data_, other.data_);
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }

    void copy_to_host(T* host_ptr) const {
        if (size_ == 0) return;
        if (host_ptr == nullptr) throw std::invalid_argument("copy_to_host: null host pointer");
        cuda_check(cudaMemcpy(host_ptr, data_, size_ * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy device-to-host");
    }

    void copy_from_host(const T* host_ptr) {
        if (size_ == 0) return;
        if (host_ptr == nullptr) throw std::invalid_argument("copy_from_host: null host pointer");
        cuda_check(cudaMemcpy(data_, host_ptr, size_ * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy host-to-device");
    }

private:
    std::size_t size_{0};
    T* data_{nullptr};
};
