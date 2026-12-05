
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

inline void checkCuda(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

// Data: владеет памятью GPU (RAII)
template <typename T>
class Data {
private:
    T* data_ = nullptr;
    std::size_t size_ = 0;

public:
    explicit Data(std::size_t n = 0) : size_(n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::length_error("Vector is too large");
        }

        if (n > 0) {
            checkCuda(cudaMalloc(
                reinterpret_cast<void**>(&data_),
                n * sizeof(T)
            ));
        }
    }

    ~Data() {
        if (data_) {
            cudaFree(data_);
        }
    }

    Data(const Data& other) : Data(other.size_) {
        if (size_ > 0) {
            checkCuda(cudaMemcpy(
                data_, other.data_,
                size_ * sizeof(T),
                cudaMemcpyDeviceToDevice
            ));
        }
    }

    Data& operator=(const Data& other) {
        if (this != &other) {
            Data temp(other);
            swap(temp);
        }
        return *this;
    }

    Data(Data&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)),
          size_(std::exchange(other.size_, 0)) {}

    Data& operator=(Data&& other) noexcept {
        if (this != &other) {
            if (data_) {
                cudaFree(data_);
            }

            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }

        return *this;
    }

    void swap(Data& other) noexcept {
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
    }

    T* data() noexcept {
        return data_;
    }

    const T* data() const noexcept {
        return data_;
    }

    std::size_t size() const noexcept {
        return size_;
    }

    void copyFromHost(const T* source) {
        if (size_ > 0) {
            checkCuda(cudaMemcpy(
                data_, source,
                size_ * sizeof(T),
                cudaMemcpyHostToDevice
            ));
        }
    }

    void copyToHost(T* destination) const {
        if (size_ > 0) {
            checkCuda(cudaMemcpy(
                destination, data_,
                size_ * sizeof(T),
                cudaMemcpyDeviceToHost
            ));
        }
    }
};

// VectorView: невладеющее представление данных
template <typename T>
class VectorView {
private:
    T* data_ = nullptr;
    std::size_t size_ = 0;

public:
    __host__ __device__
    VectorView() = default;

    __host__ __device__
    VectorView(T* data, std::size_t size)
        : data_(data), size_(size) {}

    __host__ __device__
    std::size_t size() const {
        return size_;
    }

    __host__ __device__
    T* data() const {
        return data_;
    }

    __host__ __device__
    T& operator[](std::size_t index) const {
        return data_[index];
    }
};

static_assert(
    std::is_trivially_copyable_v<VectorView<float>>
);

// Vector: фасад над Data и VectorView
template <typename T>
class Vector {
private:
    std::shared_ptr<Data<T>> data_;
    VectorView<T> view_;

public:
    explicit Vector(std::size_t n = 0)
        : data_(std::make_shared<Data<T>>(n)),
          view_(data_->data(), n) {}

    Vector(const Vector&) = default;

    Vector& operator=(const Vector&) = default;

    Vector(Vector&& other) noexcept
        : data_(std::move(other.data_)),
          view_(other.view_) {
        other.view_ = VectorView<T>();
    }

    Vector& operator=(Vector&& other) noexcept {
        if (this != &other) {
            data_ = std::move(other.data_);
            view_ = other.view_;
            other.view_ = VectorView<T>();
        }
        return *this;
    }

    std::size_t size() const {
        return view_.size();
    }

    Data<T>& data() {
        return *data_;
    }

    const Data<T>& data() const {
        return *data_;
    }

    VectorView<T> view() const {
        return view_;
    }

    void copyFromHost(const std::vector<T>& values) {
        if (values.size() != size()) {
            throw std::invalid_argument("Size mismatch");
        }

        data_->copyFromHost(values.data());
    }

    std::vector<T> copyToHost() const {
        std::vector<T> result(size());
        data_->copyToHost(result.data());
        return result;
    }
};

// CUDA-операции объявлены здесь, реализованы в vector.cu
template <typename T>
void add_into(
    const Vector<T>& a,
    const Vector<T>& b,
    Vector<T>& result
);

template <typename T>
Vector<T> operator+(
    const Vector<T>& a,
    const Vector<T>& b
);
