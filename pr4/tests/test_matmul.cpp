
#include "matrix.hpp"
#include <cuda_runtime.h>
#include <Eigen/Core>
#include <gtest/gtest.h>
#include <random>
#include <tuple>
#include <stdexcept>

namespace {

using Sizes = std::tuple<int, int, int>;

class WmmaMatmulTest : public ::testing::TestWithParam<Sizes> {};

TEST_P(WmmaMatmulTest, MatchesEigenHalfReference) {
    const auto [m, n, k] = GetParam();

    Matrix<__half> a(m, k), b(k, n);

    std::mt19937 gen(42 + m * 3 + n * 5 + k * 7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    Eigen::Matrix<
        Eigen::half,
        Eigen::Dynamic,
        Eigen::Dynamic,
        Eigen::RowMajor
    > ea(m, k), eb(k, n);

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < k; ++j) {
            float v = dist(gen);
            a(i, j) = __float2half(v);
            ea(i, j) = Eigen::half(v);
        }
    }

    for (int i = 0; i < k; ++i) {
        for (int j = 0; j < n; ++j) {
            float v = dist(gen);
            b(i, j) = __float2half(v);
            eb(i, j) = Eigen::half(v);
        }
    }

    const Matrix<float> actual = a * b;

    // Эталон: входы half, умножение и накопление во float.
    const Eigen::MatrixXf expected =
        ea.cast<float>() * eb.cast<float>();

    ASSERT_EQ(actual.rows(), static_cast<std::size_t>(m));
    ASSERT_EQ(actual.cols(), static_cast<std::size_t>(n));

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            EXPECT_NEAR(actual(i, j), expected(i, j), 1.0e-2f);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    RequiredSizes,
    WmmaMatmulTest,
    ::testing::Combine(
        ::testing::Values(16, 32, 64, 128, 256, 512),
        ::testing::Values(16, 32, 64, 128, 256, 512),
        ::testing::Values(16, 32, 64, 128, 256, 512)
    )
);

TEST(MatmulEdgeCases, RejectsIncompatibleDimensions) {
    Matrix<__half> a(16, 32);
    Matrix<__half> b(16, 16);

    EXPECT_THROW(
        (void)(a * b),
        std::invalid_argument
    );
}

TEST(MatmulEdgeCases, RejectsDimensionsNotMultipleOf16ForWmma) {
    __half* a = nullptr;
    __half* b = nullptr;
    float* c = nullptr;

    ASSERT_EQ(
        cudaMalloc(
            reinterpret_cast<void**>(&a),
            17 * 16 * sizeof(__half)
        ),
        cudaSuccess
    );

    ASSERT_EQ(
        cudaMalloc(
            reinterpret_cast<void**>(&b),
            16 * 16 * sizeof(__half)
        ),
        cudaSuccess
    );

    ASSERT_EQ(
        cudaMalloc(
            reinterpret_cast<void**>(&c),
            17 * 16 * sizeof(float)
        ),
        cudaSuccess
    );

    EXPECT_THROW(
        matmul_device(
            a, b, c,
            17, 16, 16,
            MatmulStrategy::WMMA
        ),
        std::invalid_argument
    );

    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
}

TEST(MatmulEdgeCases, ZeroInnerDimensionProducesZeros) {
    Matrix<__half> a(16, 0);
    Matrix<__half> b(0, 16);

    Matrix<float> c = a * b;

    for (std::size_t i = 0; i < c.rows(); ++i) {
        for (std::size_t j = 0; j < c.cols(); ++j) {
            EXPECT_FLOAT_EQ(c(i, j), 0.0f);
        }
    }
}

} // namespace
