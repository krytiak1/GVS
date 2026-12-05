#include "matrix.hpp"
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <cmath>
#include <random>
#include <tuple>
#include <vector>

class MatrixMultiplicationTest : public ::testing::TestWithParam<std::tuple<int, int, int>> {};

TEST_P(MatrixMultiplicationTest, SharedOperatorMatchesEigen) {
    const auto [m, n, k] = GetParam();
    std::mt19937 generator(static_cast<unsigned>(m * 100000 + n * 100 + k));
    std::uniform_real_distribution<float> distribution(-0.01f, 0.01f);
    std::vector<float> av(static_cast<std::size_t>(m) * k);
    std::vector<float> bv(static_cast<std::size_t>(k) * n);
    for (auto& x : av) x = distribution(generator);
    for (auto& x : bv) x = distribution(generator);

    Eigen::MatrixXf ea(m, k), eb(k, n);
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < k; ++c) ea(r, c) = av[static_cast<std::size_t>(r) * k + c];
    for (int r = 0; r < k; ++r)
        for (int c = 0; c < n; ++c) eb(r, c) = bv[static_cast<std::size_t>(r) * n + c];

    const Matrix<float> a(m, k, av);
    const Matrix<float> b(k, n, bv);
    const Matrix<float> actual = a * b;
    const auto host = actual.to_host();
    Eigen::MatrixXf gpu_result(m, n);
    for (int r = 0; r < m; ++r)
        for (int c = 0; c < n; ++c) gpu_result(r, c) = host[static_cast<std::size_t>(r) * n + c];

    const Eigen::MatrixXf expected = ea * eb;
    EXPECT_TRUE(gpu_result.isApprox(expected, 1e-5f));
    EXPECT_LE((gpu_result - expected).cwiseAbs().maxCoeff(), 1e-5f);
    EXPECT_EQ(actual.nrows(), static_cast<std::size_t>(m));
    EXPECT_EQ(actual.ncols(), static_cast<std::size_t>(n));
}

INSTANTIATE_TEST_SUITE_P(
    RequiredSizes, MatrixMultiplicationTest,
    ::testing::Combine(::testing::Values(1, 2, 3, 127, 128, 129, 512),
                       ::testing::Values(1, 2, 3, 127, 128, 129, 512),
                       ::testing::Values(1, 2, 3, 127, 128, 129, 512)));

TEST(MatrixEdgeCases, NaiveAndSharedAgreeOnNonMultipleOfTile) {
    constexpr int m = 17, k = 19, n = 15;
    std::vector<float> av(m * k, 0.25f), bv(k * n, -0.5f);
    Matrix<float> a(m, k, av), b(k, n, bv);
    Matrix<float> naive(m, n), shared(m, n);
    matmul_into(a, b, naive, MatmulStrategy::Naive);
    matmul_into(a, b, shared, MatmulStrategy::Shared);
    const auto x = naive.to_host();
    const auto y = shared.to_host();
    ASSERT_EQ(x.size(), y.size());
    for (std::size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(x[i], y[i], 1e-5f);
}

TEST(MatrixEdgeCases, RejectsIncompatibleDimensions) {
    Matrix<float> a(2, 3), b(4, 2);
    EXPECT_THROW((void)(a * b), std::invalid_argument);
}

TEST(MatrixEdgeCases, ZeroInnerDimensionProducesZeroMatrix) {
    Matrix<float> a(3, 0), b(0, 4), c(3, 4);
    matmul_into(a, b, c, MatmulStrategy::Shared);
    for (float value : c.to_host()) EXPECT_FLOAT_EQ(value, 0.0f);
}
