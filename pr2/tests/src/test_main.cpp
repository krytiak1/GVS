#include "matrix.hpp"
#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <tuple>
#include <type_traits>
#include <vector>

class MatrixMultiplicationTest : public ::testing::TestWithParam<std::tuple<int, int, int>> {};

TEST_P(MatrixMultiplicationTest, MatchesEigen) {
    const auto [m, n, k] = GetParam();
    Matrix<float> a(m, k), b(k, n);
    std::vector<float> host_a(static_cast<std::size_t>(m) * k);
    std::vector<float> host_b(static_cast<std::size_t>(k) * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < k; ++j)
            host_a[static_cast<std::size_t>(i) * k + j] = 0.1f * float((i + 1) + (j + 1));
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < n; ++j)
            host_b[static_cast<std::size_t>(i) * n + j] = 0.05f * float((i + 1) - (j + 1));

    a.data().copy_from_host(host_a.data());
    b.data().copy_from_host(host_b.data());
    Matrix<float> gpu = a * b;
    std::vector<float> host_gpu(gpu.size());
    gpu.data().copy_to_host(host_gpu.data());

    Eigen::MatrixXf eigen_a(m, k), eigen_b(k, n), actual(m, n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < k; ++j) eigen_a(i, j) = host_a[static_cast<std::size_t>(i) * k + j];
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < n; ++j) eigen_b(i, j) = host_b[static_cast<std::size_t>(i) * n + j];
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) actual(i, j) = host_gpu[static_cast<std::size_t>(i) * n + j];

    const Eigen::MatrixXf expected = eigen_a * eigen_b;
    EXPECT_TRUE(actual.isApprox(expected, 1e-5f)) << "Sizes: " << m << "x" << k << " * " << k << "x" << n;
}

INSTANTIATE_TEST_SUITE_P(
    RequiredSizes, MatrixMultiplicationTest,
    ::testing::Combine(
        ::testing::Values(1, 2, 3, 127, 128, 129, 512),
        ::testing::Values(1, 2, 3, 127, 128, 129, 512),
        ::testing::Values(1, 2, 3, 127, 128, 129, 512)));

TEST(MatrixExtraTests, RejectsIncompatibleDimensions) {
    Matrix<float> a(2, 3), b(4, 2);
    EXPECT_THROW((void)(a * b), std::invalid_argument);
}

TEST(MatrixExtraTests, HandlesZeroSizedOutput) {
    Matrix<float> a(0, 3), b(3, 2);
    Matrix<float> c = a * b;
    EXPECT_EQ(c.nrows(), 0u);
    EXPECT_EQ(c.ncols(), 2u);
    EXPECT_EQ(c.size(), 0u);
}

TEST(MatrixExtraTests, MatrixViewIsTriviallyCopyable) {
    EXPECT_TRUE((std::is_trivially_copyable_v<MatrixView<float>>));
}
