#include "vector.hpp"

#include <Eigen/Core>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

namespace {
constexpr float EPS = 1.0e-4f;

float eigenSum(const std::vector<float>& values) {
    if (values.empty()) return 0.0f;
    Eigen::Map<const Eigen::VectorXf> mapped(
        values.data(), static_cast<Eigen::Index>(values.size()));
    return mapped.sum();
}

std::vector<float> makeInput(std::size_t n, unsigned int seed = 42) {
    std::mt19937 generator(seed + static_cast<unsigned int>(n));
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> values(n);
    for (float& value : values) value = distribution(generator);
    return values;
}

class ReductionTest : public ::testing::TestWithParam<int> {};

TEST_P(ReductionTest, NoBRMatchesEigen) {
    const auto values = makeInput(static_cast<std::size_t>(GetParam()));
    const float expected = eigenSum(values);
    const float actual = reduceVector(values, ReductionAlgorithm::NoBR);
    EXPECT_NEAR(actual, expected, EPS);
}

TEST_P(ReductionTest, BRMatchesEigen) {
    const auto values = makeInput(static_cast<std::size_t>(GetParam()));
    const float expected = eigenSum(values);
    const float actual = reduceVector(values, ReductionAlgorithm::BR);
    EXPECT_NEAR(actual, expected, EPS);
}

INSTANTIATE_TEST_SUITE_P(
    RequiredSizes,
    ReductionTest,
    ::testing::Values(1, 2, 3, 127, 129, 512, 541, 1037)
);

TEST(ReductionEdgeCases, EmptyVectorReturnsZero) {
    const std::vector<float> values;
    EXPECT_FLOAT_EQ(reduceVector(values, ReductionAlgorithm::NoBR), 0.0f);
    EXPECT_FLOAT_EQ(reduceVector(values, ReductionAlgorithm::BR), 0.0f);
}

TEST(ReductionEdgeCases, AllZerosReturnZero) {
    const std::vector<float> values(1025, 0.0f);
    EXPECT_FLOAT_EQ(reduceVector(values, ReductionAlgorithm::NoBR), 0.0f);
    EXPECT_FLOAT_EQ(reduceVector(values, ReductionAlgorithm::BR), 0.0f);
}

TEST(ReductionEdgeCases, NegativeValues) {
    const std::vector<float> values(541, -2.0f);
    const float expected = -1082.0f;
    EXPECT_NEAR(reduceVector(values, ReductionAlgorithm::NoBR), expected, EPS);
    EXPECT_NEAR(reduceVector(values, ReductionAlgorithm::BR), expected, EPS);
}

TEST(ReductionEdgeCases, MixedKnownValues) {
    const std::vector<float> values{1.0f, -2.0f, 3.5f, 4.0f, -0.5f};
    const float expected = 6.0f;
    EXPECT_NEAR(reduceVector(values, ReductionAlgorithm::NoBR), expected, EPS);
    EXPECT_NEAR(reduceVector(values, ReductionAlgorithm::BR), expected, EPS);
}
} // namespace
