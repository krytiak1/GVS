
#include "vector.hpp"

#include <gtest/gtest.h>
#include <Eigen/Dense>

#include <vector>
#include <cmath>

TEST(VectorAddition, RequiredSizes) {
    const std::vector<int> sizes = {
        1, 2, 3, 127, 128, 129, 512, 1024, 1029
    };

    for (int n : sizes) {
        std::vector<float> a(n);
        std::vector<float> b(n);

        for (int i = 0; i < n; ++i) {
            a[i] = static_cast<float>(i) * 0.5f;
            b[i] = static_cast<float>(i) * 0.25f + 1.0f;
        }

        Vector<float> gpuA(n);
        Vector<float> gpuB(n);

        gpuA.copyFromHost(a);
        gpuB.copyFromHost(b);

        Vector<float> gpuResult = gpuA + gpuB;

        std::vector<float> actual = gpuResult.copyToHost();

        Eigen::VectorXf eigenA(n);
        Eigen::VectorXf eigenB(n);

        for (int i = 0; i < n; ++i) {
            eigenA[i] = a[i];
            eigenB[i] = b[i];
        }

        Eigen::VectorXf expected = eigenA + eigenB;

        Eigen::Map<Eigen::VectorXf> actualEigen(
            actual.data(), n
        );

        EXPECT_TRUE(actualEigen.isApprox(expected, 1e-6f))
            << "Failed for size " << n;

        EXPECT_LE(
            (actualEigen - expected).cwiseAbs().maxCoeff(),
            1e-6f
        ) << "Absolute error too large for size " << n;
    }
}

TEST(VectorAddition, EmptyVectors) {
    Vector<float> a(0);
    Vector<float> b(0);

    Vector<float> result = a + b;

    EXPECT_EQ(result.size(), 0);
}

TEST(VectorAddition, DifferentSizes) {
    Vector<float> a(10);
    Vector<float> b(20);

    EXPECT_THROW(a + b, std::invalid_argument);
}

TEST(DataTest, CopyAndMove) {
    std::vector<float> values = {1.0f, 2.0f, 3.0f};

    Data<float> original(3);
    original.copyFromHost(values.data());

    Data<float> copied(original);

    auto copiedValues = std::vector<float>(3);
    copied.copyToHost(copiedValues.data());

    EXPECT_EQ(copiedValues, values);

    Data<float> moved(std::move(copied));

    EXPECT_EQ(moved.size(), 3);
    EXPECT_EQ(copied.size(), 0);
}
