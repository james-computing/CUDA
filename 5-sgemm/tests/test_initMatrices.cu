#include "../include/initMatrices.cuh"

#include <gtest/gtest.h>
#include <thrust/device_vector.h>
#include "maxAbsoluteValue.cuh"
#include "params_initMatrix.hpp"

class initMatrixAsZeroTest : public testing::TestWithParam<InitMatrixParams> {};

TEST_P(initMatrixAsZeroTest, initializesAsZero) {
    InitMatrixParams matrixDims {GetParam()};
    uint const rows {matrixDims.rows};
    uint const cols {matrixDims.cols};

    thrust::device_vector<float> d_M(rows * cols);

    initMatrixAsZero(d_M);

    float const maxAbsValue {maxAbsoluteValue(d_M)};

    EXPECT_EQ(maxAbsValue, 0.0);
}

INSTANTIATE_TEST_SUITE_P(
    InstanceName, // lack of better name,
    initMatrixAsZeroTest,
    testing::ValuesIn(initMatrixParams)
);