#include "../include/initMatrices.cuh"

#include <gtest/gtest.h>
#include <thrust/device_vector.h>
#include <thrust/transform_reduce.h>
#include "params_initMatrix.hpp"

class initMatrixAsZeroTest : public testing::TestWithParam<InitMatrixParams> {};

TEST_P(initMatrixAsZeroTest, initializesAsZero) {
    InitMatrixParams matrixDims {GetParam()};
    uint const rows {matrixDims.rows};
    uint const cols {matrixDims.cols};

    thrust::device_vector<float> d_M(rows * cols);

    initMatrixAsZero(d_M);

    float const maxAbsoluteValue {
        thrust::transform_reduce(
            d_M.begin(),
            d_M.end(),
            // lambda function which computes the maximum
            [] __device__ (float x) -> float {
                return fabs(x);
            },
            -1.0f, // some negative number, so any maximum evaluation should replace it by a non-negative value
            thrust::maximum<float>()
        )
    };

    EXPECT_EQ(maxAbsoluteValue, 0.0);
}

INSTANTIATE_TEST_SUITE_P(
    InstanceName, // lack of better name,
    initMatrixAsZeroTest,
    testing::ValuesIn(initMatrixParams)
);