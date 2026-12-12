#include "../include/initMatrices.cuh"

#include <gtest/gtest.h>
#include <cublas_v2.h>
#include <thrust/device_vector.h>
#include "params_initMatrix.hpp"

class initMatrixAsZeroTest : public testing::TestWithParam<InitMatrixParams> {};

TEST_P(initMatrixAsZeroTest, initializesAsZero) {
    InitMatrixParams matrixDims {GetParam()};
    uint const rows {matrixDims.rows};
    uint const cols {matrixDims.cols};
    size_t const size_M {rows * cols * sizeof(float)};

    thrust::device_vector<float> d_M(rows * cols);

    initMatrixAsZero(d_M);

    cublasHandle_t cublasHandle;
    cublasStatus_t cublasStatus;
    cublasStatus = cublasCreate(&cublasHandle);
    if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to create cublas handle");
    }

    // Use cublas to get the index of C with the max abolute value.
    // I'll use cublasIsamax.
    // From CUDA Toolkit documentation:
    // This function finds the (smallest) index of the element of the maximum magnitude.
    int const numberOfElements {static_cast<int>(rows * cols)}; // number of elements, not size in bytes!
    int constexpr incx {1};
    int indexForMaxAbsoluteValue {-1};
    cublasIsamax(
        cublasHandle,
        numberOfElements,
        thrust::raw_pointer_cast(d_M.data()),
        incx,
        &indexForMaxAbsoluteValue
    );
    // cublasIsamax is 1-based, so subtract 1 to get a 0-based value.
    --indexForMaxAbsoluteValue;

    // The index should be >= 0
    ASSERT_GE(indexForMaxAbsoluteValue, 0);
    // The index should also be bounded by the array size, that is, index < size_C.
    ASSERT_LT(indexForMaxAbsoluteValue, size_M);

    // Get the max absolute value corresponding to the index obtained.
    // The value is in device memory, so we need to copy from device to host.
    float maxAbsoluteValue {-1.0};
    float const * const maxAbsoluteValueDevicePtr {thrust::raw_pointer_cast(d_M.data()) + indexForMaxAbsoluteValue};
    cudaError_t cuda_error {
        cudaMemcpy(&maxAbsoluteValue, maxAbsoluteValueDevicePtr, sizeof(float), cudaMemcpyDeviceToHost)
    };
    if (cuda_error != cudaSuccess) {
        std::cerr << "Failed from device to host" << std::endl;
        throw std::runtime_error(cudaGetErrorString(cuda_error));
    }

    EXPECT_EQ(maxAbsoluteValue, 0.0);
}

INSTANTIATE_TEST_SUITE_P(
    InstanceName, // lack of better name,
    initMatrixAsZeroTest,
    testing::ValuesIn(initMatrixParams)
);