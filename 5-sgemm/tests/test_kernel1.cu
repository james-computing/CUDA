#include "../include/kernels/kernel1.cuh"

#include <gtest/gtest.h>
#include <cublas_v2.h>
#include "../include/initMatrices.cuh"
#include "params_kernel.hpp"

class kernel1Test : public testing::TestWithParam<KernelParams> {};

TEST_P(kernel1Test, ZeroInputGivesZeroOutput) {
    KernelParams const matrixDims {GetParam()};
    uint const m {matrixDims.m};
    uint const n {matrixDims.n};
    uint const k {matrixDims.k};

    float constexpr alpha {0};
    float constexpr beta {0};

    size_t const size_A {m * k * sizeof(float)};
    size_t const size_B {k * n * sizeof(float)};
    size_t const size_C {m * n * sizeof(float)};

    // Create device arrays
    float * d_A;
    float * d_B;
    float * d_C;
    cudaError_t cuda_error; // use underscore, because cudaError already exists and is an enum
    cuda_error = cudaMalloc(&d_A, size_A);
    if (cuda_error != cudaSuccess)
        throw std::runtime_error("Failed to alloc d_A");
    cuda_error = cudaMalloc(&d_B, size_B);
    if (cuda_error != cudaSuccess)
        throw std::runtime_error("Failed to alloc d_B");
    cuda_error = cudaMalloc(&d_C, size_C);
    if (cuda_error != cudaSuccess)
        throw std::runtime_error("Failed to alloc d_C");

    initMatrixAsZero(m, k, d_A);
    initMatrixAsZero(k, n, d_B);
    initMatrixAsZero(m, n, d_C);

    launchKernel1(m, n, k, alpha, d_A, d_B, beta, d_C);

    cudaError_t lastError {cudaGetLastError()};
    if (lastError != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(lastError));
    }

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
    int const numberOfElements {static_cast<int>(m * n)}; // number of elements, not size in bytes!
    int constexpr incx {1};
    int indexForMaxAbsoluteValue {-1};
    cublasIsamax(cublasHandle, numberOfElements, d_C, incx, &indexForMaxAbsoluteValue);
    // cublasIsamax is 1-based, so subtract 1 to get a 0-based value.
    --indexForMaxAbsoluteValue;

    // The index should be >= 0
    ASSERT_GE(indexForMaxAbsoluteValue, 0);
    // The index should also be bounded by the array size, that is, index < size_C.
    ASSERT_LT(indexForMaxAbsoluteValue, size_C);

    // Get the max absolute value corresponding to the index obtained.
    // The value is in device memory, so we need to copy from device to host.
    float maxAbsoluteValue {-1.0};
    float const * const maxAbsoluteValueDevicePtr {d_C + indexForMaxAbsoluteValue};
    cuda_error = cudaMemcpy(&maxAbsoluteValue, maxAbsoluteValueDevicePtr, sizeof(float), cudaMemcpyDeviceToHost);
    if (cuda_error != cudaSuccess) {
        std::cerr << "Failed from device to host" << std::endl;
        throw std::runtime_error(cudaGetErrorString(cuda_error));
    }

    // Check that the max value of C is 0.
    EXPECT_EQ(maxAbsoluteValue, 0.0);

    // Cleanup
    cublasStatus = cublasDestroy(cublasHandle);
    if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to destroy cublas handle");
    }

    cudaFree(d_A);
    d_A = nullptr;
    cudaFree(d_B);
    d_B = nullptr;
    cudaFree(d_C);
    d_C = nullptr;
}

INSTANTIATE_TEST_SUITE_P(MatrixDims, kernel1Test, testing::ValuesIn(kernelParams));