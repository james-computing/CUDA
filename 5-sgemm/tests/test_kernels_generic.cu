#include "params_kernel_generic.hpp"

#include <gtest/gtest.h>
#include <tuple>
#include "../include/initMatrices.cuh"
#include "maxAbsoluteValue.cuh"
#include <thrust/equal.h>
#include <cublas_v2.h>
#include "../include/print.cuh"

class kernelTestGeneric : public testing::TestWithParam<KernelTestParams> {};

TEST_P(kernelTestGeneric, ZeroInputGivesZeroOutput) {
    std::tuple<NamedLaunchKernel, KernelParams> const param {GetParam()};
    launchKernel_t const launchKernel {std::get<0>(param).launchKernel};
    KernelParams const kernelParams {std::get<1>(param)};
    uint const m {kernelParams.m};
    uint const n {kernelParams.n};
    uint const k {kernelParams.k};

    float constexpr alpha {0};
    float constexpr beta {0};

    // Create device arrays
    thrust::device_vector<float> d_A(m * k);
    thrust::device_vector<float> d_B(k * n);
    thrust::device_vector<float> d_C(m * n);

    initMatrixAsZero(d_A);
    initMatrixAsZero(d_B);
    initMatrixAsZero(d_C);

    launchKernel(m, n, k, alpha, d_A, d_B, beta, d_C);

    cudaDeviceSynchronize();

    float const maxAbsValue {maxAbsoluteValue(d_C)};

    // Check that the max value of C is 0.
    EXPECT_EQ(maxAbsValue, 0.0);
}

TEST_P(kernelTestGeneric, AlphaBetaBothZeroGivesZero) {
    std::tuple<NamedLaunchKernel, KernelParams> const param {GetParam()};
    launchKernel_t const launchKernel {std::get<0>(param).launchKernel};
    KernelParams const kernelParams {std::get<1>(param)};
    uint const m {kernelParams.m};
    uint const n {kernelParams.n};
    uint const k {kernelParams.k};

    float constexpr alpha {0};
    float constexpr beta {0};

    // Create device arrays
    thrust::device_vector<float> d_A(m * k);
    thrust::device_vector<float> d_B(k * n);
    thrust::device_vector<float> d_C(m * n);

    initMatrixAsConstant(d_A);
    initMatrixAsConstant(d_B);
    initMatrixAsConstant(d_C);

    launchKernel(m, n, k, alpha, d_A, d_B, beta, d_C);

    cudaDeviceSynchronize();

    float const maxAbsValue {maxAbsoluteValue(d_C)};

    // Check that the max value of C is 0.
    EXPECT_EQ(maxAbsValue, 0.0);
}

TEST_P(kernelTestGeneric, AlphaZeroBetaOneThenCOutputEqualsCInput) {
    std::tuple<NamedLaunchKernel, KernelParams> const param {GetParam()};
    launchKernel_t const launchKernel {std::get<0>(param).launchKernel};
    KernelParams const kernelParams {std::get<1>(param)};
    uint const m {kernelParams.m};
    uint const n {kernelParams.n};
    uint const k {kernelParams.k};

    float constexpr alpha {0};
    float constexpr beta {1.0};

    // Create device arrays
    thrust::device_vector<float> d_A(m * k);
    thrust::device_vector<float> d_B(k * n);
    thrust::device_vector<float> d_C(m * n);
    thrust::device_vector<float> d_C_input_copy(m * n);

    initMatrixAsConstant(d_A);
    initMatrixAsConstant(d_B);
    initMatrixAsConstant(d_C);
    d_C_input_copy = d_C;

    launchKernel(m, n, k, alpha, d_A, d_B, beta, d_C);

    cudaDeviceSynchronize();

    bool const outputCEqualsInputC {thrust::equal(d_C.begin(), d_C.end(), d_C_input_copy.begin())};

    EXPECT_EQ(outputCEqualsInputC, true);
}

TEST_P(kernelTestGeneric, IsCompatibleWithCUBLAS) {
    std::tuple<NamedLaunchKernel, KernelParams> const param {GetParam()};
    launchKernel_t const launchKernel {std::get<0>(param).launchKernel};
    KernelParams const kernelParams {std::get<1>(param)};
    uint const m {kernelParams.m};
    uint const n {kernelParams.n};
    uint const k {kernelParams.k};

    float constexpr alpha {2.0};
    float constexpr beta {3.0};

    // Create device vectors
    thrust::device_vector<float> d_A(m * k);
    thrust::device_vector<float> d_B(k * n);
    thrust::device_vector<float> d_C(m * n);
    // Create one more vector d_C_initial to store the initialization of C,
    // since C is both input and output for SGEMM.
    thrust::device_vector<float> d_C_initial(m * n);

    // Host vectors to copy the result from device to host
    thrust::host_vector<float> h_C_cublas(m * n);
    thrust::host_vector<float> h_C_kernel(m * n);

    // Initialize matrices.
    // Pass some of the host vectors to avoid allocing more memory.
    // Any host vector for C is allowed.
    // Use random initialization for the moment, because at least the numbers are in [0,1],
    // which avoids large numbers.
    initMatricesRandomly(m, n, k, d_A, d_B, d_C_initial);
    //initMatricesAsLexicographicSequence(m, n, k, d_A, d_B, h_C_cublas, d_C_initial);

    // Initialize d_C by copying d_C_initial
    d_C = d_C_initial;

    cublasHandle_t cublasHandle;
    cublasStatus_t cublasStatus;
    cublasStatus = cublasCreate(&cublasHandle);
    if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to create cublas handle");
    }

    cublasStatus = cublasSgemm(
        cublasHandle,
        CUBLAS_OP_N, CUBLAS_OP_N, // no transposition of matrices
        m, n, k,
        &alpha,
        thrust::raw_pointer_cast(d_A.data()), m,
        thrust::raw_pointer_cast(d_B.data()), k,
        &beta,
        thrust::raw_pointer_cast(d_C.data()),
        m
    );
    cudaError_t lastError {cudaGetLastError()};
    if (lastError != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(lastError));
    }

    // Copy the result from device to host.
    // Notice that copying memory waits for the kernel to return.
    h_C_cublas = d_C;

    // Cleanup
    cublasStatus = cublasDestroy(cublasHandle);
    if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to destroy cublas handle");
    }

    // Initialize d_C again, since cuBLAS may have modified it.
    d_C = d_C_initial;

    launchKernel(m, n, k, alpha, d_A, d_B, beta, d_C);

    // Copy result from device to host.
    // Notice that copying memory waits for the kernel to return.
    h_C_kernel = d_C;

    // Compare the results from cuBLAS and my kernel.
    float constexpr tolerance {1e-2};
    bool const resultsApproximatelyEqual {
        thrust::equal(
            h_C_kernel.begin(),
            h_C_kernel.end(),
            h_C_cublas.begin(),
            [tolerance](float x, float y) -> bool {
                bool const approximatelyEqual {fabs(x - y) <= tolerance};
                return approximatelyEqual;
            }
        )
    };

    EXPECT_EQ(resultsApproximatelyEqual, true);

    if (resultsApproximatelyEqual == false) {
        // diff = kernel - cublas
        // Print the difference
        thrust::host_vector<float> h_C_diff(m * n);
        thrust::transform(
            h_C_kernel.begin(),
            h_C_kernel.end(),
            h_C_cublas.begin(),
            h_C_diff.begin(),
            thrust::minus()
        );
        std::cerr << "h_C_kernel - h_C_cublas =\n";
        printHostMatrix(m, n, h_C_diff);
    }
}

INSTANTIATE_TEST_SUITE_P(
    GenericMatrices,
    kernelTestGeneric,
    testing::Combine(
        testing::ValuesIn(namedLaunchKernelArray),
        testing::ValuesIn(kernelParams)
    )
);