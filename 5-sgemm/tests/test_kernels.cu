#include "params_kernel.hpp"

#include <gtest/gtest.h>
#include <tuple>
#include "../include/initMatrices.cuh"
#include "maxAbsoluteValue.cuh"
#include <thrust/equal.h>

class kernelTest : public testing::TestWithParam<KernelTestParams> {};

TEST_P(kernelTest, ZeroInputGivesZeroOutput) {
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

TEST_P(kernelTest, AlphaBetaBothZeroGivesZero) {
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

TEST_P(kernelTest, AlphaZeroBetaOneThenCOutputEqualsCInput) {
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

INSTANTIATE_TEST_SUITE_P(
    InstanceName, // lack of better name
    kernelTest,
    testing::Combine(
        testing::ValuesIn(namedLaunchKernelArray),
        testing::ValuesIn(kernelParams)
    )
);