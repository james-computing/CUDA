#include "params_kernel.hpp"

#include <gtest/gtest.h>
#include <tuple>
#include "../include/initMatrices.cuh"
#include <thrust/transform_reduce.h>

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

    cudaError_t lastError {cudaGetLastError()};
    if (lastError != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(lastError));
    }

    float const maxAbsoluteValue {
        thrust::transform_reduce(
            d_C.begin(),
            d_C.end(),
            // lambda function which computes the maximum
            [] __device__ (float x) -> float {
                return fabs(x);
            },
            -1.0f, // some negative number, so any maximum evaluation should replace it by a non-negative value
            thrust::maximum<float>()
        )
    };

    // Check that the max value of C is 0.
    EXPECT_EQ(maxAbsoluteValue, 0.0);
}

INSTANTIATE_TEST_SUITE_P(
    InstanceName, // lack of better name
    kernelTest,
    testing::Combine(
        testing::ValuesIn(namedLaunchKernelArray),
        testing::ValuesIn(kernelParams)
    )
);