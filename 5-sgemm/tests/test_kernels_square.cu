#include "params_kernel_square.hpp"

#include <gtest/gtest.h>
#include <tuple>
#include "../include/initMatrices.cuh"
#include "maxAbsoluteValue.cuh"
#include <thrust/equal.h>
#include <cuda/iterator>
#include "../include/print.cuh"

class kernelTestSquare : public testing::TestWithParam<KernelTestSquareParams> {};

TEST_P(kernelTestSquare, BothAAndBIdentityCInputZeroThenCOutputIdentity) {
    std::tuple<NamedLaunchKernel, KernelSquareParams> const param {GetParam()};
    launchKernel_t const launchKernel {std::get<0>(param).launchKernel};
    KernelSquareParams const kernelParams {std::get<1>(param)};
    uint const d {kernelParams.d};
    uint const d2 {d * d};

    float constexpr alpha {1};
    float constexpr beta {0};

    // Create device arrays
    thrust::device_vector<float> d_A(d2);
    thrust::device_vector<float> d_B(d2);
    thrust::device_vector<float> d_C(d2);

    thrust::host_vector<float> h_C(d2);
    initMatricesAsIdentity(d, d, d, d_A, d_B, h_C, d_C);

    launchKernel(d, d, d, alpha, d_A, d_B, beta, d_C);

    cudaDeviceSynchronize();

    h_C = d_C;

    bool isIdentity {true};

    // Checking if d_C is identity with thrust may be faster
    uint k {0};
    for (uint j {0}; j < d; ++j) {
        for (uint i {0}; i < d; ++i) {
            float const id {(i == j) ? 1.0f : 0.0f};
            if (h_C[k] != id) {
                isIdentity = false;
                goto end;
            }
            ++k;
        }
    }
    end:

    EXPECT_EQ(isIdentity, true);

    if (!isIdentity) {
        std::cout << "h_C =\n";
        printHostMatrix(d, d, h_C);
    }
}

TEST_P(kernelTestSquare, BothAAndBConstantOneCInputZeroThenCOutputConstantDimension) {
    std::tuple<NamedLaunchKernel, KernelSquareParams> const param {GetParam()};
    launchKernel_t const launchKernel {std::get<0>(param).launchKernel};
    KernelSquareParams const kernelParams {std::get<1>(param)};
    uint const d {kernelParams.d};
    uint const d2 {d * d};

    float constexpr alpha {1};
    float constexpr beta {0};

    // Create device arrays
    thrust::device_vector<float> d_A(d2);
    thrust::device_vector<float> d_B(d2);
    thrust::device_vector<float> d_C(d2);

    initMatrixAsConstant(d_A);
    initMatrixAsConstant(d_B);
    initMatrixAsConstant(d_C);

    launchKernel(d, d, d, alpha, d_A, d_B, beta, d_C);

    cudaDeviceSynchronize();

    bool allEntriesAreD {thrust::equal(
        d_C.begin(),
        d_C.end(),
        cuda::make_constant_iterator(d)
    )};

    EXPECT_EQ(allEntriesAreD, true);

    if (!allEntriesAreD) {
        thrust::host_vector<float> h_C (d2);
        h_C = d_C;
        std::cout << "h_C =\n";
        printHostMatrix(d, d, h_C);
    }
}

INSTANTIATE_TEST_SUITE_P(
    SquareMatrices,
    kernelTestSquare,
    testing::Combine(
        testing::ValuesIn(namedLaunchKernelArray),
        testing::ValuesIn(kernelSquareParams)
    )
);