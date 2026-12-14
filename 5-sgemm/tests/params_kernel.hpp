#pragma once

#include "../include/uint.hpp"
#include "../include/kernels/kernel1.cuh"
#include "../include/kernels/kernel2.cuh"
#include "../include/kernels/kernel3.cuh"
#include "../include/kernels/kernel4.cuh"
#include "../include/kernels/kernel5.cuh"
#include "../include/kernels/kernel6.cuh"
#include "../include/kernels/kernel7.cuh"
#include "../include/kernels/kernel8.cuh"
#include "../include/kernels/kernel9.cuh"
#include "../include/kernels/kernel10.cuh"

#include <functional>
#include <gtest/gtest.h> // because of PrintTo

using launchKernel_t = std::function<
    void(
        uint const,
        uint const,
        uint const,
        float const,
        thrust::device_vector<float> const &,
        thrust::device_vector<float> const &,
        float const,
        thrust::device_vector<float> &
    )
>;

struct NamedLaunchKernel {
    launchKernel_t launchKernel;
    std::string name;

    friend void PrintTo(NamedLaunchKernel const & namedLaunchKernel, std::ostream * os) {
        *os << namedLaunchKernel.name;
    }
};

// #launchKernel is the corresponding string
#define MAKE_NAMED_LAUNCH_KERNEL(launchKernel) NamedLaunchKernel{launchKernel, #launchKernel}

struct KernelParams {
    uint m;
    uint n;
    uint k;

    friend void PrintTo(KernelParams const & kernelParams, std::ostream * os) {
        *os << '(' << kernelParams.m << ", " << kernelParams.n << ", " << kernelParams.k << ')';   
    }
};

using KernelTestParams = std::tuple<NamedLaunchKernel, KernelParams>;

NamedLaunchKernel const namedLaunchKernelArray[] {
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel1),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel2),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel3),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel4),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel5),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel6),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel7),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel8),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel9),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel10),
};

KernelParams constexpr params1 {
    .m = 1,
    .n = 1,
    .k = 1,
};

KernelParams constexpr params2 {
    .m = 2,
    .n = 2,
    .k = 2,
};

KernelParams constexpr params3 {
    .m = 1024,
    .n = 1024,
    .k = 1024,
};

KernelParams constexpr params4 {
    .m = 2,
    .n = 3,
    .k = 5,
};

KernelParams constexpr params5 {
    .m = 5,
    .n = 3,
    .k = 2,
};

KernelParams constexpr params6 {
    .m = 3,
    .n = 2,
    .k = 2,
};

KernelParams constexpr params7 {
    .m = 2,
    .n = 3,
    .k = 2,
};

KernelParams constexpr params8 {
    .m = 2,
    .n = 2,
    .k = 3,
};

KernelParams constexpr params9 {
    .m = 2,
    .n = 2,
    .k = 4,
};

KernelParams constexpr params10 {
    .m = 2,
    .n = 2,
    .k = 5,
};

KernelParams constexpr params11 {
    .m = 2,
    .n = 2,
    .k = 6,
};

KernelParams constexpr params12 {
    .m = 2,
    .n = 2,
    .k = 7,
};

KernelParams constexpr params13 {
    .m = 2,
    .n = 2,
    .k = 8,
};

KernelParams constexpr params14 {
    .m = 2,
    .n = 2,
    .k = 11,
};

KernelParams constexpr params15 {
    .m = 2,
    .n = 2,
    .k = 12,
};

KernelParams constexpr params16 {
    .m = 7,
    .n = 7,
    .k = 4,
};

KernelParams constexpr kernelParams[] {
    params1,
    params2,
    params3,
    params4,
    params5,
    params6,
    params7,
    params8,
    params9,
    params10,
    params11,
    params12,
    params13,
    params14,
    params15,
    params16,
};