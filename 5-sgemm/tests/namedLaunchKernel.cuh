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

#include <thrust/device_vector.h>
#include <functional>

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

NamedLaunchKernel const namedLaunchKernelArray[] {/*
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel1),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel2),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel3),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel4),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel5),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel6),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel7),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel8),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel9),*/
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel10),
};