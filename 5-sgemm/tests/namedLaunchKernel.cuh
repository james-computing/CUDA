#pragma once

#include "../include/uint.hpp"
#include "../include/kernels/launcher1.cuh"
#include "../include/kernels/launcher2.cuh"
#include "../include/kernels/launcher3.cuh"
#include "../include/kernels/launcher4.cuh"
#include "../include/kernels/launcher5.cuh"
#include "../include/kernels/launcher6.cuh"
#include "../include/kernels/launcher7.cuh"
#include "../include/kernels/launcher8.cuh"
#include "../include/kernels/launcher9.cuh"
#include "../include/kernels/launcher10.cuh"
#include "../include/kernels/launcher11.cuh"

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
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel9),
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel10),*/
    MAKE_NAMED_LAUNCH_KERNEL(launchKernel11),
};