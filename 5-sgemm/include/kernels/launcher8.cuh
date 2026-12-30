#pragma once

#include "kernel8.cuh"
#include <thrust/device_vector.h>

dim3 gridDimKernel8(uint const m, uint const n);

dim3 constexpr blockDimKernel8() {
    return dim3(BX_KERNEL8, BY_KERNEL8, 1);
}

void launchKernel8(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
);