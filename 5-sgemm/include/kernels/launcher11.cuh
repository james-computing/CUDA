#pragma once

#include "kernel11.cuh"
#include <thrust/device_vector.h>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel11(uint const m, uint const n);

dim3 constexpr blockDimKernel11() {
    return dim3(BX_KERNEL11, BY_KERNEL11, 1);
}

void launchKernel11(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
);