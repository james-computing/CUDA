#pragma once

#include "kernel9.cuh"
#include <thrust/device_vector.h>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel9(uint const m, uint const n);

dim3 constexpr blockDimKernel9() {
    return dim3(BX_KERNEL9, BY_KERNEL9, 1);
}

void launchKernel9(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
);