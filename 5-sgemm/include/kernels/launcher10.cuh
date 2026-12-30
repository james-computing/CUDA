#pragma once

#include "kernel10.cuh"
#include <thrust/device_vector.h>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel10(uint const m, uint const n);

dim3 constexpr blockDimKernel10() {
    return dim3(BX_KERNEL10, BY_KERNEL10, 1);
}

void launchKernel10(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
);