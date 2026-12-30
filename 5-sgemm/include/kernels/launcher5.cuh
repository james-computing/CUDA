#pragma once

#include "kernel5.cuh"
#include <thrust/device_vector.h>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel5(uint const m, uint const n);

dim3 constexpr blockDimKernel5() {
    return dim3(BLOCKSIZE_KERNEL5, BLOCKSIZE_KERNEL5, 1);
}

void launchKernel5(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
);