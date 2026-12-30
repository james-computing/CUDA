#pragma once

#include "kernel3.cuh"
#include <thrust/device_vector.h>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel3(uint const m, uint const n);

dim3 constexpr blockDimKernel3() {
    return dim3(BLOCKSIZE_KERNEL3, BLOCKSIZE_KERNEL3, 1); // would like to use 64 here, but can't, 32 is the max.
}

void launchKernel3(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
);