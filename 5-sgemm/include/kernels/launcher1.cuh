#pragma once

#include "kernel1.cuh"
#include <thrust/device_vector.h>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel1(uint const m, uint const n);

dim3 constexpr blockDimKernel1() {
    return dim3(BLOCKSIZE_KERNEL1, BLOCKSIZE_KERNEL1, 1);
}

void launchKernel1(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
);