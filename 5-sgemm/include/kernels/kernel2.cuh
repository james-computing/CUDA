#pragma once

#include <thrust/device_vector.h>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

uint constexpr BLOCKSIZE_KERNEL2 {32};
uint constexpr TILESIZE_KERNEL2 {1}; // Better performace was 1, which reduces to the idea of kernel1. That is, kernel2 is less performant any tile size greater than 1.

__global__ void kernel2(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
);

dim3 gridDimKernel2(uint const m, uint const n);

dim3 constexpr blockDimKernel2() {
    return dim3(BLOCKSIZE_KERNEL2, BLOCKSIZE_KERNEL2, 1);
}

void launchKernel2(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
);