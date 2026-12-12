#pragma once

#include <thrust/device_vector.h>

#ifdef kernel_tuner
#include "../../include/uint.hpp" // for Kernel Tuner
#endif

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

#ifndef kernel_tuner

uint constexpr BX_KERNEL10 {32};
uint constexpr BY_KERNEL10 {32};
uint constexpr TX_KERNEL10 {1};
uint constexpr TY_KERNEL10 {4};
uint constexpr L_KERNEL10 {32};

#else

uint constexpr BX_KERNEL10 {BX};
uint constexpr BY_KERNEL10 {BY};
uint constexpr TX_KERNEL10 {TX};
uint constexpr TY_KERNEL10 {TY};
uint constexpr L_KERNEL10 {L};

#endif

__global__ void kernel10(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
);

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