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

uint constexpr BX_KERNEL8 {32};
uint constexpr BY_KERNEL8 {32};
uint constexpr TX_KERNEL8 {1};
uint constexpr TY_KERNEL8 {4};
uint constexpr L_KERNEL8 {32};

#else

uint constexpr BX_KERNEL8 {BX};
uint constexpr BY_KERNEL8 {BY};
uint constexpr TX_KERNEL8 {TX};
uint constexpr TY_KERNEL8 {TY};
uint constexpr L_KERNEL8 {L};

#endif

__global__ void kernel8(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
);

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