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

uint constexpr BX_KERNEL9 {16};
uint constexpr BY_KERNEL9 {16};
uint constexpr TX_KERNEL9 {1};
uint constexpr TY_KERNEL9 {4};
uint constexpr L_KERNEL9 {64};

#else

uint constexpr BX_KERNEL9 {BX};
uint constexpr BY_KERNEL9 {BY};
uint constexpr TX_KERNEL9 {TX};
uint constexpr TY_KERNEL9 {TY};
uint constexpr L_KERNEL9 {L};

#endif

__global__ void kernel9(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
);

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