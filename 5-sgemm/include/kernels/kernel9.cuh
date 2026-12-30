#pragma once

#include "params9.h"

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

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