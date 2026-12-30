#pragma once

#include "params10.h"

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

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