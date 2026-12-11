#pragma once

// The functions which initialize a single matrix do it using device functions.
// The functions which need to first initialize a host matrix and then copy to the device will
// initialize all matrices at once. This is because the C matrix already has a host matrix h_C,
// which can be used instead of creating another host matrix. For A and B, which don't have
// a host matrix in the main code, we'll alloc host matrices for initialization and free them
// right after.

void initMatrixRandomly(
    uint const rows,
    uint const cols,
    float * const d_M
);

void initMatrixAsZero(
    uint const rows,
    uint const cols,
    float * const d_M
);

void initMatrixAsConstant(
    uint const rows,
    uint const cols,
    float * const d_M
);

void initMatricesAsIdentity(
    uint const m,
    uint const n,
    uint const k,
    float * const d_A,
    float * const d_B,
    float * const h_C,
    float * const d_C_initial
);

void initMatricesAsIncreasingDiagonal(
    uint const m,
    uint const n,
    uint const k,
    float * const d_A,
    float * const d_B,
    float * const h_C,
    float * const d_C_initial
);

void initMatricesAsLexicographicSequence(
    uint const m,
    uint const n,
    uint const k,
    float * const d_A,
    float * const d_B,
    float * const h_C,
    float * const d_C_initial
);