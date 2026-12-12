#pragma once

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

// The functions which initialize a single matrix do it using device functions.
// The functions which need to first initialize a host matrix and then copy to the device will
// initialize all matrices at once. This is because the C matrix already has a host matrix h_C,
// which can be used instead of creating another host matrix. For A and B, which don't have
// host matrices in the main code, we'll alloc host matrices for initialization and free them
// right after.

void initMatrixRandomly(
    uint const rows,
    uint const cols,
    thrust::device_vector<float> & d_M
);

void initMatrixAsZero(thrust::device_vector<float> & d_M);

void initMatrixAsConstant(thrust::device_vector<float> & d_M);

void initMatricesAsIdentity(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::host_vector<float> & h_C,
    thrust::device_vector<float> & d_C_initial
);

void initMatricesAsIncreasingDiagonal(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::host_vector<float> & h_C,
    thrust::device_vector<float> & d_C_initial
);

void initMatricesAsLexicographicSequence(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::host_vector<float> & h_C,
    thrust::device_vector<float> & d_C_initial
);