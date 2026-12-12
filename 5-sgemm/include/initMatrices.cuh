#pragma once

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

// Some functions initialize a single matrix, while others initialize all of them at once.
// The reason for this is to reuse resources instead of creating them again.
// For example, initMatricesRandomly needs to initialize cuRAND. It is better to do it a single time
// and then feed all matrices with random numbers at once.
// Other functions initialize a host matrix and then copy to the device.
// Since the C matrix already has a host matrix h_C, this is used instead of allocing more memory.

enum class initMatrixModes {
    zero,
    constant,
    random,
    identity,
    increasingDiagonal,
    lexicographicSequence,
};

void initMatrixAsZero(thrust::device_vector<float> & d_M);

void initMatrixAsConstant(thrust::device_vector<float> & d_M);

void initMatricesRandomly(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::device_vector<float> & d_C_initial
);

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

void initMatrices(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::host_vector<float> & h_C,
    thrust::device_vector<float> & d_C_initial,
    initMatrixModes const mode
);