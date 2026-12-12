#pragma once

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

#define PRINT_RESULTS false

void printHostMatrix(uint const rows, uint const cols, thrust::host_vector<float> const & h_M);

void printInput(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const beta,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    thrust::device_vector<float> const & d_C_initial
);