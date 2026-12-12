#pragma once

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

// For debugging
#define COMPARE_OUTPUT_TO_CUBLAS true

void launchSGEMMKernel(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> const & d_C_initial, // device vector to initialize d_C
    thrust::device_vector<float> & d_C, // device vector C 
    thrust::host_vector<float> & h_C, // host vector to store copy of d_C
#if COMPARE_OUTPUT_TO_CUBLAS == true
    thrust::host_vector<float> const & h_C_reference,
#endif
    uint const kernelNumber
);