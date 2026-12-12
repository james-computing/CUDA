#pragma once

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

void launchSGEMMCublas(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> const & d_C_initial, // device vector to initialize d_C
    thrust::device_vector<float> & d_C,
    thrust::host_vector<float> & h_C // host vector to store d_C copy
);