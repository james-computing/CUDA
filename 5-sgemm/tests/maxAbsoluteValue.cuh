#pragma once

#include <thrust/device_vector.h>
#include <thrust/transform_reduce.h>
#include <cuda/std/cmath>

template <typename T>
T maxAbsoluteValue(thrust::device_vector<T> const & v) {
    return thrust::transform_reduce(
        v.begin(),
        v.end(),
        // lambda function which computes the maximum
        [] __device__ (T x) -> T {
            return cuda::std::abs(x);
        },
        -1, // some negative number, so any maximum evaluation should replace it by a non-negative value
        thrust::maximum<T>()
    );
}