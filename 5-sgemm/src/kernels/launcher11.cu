#include "../../include/kernels/launcher11.cuh"
#include <cuda/cmath>
#include <cuda/std/bit> // to guarantee that warp size is a power of 2

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel11(uint const m, uint const n) {
    return dim3(cuda::ceil_div(m, TX_KERNEL11), cuda::ceil_div(n, TY_KERNEL11), 1);
}

void launchKernel11(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
) {
    dim3 const gridDim = gridDimKernel11(m, n);
    dim3 constexpr blockDim = blockDimKernel11();
    kernel11<<<gridDim,blockDim>>>(
        m,
        n,
        k,
        alpha,
        thrust::raw_pointer_cast(d_A.data()),
        thrust::raw_pointer_cast(d_B.data()),
        beta,
        thrust::raw_pointer_cast(d_C.data())
    );
    
    cudaError_t lastError {cudaGetLastError()};
    if (lastError != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(lastError));
    }
}