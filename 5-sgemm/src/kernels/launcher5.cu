#include "../../include/kernels/launcher5.cuh"
#include <cuda/cmath>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel5(uint const m, uint const n) {
    return dim3(cuda::ceil_div(m, BLOCKSIZE_KERNEL5), cuda::ceil_div(n, BLOCKSIZE_KERNEL5), 1);
}

void launchKernel5(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
) {
    dim3 const gridDim = gridDimKernel5(m, n);
    dim3 constexpr blockDim = blockDimKernel5();
    kernel5<<<gridDim,blockDim>>>(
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