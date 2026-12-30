#include "../../include/kernels/launcher2.cuh"
#include <cuda/cmath>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel2(uint const m, uint const n) {
    return dim3(
        cuda::ceil_div(m, BLOCKSIZE_KERNEL2 * TILESIZE_KERNEL2),
        cuda::ceil_div(n, BLOCKSIZE_KERNEL2 * TILESIZE_KERNEL2),
        1
    );
}

void launchKernel2(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
) {
    dim3 const gridDim = gridDimKernel2(m, n);
    dim3 constexpr blockDim = blockDimKernel2();
    kernel2<<<gridDim,blockDim>>>(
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