#include "../../include/kernels/launcher9.cuh"
#include <cuda/cmath>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

// A thread computes a TX x TY block of C.
// A thread block computes a BX*TX x BY*TY block of C.
dim3 gridDimKernel9(uint const m, uint const n) {
    return dim3(cuda::ceil_div(m, BX_KERNEL9 * TX_KERNEL9), cuda::ceil_div(n, BY_KERNEL9 * TY_KERNEL9), 1);
}

void launchKernel9(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
) {
    dim3 const gridDim = gridDimKernel9(m, n);
    dim3 constexpr blockDim = blockDimKernel9();
    kernel9<<<gridDim,blockDim>>>(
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