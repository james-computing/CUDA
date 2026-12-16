#include "../../include/kernels/kernel10.cuh"
#include "../../include/lexicographicIndex.cuh"
#include <cuda/cmath>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

__device__ void kernel10StaticAsserts() {
}


__global__ void kernel10(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
) {
    kernel10StaticAsserts();

}

// A thread computes a TX x TY block of C.
// A thread block computes a BX*TX x BY*TY block of C.
dim3 gridDimKernel10(uint const m, uint const n) {
    return dim3(cuda::ceil_div(m, BX_KERNEL10 * TX_KERNEL10), cuda::ceil_div(n, BY_KERNEL10 * TY_KERNEL10), 1);
}

void launchKernel10(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
) {
    dim3 const gridDim = gridDimKernel10(m, n);
    dim3 constexpr blockDim = blockDimKernel10();
    kernel10<<<gridDim,blockDim>>>(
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