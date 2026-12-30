#include "../../include/kernels/launcher4.cuh"
#include <cuda/cmath>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

dim3 gridDimKernel4(uint const m, uint const n) {
    return dim3(cuda::ceil_div(m, BLOCKSIZE_KERNEL4), cuda::ceil_div(n, BLOCKSIZE_KERNEL4), 1);
}

void launchKernel4(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
) {
    dim3 const gridDim = gridDimKernel4(m, n);
    dim3 constexpr blockDim = blockDimKernel4();
    kernel4<<<gridDim,blockDim>>>(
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