#include "../../include/kernels/kernel1.cuh"
#include "../../include/lexicographicIndex.cuh"
#include "../../include/ceildiv.hpp"

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

// kernel1 uses a single thread for each entry C_ij of C.
// It suffers from latency, each thread loads a row of A and a column of B from L2 (VRAM).

__global__ void kernel1(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
) {
    uint const i {blockDim.x * blockIdx.x + threadIdx.x};
    uint const j {blockDim.y * blockIdx.y + threadIdx.y};

    if (i < m && j < n) {
        float AB_ij {0};
        for (uint l {0}; l < k; ++l) {
            float const A_il {A[lexicographicIndex(m, i, l)]};
            float const B_lj {B[lexicographicIndex(k, l, j)]};
            AB_ij += A_il * B_lj;
        }
        uint const ij {lexicographicIndex(m, i, j)};
        C[ij] = alpha * AB_ij + beta * C[ij];
    }
};

dim3 gridDimKernel1(uint const m, uint const n) {
    return dim3(CEIL_DIV(m, BLOCKSIZE_KERNEL1), CEIL_DIV(n, BLOCKSIZE_KERNEL1), 1);
}

void launchKernel1(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> & d_C
) {
    dim3 const gridDim = gridDimKernel1(m, n);
    dim3 constexpr blockDim = blockDimKernel1();
    kernel1<<<gridDim,blockDim>>>(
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