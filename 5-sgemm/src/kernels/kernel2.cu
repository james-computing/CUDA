#include "../../include/kernels/kernel2.cuh"
#include "../../include/lexicographicIndex.cuh"
#include <cuda/cmath>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

// In kernel1 each entry C_ij of C was computed by a different thread.
// The problem with this approach is that it requires too much communication and each
// thread receives little work. Now I'll use a single thread to compute an entire tile of C.

// It actually gave worse performance than kernel1.
// I think the problem is that using a thread for tile serializes the computation.
// In any case, using tiles will be important for working with whole cache lines.
// This then points to using tiles for loading memory into shared memory,
// but keep using multiple threads for tile.

__global__ void kernel2(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
) {
    // We'll compute a tile C_IJ of C.
    // (I,J) is indexing the tile, not a single float of C.
    uint const I {blockDim.x * blockIdx.x + threadIdx.x};
    uint const J {blockDim.y * blockIdx.y + threadIdx.y};

    // Do the tile multiplication
    for (uint i_tile {0}; i_tile < TILESIZE_KERNEL2; ++i_tile) {
        uint const i {I * TILESIZE_KERNEL2 + i_tile};

        if (i >= m) {
            break;
        }

        for (uint j_tile {0}; j_tile < TILESIZE_KERNEL2; ++j_tile) {
            uint const j {J * TILESIZE_KERNEL2 + j_tile};

            if (j >= n) {
                break;
            }

            // Compute C_ij
            float AB_ij {0};
            for (uint l {0}; l < k; ++l) {
                float A_il {A[lexicographicIndex(m, i, l)]};
                float B_lj {B[lexicographicIndex(k, l, j)]};
                AB_ij += A_il * B_lj;
            }

            uint const ij {lexicographicIndex(m, i, j)};
            C[ij] = alpha * AB_ij + beta * C[ij];
        }
    }
};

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