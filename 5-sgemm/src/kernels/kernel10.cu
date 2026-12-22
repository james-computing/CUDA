#include "../../include/kernels/kernel10.cuh"
#include "../../include/lexicographicIndex.cuh"
#include <cuda/cmath>
#include <cuda/std/bit> // to guarantee that warp size is a power of 2

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

// A thread block computes a TX x TY tile of C.
uint constexpr TX {QX_KERNEL10 * BX_KERNEL10};
uint constexpr TY {QY_KERNEL10 * BY_KERNEL10};
// The threads won't compute continuous tiles of C by themselves.
// Thread 0 will compute the entry row, then thread 1 the next, and so on,
// until we go back to thread 0. Doing so guaratees coalescing of global memory operations.
// This requires that threads are strided in rows.
uint constexpr rowStride {BX_KERNEL10};

__host__ __device__ bool constexpr isEven(uint const n) {
    return (n%2 == 0);
}

__host__ __device__ bool constexpr isOdd(uint const n) {
    return !isEven(n);
}

__host__ __device__ uint constexpr makeOdd(uint const n) {
    if (isEven(n)) {
        return n + 1;
    } else {
        return n;
    }
}

uint constexpr sharedABlockRows {TX};
uint constexpr sharedABlockCols {makeOdd(L_KERNEL10)};
uint constexpr sharedBBlockRows {L_KERNEL10};
uint constexpr sharedBBlockCols {makeOdd(TY)};

// Alternative to cuda::std::has_single_bit
/*
__host__ __device__ bool constexpr isPowerOfTwo(uint const n) {
    return (n > 0) && ((n & (n - 1)) == 0);
}
*/

__device__ __forceinline__ void kernel10StaticAsserts() {
    uint constexpr warpSize {32};
    static_assert(cuda::std::has_single_bit(warpSize)); // warpSize is power of 2
    // warpSize | BX, so a warp loads warpSize consecutive floats of a column (from global memory),
    // which is good for coalescing.
    static_assert(BX_KERNEL10 % warpSize == 0);

    // Better for loading A to shared memory.
    static_assert(L_KERNEL10 % BY_KERNEL10 == 0);

    // Better for loading B to shared memory.
    // It also implies that warpSize | L, which is good for coalescing.
    static_assert(L_KERNEL10 % BX_KERNEL10 == 0);

    // Sanity check.
    // Will allow the number of colums to be higher, so we can avoid shared memory bank conflicts.
    static_assert(sharedABlockCols >= L_KERNEL10);
    static_assert(sharedBBlockCols >= TY);

    // To avoid shared memory bank conflicts,
    // take the number of columns to be coprime with the warp size.
    // Since warpSize is a power of 2, this is equivalent for the number of columns to be odd.
    static_assert(isOdd(sharedABlockCols));
    static_assert(isOdd(sharedBBlockCols));

    // Check that is not requesting more shared memory than available
    uint constexpr sharedMemoryUsageInFloats {
        sharedABlockRows * sharedABlockCols
        + sharedBBlockRows * sharedBBlockCols
    };
    uint constexpr maxFloatsInSharedMemory {8192};
    static_assert(sharedMemoryUsageInFloats <= maxFloatsInSharedMemory);
}

__device__ __forceinline__ void initABSubmatrix(float ABSubmatrix[QX_KERNEL10][QY_KERNEL10]) {
    // The array is row major, so j should vary first.
    for (uint i {0}; i < QX_KERNEL10; ++i) {
        for (uint j {0}; j < QY_KERNEL10; ++j) {
            ABSubmatrix[i][j] = 0;
        }
    }
}

__device__ __forceinline__ void loadABlockToSharedMemory(
    uint const m,
    uint const k,
    float const * const A,
    float sharedABlock [sharedABlockRows][sharedABlockCols],
    uint const blockPair
) {
    // Repeated from computeOutputC.
    // First row of tile computed by thread block.
    // LU = left upper.
    uint const tileLUCornerX {blockIdx.x * TX};
    uint const verticalDisplacementForThread {threadIdx.x};
    uint const rowAStart {tileLUCornerX + verticalDisplacementForThread}; // same for C

    uint constexpr lengthOfRowLoadedByThread {L_KERNEL10 / BY_KERNEL10};
    uint const horizontalDisplacementForBlockPair {blockPair * L_KERNEL10};
    uint const horizontalDisplacementForThread {threadIdx.y * lengthOfRowLoadedByThread};
    uint colA {horizontalDisplacementForBlockPair + horizontalDisplacementForThread};
    uint colShared {horizontalDisplacementForThread};
    for (uint colCounter {0}; colCounter < lengthOfRowLoadedByThread; ++colCounter) {
        if (colA >= k) {
            break;
        }

        uint rowA {rowAStart};
        uint rowShared {threadIdx.x};
        for (uint rowCounter {0}; rowCounter < QX_KERNEL10; ++rowCounter) {
            if (rowA >= m) {
                break;
            }

            // A is column major.
            // The threadIdx.x varies with rowA, which guarantees coalescing
            // of the memory load from device.
            //
            // For shared memory, the 2D array is row major.
            // The best case would then to vary colShared first, and then rowShared.
            // This would avoid shared memory bank conflicts.
            // But that is not the case here, we are varying the row first (it is threadIdx.x + stride).
            // Therefore we may have bank conflicts, which can be solved by taking sharedABlockCols
            // to be relatively prime to warpSize, that is, gcd(sharedABlockCols, warpSize) = 1.
            sharedABlock[rowShared][colShared] = A[lexicographicIndex(m, rowA, colA)];

            rowA += rowStride;
            rowShared += rowStride;
        }
        ++colA;
        ++colShared;
    }
}

__device__ __forceinline__ void loadBBlockToSharedMemory(
    uint const n,
    uint const k,
    float const * const B,
    float sharedBBlock [sharedBBlockRows][sharedBBlockCols],
    uint const blockPair
) {
    // Repeated from computeOutputC.
    // First column of tile computed by thread block.
    // LU = left upper.
    uint const tileLUCornerY {blockIdx.y * TY};

    uint const horizontalDisplacementForThread {threadIdx.y * QY_KERNEL10};
    uint const colBStart {tileLUCornerY + horizontalDisplacementForThread};

    uint const numRowsLoadedByThread {L_KERNEL10/BX_KERNEL10};
    uint const verticalDisplacementForBlockPair {blockPair * L_KERNEL10};
    uint const verticalDisplacementForThread {threadIdx.x};
    uint const rowBStart {verticalDisplacementForBlockPair + verticalDisplacementForThread};

    uint colB {colBStart};
    uint colShared {horizontalDisplacementForThread};
    for (uint colCounter {0}; colCounter < QY_KERNEL10; ++colCounter) {
        if (colB >= n) {
            break;
        }

        uint rowB {rowBStart};
        uint rowShared {verticalDisplacementForThread};
        for (uint rowCounter {0}; rowCounter < numRowsLoadedByThread; ++rowCounter) {
            if (rowB >= k) {
                break;
            }

            sharedBBlock[rowShared][colShared] = B[lexicographicIndex(k, rowB, colB)];
            rowB += rowStride;
            rowShared += rowStride;
        }
        ++colB;
        ++colShared;
    }
}

__device__ __forceinline__ void loadFromGlobalToSharedMemory(
    uint const m,
    uint const n,
    uint const k,
    float const * const A,
    float const * const B,
    float sharedABlock [sharedABlockRows][sharedABlockCols],
    float sharedBBlock [sharedBBlockRows][sharedBBlockCols],
    uint const blockPair
) {
    loadABlockToSharedMemory(m, k, A, sharedABlock, blockPair);
    loadBBlockToSharedMemory(n, k, B, sharedBBlock, blockPair);
}

__device__ __forceinline__ void loadRowFromSharedABlock(
    float const sharedABlock [sharedABlockRows][sharedABlockCols],
    float sharedABlockRow[L_KERNEL10],
    uint const rowABSubmatrix,
    uint const vectorSize
) {
    uint col {0};
    for (; col < vectorSize; ++col) {
        sharedABlockRow[col] = sharedABlock[threadIdx.x + rowABSubmatrix * rowStride][col];
    }
    // Invalid entries receive 0, so we can still use the whole vector in scalar product
    for (; col < L_KERNEL10; ++col) {
        sharedABlockRow[col] = 0;
    }
}

__device__ __forceinline__ void loadColumnFromSharedBBlock(
    float const sharedBBlock [sharedBBlockRows][sharedBBlockCols],
    float sharedBBlockCol[L_KERNEL10],
    uint const colABSubmatrix,
    uint const vectorSize
) {
    uint row {0};
    for (; row < vectorSize; ++row) {
        sharedBBlockCol[row] = sharedBBlock[row][threadIdx.y * QY_KERNEL10 + colABSubmatrix];
    }
    // Invalid entries receive 0, so we can still use the whole vector in scalar product
    for (; row < L_KERNEL10; ++row) {
        sharedBBlockCol[row] = 0;
    }
}

__device__ __forceinline__ float scalarProduct(
    float const v1[L_KERNEL10],
    float const v2[L_KERNEL10]
) {
    float result {0};
    #pragma unroll
    for (uint i {0}; i < L_KERNEL10; ++i) {
        result += v1[i] * v2[i];
    }
    return result;
}

__device__ __forceinline__ void computePartialTermOfABSubmatrix(
    float sharedABlock [sharedABlockRows][sharedABlockCols],
    float sharedBBlock [sharedBBlockRows][sharedBBlockCols],
    float ABSubmatrix[QX_KERNEL10][QY_KERNEL10],
    uint const vectorSize
) {
    float sharedABlockRow[L_KERNEL10];
    float sharedBBlockCol[L_KERNEL10];
    #pragma unroll
    for (uint rowABSubmatrix {0}; rowABSubmatrix < QX_KERNEL10; ++rowABSubmatrix) {
        loadRowFromSharedABlock(sharedABlock, sharedABlockRow, rowABSubmatrix, vectorSize);
        #pragma unroll
        for (uint colABSubmatrix {0}; colABSubmatrix < QY_KERNEL10; ++colABSubmatrix) {
            loadColumnFromSharedBBlock(sharedBBlock, sharedBBlockCol, colABSubmatrix, vectorSize);
            float const sp {scalarProduct(sharedABlockRow, sharedBBlockCol)};
            ABSubmatrix[rowABSubmatrix][colABSubmatrix] += sp;
        }
    }
}

__device__ __forceinline__ void computeABSubmatrix(
    uint const m,
    uint const n,
    uint const k,
    float const * const A,
    float const * const B,
    float ABSubmatrix[QX_KERNEL10][QY_KERNEL10]
) {
    initABSubmatrix(ABSubmatrix);

    // Compute the ABSubmatrix is separated into two main stages:
    // 1. Loading blocks of A and B from global memory and storing them to shared memory.
    // 2. Reading the data in shared memory to compute a partial term of ABSubmatrix.
    //
    // For big matrices, we can't load all data to shared memory at once, so both stages
    // are inserted in a loop.

    __shared__ float sharedABlock [sharedABlockRows][sharedABlockCols];
    __shared__ float sharedBBlock [sharedBBlockRows][sharedBBlockCols];

    uint const numBlockPairs {cuda::ceil_div(k, L_KERNEL10)};
    uint vectorSize {L_KERNEL10};
    uint const trimmedVectorSize {k % L_KERNEL10};
    bool const trimVector {trimmedVectorSize > 0};
    uint const lastBlockPair {numBlockPairs - 1};

    for (uint blockPair {0}; blockPair < numBlockPairs; ++blockPair) {
        loadFromGlobalToSharedMemory(m, n, k, A, B, sharedABlock, sharedBBlock, blockPair);
        __syncthreads();
        if (blockPair == lastBlockPair && trimVector) {
            vectorSize = trimmedVectorSize;
        }

        computePartialTermOfABSubmatrix(sharedABlock, sharedBBlock, ABSubmatrix, vectorSize);
        __syncthreads();
    }
}

__device__ __forceinline__ void computeOutputC(
    uint const m,
    uint const n,
    float const alpha,
    float const ABSubmatrix[QX_KERNEL10][QY_KERNEL10],
    float const beta,
    float * const C
) {
    // First row of tile computed by thread block.
    // LU = left upper.
    uint const tileLUCornerX {blockIdx.x * TX};
    // First column of tile computed by thread block.
    uint const tileLUCornerY {blockIdx.y * TY};

    uint const verticalDisplacementForThread {threadIdx.x};
    uint const iStart {tileLUCornerX + verticalDisplacementForThread};
    uint const horizontalDisplacementForThread {threadIdx.y * QY_KERNEL10};
    uint const jStart {tileLUCornerY + horizontalDisplacementForThread};

    // C is column major, so first loop over i, then j.
    uint j {jStart};
    for (uint colABSubmatrix {0}; colABSubmatrix < QY_KERNEL10; ++colABSubmatrix) {
        if (j >= n) {
            break;
        }

        uint i {iStart};
        for (uint rowABSubmatrix {0}; rowABSubmatrix < QX_KERNEL10; ++rowABSubmatrix) {
            if (i >= m) {
                break;
            }

            uint const i_j {lexicographicIndex(m, i, j)};
            C[i_j] = alpha * ABSubmatrix[rowABSubmatrix][colABSubmatrix] + beta * C[i_j];
            i += rowStride;
        }
        ++j;
    }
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

    // Submatrix of AB to be computed by this thread.
    float ABSubmatrix[QX_KERNEL10][QY_KERNEL10];

    computeABSubmatrix(m, n, k, A, B, ABSubmatrix);

    computeOutputC(m, n, alpha, ABSubmatrix, beta, C);
}

dim3 gridDimKernel10(uint const m, uint const n) {
    return dim3(cuda::ceil_div(m, TX), cuda::ceil_div(n, TY), 1);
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