#include "../../include/kernels/kernel11.cuh"
#include "../../include/lexicographicIndex.cuh"
#include <cuda/cmath>
#include <cuda/std/bit> // to guarantee that warp size is a power of 2

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

// The threads won't compute continuous tiles of C by themselves.
// Thread 0 will compute the entry row, then thread 1 the next, and so on,
// until we go back to thread 0. Doing so guaratees coalescing of global memory operations.
// This requires that threads are strided in rows.
uint constexpr rowStride {BX_KERNEL11};

__device__ bool constexpr isEven(uint const n) {
    return (n%2 == 0);
}

__device__ bool constexpr isOdd(uint const n) {
    return !isEven(n);
}

__device__ uint constexpr makeOdd(uint const n) {
    if (isEven(n)) {
        return n + 1;
    } else {
        return n;
    }
}

uint constexpr sharedABlockRows {TX_KERNEL11};
uint constexpr sharedABlockCols {makeOdd(L_KERNEL11)};
uint constexpr sharedBBlockRows {L_KERNEL11};
uint constexpr sharedBBlockCols {makeOdd(TY_KERNEL11)};

__device__ __forceinline__ void kernel11StaticAsserts() {
    uint constexpr warpSize {32};
    static_assert(cuda::std::has_single_bit(warpSize)); // warpSize is power of 2
    // warpSize | BX, so a warp loads warpSize consecutive floats of a column (from global memory),
    // which is good for coalescing.
    static_assert(BX_KERNEL11 % warpSize == 0);

    // Better for loading A to shared memory.
    static_assert(L_KERNEL11 % BY_KERNEL11 == 0);

    // Better for loading B to shared memory.
    // It also implies that warpSize | L, which is good for coalescing.
    static_assert(L_KERNEL11 % BX_KERNEL11 == 0);

    // For convenience
    static_assert(L_KERNEL11 % PIECE_SIZE_KERNEL11 == 0);

    // Sanity check.
    // Will allow the number of colums to be higher, so we can avoid shared memory bank conflicts.
    static_assert(sharedABlockCols >= L_KERNEL11);
    static_assert(sharedBBlockCols >= TY_KERNEL11);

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

__device__ __forceinline__ void initABSubmatrix(float ABSubmatrix[QX_KERNEL11][QY_KERNEL11]) {
    // The array is row major, so j should vary first.
    for (uint i {0}; i < QX_KERNEL11; ++i) {
        for (uint j {0}; j < QY_KERNEL11; ++j) {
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
    uint const tileLUCornerX {blockIdx.x * TX_KERNEL11};
    uint const verticalDisplacementForThread {threadIdx.x};
    uint const rowAStart {tileLUCornerX + verticalDisplacementForThread}; // same for C

    uint constexpr lengthOfRowLoadedByThread {L_KERNEL11 / BY_KERNEL11};
    uint const horizontalDisplacementForBlockPair {blockPair * L_KERNEL11};
    uint const horizontalDisplacementForThread {threadIdx.y * lengthOfRowLoadedByThread};
    uint colA {horizontalDisplacementForBlockPair + horizontalDisplacementForThread};
    uint colShared {horizontalDisplacementForThread};
    for (uint colCounter {0}; colCounter < lengthOfRowLoadedByThread; ++colCounter) {
        if (colA >= k) {
            break;
        }

        uint rowA {rowAStart};
        uint rowShared {threadIdx.x};
        for (uint rowCounter {0}; rowCounter < QX_KERNEL11; ++rowCounter) {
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
    uint const tileLUCornerY {blockIdx.y * TY_KERNEL11};

    uint const horizontalDisplacementForThread {threadIdx.y * QY_KERNEL11};
    uint const colBStart {tileLUCornerY + horizontalDisplacementForThread};

    uint const numRowsLoadedByThread {L_KERNEL11/BX_KERNEL11};
    uint const verticalDisplacementForBlockPair {blockPair * L_KERNEL11};
    uint const verticalDisplacementForThread {threadIdx.x};
    uint const rowBStart {verticalDisplacementForBlockPair + verticalDisplacementForThread};

    uint colB {colBStart};
    uint colShared {horizontalDisplacementForThread};
    for (uint colCounter {0}; colCounter < QY_KERNEL11; ++colCounter) {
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

__device__ __forceinline__ void loadRowPieceFromSharedABlock(
    float const sharedABlock [sharedABlockRows][sharedABlockCols],
    float sharedABlockRowPiece[PIECE_SIZE_KERNEL11],
    uint const rowABSubmatrix,
    uint const vectorSize,
    uint const piece
) {
    uint col {piece * PIECE_SIZE_KERNEL11};
#if UNROLL_PIECE_KERNEL11 == true
    #pragma unroll
#endif
    for (uint pieceIndex {0}; pieceIndex < PIECE_SIZE_KERNEL11; ++pieceIndex) {
        sharedABlockRowPiece[col] = (col < vectorSize) ? sharedABlock[threadIdx.x + rowABSubmatrix * rowStride][col] : 0;
        ++col;
    }
}

__device__ __forceinline__ void loadColumnPieceFromSharedBBlock(
    float const sharedBBlock [sharedBBlockRows][sharedBBlockCols],
    float sharedBBlockColPiece[PIECE_SIZE_KERNEL11],
    uint const colABSubmatrix,
    uint const vectorSize,
    uint const piece
) {
    uint row {piece * PIECE_SIZE_KERNEL11};
#if UNROLL_PIECE_KERNEL11 == true
    #pragma unroll
#endif
    for (uint pieceIndex {0}; pieceIndex < PIECE_SIZE_KERNEL11; ++pieceIndex) {
        sharedBBlockColPiece[pieceIndex] = (row < vectorSize) ? sharedBBlock[row][threadIdx.y * QY_KERNEL11 + colABSubmatrix] : 0;
        ++row;
    }
}

__device__ __forceinline__ float scalarProduct(
    float const v1[PIECE_SIZE_KERNEL11],
    float const v2[PIECE_SIZE_KERNEL11]
) {
    float result {0};
#if UNROLL_PIECE_KERNEL11 == true
    #pragma unroll
#endif
    for (uint i {0}; i < PIECE_SIZE_KERNEL11; ++i) {
        result += v1[i] * v2[i];
    }
    return result;
}

__device__ __forceinline__ void computePartialTermOfABSubmatrix(
    float sharedABlock [sharedABlockRows][sharedABlockCols],
    float sharedBBlock [sharedBBlockRows][sharedBBlockCols],
    float ABSubmatrix[QX_KERNEL11][QY_KERNEL11],
    uint const vectorSize
) {
    float sharedABlockRowPiece[PIECE_SIZE_KERNEL11];
    float sharedBBlockColPiece[PIECE_SIZE_KERNEL11];
    uint constexpr numPieces {L_KERNEL11 / PIECE_SIZE_KERNEL11}; // there is no remainder
    for (uint piece {0}; piece < numPieces; ++piece) {
#if UNROLL_ABSUBMATRIXROW_KERNEL11 == true
        #pragma unroll
#endif
        for (uint rowABSubmatrix {0}; rowABSubmatrix < QX_KERNEL11; ++rowABSubmatrix) {
            loadRowPieceFromSharedABlock(sharedABlock, sharedABlockRowPiece, rowABSubmatrix, vectorSize, piece);
#if UNROLL_ABSUBMATRIXCOL_KERNEL11 == true
            #pragma unroll
#endif
            for (uint colABSubmatrix {0}; colABSubmatrix < QY_KERNEL11; ++colABSubmatrix) {
                loadColumnPieceFromSharedBBlock(sharedBBlock, sharedBBlockColPiece, colABSubmatrix, vectorSize, piece);
                float const sp {scalarProduct(sharedABlockRowPiece, sharedBBlockColPiece)};
                ABSubmatrix[rowABSubmatrix][colABSubmatrix] += sp;
            }
        }
    }
}

__device__ __forceinline__ void computeABSubmatrix(
    uint const m,
    uint const n,
    uint const k,
    float const * const A,
    float const * const B,
    float ABSubmatrix[QX_KERNEL11][QY_KERNEL11]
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

    uint const numBlockPairs {cuda::ceil_div(k, L_KERNEL11)};
    uint vectorSize {L_KERNEL11};
    uint const trimmedVectorSize {k % L_KERNEL11};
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
    float const ABSubmatrix[QX_KERNEL11][QY_KERNEL11],
    float const beta,
    float * const C
) {
    // First row of tile computed by thread block.
    // LU = left upper.
    uint const tileLUCornerX {blockIdx.x * TX_KERNEL11};
    // First column of tile computed by thread block.
    uint const tileLUCornerY {blockIdx.y * TY_KERNEL11};

    uint const verticalDisplacementForThread {threadIdx.x};
    uint const iStart {tileLUCornerX + verticalDisplacementForThread};
    uint const horizontalDisplacementForThread {threadIdx.y * QY_KERNEL11};
    uint const jStart {tileLUCornerY + horizontalDisplacementForThread};

    // C is column major, so first loop over i, then j.
    uint j {jStart};
    for (uint colABSubmatrix {0}; colABSubmatrix < QY_KERNEL11; ++colABSubmatrix) {
        if (j >= n) {
            break;
        }

        uint i {iStart};
        for (uint rowABSubmatrix {0}; rowABSubmatrix < QX_KERNEL11; ++rowABSubmatrix) {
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

__global__ void kernel11(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
) {
    kernel11StaticAsserts();

    // Submatrix of AB to be computed by this thread.
    float ABSubmatrix[QX_KERNEL11][QY_KERNEL11];

    computeABSubmatrix(m, n, k, A, B, ABSubmatrix);

    computeOutputC(m, n, alpha, ABSubmatrix, beta, C);
}