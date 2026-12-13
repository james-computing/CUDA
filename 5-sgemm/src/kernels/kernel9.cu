#include "../../include/kernels/kernel9.cuh"
#include "../../include/lexicographicIndex.cuh"
#include <cuda/cmath>

// Each kernel computer alpha*A*B + beta*C

// A mxk
// B kxn
// C mxn

// kernel7 was made in preparation for using float4. That's why I already transposed the block of A
// when loading it to shared memory.
// kernel9 will now use the float4.
// There is a problem in using float4 that all matrices are column major, but we need the row of A.
// For this kernel, I'll only work with float4 in the sharedArray, and assume that L is a multiple of 4.

__device__ void kernel9StaticAsserts() {
    // Each thread will compute a block of C of size TX_KERNEL9 x TY_KERNEL9.
    // I'll work with multiples of 4, because of float4.
    static_assert(TX_KERNEL9 > 0);
    //static_assert(TX_KERNEL9 % 4 == 0);

    // I want to pick a square block (TY_KERNEL9 = TX_KERNEL9) or a column (TY_KERNEL9 = 1).
    // A column may be better for cache locality.
    // I at least expect TY_KERNEL9 to divide TX_KERNEL9.
    // I see no good reason to take TY_KERNEL9 > TX_KERNEL9, because it may be worse for cache locality.
    static_assert(TY_KERNEL9 > 0);
    //static_assert(TX_KERNEL8 % 4 == 0);
    //static_assert(TX_KERNEL9 % TY_KERNEL9 == 0); // TY_KERNEL9 | TX_KERNEL9

    // Width of the block of A to be loaded in shared memory, in multiples of TX_KERNEL9.
    // That is, the actual width is L_KERNEL9 * TX_KERNEL9.
    // It is also the height for the block of B to be loaded in shared memory.
    static_assert(L_KERNEL9 > 0);
    // I want L_KERNEL9 to be a multiple of BX_KERNEL9 and BY_KERNEL9,
    // so we can divide nicely the data that will be loaded in shared memory.
    // Since I'm working with float4 now, it is convenient to require that 4 * BX and 4 * BY divide L.
    static_assert(L_KERNEL9 % (4 * BX_KERNEL9) == 0); // 4 * BX_KERNEL9 | L_KERNEL9
    static_assert(L_KERNEL9 % (4 * BY_KERNEL9) == 0); // 4 * BY_KERNEL9 | L_KERNEL9
}

__global__ void kernel9(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const A,
    float const * const B,
    float const beta,
    float * const C
) {
    kernel9StaticAsserts();

    // Data for shared shared array allocation
    uint constexpr sizeBlockOfA         {BX_KERNEL9 * TX_KERNEL9 * L_KERNEL9}; // number of floats in the block
    uint constexpr sizeBlockOfB         {BY_KERNEL9 * TY_KERNEL9 * L_KERNEL9};
    uint constexpr blockPairSize        {sizeBlockOfA + sizeBlockOfB}; // total number of floats to load in shared memory
    uint constexpr sizeBlockOfAFloat4   {sizeBlockOfA/4};

    // Divide the matrix C into blocks of size TX_KERNEL9 x TY_KERNEL9.
    // (I,J) is the row and column of one of these blocks, seeing C as a block matrix.
    // This thread will compute this block of C.
    uint const I {BX_KERNEL9 * blockIdx.x + threadIdx.x};
    uint const J {BY_KERNEL9 * blockIdx.y + threadIdx.y};

    // M is the height of C as a block matrix. Each block is TX_KERNEL9 x TY_KERNEL9 (except maybe the last blocks).
    //uint const M {CEIL_DIV(m, TX_KERNEL9)};
    // N is the width of C as a block matrix.
    //uint const N {CEIL_DIV(n, TY_KERNEL9)};

    // The shared array will store a block pair (a block of A and a block of B).
    uint constexpr sharedArraySize {blockPairSize/4}; // notice that L is multiple of 4, so this division is exact, with no rest
    // Caution to not exceed shared memory capacity
    uint constexpr maxFloatsInSharedMemory  {8192}; // 8192 = 2 * 64 * 64
    static_assert(maxFloatsInSharedMemory % 4 == 0);
    uint constexpr maxFloat4sInSharedMemory  {maxFloatsInSharedMemory/4};
    static_assert(sharedArraySize < maxFloat4sInSharedMemory);
    __shared__ float4 sharedArray[sharedArraySize];

    // All threads will participate in loading data to shared memory,
    // but some of them may not compute entries of C.
    // For this reason, I can't immediately require that I < M and J < N.
    // This will only be required for the steps that compute an entry of C,
    // but not for loading data into shared memory.
    // Since I'll also check for individual entries with indices (i,j),
    // checking for I and J is redundant.

    // The thread will compute the multiplication of a block of A and a block of B,
    // resulting in a TX_KERNEL9 x TY_KERNEL9 block.
    float AB_block[TX_KERNEL9][TY_KERNEL9];

    // Initialize it with zeros
    for (uint dj {0}; dj < TY_KERNEL9; ++dj) {
        for (uint di {0}; di < TX_KERNEL9; ++di) {
            AB_block[di][dj] = 0;
        }
    }
    
    // To compute AB_block we'll repeatedly load a block pairs, a block of A and a block of B,
    // store it in shared memory, and then compute the multiplication of the blocks.
    // The result of each multiplication will be added to AB_block.
    // We need multiple blocks pairs, because shared memory may not have enough space.
    // numBlockPairs is the number of blocks pairs we need to load in total.
    // The blocks move in the k dimension of the each matrix, A and B.
    // Since the length of the loaded block in the k dimension is L_KERNEL9,
    // the number of block pairs is:
    uint const numBlockPairs {cuda::ceil_div(k, L_KERNEL9)};
    uint vectorFloat4Size {L_KERNEL9 / 4}; // L_KERNEL9 / 4 or k % (L_KERNEL9 / 4);
    uint const trimmedVectorFloat4Size {k % (L_KERNEL9 / 4)};
    bool const trimVectorFloat4 {trimmedVectorFloat4Size != 0};
    uint const lastBlockPair {numBlockPairs - 1};

    // For each block pair, load them to shared memory and then compute their product.
    for (uint blockPair {0}; blockPair < numBlockPairs; ++blockPair) {
        // Load a block of A and a block of B cooperatively into shared memory
        
        // A, B and C are column major matrices.
        // For good cache locality, we should load the matrices by columns.
        // Since we need rows of A and columns of B, there is a difference in their loading patterns.

        // Each thread loads a TX_KERNEL9 x L_KERNEL9/BY_KERNEL9 block of A
        uint const iStartA {I * TX_KERNEL9};
        uint const jStartA {blockPair * L_KERNEL9 + threadIdx.y * (L_KERNEL9/BY_KERNEL9)};

        uint jLoadAx {jStartA};
        uint jLoadRelativeFloat4A {threadIdx.y * (L_KERNEL9/(4 * BY_KERNEL9))}; // index relative to the block of A loaded by the thread block
        uint iLoadA {iStartA};
        uint iLoadRelativeA {threadIdx.x * TX_KERNEL9}; // index relative to the block of A loaded by the thread block
        for (uint dj4 {0}; dj4 < L_KERNEL9/(4 * BY_KERNEL9); ++dj4) {
            if (jLoadAx >= k) {
                break;
            }

            for (uint di {0}; di < TX_KERNEL9; ++di) {
                if (iLoadA >= m) {
                    break;
                }

                float4 f4 {0};

                f4.x = (jLoadAx < k) ? A[lexicographicIndex(m, iLoadA, jLoadAx)] : 0;
                f4.y = (jLoadAx < k) ? A[lexicographicIndex(m, iLoadA, jLoadAx + 1)] : 0;
                f4.z = (jLoadAx < k) ? A[lexicographicIndex(m, iLoadA, jLoadAx + 2)] : 0;
                f4.w = (jLoadAx < k) ? A[lexicographicIndex(m, iLoadA, jLoadAx + 3)] : 0;

                uint const indexStoreA = lexicographicIndex(L_KERNEL9/4, jLoadRelativeFloat4A, iLoadRelativeA);
                sharedArray[indexStoreA] = f4;
                
                ++iLoadA;
                ++iLoadRelativeA;
            }
            ++jLoadRelativeFloat4A;
            jLoadAx += 4;
        }
        

        // Each thread loads a L_KERNEL9/BX_KERNEL9 x TY_KERNEL9 block of B

        uint const iStartB {blockPair * L_KERNEL9 + threadIdx.x * (L_KERNEL9/BX_KERNEL9)};
        uint const jStartB {J * TY_KERNEL9};
        
        uint jLoadB {jStartB};
        uint jLoadRelativeB {threadIdx.y * TY_KERNEL9};
        for (uint dj {0}; dj < TY_KERNEL9; ++dj) {
            if (jLoadB >= n) {
                break;
            }
            uint iLoadB {iStartB};
            uint iLoadRelativeFloat4B {threadIdx.x * (L_KERNEL9/(4 * BX_KERNEL9))};
            for (uint di4 {0}; di4 < L_KERNEL9/(4 * BX_KERNEL9); ++di4) {
                if (iLoadB >= k) {
                    break;
                }

                float4 f {0};
                f.x = (iLoadB < k) ? B[lexicographicIndex(k, iLoadB, jLoadB)] : 0;
                ++iLoadB;
                f.y = (iLoadB < k) ? B[lexicographicIndex(k, iLoadB, jLoadB)] : 0;
                ++iLoadB;
                f.z = (iLoadB < k) ? B[lexicographicIndex(k, iLoadB, jLoadB)] : 0;
                ++iLoadB;
                f.w = (iLoadB < k) ? B[lexicographicIndex(k, iLoadB, jLoadB)] : 0;
                ++iLoadB;

                uint const indexStoreB {sizeBlockOfAFloat4 + lexicographicIndex(L_KERNEL9/4, iLoadRelativeFloat4B, jLoadRelativeB)};
                sharedArray[indexStoreB] = f;
                ++iLoadRelativeFloat4B;
            }
            ++jLoadB;
            ++jLoadRelativeB;
        }

        __syncthreads();
        
        // Multiply the block of A with the block of B
        // Do it by columns, since C is column major.
        if (blockPair == lastBlockPair && trimVectorFloat4) {
            vectorFloat4Size = trimmedVectorFloat4Size;
        }

        for (uint dj {0}; dj < TY_KERNEL9; ++dj) {
            uint const j {J * TY_KERNEL9 + dj};
            if (j >= n) {
                break;
            }
            for (uint di {0}; di < TX_KERNEL9; ++di) {
                uint const i {I * TX_KERNEL9 + di};
                if (i >= m) {
                    break;
                }
                for (uint p {0}; p < vectorFloat4Size; ++p) {
                    uint const indexLoadA {lexicographicIndex(L_KERNEL9/4, p, threadIdx.x * TX_KERNEL9 + di)};
                    uint const indexLoadB {sizeBlockOfAFloat4 + lexicographicIndex(L_KERNEL9/4, p, threadIdx.y * TY_KERNEL9 + dj)};
                    float4 const a4 {sharedArray[indexLoadA]};
                    float4 const b4 {sharedArray[indexLoadB]};
                    AB_block[di][dj] += a4.x * b4.x + a4.y * b4.y + a4.z * b4.z + a4.w * b4.w;
                }
            }
        }

        __syncthreads();
    }
    
    // Compute the block of C
    for (uint dj {0}; dj < TY_KERNEL9; ++dj) {
        uint const j {J * TY_KERNEL9 + dj};
        if (j >= n) {
            break;
        }
        for (uint di {0}; di < TX_KERNEL9; ++di) {
            uint const i {I * TX_KERNEL9 + di};
            if (i >= m) {
                break;
            }
            uint const ij {lexicographicIndex(m, i, j)};
            C[ij] = alpha * AB_block[di][dj] + beta * C[ij];
        }
    }
}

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