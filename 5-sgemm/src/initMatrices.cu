#include "../include/initMatrices.cuh"

#include <iostream>
#include <curand.h> // random numbers on the GPU with CUDA

void initMatrixAsZero(thrust::device_vector<float> & d_M) {
    thrust::fill(d_M.begin(), d_M.end(), 0.0);
}

void initMatrixAsConstant(thrust::device_vector<float> & d_M) {
    float constexpr c {1.0};
    thrust::fill(d_M.begin(), d_M.end(), c);
}

void initMatricesRandomly(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::device_vector<float> & d_C_initial
 ) {
    // Initialize the matrix randomly on the GPU
    curandGenerator_t curandGenerator;
    curandStatus_t curand_status; // use underscore, because curandStatus already exists and is an enum
    curand_status = curandCreateGenerator(&curandGenerator, CURAND_RNG_PSEUDO_DEFAULT);
    if (curand_status != CURAND_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to crate CUDA random number generator");
    }
    unsigned long long seed {0};
    curand_status = curandSetPseudoRandomGeneratorSeed(curandGenerator, seed);
    if (curand_status != CURAND_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to set CUDA random number generator seed");
    }

    curand_status = curandGenerateUniform(curandGenerator, thrust::raw_pointer_cast(d_A.data()), m * k);
    if (curand_status != CURAND_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to initialize d_A with random numbers using curand.");
    }
    curand_status = curandGenerateUniform(curandGenerator, thrust::raw_pointer_cast(d_B.data()), k * n);
    if (curand_status != CURAND_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to initialize d_A with random numbers using curand.");
    }
    curand_status = curandGenerateUniform(curandGenerator, thrust::raw_pointer_cast(d_C_initial.data()), m * n);
    if (curand_status != CURAND_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to initialize d_A with random numbers using curand.");
    }

    // Cleanup
    curandDestroyGenerator(curandGenerator);
}

void initMatricesAsIdentity(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::host_vector<float> & h_C,
    thrust::device_vector<float> & d_C_initial
) {
    thrust::host_vector<float> h_A(m * k);
    thrust::host_vector<float> h_B(k * n);

    uint index {0};
    for (uint j {0}; j < k; ++j) {
        for (uint i {0}; i < m; ++i) {
            if (i == j) {
                h_A[index] = 1;
            } else {
                h_A[index] = 0;
            }
            ++index;
        }
    }

    index = 0;
    for (uint j {0}; j < n; ++j) {
        for (uint i {0}; i < k; ++i) {
            if (i == j) {
                h_B[index] = 1;
            } else {
                h_B[index] = 0;
            }
            ++index;
        }
    }

    index = 0;
    for (uint j {0}; j < n; ++j) {
        for (uint i {0}; i < m; ++i) {
            if (i == j) {
                h_C[index] = 1;
            } else {
                h_C[index] = 0;
            }
            ++index;
        }
    }

    d_A = h_A;
    d_B = h_B;
    d_C_initial = h_C;
}

void initMatricesAsIncreasingDiagonal(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::host_vector<float> & h_C,
    thrust::device_vector<float> & d_C_initial
) {
    thrust::host_vector<float> h_A(m * k);
    thrust::host_vector<float> h_B(k * n);

    uint index {0};
    uint diagonalValue {1};
    for (uint j {0}; j < k; ++j) {
        for (uint i {0}; i < m; ++i) {
            if (i == j) {
                h_A[index] = diagonalValue;
                ++diagonalValue;
            } else {
                h_A[index] = 0;
            }
            ++index;
        }
    }

    index = 0;
    diagonalValue = 1;
    for (uint j {0}; j < n; ++j) {
        for (uint i {0}; i < k; ++i) {
            if (i == j) {
                h_B[index] = diagonalValue;
                ++diagonalValue;
            } else {
                h_B[index] = 0;
            }
            ++index;
        }
    }

    index = 0;
    diagonalValue = 1;
    for (uint j {0}; j < n; ++j) {
        for (uint i {0}; i < m; ++i) {
            if (i == j) {
                h_C[index] = diagonalValue;
                ++diagonalValue;
            } else {
                h_C[index] = 0;
            }
            ++index;
        }
    }

    d_A = h_A;
    d_B = h_B;
    d_C_initial = h_C;
}

void initMatricesAsLexicographicSequence(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::host_vector<float> & h_C,
    thrust::device_vector<float> & d_C_initial
) {
    thrust::host_vector<float> h_A(m * k);
    thrust::host_vector<float> h_B(k * n);

    // Matrices are column major, so A is initialized as
    // 1            height + 1      ...
    // 2            height + 2      ...
    // 3            height + 3      ...
    // ...          ...             ...
    // height       2 * height      ...

    float value {1};
    for (uint index {0}; index < m * k; ++index) {
        h_A[index] = value;
        ++value;
    }

    // For the next matrices I will keeping adding to value, so no value is repeated.
    for (uint index {0}; index < k * n; ++index) {
        h_B[index] = value;
        ++value;
    }

    for (uint index {0}; index < m * n; ++index) {
        h_C[index] = value;
        ++value;
    }

    d_A = h_A;
    d_B = h_B;
    d_C_initial = h_C;
}

void initMatrices(
    uint const m,
    uint const n,
    uint const k,
    thrust::device_vector<float> & d_A,
    thrust::device_vector<float> & d_B,
    thrust::host_vector<float> & h_C,
    thrust::device_vector<float> & d_C_initial,
    initMatrixModes const mode
) {
    switch(mode) {
        case initMatrixModes::zero:
            initMatrixAsZero(d_A);
            initMatrixAsZero(d_B);
            initMatrixAsZero(d_C_initial);
            break;
        case initMatrixModes::constant:
            initMatrixAsConstant(d_A);
            initMatrixAsConstant(d_B);
            initMatrixAsConstant(d_C_initial);
            break;
        case initMatrixModes::random:
            initMatricesRandomly(m, n, k, d_A, d_B, d_C_initial);
            break;
        case initMatrixModes::identity:
            initMatricesAsIdentity(m, n, k, d_A, d_B, h_C, d_C_initial);
            break;
        case initMatrixModes::increasingDiagonal:
            initMatricesAsIncreasingDiagonal(m, n, k, d_A, d_B, h_C, d_C_initial);
            break;
        case initMatrixModes::lexicographicSequence:
            initMatricesAsLexicographicSequence(m, n, k, d_A, d_B, h_C, d_C_initial);
            break;
        default:
            throw std::runtime_error("Init matrix mode not implemented in initMatrices.");
    }
}