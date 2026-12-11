#include "../include/launchSGEMMKernel.cuh"

#include "../include/kernels/kernel1.cuh"
#include "../include/kernels/kernel2.cuh"
#include "../include/kernels/kernel3.cuh"
#include "../include/kernels/kernel4.cuh"
#include "../include/kernels/kernel5.cuh"
#include "../include/kernels/kernel6.cuh"
#include "../include/kernels/kernel7.cuh"
#include "../include/kernels/kernel8.cuh"
#include "../include/kernels/kernel9.cuh"
#include "../include/kernels/kernel10.cuh"

#include <iostream>

void launchSGEMMKernel(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const d_A, // device array A
    float const * const d_B, // device array B
    float const beta,
    float const * const d_C_initial, // device array to initialize d_C
    float * const d_C, // device array C 
    float * const h_C, // host array to store d_C
#if COMPARE_OUTPUT_TO_CUBLAS == true
    float const * const h_C_reference,
#endif
    uint const kernelNumber
) {
    std::cout << "\nkernel" << kernelNumber << std::endl;

    cudaError_t cuda_error;

    #if COMPARE_OUTPUT_TO_CUBLAS == true
    float constexpr tolerance {1e-2};
    #endif

    // d_C is initialized by copying d_C_initial
    size_t const size_C {m * n * sizeof(float)};
    cudaMemcpy(d_C, d_C_initial, size_C, cudaMemcpyDeviceToDevice);

    // Warm up before measuring time
    switch(kernelNumber) {
        case 1:
            launchKernel1(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 2:
            launchKernel2(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 3:
            launchKernel3(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 4:
            launchKernel4(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 5:
            launchKernel5(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 6:
            launchKernel6(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 7:
            launchKernel7(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 8:
            launchKernel8(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 9:
            launchKernel9(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 10:
            launchKernel10(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        default:
            throw std::runtime_error("Unknown kernel");
    }
    cudaError_t lastError {cudaGetLastError()};
    if (lastError != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(lastError));
    }

    // Copy the result form device to host
    cuda_error = cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost);
    if (cuda_error != cudaSuccess) {
        std::cerr << "Failed to copy C from device to host" << std::endl;
        throw std::runtime_error(cudaGetErrorString(cuda_error));
    }

#if PRINT_RESULTS == true
    std::cout << "Last result" << std::endl;
    printHostMatrix(m, n, h_C);
#endif

    // compare with reference result from cublas
#if COMPARE_OUTPUT_TO_CUBLAS == true
    bool correct {true};
    for (size_t i {0}; i < m * n; ++i) {
        float const err {abs(h_C[i] - h_C_reference[i])};
        if (err > tolerance) {
            size_t const row {i % m};
            size_t const col {i / m};
            std::cerr << "kernel" << kernelNumber << " doesn't match reference. (i, j) = (" << row << ", " << col  << "). Error = " << err << std::endl;
            correct = false;
            break;
        }
    }
    std::cout << std::boolalpha;
    std::cout << "Correct? " << correct << std::endl;
#endif
}