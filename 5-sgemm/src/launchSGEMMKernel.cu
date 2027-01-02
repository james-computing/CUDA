#include "../include/launchSGEMMKernel.cuh"

#include "../include/kernels/launcher1.cuh"
#include "../include/kernels/launcher2.cuh"
#include "../include/kernels/launcher3.cuh"
#include "../include/kernels/launcher4.cuh"
#include "../include/kernels/launcher5.cuh"
#include "../include/kernels/launcher6.cuh"
#include "../include/kernels/launcher7.cuh"
#include "../include/kernels/launcher8.cuh"
#include "../include/kernels/launcher9.cuh"
#include "../include/kernels/launcher10.cuh"
#include "../include/kernels/launcher11.cuh"

#include <iostream>
#include "../include/print.cuh"

void launchSGEMMKernel(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> const & d_C_initial, // device vector to initialize d_C
    thrust::device_vector<float> & d_C, // device vector C 
    thrust::host_vector<float> & h_C, // host vector to store copy of d_C
#if COMPARE_OUTPUT_TO_CUBLAS == true
    thrust::host_vector<float> const & h_C_reference,
#endif
    uint const kernelNumber
) {
    std::cout << "\nkernel" << kernelNumber << std::endl;

    #if COMPARE_OUTPUT_TO_CUBLAS == true
    float constexpr tolerance {1e-2};
    #endif

    // d_C is initialized by copying d_C_initial
    d_C = d_C_initial;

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
        case 11:
            launchKernel11(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        default:
            throw std::runtime_error("Unknown kernel");
    }

    // Copy the result from device to host
    h_C = d_C;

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