#include "../include/sgemmKernel.cuh"

#include "../include/kernel1.cuh"
#include "../include/kernel2.cuh"
#include "../include/kernel3.cuh"
#include "../include/kernel4.cuh"
#include "../include/kernel5.cuh"
#include "../include/kernel6.cuh"
#include "../include/kernel7.cuh"
#include "../include/kernel8.cuh"
#include "../include/kernel9.cuh"
#include "../include/kernel10.cuh"

#include "../include/ceildiv.hpp"

#include <iostream>

// For debugging
#define COMPARE_OUTPUT_TO_CUBLAS true
#define PRINT_RESULTS false
#define PRINT_LAST_RESULT false

void sgemmKernel(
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
    float const * const h_C_reference,
    uint const kernelNumber
#if PROFILE_WITH_NSIGHT == false
    ,float const cublasElapsedTime
#endif
) {
    std::cout << "\nkernel" << kernelNumber << std::endl;

    cudaError_t cuda_error;

    #if COMPARE_OUTPUT_TO_CUBLAS == true
    float constexpr tolerance {1e-2};
    #endif

    dim3 gridDim;
    dim3 blockDim; // supports up to 1024 = 32 * 32 threads for my GPU

    switch(kernelNumber) {
        case 1:
            gridDim = gridDimKernel1(m, n);
            blockDim = blockDimKernel1();
            break;
        case 2:
            gridDim = gridDimKernel2(m, n);
            blockDim = blockDimKernel2();
            break;
        case 3:
            gridDim = gridDimKernel3(m, n);
            blockDim = blockDimKernel3();
            break;
        case 4:
            gridDim = gridDimKernel4(m, n);
            blockDim = blockDimKernel4();
            break;
        case 5:
            gridDim = gridDimKernel5(m, n);
            blockDim = blockDimKernel5();
            break;
        case 6:
            gridDim = gridDimKernel6(m, n);
            blockDim = blockDimKernel6();
            break;
        case 7:
            gridDim = gridDimKernel7(m, n);
            blockDim = blockDimKernel7();
            break;
        case 8:
            gridDim = gridDimKernel8(m, n);
            blockDim = blockDimKernel8();
            break;
        case 9:
            gridDim = gridDimKernel9(m, n);
            blockDim = blockDimKernel9();
            break;
        case 10:
            gridDim = gridDimKernel10(m, n);
            blockDim = blockDimKernel10();
            break;
        default:
            throw std::runtime_error("No definition of gridDim for kernel");
    }
            

    std::cout << "gridDim = (" << gridDim.x << ", " << gridDim.y << ", " << gridDim.z << ")\n";
    std::cout << "blockDim = (" << blockDim.x << ", " << blockDim.y << ", " << blockDim.z << ")\n";

    // d_C is initialized by copying d_C_initial
    size_t const size_C {m * n * sizeof(float)};
    cudaMemcpy(d_C, d_C_initial, size_C, cudaMemcpyDeviceToDevice);

    cudaEvent_t start;
    cudaEvent_t end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    // Warm up before measuring time
    switch(kernelNumber) {
        case 1:
            kernel1<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 2:
            kernel2<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 3:
            kernel3<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 4:
            kernel4<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 5:
            kernel5<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 6:
            kernel6<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 7:
            kernel7<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 8:
            kernel8<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 9:
            kernel9<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        case 10:
            kernel10<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
            break;
        default:
            throw std::runtime_error("Unknown kernel");
    }
    cudaError_t lastError {cudaGetLastError()};
    if (lastError != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(lastError));
    }
    cuda_error = cudaDeviceSynchronize(); // must synchronize before recording time
    if (cuda_error != cudaSuccess) {
        std::cout << cudaGetErrorString(cuda_error) << std::endl;
        throw std::runtime_error("Failed to synchronize device after warm up");
    }

#if PRINT_RESULTS == true
    // Copy the result form device to host
    cuda_error = cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost);
    if (cuda_error != cudaSuccess)
        throw std::runtime_error("Failed to copy C from device to host");
    
    std::cout << "First result" << std::endl;
    printResult(m, n, h_C);
#endif

    // After the warm up, measure time
#if PROFILE_WITH_NSIGHT == false
    float elapsedTimeSum {0};
    float elapsedTimeSquaredSum {0};
    for (uint i {0}; i < runs; ++i) {
        // Initialize d_C again, since sgemm modifies uses the input d_C as output also.
        cudaMemcpy(d_C, d_C_initial, size_C, cudaMemcpyDeviceToDevice);

        cudaEventRecord(start);

        switch(kernelNumber) {
            case 1:
                kernel1<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 2:
                kernel2<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 3:
                kernel3<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 4:
                kernel4<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 5:
                kernel5<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 6:
                kernel6<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 7:
                kernel7<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 8:
                kernel8<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 9:
                kernel9<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            case 10:
                kernel10<<<gridDim,blockDim>>>(m, n, k, alpha, d_A, d_B, beta, d_C);
                break;
            default:
                throw std::runtime_error("Unknown kernel");
        }

        lastError = cudaGetLastError();
        if (lastError != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(lastError));
        }
        cuda_error = cudaDeviceSynchronize(); // must synchronize before recording time
        if (cuda_error != cudaSuccess) {
            throw std::runtime_error("Failed to synchronize device");
        }
        cudaEventRecord(end);
        cudaEventSynchronize(end); // only need to synchronize the last event
        float elapsedTime; // in milliseconds
        cudaEventElapsedTime(&elapsedTime, start, end);
        elapsedTimeSum += elapsedTime;
        elapsedTimeSquaredSum += elapsedTime * elapsedTime;
    }

    float const elapsedTimeAverage {elapsedTimeSum/runs};
    float const elapsedTimeStardardDeviation {sqrt(elapsedTimeSquaredSum/runs - elapsedTimeAverage * elapsedTimeAverage)};
    std::cout << "Average elapsed time = " << elapsedTimeAverage << "ms" << std::endl;
    std::cout << "Standard deviation =   " << elapsedTimeStardardDeviation << "ms" << std::endl;
    std::cout << "Relative performance = " << 100 * cublasElapsedTime/elapsedTimeAverage << '%' << std::endl; // percentage of cublas performance
#endif

    // Copy the result form device to host
    cuda_error = cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost);
    if (cuda_error != cudaSuccess)
        throw std::runtime_error("Failed to copy C from device to host");

#if PRINT_RESULTS == true && PRINT_LAST_RESULT == true
    std::cout << "Last result" << std::endl;
    printResult(m, n, h_C);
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