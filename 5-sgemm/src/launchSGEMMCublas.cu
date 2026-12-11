#include "../include/launchSGEMMCublas.cuh"

#include <cublas_v2.h> // basic linear algebra optimized for CUDA
#include <iostream>

void launchSGEMMCublas(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const * const d_A, // device array A
    float const * const d_B, // device array B
    float const beta,
    float const * const d_C_initial, // device array to initialize d_C
    float * const d_C, // device array C
    float * const h_C // host array to store d_C
) {
    std::cout << "\ncublas" << std::endl;
    cudaError_t cuda_error;

    // d_C is initialized by copying d_C_initial
    size_t const size_C {m * n * sizeof(float)};
    cudaMemcpy(d_C, d_C_initial, size_C, cudaMemcpyDeviceToDevice);
    
    cublasHandle_t cublasHandle;
    cublasStatus_t cublasStatus;
    cublasStatus = cublasCreate(&cublasHandle);
    if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to create cublas handle");
    }

    // Use cublas one time for a warm up
    cublasStatus = cublasSgemm(
        cublasHandle,
        CUBLAS_OP_N, CUBLAS_OP_N, // no transposition of matrices
        m, n, k,
        &alpha,
        d_A, m, // ld = leading dimension = number of rows of the whole matrix, if passing a submatrix
        d_B, k,
        &beta,
        d_C,
        m
    );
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

    // Cleanup
    cublasStatus = cublasDestroy(cublasHandle);
    if (cublasStatus != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("Failed to destroy cublas handle");
    }
}