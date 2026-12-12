#include "../include/launchSGEMMCublas.cuh"

#include <cublas_v2.h> // basic linear algebra optimized for CUDA
#include <iostream>
#include "../include/print.cuh"

void launchSGEMMCublas(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    float const beta,
    thrust::device_vector<float> const & d_C_initial, // device vector to initialize d_C
    thrust::device_vector<float> & d_C,
    thrust::host_vector<float> & h_C // host vector to store d_C copy
) {
    std::cout << "\ncublas" << std::endl;

    // d_C is initialized by copying d_C_initial
    d_C = d_C_initial;
    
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
        thrust::raw_pointer_cast(d_A.data()), m, // ld = leading dimension = number of rows of the whole matrix, if passing a submatrix
        thrust::raw_pointer_cast(d_B.data()), k,
        &beta,
        thrust::raw_pointer_cast(d_C.data()),
        m
    );
    cudaError_t lastError {cudaGetLastError()};
    if (lastError != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(lastError));
    }

    // Copy the result form device to host
    h_C = d_C;
        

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