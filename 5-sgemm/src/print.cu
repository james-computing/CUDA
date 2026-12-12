#include "../include/print.cuh"

#include <iostream>

void printHostMatrix(uint const rows, uint const cols, thrust::host_vector<float> const & h_M) {
    uint ij;
    for (uint i {0}; i < rows; ++i) {
        for (uint j {0}; j < cols; ++j) {
            ij = rows * j + i; // lexicographic index
            std::cout << h_M[ij] << ' ';
        }
        std::cout << std::endl;
    }
}

void printInput(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const beta,
    thrust::device_vector<float> const & d_A,
    thrust::device_vector<float> const & d_B,
    thrust::device_vector<float> const & d_C_initial
) {
    std::cout << "\nInputs:\n";
    
    // First copy arrays to host
    thrust::host_vector<float> h_A(m * k);
    thrust::host_vector<float> h_B(k * n);
    thrust::host_vector<float> h_C(m * n);
    h_A = d_A;
    h_B = d_B;
    h_C = d_C_initial;

    // Print the inputs
    std::cout << "alpha = " << alpha << '\n';
    std::cout << "beta = " << beta << '\n';
    std::cout << "A =\n";
    for (size_t i {0}; i < m * k; ++i) {
        std::cout << h_A[i] << ' ';
    }
    std::cout << std::endl;
    std::cout << "B =\n";
    for (size_t i {0}; i < k * n; ++i) {
        std::cout << h_B[i] << ' ';
    }
    std::cout << std::endl;
    std::cout << "C =\n";
    for (size_t i {0}; i < m * n; ++i) {
        std::cout << h_C[i] << ' ';
    }
    std::cout << '\n' <<  std::endl;
}