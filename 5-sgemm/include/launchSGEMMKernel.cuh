#pragma once

// For debugging
#define COMPARE_OUTPUT_TO_CUBLAS true
#define PRINT_RESULTS false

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
);