#pragma once

void printHostMatrix(uint const rols, uint const cols, float const * const h_M);

void printInput(
    uint const m,
    uint const n,
    uint const k,
    float const alpha,
    float const beta,
    float const * const d_A,
    float const * const d_B,
    float const * const d_C_initial
);