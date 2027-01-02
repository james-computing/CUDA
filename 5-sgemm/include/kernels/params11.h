#pragma once

#if defined(kernel_tuner) || defined(__CUDACC_RTC__)

#include "../../include/uint.hpp" // for Kernel Tuner

uint constexpr BX_KERNEL11 {BX};
uint constexpr BY_KERNEL11 {BY};
uint constexpr QX_KERNEL11 {QX};
uint constexpr QY_KERNEL11 {QY};
uint constexpr L_KERNEL11 {L};
uint constexpr PIECE_SIZE_KERNEL11 {P};

#define UINT_TO_BOOL(n) (n != 0)

bool constexpr UNROLL_PIECE_KERNEL11 {UINT_TO_BOOL(UP)};
bool constexpr UNROLL_ABSUBMATRIXROW_KERNEL11 {UINT_TO_BOOL(UABSROW)};
bool constexpr UNROLL_ABSUBMATRIXCOL_KERNEL11 {UINT_TO_BOOL(UABSCOL)};

#else

uint constexpr BX_KERNEL11 {32};
uint constexpr BY_KERNEL11 {16};
uint constexpr QX_KERNEL11 {4};
uint constexpr QY_KERNEL11 {4};
uint constexpr L_KERNEL11 {32};
uint constexpr PIECE_SIZE_KERNEL11 {1};
bool constexpr UNROLL_PIECE_KERNEL11 {false};
bool constexpr UNROLL_ABSUBMATRIXROW_KERNEL11 {false};
bool constexpr UNROLL_ABSUBMATRIXCOL_KERNEL11 {true};

#endif

// A thread block computes a TX x TY tile of C.
uint constexpr TX_KERNEL11 {QX_KERNEL11 * BX_KERNEL11};
uint constexpr TY_KERNEL11 {QY_KERNEL11 * BY_KERNEL11};