#pragma once

#if defined(kernel_tuner) || defined(__CUDACC_RTC__)

#include "../../include/uint.hpp" // for Kernel Tuner

uint constexpr BX_KERNEL10 {BX};
uint constexpr BY_KERNEL10 {BY};
uint constexpr QX_KERNEL10 {QX};
uint constexpr QY_KERNEL10 {QY};
uint constexpr L_KERNEL10 {L};
uint constexpr PIECE_SIZE {P};
bool constexpr UNROLL_PIECE {UP};
bool constexpr UNROLL_ABSUBMATRIXROW {UABSROW};
bool constexpr UNROLL_ABSUBMATRIXCOL {UABSCOL};

#else

uint constexpr BX_KERNEL10 {32};
uint constexpr BY_KERNEL10 {1};
uint constexpr QX_KERNEL10 {1};
uint constexpr QY_KERNEL10 {64};
uint constexpr L_KERNEL10 {32};
uint constexpr PIECE_SIZE {1};
bool constexpr UNROLL_PIECE {true};
bool constexpr UNROLL_ABSUBMATRIXROW {true};
bool constexpr UNROLL_ABSUBMATRIXCOL {true};

#endif

// A thread block computes a TX x TY tile of C.
uint constexpr TX {QX_KERNEL10 * BX_KERNEL10};
uint constexpr TY {QY_KERNEL10 * BY_KERNEL10};