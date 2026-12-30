#pragma once

#if defined(kernel_tuner) || defined(__CUDACC_RTC__)

#include "../../include/uint.hpp" // for Kernel Tuner

uint constexpr BX_KERNEL7 {BX};
uint constexpr BY_KERNEL7 {BY};
uint constexpr TX_KERNEL7 {TX};
uint constexpr TY_KERNEL7 {TY};
uint constexpr L_KERNEL7 {L};

#else

uint constexpr BX_KERNEL7 {8};
uint constexpr BY_KERNEL7 {8};
uint constexpr TX_KERNEL7 {1};
uint constexpr TY_KERNEL7 {1};
uint constexpr L_KERNEL7 {8};

#endif