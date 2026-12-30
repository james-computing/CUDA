#pragma once

#if defined(kernel_tuner) || defined(__CUDACC_RTC__)

#include "../../include/uint.hpp" // for Kernel Tuner

uint constexpr BX_KERNEL8 {BX};
uint constexpr BY_KERNEL8 {BY};
uint constexpr TX_KERNEL8 {TX};
uint constexpr TY_KERNEL8 {TY};
uint constexpr L_KERNEL8 {L};

#else

uint constexpr BX_KERNEL8 {32};
uint constexpr BY_KERNEL8 {32};
uint constexpr TX_KERNEL8 {1};
uint constexpr TY_KERNEL8 {4};
uint constexpr L_KERNEL8 {32};

#endif