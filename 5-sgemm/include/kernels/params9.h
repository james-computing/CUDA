#pragma once

#if defined(kernel_tuner) || defined(__CUDACC_RTC__)

#include "../../include/uint.hpp" // for Kernel Tuner

uint constexpr BX_KERNEL9 {BX};
uint constexpr BY_KERNEL9 {BY};
uint constexpr TX_KERNEL9 {TX};
uint constexpr TY_KERNEL9 {TY};
uint constexpr L_KERNEL9 {L};

#else

uint constexpr BX_KERNEL9 {16};
uint constexpr BY_KERNEL9 {16};
uint constexpr TX_KERNEL9 {1};
uint constexpr TY_KERNEL9 {4};
uint constexpr L_KERNEL9 {64};

#endif