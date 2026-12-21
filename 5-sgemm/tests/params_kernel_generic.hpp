#pragma once

#include "namedLaunchKernel.cuh"
#include <gtest/gtest.h> // because of PrintTo

struct KernelParams {
    uint m;
    uint n;
    uint k;

    friend void PrintTo(KernelParams const & kernelParams, std::ostream * os) {
        *os << '(' << kernelParams.m << ", " << kernelParams.n << ", " << kernelParams.k << ')';   
    }
};

using KernelTestParams = std::tuple<NamedLaunchKernel, KernelParams>;

KernelParams constexpr params1 {
    .m = 1,
    .n = 1,
    .k = 1,
};

KernelParams constexpr params2 {
    .m = 2,
    .n = 2,
    .k = 2,
};

KernelParams constexpr params3 {
    .m = 1024,
    .n = 1024,
    .k = 1024,
};

KernelParams constexpr params4 {
    .m = 2,
    .n = 3,
    .k = 5,
};

KernelParams constexpr params5 {
    .m = 5,
    .n = 3,
    .k = 2,
};

KernelParams constexpr params6 {
    .m = 3,
    .n = 2,
    .k = 2,
};

KernelParams constexpr params7 {
    .m = 2,
    .n = 3,
    .k = 2,
};

KernelParams constexpr params8 {
    .m = 2,
    .n = 2,
    .k = 3,
};

KernelParams constexpr params9 {
    .m = 2,
    .n = 2,
    .k = 4,
};

KernelParams constexpr params10 {
    .m = 2,
    .n = 2,
    .k = 5,
};

KernelParams constexpr params11 {
    .m = 2,
    .n = 2,
    .k = 6,
};

KernelParams constexpr params12 {
    .m = 2,
    .n = 2,
    .k = 7,
};

KernelParams constexpr params13 {
    .m = 2,
    .n = 2,
    .k = 8,
};

KernelParams constexpr params14 {
    .m = 2,
    .n = 2,
    .k = 11,
};

KernelParams constexpr params15 {
    .m = 2,
    .n = 2,
    .k = 12,
};

KernelParams constexpr params16 {
    .m = 7,
    .n = 7,
    .k = 4,
};

KernelParams constexpr params17 {
    .m = 8,
    .n = 8,
    .k = 4,
};

KernelParams constexpr kernelParams[] {
    params1,
    params2,/*
    params3,
    params4,
    params5,
    params6,
    params7,
    params8,
    params9,
    params10,
    params11,
    params12,
    params13,
    params14,
    params15,*/
    params16,
    params17,
};