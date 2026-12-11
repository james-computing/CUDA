#pragma once

#include "../include/uint.hpp"

struct KernelParams {
    uint m;
    uint n;
    uint k;
};

KernelParams constexpr params1 {
    .m = 1,
    .n = 1,
    .k = 1
};

KernelParams constexpr params2 {
    .m = 2,
    .n = 3,
    .k = 5
};

KernelParams constexpr params3 {
    .m = 2,
    .n = 2,
    .k = 2
};

KernelParams constexpr params4 {
    .m = 4,
    .n = 4,
    .k = 4
};

KernelParams constexpr params5 {
    .m = 8,
    .n = 8,
    .k = 8
};

KernelParams constexpr params6 {
    .m = 16,
    .n = 16,
    .k = 16
};

KernelParams constexpr params7 {
    .m = 32,
    .n = 32,
    .k = 32
};

KernelParams constexpr params8 {
    .m = 64,
    .n = 64,
    .k = 64
};

KernelParams constexpr params9 {
    .m = 128,
    .n = 128,
    .k = 128
};

KernelParams constexpr params10 {
    .m = 256,
    .n = 256,
    .k = 256
};

KernelParams constexpr params11 {
    .m = 512,
    .n = 512,
    .k = 512
};

KernelParams constexpr params12 {
    .m = 1024,
    .n = 1024,
    .k = 1024
};

KernelParams constexpr kernelParams[] {
    params1,
    params2,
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
};