#pragma once

#include "namedLaunchKernel.cuh"
#include <gtest/gtest.h> // because of PrintTo

struct KernelSquareParams {
    uint d;

    friend void PrintTo(KernelSquareParams const & kernelParams, std::ostream * os) {
        *os << kernelParams.d;   
    }
};

using KernelTestSquareParams = std::tuple<NamedLaunchKernel, KernelSquareParams>;

KernelSquareParams constexpr params1 {
    .d = 1,
};

KernelSquareParams constexpr params2 {
    .d = 2,
};

KernelSquareParams constexpr params3 {
    .d = 3,
};

KernelSquareParams constexpr params4 {
    .d = 4,
};

KernelSquareParams constexpr params5 {
    .d = 8,
};

KernelSquareParams constexpr params6 {
    .d = 16,
};

KernelSquareParams constexpr kernelSquareParams[] {
    params1,
    params2,
    params3,
    params4,
    params5,
    params6,
};