#pragma once

#include "../include/uint.hpp"

struct InitMatrixParams {
    uint rols;
    uint cols;
};

InitMatrixParams constexpr params1 {
    .rols = 1,
    .cols = 1,
};

InitMatrixParams constexpr params2 {
    .rols = 2,
    .cols = 3,
};

InitMatrixParams constexpr params3 {
    .rols = 2,
    .cols = 2,
};

InitMatrixParams constexpr params4 {
    .rols = 4,
    .cols = 4,
};

InitMatrixParams constexpr params5 {
    .rols = 8,
    .cols = 8,
};

InitMatrixParams constexpr params6 {
    .rols = 16,
    .cols = 16,
};

InitMatrixParams constexpr params7 {
    .rols = 32,
    .cols = 32,
};

InitMatrixParams constexpr params8 {
    .rols = 64,
    .cols = 64,
};

InitMatrixParams constexpr params9 {
    .rols = 128,
    .cols = 128,
};

InitMatrixParams constexpr params10 {
    .rols = 256,
    .cols = 256,
};

InitMatrixParams constexpr params11 {
    .rols = 512,
    .cols = 512,
};

InitMatrixParams constexpr params12 {
    .rols = 1024,
    .cols = 1024,
};

InitMatrixParams constexpr initMatrixParams[] {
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