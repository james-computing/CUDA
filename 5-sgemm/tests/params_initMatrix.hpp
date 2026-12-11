#pragma once

#include "../include/uint.hpp"
#include <gtest/gtest.h> // because of PrintTo

struct InitMatrixParams {
    uint rows;
    uint cols;

    friend void PrintTo(InitMatrixParams const & initMatrixParams, std::ostream * os) {
        *os << '(' << initMatrixParams.rows << ", " << initMatrixParams.cols << ')';
    }
};

InitMatrixParams constexpr params1 {
    .rows = 1,
    .cols = 1,
};

InitMatrixParams constexpr params2 {
    .rows = 2,
    .cols = 3,
};

InitMatrixParams constexpr params3 {
    .rows = 2,
    .cols = 2,
};

InitMatrixParams constexpr params4 {
    .rows = 4,
    .cols = 4,
};

InitMatrixParams constexpr params5 {
    .rows = 8,
    .cols = 8,
};

InitMatrixParams constexpr params6 {
    .rows = 16,
    .cols = 16,
};

InitMatrixParams constexpr params7 {
    .rows = 32,
    .cols = 32,
};

InitMatrixParams constexpr params8 {
    .rows = 64,
    .cols = 64,
};

InitMatrixParams constexpr params9 {
    .rows = 128,
    .cols = 128,
};

InitMatrixParams constexpr params10 {
    .rows = 256,
    .cols = 256,
};

InitMatrixParams constexpr params11 {
    .rows = 512,
    .cols = 512,
};

InitMatrixParams constexpr params12 {
    .rows = 1024,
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