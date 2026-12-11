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
    .rows = 1024,
    .cols = 1024,
};

InitMatrixParams constexpr initMatrixParams[] {
    params1,
    params2,
    params3,
    params4,
};