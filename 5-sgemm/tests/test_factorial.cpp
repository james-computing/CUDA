#include "../include/factorial.hpp"

#include <gtest/gtest.h>

TEST(factorialTest, HandlesZero) {
    EXPECT_EQ(factorial(0), 1);
}

TEST(factorialTest, HandlesPositiveInput) {
    EXPECT_EQ(factorial(1), 1);
    EXPECT_EQ(factorial(2), 2);
    EXPECT_EQ(factorial(3), 6);
    EXPECT_EQ(factorial(4), 24);
}