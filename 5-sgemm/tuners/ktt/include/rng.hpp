#pragma once

#include <random>

// random number generator
class RNG {
private:
    std::random_device rd;
    std::mt19937 gen;
    std::uniform_real_distribution<float> dist;

public:
    RNG();
    float generate();
};