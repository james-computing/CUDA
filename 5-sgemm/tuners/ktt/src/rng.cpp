#include "../include/rng.hpp"

RNG::RNG()
: rd(),
gen(rd()),
dist(0.0f, 1.0f)
{}

float RNG::generate() {
    return dist(gen);
}