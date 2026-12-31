cmake_minimum_required(VERSION 4.2)

project(Tuner LANGUAGES CXX)

target_sources(tuner
    PRIVATE
        kernelParams.cpp
        kernel10Params.cpp
        main.cpp
        rng.cpp
)