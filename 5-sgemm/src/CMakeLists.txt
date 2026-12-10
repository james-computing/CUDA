cmake_minimum_required(VERSION 4.2)

project(app LANGUAGES CXX CUDA)

target_sources(core_lib
    PRIVATE
        factorial.cpp
        initMatrices.cu
)

add_subdirectory(kernels)

target_sources(app
    PRIVATE
        main.cu
        print.cu
        launchSGEMMCublas.cu
        launchSGEMMKernel.cu
)