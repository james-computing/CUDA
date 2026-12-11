cmake_minimum_required(VERSION 4.2)

project(CUDAProgramming LANGUAGES CXX CUDA)

target_sources(core_lib
    PRIVATE
        initMatrices.cu
        print.cu
)

add_subdirectory(kernels)

target_sources(app
    PRIVATE
        main.cu
        launchSGEMMCublas.cu
        launchSGEMMKernel.cu
)