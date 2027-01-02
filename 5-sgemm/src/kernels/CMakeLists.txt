cmake_minimum_required(VERSION 4.2)

project(CUDAProgramming LANGUAGES CXX CUDA)

target_sources(core_lib
    PRIVATE
        kernel1.cu
        kernel2.cu
        kernel3.cu
        kernel4.cu
        kernel5.cu
        kernel6.cu
        kernel7.cu
        kernel8.cu
        kernel9.cu
        kernel10.cu
        kernel11.cu
        launcher1.cu
        launcher2.cu
        launcher3.cu
        launcher4.cu
        launcher5.cu
        launcher6.cu
        launcher7.cu
        launcher8.cu
        launcher9.cu
        launcher10.cu
        launcher11.cu
)