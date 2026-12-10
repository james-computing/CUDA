cmake_minimum_required(VERSION 4.2)

project(app LANGUAGES CXX CUDA)

# source files
target_sources(app
    PRIVATE
        #initMatrices.cu
        main.cu
        #kernel1.cu
        kernel2.cu
        kernel3.cu
        kernel4.cu
        kernel5.cu
        kernel6.cu
        kernel7.cu
        kernel8.cu
        kernel9.cu
        kernel10.cu
        print.cu
        launchSGEMMCublas.cu
        launchSGEMMKernel.cu
)