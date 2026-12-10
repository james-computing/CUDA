cmake_minimum_required(VERSION 4.2)

project(app LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES "75") # 75 = Turing
set(CMAKE_CUDA_SEPARABLE_COMPILATION ON)

# If using cpp file instead of cu file
#find_package(CUDAToolkit REQUIRED)

add_library(core_lib)
target_sources(core_lib
    PRIVATE
        src/factorial.cpp
        src/initMatrices.cu
        src/kernel1.cu
)

add_executable(app)

add_subdirectory(src)

# header files
target_include_directories(app
    PRIVATE
        include
)

target_link_libraries(app
    PRIVATE
        core_lib
        #CUDA::cudart # if using cpp file instead of cu file
        curand
        cublas
)

option(BUILD_TESTING "Build unit tests" ON)
if(BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()