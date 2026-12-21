cmake_minimum_required(VERSION 4.2)

project(CUDAProgramming LANGUAGES CXX CUDA)

# Google Tests
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest/
    GIT_TAG v1.18.0
)
FetchContent_MakeAvailable(googletest)

add_executable(unit_tests)

target_sources(unit_tests
    PRIVATE
        test_initMatrices.cu
        test_kernels_generic.cu
        test_kernels_square.cu
)

target_link_libraries(unit_tests
    PRIVATE
        core_lib
        cublas
        curand
        GTest::gtest_main # Google Tests
)

# Google Tests
include(GoogleTest)
gtest_discover_tests(unit_tests)