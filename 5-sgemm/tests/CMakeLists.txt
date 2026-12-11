cmake_minimum_required(VERSION 4.2)

project(CUDAProgramming LANGUAGES CXX CUDA)

# Google Tests
include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)
FetchContent_MakeAvailable(googletest)

add_executable(unit_tests)

target_sources(unit_tests
    PRIVATE
        test_initMatrices.cu
        test_kernels.cu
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