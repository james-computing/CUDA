cmake_minimum_required(VERSION 4.2)

project(Tuner LANGUAGES CXX)

# 23 gives "warning: space between quotes and suffix is deprecated in C++23",
# but it compiles.
set(CMAKE_CXX_STANDARD 23)

add_executable(tuner)

add_subdirectory(src)

target_link_libraries(tuner
    PRIVATE
        ktt # Kernel Tuning Toolkit
)