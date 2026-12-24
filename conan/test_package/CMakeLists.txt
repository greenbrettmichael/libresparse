cmake_minimum_required(VERSION 3.16)
project(libresparse_conan_test LANGUAGES CXX)

find_package(libresparse REQUIRED)

add_executable(example src/example.cpp)
set_target_properties(example PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_libraries(example PRIVATE libresparse::libresparse)
