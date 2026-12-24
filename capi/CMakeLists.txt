cmake_minimum_required(VERSION 3.16)
project(libresparse_capi LANGUAGES C CXX)

# Options for C/C++ consumers (e.g. Ceres Solver, CMake FetchContent, add_subdirectory)
set(LIBRESPARSE_FEATURES "cuda,wgpu-spirv" CACHE STRING
    "Cargo feature list passed to libresparse-capi (e.g. cuda, wgpu, wgpu-spirv, cuda,wgpu-spirv)")
set(LIBRESPARSE_PROFILE "release" CACHE STRING
    "Cargo build profile: release or debug")
option(LIBRESPARSE_STATIC "Link against static liblibresparse.a instead of shared library" OFF)
option(LIBRESPARSE_BUILD_TESTS "Build C99 API test executable" ON)
option(LIBRESPARSE_BUILD_EXAMPLES "Build C++17 Ceres-style example executable" ON)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

get_filename_component(LIBRESPARSE_WORKSPACE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
if(LIBRESPARSE_PROFILE STREQUAL "release")
    set(LIBRESPARSE_CARGO_FLAGS "--release")
    set(LIBRESPARSE_TARGET_DIR "${LIBRESPARSE_WORKSPACE_DIR}/target/release")
else()
    set(LIBRESPARSE_CARGO_FLAGS "")
    set(LIBRESPARSE_TARGET_DIR "${LIBRESPARSE_WORKSPACE_DIR}/target/debug")
endif()

if(LIBRESPARSE_STATIC)
    set(LIBRESPARSE_LIB_FILE "${LIBRESPARSE_TARGET_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}libresparse${CMAKE_STATIC_LIBRARY_SUFFIX}")
    set(LIBRESPARSE_LIB_TYPE STATIC)
else()
    set(LIBRESPARSE_LIB_FILE "${LIBRESPARSE_TARGET_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}libresparse${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(LIBRESPARSE_LIB_TYPE SHARED)
endif()

add_custom_target(libresparse_cargo_build ALL
    COMMAND ${CARGO_EXECUTABLE} build -p libresparse-capi ${LIBRESPARSE_CARGO_FLAGS} --no-default-features --features "${LIBRESPARSE_FEATURES}"
    WORKING_DIRECTORY "${LIBRESPARSE_WORKSPACE_DIR}"
    COMMENT "Building libresparse-capi (${LIBRESPARSE_PROFILE}, features=${LIBRESPARSE_FEATURES})"
    BYPRODUCTS "${LIBRESPARSE_LIB_FILE}"
)

add_library(libresparse::libresparse ${LIBRESPARSE_LIB_TYPE} IMPORTED GLOBAL)
add_dependencies(libresparse::libresparse libresparse_cargo_build)
set_target_properties(libresparse::libresparse PROPERTIES
    IMPORTED_LOCATION "${LIBRESPARSE_LIB_FILE}"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

if(LIBRESPARSE_STATIC)
    target_compile_definitions(libresparse::libresparse INTERFACE LIBRESPARSE_STATIC)
    if(UNIX AND NOT APPLE)
        set_property(TARGET libresparse::libresparse APPEND PROPERTY
            INTERFACE_LINK_LIBRARIES pthread dl m)
    elseif(APPLE)
        set_property(TARGET libresparse::libresparse APPEND PROPERTY
            INTERFACE_LINK_LIBRARIES "-framework Security" "-framework CoreFoundation" "-framework Metal" "-framework QuartzCore" pthread m)
    endif()
endif()

if(LIBRESPARSE_BUILD_TESTS)
    add_executable(test_c_api tests/test_c_api.c)
    set_target_properties(test_c_api PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    target_compile_options(test_c_api PRIVATE -Wall -Wextra -Werror -pedantic)
    target_link_libraries(test_c_api PRIVATE libresparse::libresparse m)
    if(NOT LIBRESPARSE_STATIC AND UNIX AND NOT APPLE)
        set_target_properties(test_c_api PROPERTIES
            BUILD_RPATH "${LIBRESPARSE_TARGET_DIR}"
        )
    endif()
    enable_testing()
    add_test(NAME libresparse_c_api COMMAND test_c_api)
endif()

if(LIBRESPARSE_BUILD_EXAMPLES)
    add_executable(ceres_style_lm examples/ceres_style_lm.cpp)
    set_target_properties(ceres_style_lm PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_compile_options(ceres_style_lm PRIVATE -Wall -Wextra -Werror -pedantic)
    target_link_libraries(ceres_style_lm PRIVATE libresparse::libresparse)
    if(NOT LIBRESPARSE_STATIC AND UNIX AND NOT APPLE)
        set_target_properties(ceres_style_lm PROPERTIES
            BUILD_RPATH "${LIBRESPARSE_TARGET_DIR}"
        )
    endif()
endif()
