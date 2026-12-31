cmake_minimum_required(VERSION 3.16)
project(libresparse VERSION 0.1.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Default GPU feature selection per host OS (override with -DLIBRESPARSE_FEATURES=...)
if(APPLE)
    set(_libresparse_default_features "metal")
else()
    set(_libresparse_default_features "cuda,wgpu-spirv")
endif()

# Options for C/C++ consumers (e.g. Ceres Solver, Conan, CMake FetchContent, add_subdirectory)
set(LIBRESPARSE_FEATURES "${_libresparse_default_features}" CACHE STRING
    "Cargo feature list passed to libresparse-capi (e.g. cuda, hip, metal, metal-native, spirv, webgpu, cuda,wgpu-spirv)")
set(LIBRESPARSE_PROFILE "release" CACHE STRING
    "Cargo build profile: release, debug, or any custom [profile.*] name (e.g. ci-test)")
option(LIBRESPARSE_STATIC "Link against static liblibresparse.a/.lib instead of shared library" OFF)
option(LIBRESPARSE_BUILD_TESTS "Build C99 API test executable" ON)
option(LIBRESPARSE_BUILD_EXAMPLES "Build C++17 Ceres-style example executable" ON)
option(LIBRESPARSE_INSTALL "Generate CMake install rules (lib, header, CMake config, pkg-config)" ON)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

get_filename_component(LIBRESPARSE_WORKSPACE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
if(DEFINED ENV{CARGO_TARGET_DIR} AND NOT "$ENV{CARGO_TARGET_DIR}" STREQUAL "")
    file(TO_CMAKE_PATH "$ENV{CARGO_TARGET_DIR}" _libresparse_cargo_target_root)
    if(NOT IS_ABSOLUTE "${_libresparse_cargo_target_root}")
        get_filename_component(_libresparse_cargo_target_root "${LIBRESPARSE_WORKSPACE_DIR}/${_libresparse_cargo_target_root}" ABSOLUTE)
    endif()
else()
    set(_libresparse_cargo_target_root "${LIBRESPARSE_WORKSPACE_DIR}/target")
endif()
if(LIBRESPARSE_PROFILE STREQUAL "release")
    set(LIBRESPARSE_CARGO_FLAGS "--release")
    set(LIBRESPARSE_TARGET_DIR "${_libresparse_cargo_target_root}/release")
elseif(LIBRESPARSE_PROFILE STREQUAL "debug")
    set(LIBRESPARSE_CARGO_FLAGS "")
    set(LIBRESPARSE_TARGET_DIR "${_libresparse_cargo_target_root}/debug")
else()
    set(LIBRESPARSE_CARGO_FLAGS "--profile" "${LIBRESPARSE_PROFILE}")
    set(LIBRESPARSE_TARGET_DIR "${_libresparse_cargo_target_root}/${LIBRESPARSE_PROFILE}")
endif()

if(LIBRESPARSE_STATIC)
    set(LIBRESPARSE_LIB_FILE "${LIBRESPARSE_TARGET_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}libresparse${CMAKE_STATIC_LIBRARY_SUFFIX}")
    set(LIBRESPARSE_LIB_TYPE STATIC)
    set(LIBRESPARSE_BYPRODUCTS "${LIBRESPARSE_LIB_FILE}")
else()
    set(LIBRESPARSE_LIB_FILE "${LIBRESPARSE_TARGET_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}libresparse${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(LIBRESPARSE_LIB_TYPE SHARED)
    if(WIN32)
        set(LIBRESPARSE_IMPLIB_FILE "${LIBRESPARSE_TARGET_DIR}/libresparse.dll.lib")
        set(LIBRESPARSE_BYPRODUCTS "${LIBRESPARSE_LIB_FILE}" "${LIBRESPARSE_IMPLIB_FILE}")
    else()
        set(LIBRESPARSE_BYPRODUCTS "${LIBRESPARSE_LIB_FILE}")
    endif()
endif()

if(LIBRESPARSE_FEATURES STREQUAL "")
    set(_libresparse_feature_args "--no-default-features")
else()
    set(_libresparse_feature_args "--no-default-features" "--features" "${LIBRESPARSE_FEATURES}")
endif()

add_custom_target(libresparse_cargo_build ALL
    COMMAND ${CARGO_EXECUTABLE} build -p libresparse-capi ${LIBRESPARSE_CARGO_FLAGS} ${_libresparse_feature_args}
    WORKING_DIRECTORY "${LIBRESPARSE_WORKSPACE_DIR}"
    COMMENT "Building libresparse-capi (${LIBRESPARSE_PROFILE}, features=${LIBRESPARSE_FEATURES})"
    BYPRODUCTS ${LIBRESPARSE_BYPRODUCTS}
)

add_library(libresparse::libresparse ${LIBRESPARSE_LIB_TYPE} IMPORTED GLOBAL)
add_dependencies(libresparse::libresparse libresparse_cargo_build)
set_target_properties(libresparse::libresparse PROPERTIES
    IMPORTED_LOCATION "${LIBRESPARSE_LIB_FILE}"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(NOT LIBRESPARSE_STATIC AND WIN32)
    set_target_properties(libresparse::libresparse PROPERTIES
        IMPORTED_IMPLIB "${LIBRESPARSE_IMPLIB_FILE}"
    )
endif()

if(LIBRESPARSE_STATIC)
    target_compile_definitions(libresparse::libresparse INTERFACE LIBRESPARSE_STATIC)
    if(UNIX AND NOT APPLE)
        set_property(TARGET libresparse::libresparse APPEND PROPERTY
            INTERFACE_LINK_LIBRARIES pthread dl m)
    elseif(APPLE)
        set_property(TARGET libresparse::libresparse APPEND PROPERTY
            INTERFACE_LINK_LIBRARIES
            "-framework Security"
            "-framework CoreFoundation"
            "-framework Metal"
            "-framework QuartzCore"
            pthread m)
    elseif(WIN32)
        set_property(TARGET libresparse::libresparse APPEND PROPERTY
            INTERFACE_LINK_LIBRARIES ws2_32 bcrypt userenv ntdll)
    endif()
endif()

if(LIBRESPARSE_BUILD_TESTS)
    add_executable(test_c_api tests/test_c_api.c)
    set_target_properties(test_c_api PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(test_c_api PRIVATE /W4 /WX)
    else()
        target_compile_options(test_c_api PRIVATE -Wall -Wextra -Werror -pedantic)
    endif()
    target_link_libraries(test_c_api PRIVATE libresparse::libresparse)
    if(UNIX)
        target_link_libraries(test_c_api PRIVATE m)
    endif()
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
    if(MSVC)
        target_compile_options(ceres_style_lm PRIVATE /W4 /WX)
    else()
        target_compile_options(ceres_style_lm PRIVATE -Wall -Wextra -Werror -pedantic)
    endif()
    target_link_libraries(ceres_style_lm PRIVATE libresparse::libresparse)
    if(NOT LIBRESPARSE_STATIC AND UNIX AND NOT APPLE)
        set_target_properties(ceres_style_lm PROPERTIES
            BUILD_RPATH "${LIBRESPARSE_TARGET_DIR}"
        )
    endif()
endif()

if(LIBRESPARSE_INSTALL)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/include/libresparse.h"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    if(LIBRESPARSE_STATIC)
        install(FILES "${LIBRESPARSE_LIB_FILE}"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        )
    elseif(WIN32)
        install(FILES "${LIBRESPARSE_LIB_FILE}"
            DESTINATION "${CMAKE_INSTALL_BINDIR}"
        )
        install(FILES "${LIBRESPARSE_IMPLIB_FILE}"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        )
    else()
        install(FILES "${LIBRESPARSE_LIB_FILE}"
            DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        )
    endif()

    install(FILES
        "${LIBRESPARSE_WORKSPACE_DIR}/LICENSE-MIT"
        "${LIBRESPARSE_WORKSPACE_DIR}/LICENSE-APACHE"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/libresparse"
    )

    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/libresparseConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/libresparseConfig.cmake"
        INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libresparse"
        PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_BINDIR
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/libresparseConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/libresparseConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/libresparseConfigVersion.cmake"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/libresparse"
    )

    if(LIBRESPARSE_STATIC)
        set(LIBRESPARSE_PC_CFLAGS "-DLIBRESPARSE_STATIC")
        if(UNIX AND NOT APPLE)
            set(LIBRESPARSE_PC_LIBS_PRIVATE "-lpthread -ldl -lm")
        elseif(APPLE)
            set(LIBRESPARSE_PC_LIBS_PRIVATE "-framework Security -framework CoreFoundation -framework Metal -framework QuartzCore -lpthread -lm")
        else()
            set(LIBRESPARSE_PC_LIBS_PRIVATE "")
        endif()
    else()
        set(LIBRESPARSE_PC_CFLAGS "")
        set(LIBRESPARSE_PC_LIBS_PRIVATE "")
    endif()
    configure_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/libresparse.pc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/libresparse.pc"
        @ONLY
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/libresparse.pc"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig"
    )
endif()
