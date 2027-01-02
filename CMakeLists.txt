cmake_minimum_required(VERSION 3.20)
project(drumform_cpp VERSION 0.1.0 LANGUAGES C CXX)

if(WIN32)
    # Keep ggml's nested Vulkan shader build near this build root: long paths break MSBuild.
    include(ExternalProject)
    set_property(DIRECTORY PROPERTY EP_BASE "${CMAKE_BINARY_DIR}/ep")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    set(DRUMFORM_TOP ON)
else()
    set(DRUMFORM_TOP OFF)
endif()

option(DRUMFORM_CUDA   "Build the GGML CUDA backend"   OFF)
option(DRUMFORM_VULKAN "Build the GGML Vulkan backend" OFF)
option(DRUMFORM_METAL  "Build the GGML Metal backend"  ${APPLE})
option(DRUMFORM_BUILD_TOOLS "Build the command line tool and the parity test" ${DRUMFORM_TOP})
# A DAW process can hold several ggml.dll files from different vendors, and Windows binds an import to
# whichever loaded first. Plugins name theirs after the backend and the exact ggml commit.
option(DRUMFORM_PRIVATE_GGML "Name ggml's shared libraries drumform-<backend>-<commit>-ggml* (for plugins)" OFF)
option(DRUMFORM_TRIM_SOURCE_PATHS "Remove this folder from paths compiled into the libraries" ${DRUMFORM_PRIVATE_GGML})

foreach(_backend CUDA VULKAN METAL)
    set(GGML_${_backend} ${DRUMFORM_${_backend}} CACHE BOOL "" FORCE)
endforeach()
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/ggml/CMakeLists.txt")
    message(FATAL_ERROR "ggml is missing. Run: git submodule update --init ggml")
endif()

if(DRUMFORM_PRIVATE_GGML)
    set(_tag cpu)
    foreach(_backend CUDA VULKAN METAL)
        if(DRUMFORM_${_backend})
            string(TOLOWER ${_backend} _tag)
        endif()
    endforeach()
    find_package(Git REQUIRED)
    execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${CMAKE_CURRENT_SOURCE_DIR}/ggml" rev-parse --short=8 HEAD
        OUTPUT_VARIABLE _commit OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    # A cache entry: ggml's own cmake_minimum_required would hide a plain variable.
    set(GGML_LIBRARY_PREFIX "drumform-${_tag}-${_commit}-" CACHE STRING "prefix for ggml's library names" FORCE)
endif()

if(DRUMFORM_TRIM_SOURCE_PATHS)
    file(TO_NATIVE_PATH "${CMAKE_CURRENT_SOURCE_DIR}" _native)
    add_compile_options(
        "$<$<COMPILE_LANG_AND_ID:C,MSVC>:/d1trimfile:${_native}>"
        "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/d1trimfile:${_native}>"
        "$<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.>"
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.>"
        "$<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.>") # ggml's Metal backend
    if(MSVC)
        add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/d1trimfile:${_native}>")
    endif()
endif()

add_subdirectory(ggml)

file(GLOB _sources CONFIGURE_DEPENDS src/*.cpp src/*.h)
add_library(drumform_core STATIC ${_sources})
target_include_directories(drumform_core PUBLIC src include PRIVATE third_party/pocketfft)
target_link_libraries(drumform_core PUBLIC ggml)
target_compile_definitions(drumform_core PRIVATE DRUMFORM_VERSION="${PROJECT_VERSION}" $<$<BOOL:${DRUMFORM_VULKAN}>:DRUMFORM_VULKAN>)
set_target_properties(drumform_core PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(MSVC)
    target_compile_options(drumform_core PRIVATE /utf-8 /W3 /wd4244 /wd4267 /wd4305)
    target_compile_definitions(drumform_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(drumform_core PRIVATE -Wall)
endif()

if(DRUMFORM_BUILD_TOOLS)
    add_executable(drumform-cli tools/drumform-cli.cpp)
    target_link_libraries(drumform-cli PRIVATE drumform_core)
    add_executable(drumform-parity tests/parity.cpp)
    target_link_libraries(drumform-parity PRIVATE drumform_core)
endif()
