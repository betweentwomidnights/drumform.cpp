# The Drumform instrument: a standalone app and a VST3 with the model running inside.
#   build.cmd plugin        (from the repository root)
cmake_minimum_required(VERSION 3.20)
set(CMAKE_OSX_DEPLOYMENT_TARGET 13.3 CACHE STRING "Minimum macOS version")
project(DrumformPlugin VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(IPLUG2_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/iPlug2" CACHE PATH "iPlug2 source directory")
set(IPLUG_DEPLOY_PLUGINS OFF CACHE BOOL "" FORCE)
if(NOT EXISTS "${IPLUG2_DIR}/iPlug2.cmake")
  message(FATAL_ERROR "iPlug2 is missing. Run: git submodule update --init plugin/vendor/iPlug2")
endif()
if(NOT EXISTS "${IPLUG2_DIR}/Dependencies/IPlug/VST3_SDK/pluginterfaces")
  message(FATAL_ERROR "The VST3 SDK is missing. Run download-vst3-sdk.sh in ${IPLUG2_DIR}/Dependencies/IPlug")
endif()
include("${IPLUG2_DIR}/iPlug2.cmake")
find_package(iPlug2 REQUIRED)

# Vulkan runs on any recent GPU and needs nothing but its driver. CUDA builds need the CUDA runtime.
if(WIN32)
  option(DRUMFORM_VULKAN "Build the GGML Vulkan backend" ON)
endif()
# GGML is linked into the plug-in, so a DAW cannot hand it another vendor's ggml.dll.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE) # its runtime would be one more DLL to ship
set(GGML_NATIVE OFF CACHE BOOL "" FORCE) # AVX2, not this computer's own instruction set
option(DRUMFORM_TRIM_SOURCE_PATHS "" ON)
add_subdirectory(.. drumform) # -DDRUMFORM_BUILD_TOOLS=ON adds the command line tool and the parity test

# A development build finds the models in this checkout. Turn it off for builds you share.
option(DRUMFORM_EMBED_DEV_PATHS "Look for models in this checkout's models folder" ON)
set(_models "")
if(DRUMFORM_EMBED_DEV_PATHS)
  get_filename_component(_models "${CMAKE_CURRENT_SOURCE_DIR}/../models" ABSOLUTE)
endif()

add_library(drumform_kit STATIC Kit.cpp Kit.h Download.cpp Download.h Files.cpp Files.h Ideas.h Platform.cpp Platform.h)
target_include_directories(drumform_kit PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(drumform_kit PUBLIC drumform_core)
if(WIN32)
  target_compile_definitions(drumform_kit PRIVATE NOMINMAX)
  target_link_libraries(drumform_kit PUBLIC shell32 ole32)
  if(DRUMFORM_VULKAN)
    target_compile_definitions(drumform_kit PRIVATE DRUMFORM_PLUGIN_VULKAN)
  endif()
endif()

iplug_add_plugin(Drumform
  SOURCES DrumformPlugin.cpp DrumformPlugin.h Controls.h ListPanel.h config.h resources/resource.h
  RESOURCES "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts/Roboto-Regular.ttf"
  LINK drumform_kit
  DEFINES DRUMFORM_DEV_MODELS="${_models}"
  RC_INCLUDE_DIRS "${IPLUG2_DIR}/Examples/IPlugEffect/resources/fonts"
  FORMATS APP VST3)
if(WIN32 AND DRUMFORM_VULKAN)
  set(_delayed Drumform-app Drumform-vst3)
  if(DRUMFORM_BUILD_TOOLS) # the command line tool that releases ship: one file, like the plug-in
    target_compile_definitions(drumform-cli PRIVATE DRUMFORM_DELAYED_VULKAN)
    list(APPEND _delayed drumform-cli drumform-parity)
  endif()
  foreach(_target ${_delayed})
    target_link_options(${_target} PRIVATE /DELAYLOAD:vulkan-1.dll)
    target_link_libraries(${_target} PRIVATE delayimp)
  endforeach()
endif()

add_executable(drumform-kit-test KitTest.cpp)
target_link_libraries(drumform-kit-test PRIVATE drumform_kit)
if(WIN32 AND DRUMFORM_VULKAN)
  target_link_options(drumform-kit-test PRIVATE /DELAYLOAD:vulkan-1.dll)
  target_link_libraries(drumform-kit-test PRIVATE delayimp)
endif()
