cmake_minimum_required(VERSION 3.24)
project(InferX VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(PROJECT_IS_TOP_LEVEL)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Export compile commands")
  set(CMAKE_COLOR_DIAGNOSTICS ON)
  if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
endif()

option(INFERX_BUILD_TESTS "Build the test suite" ${PROJECT_IS_TOP_LEVEL})
option(INFERX_ENABLE_TOKENIZERS "Build tokenizer support" ON)
option(INFERX_ENABLE_CUDA "Build CUDA components when available" ON)
option(INFERX_BUILD_ENGINE "Build the inference engine and its dependencies" ON)

# Resolve capabilities before configuring any CUDA consumers or engine dependencies.
include(cmake/InferXCUDA.cmake)
set(INFERX_ENGINE_ENABLED OFF)
if(INFERX_BUILD_ENGINE)
  if(INFERX_HAVE_CUDA_COMPILER AND INFERX_HAVE_CUDA_TOOLKIT)
    set(INFERX_ENGINE_ENABLED ON)
  else()
    message(STATUS "CUDA toolchain unavailable or disabled: skipping the inference engine")
  endif()
endif()

if(INFERX_BUILD_TESTS)
  enable_testing()
endif()

# Target-declaration helpers (inferx_add_library), available to every
# subdirectory including the engine-independent ones below.
include(cmake/InferxHelpers.cmake)

if(INFERX_ENGINE_ENABLED)
  include(cmake/InferXDependencies.cmake)
  if(INFERX_ENABLE_TOKENIZERS)
    add_subdirectory(integrations/tokenizers)
  endif()
  add_subdirectory(src)
  add_subdirectory(apps)
  add_subdirectory(examples/cpp)
  add_subdirectory(adapters/inferx)
endif()

if(INFERX_BUILD_TESTS)
  if(INFERX_ENGINE_ENABLED)
    add_subdirectory(tests)
  endif()
endif()

message(STATUS "InferX: engine=${INFERX_ENGINE_ENABLED}, "
               "CUDA toolkit=${INFERX_HAVE_CUDA_TOOLKIT}, tests=${INFERX_BUILD_TESTS}")
