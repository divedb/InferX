# Engine dependencies are configured only after its CUDA requirements are met.
# These cache entries provide defaults while preserving caller overrides.

# Abseil: status, statusor, logging, flat_hash_map, flags, spans.
set(ABSL_PROPAGATE_CXX_STD ON CACHE BOOL "")
set(ABSL_ENABLE_INSTALL OFF CACHE BOOL "")
set(ABSL_BUILD_TESTING OFF CACHE BOOL "")
set(ABSL_USE_EXTERNAL_GOOGLETEST OFF CACHE BOOL "")
set(ABSL_BUILD_TEST_HELPERS OFF CACHE BOOL "")
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/abseil-cpp"
                 "${PROJECT_BINARY_DIR}/third_party/abseil-cpp" EXCLUDE_FROM_ALL)

# Host allocator used by the core tensor/storage layer.
set(MI_BUILD_SHARED OFF CACHE BOOL "")
set(MI_BUILD_OBJECT OFF CACHE BOOL "")
set(MI_BUILD_TESTS OFF CACHE BOOL "")
set(MI_OVERRIDE OFF CACHE BOOL "")
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/mimalloc"
                 "${PROJECT_BINARY_DIR}/third_party/mimalloc" EXCLUDE_FROM_ALL)

# nlohmann/json: configuration and safetensors header parsing.
set(JSON_BuildTests OFF CACHE BOOL "Build nlohmann/json tests")
set(JSON_Install OFF CACHE BOOL "Install nlohmann/json")
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/nlohmann_json"
                 "${PROJECT_BINARY_DIR}/third_party/nlohmann_json" EXCLUDE_FROM_ALL)

# Google Highway: portable SIMD for CPU elementwise/normalization kernels.
set(HWY_ENABLE_TESTS OFF CACHE BOOL "")
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "")
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "")
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "")
set(HWY_DISABLED_TARGETS "" CACHE STRING "")
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/highway"
                 "${PROJECT_BINARY_DIR}/third_party/highway" EXCLUDE_FROM_ALL)

# oneDNN: optimized GEMM for the CPU backend's Linear op.
set(DNNL_LIBRARY_TYPE STATIC CACHE STRING "")
set(DNNL_BUILD_TESTS OFF CACHE BOOL "")
set(DNNL_BUILD_EXAMPLES OFF CACHE BOOL "")
set(DNNL_BUILD_FOR_CI OFF CACHE BOOL "")
set(DNNL_CPU_RUNTIME SEQ CACHE STRING "")
set(DNNL_GPU_RUNTIME NONE CACHE STRING "")
set(DNNL_ENABLE_JIT_PROFILING OFF CACHE BOOL "")
set(DNNL_ENABLE_ITT_TASKS OFF CACHE BOOL "")
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/onednn"
                 "${PROJECT_BINARY_DIR}/third_party/onednn" EXCLUDE_FROM_ALL)

# yaml-cpp: `logging:` section parsing for INFERX_CONFIG_FILE files.
set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "")
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "")
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "")
set(YAML_CPP_INSTALL OFF CACHE BOOL "")
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/yaml-cpp"
                 "${PROJECT_BINARY_DIR}/third_party/yaml-cpp" EXCLUDE_FROM_ALL)

# CLI11: command-line parsing for the `inferx` app (header-only).
set(CLI11_BUILD_TESTS OFF CACHE BOOL "")
set(CLI11_BUILD_EXAMPLES OFF CACHE BOOL "")
set(CLI11_BUILD_DOCS OFF CACHE BOOL "")
set(CLI11_SINGLE_FILE_TESTS OFF CACHE BOOL "")
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/cli11"
                 "${PROJECT_BINARY_DIR}/third_party/cli11" EXCLUDE_FROM_ALL)

# fmt: text styling and formatting for the CLI's terminal presentation.
set(FMT_DOC OFF CACHE BOOL "")
set(FMT_INSTALL OFF CACHE BOOL "")
set(FMT_TEST OFF CACHE BOOL "")
set(FMT_PEDANTIC OFF CACHE BOOL "")
set(FMT_WERROR OFF CACHE BOOL "")
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/fmt"
                 "${PROJECT_BINARY_DIR}/third_party/fmt" EXCLUDE_FROM_ALL)

# rapidfuzz-cpp: Levenshtein distances for CLI "Did you mean" suggestions
# (header-only; the `rapidfuzz::rapidfuzz` target carries its include dir).
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/rapidfuzz"
                 "${PROJECT_BINARY_DIR}/third_party/rapidfuzz" EXCLUDE_FROM_ALL)

# yalantinglibs (pinned checkout at third_party/yalantinglibs, main
# 0c00b9a — the project ships no newer release tag than v0.3.0/2024-01):
# HTTP transport for `inferx serve` via coro_http (cinatra + coro_io +
# async_simple). Header-only; asio and async_simple are vendored inside
# the checkout, so three include roots + pthread/dl are all it takes.
# Sessions need only the coroutine runtime, without HTTP or asio headers.
add_library(inferx_async_simple INTERFACE)
target_include_directories(inferx_async_simple INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/yalantinglibs/include/ylt/thirdparty")
target_link_libraries(inferx_async_simple INTERFACE Threads::Threads ${CMAKE_DL_LIBS})
add_library(inferx::async_simple ALIAS inferx_async_simple)

add_library(inferx_yalantinglibs INTERFACE)
target_include_directories(inferx_yalantinglibs INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/yalantinglibs/include"
  "${PROJECT_SOURCE_DIR}/third_party/yalantinglibs/include/ylt/thirdparty"
  "${PROJECT_SOURCE_DIR}/third_party/yalantinglibs/include/ylt/standalone")
target_link_libraries(inferx_yalantinglibs INTERFACE Threads::Threads ${CMAKE_DL_LIBS})
add_library(inferx::yalantinglibs ALIAS inferx_yalantinglibs)

# jsoncpp: Json::Value parsing/formatting in the serving stack's
# openai_format.cc and health/metrics handlers. Preferred source is the
# system package (`sudo apt install libjsoncpp-dev`). Until that is
# installed, fall back to a user-local extraction of the same apt package
# at ~/.local/opt/jsoncpp-dev/usr (headers + cmake config; the .so symlink
# targets the system runtime libjsoncpp.so.25).
find_package(jsoncpp QUIET CONFIG)
if(NOT jsoncpp_FOUND)
  set(INFERX_JSONCPP_PREFIX "$ENV{HOME}/.local/opt/jsoncpp-dev/usr")
  if(EXISTS "${INFERX_JSONCPP_PREFIX}/lib/x86_64-linux-gnu/cmake/jsoncpp/jsoncppConfig.cmake")
    list(APPEND CMAKE_PREFIX_PATH "${INFERX_JSONCPP_PREFIX}")
    message(STATUS "jsoncpp: using user-local apt extraction at ${INFERX_JSONCPP_PREFIX}; "
                   "run `sudo apt install libjsoncpp-dev` and remove that directory "
                   "to switch to the system package")
  endif()
endif()

# minja: header-only Jinja subset for HuggingFace chat templates
# (google/minja pinned at 021c2293c187789ef13d56c6cfd89c9b134fd80f).
# Used by the tokenizer subsystem's ApplyChatTemplate; renders over
# nlohmann::ordered_json values.
add_library(inferx_minja INTERFACE)
target_include_directories(inferx_minja INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/minja/include")
target_link_libraries(inferx_minja INTERFACE nlohmann_json::nlohmann_json)
add_library(inferx::minja ALIAS inferx_minja)

