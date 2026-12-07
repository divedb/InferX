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

# Drogon 1.9.14 (pinned checkout at third_party/drogon): HTTP transport for
# `inferx serve` (docs/server_design.md §4). Everything except the core
# server is compile-time excluded; trantor builds from its submodule via
# USE_SUBMODULE.
#
# Drogon depends on jsoncpp throughout its API (Json::Value request/response
# types) and finds it via find_package. Preferred source is the system
# package (`sudo apt install libjsoncpp-dev`). Until that is installed, fall
# back to a user-local extraction of the same apt package at
# ~/.local/opt/jsoncpp-dev/usr (headers + cmake config; the .so symlink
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
# libuuid is required by drogon on Linux and has no dev package installed;
# cmake/FindUUID.cmake provides a small header-only shim instead.
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
set(BUILD_CTL OFF CACHE BOOL "drogon_ctl" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_ORM OFF CACHE BOOL "" FORCE)
set(BUILD_BROTLI OFF CACHE BOOL "" FORCE)
set(BUILD_YAML_CONFIG OFF CACHE BOOL "" FORCE)
set(USE_SUBMODULE ON CACHE BOOL "" FORCE)
set(TRANTOR_USE_TLS "none" CACHE STRING "no TLS termination in v1" FORCE)
set(BUILD_C-ARES OFF CACHE BOOL "" FORCE)
add_subdirectory("${PROJECT_SOURCE_DIR}/third_party/drogon"
                 "${PROJECT_BINARY_DIR}/third_party/drogon" EXCLUDE_FROM_ALL)
# Consumed as the exported alias target Drogon::Drogon.

# Boost.Asio subset: asynchronous I/O for the serving layer
# (`inferx serve`). Header-only interface target; the Boost subset's
# provenance is pinned in third_party/boost/fetch.sh.
find_package(Threads REQUIRED)
add_library(inferx_boost INTERFACE)
target_include_directories(inferx_boost INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/boost/include")
target_link_libraries(inferx_boost INTERFACE Threads::Threads)
add_library(inferx::boost ALIAS inferx_boost)

# minja: header-only Jinja subset for HuggingFace chat templates
# (google/minja pinned at 021c2293c187789ef13d56c6cfd89c9b134fd80f).
# Used by the tokenizer subsystem's ApplyChatTemplate; renders over
# nlohmann::ordered_json values.
add_library(inferx_minja INTERFACE)
target_include_directories(inferx_minja INTERFACE
  "${PROJECT_SOURCE_DIR}/third_party/minja/include")
target_link_libraries(inferx_minja INTERFACE nlohmann_json::nlohmann_json)
add_library(inferx::minja ALIAS inferx_minja)

