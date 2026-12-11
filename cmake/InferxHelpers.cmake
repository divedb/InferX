# InferxHelpers.cmake
#
# Target-declaration helpers in the style of Abseil's AbseilHelpers.cmake
# (absl_cc_library), adapted to InferX's conventions:
#   * every library is a target named inferx_<name> with an inferx:: alias,
#   * the C++ standard is fixed project-wide by the top-level CMakeLists
#     (CMAKE_CXX_STANDARD 23, REQUIRED), so no per-target feature is set,
#   * first-party targets compile with -Wall -Wextra -Wpedantic, applied to
#     C++ compilations only so nvcc stays out of the warning set.

include_guard(GLOBAL)

# inferx_add_library()
#
# CMake function imitating Bazel's cc_library rule, following absl_cc_library.
#
# Parameters:
#   NAME:     logical target name (see Note)
#   HDRS:     public header files (also IDE-visible on the target)
#   SRCS:     source files; when no compiled sources are listed, an INTERFACE
#             library is created
#   DEPS:     PUBLIC link dependencies
#   PRIVATE_DEPS:     PRIVATE link dependencies
#   INCLUDE_DIRS:     PUBLIC include directories; relative paths resolve
#                     against the calling directory
#   PRIVATE_INCLUDE_DIRS: PRIVATE include directories (same resolution)
#   DEFINES:          PUBLIC compile definitions
#   PRIVATE_DEFINES:  PRIVATE compile definitions
#   COPTS:            PRIVATE compile options
#   PUBLIC_COPTS:     PUBLIC compile options
#   LINKOPTS:         PRIVATE link options
#   TEST_ONLY:        create the target only when INFERX_BUILD_TESTS is ON
#   NO_WARNINGS:      skip the default -Wall -Wextra -Wpedantic
#
# Note:
#   The real target is always inferx_${NAME} with an alias inferx::${NAME};
#   dependents must use the inferx:: form to keep the namespace clean, and
#   the unprefixed form stays available for same-directory post-processing
#   (conditional target_sources, set_source_files_properties, ...).
#
# Example:
#   inferx_add_library(
#     NAME cache
#     HDRS cache/kv_block_pool.h
#     SRCS cache/kv_block_pool.cc cache/recurrent_state_pool.cc
#     DEPS inferx::core
#   )
function(inferx_add_library)
  cmake_parse_arguments(INFERX_LIB
    "TEST_ONLY;NO_WARNINGS"
    "NAME"
    "HDRS;SRCS;DEPS;PRIVATE_DEPS;INCLUDE_DIRS;PRIVATE_INCLUDE_DIRS;DEFINES;PRIVATE_DEFINES;COPTS;PUBLIC_COPTS;LINKOPTS"
    ${ARGN})

  if(NOT INFERX_LIB_NAME)
    message(FATAL_ERROR "inferx_add_library: NAME is required")
  endif()
  if(INFERX_LIB_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "inferx_add_library(${INFERX_LIB_NAME}): "
      "unknown arguments: ${INFERX_LIB_UNPARSED_ARGUMENTS}")
  endif()
  if(INFERX_LIB_TEST_ONLY AND NOT INFERX_BUILD_TESTS)
    return()
  endif()

  set(_target inferx_${INFERX_LIB_NAME})

  # Headers listed in SRCS do not turn the library into a compiled one.
  set(_srcs "${INFERX_LIB_SRCS}")
  list(FILTER _srcs EXCLUDE REGEX "\\.(h|hpp|inc)$")

  # Include directories are declared relative to the caller, like sources.
  foreach(_kind INCLUDE_DIRS PRIVATE_INCLUDE_DIRS)
    set(_resolved)
    foreach(_dir IN LISTS INFERX_LIB_${_kind})
      if(NOT IS_ABSOLUTE "${_dir}" AND NOT _dir MATCHES "^\\$<")
        set(_dir "${CMAKE_CURRENT_LIST_DIR}/${_dir}")
      endif()
      list(APPEND _resolved "${_dir}")
    endforeach()
    set(INFERX_LIB_${_kind} "${_resolved}")
  endforeach()

  if(_srcs STREQUAL "")
    # Header-only library: only usage-requirements arguments make sense.
    foreach(_private_arg PRIVATE_DEPS PRIVATE_INCLUDE_DIRS PRIVATE_DEFINES
                             COPTS LINKOPTS)
      if(INFERX_LIB_${_private_arg})
        message(FATAL_ERROR "inferx_add_library(${INFERX_LIB_NAME}): "
          "header-only libraries cannot use ${_private_arg}")
      endif()
    endforeach()
    add_library(${_target} INTERFACE)
    target_include_directories(${_target} INTERFACE ${INFERX_LIB_INCLUDE_DIRS})
    target_link_libraries(${_target} INTERFACE ${INFERX_LIB_DEPS})
    target_compile_definitions(${_target} INTERFACE ${INFERX_LIB_DEFINES})
    target_compile_options(${_target} INTERFACE ${INFERX_LIB_PUBLIC_COPTS})
  else()
    add_library(${_target} "")
    target_sources(${_target} PRIVATE ${INFERX_LIB_SRCS} ${INFERX_LIB_HDRS})
    target_include_directories(${_target} PUBLIC ${INFERX_LIB_INCLUDE_DIRS}
      PRIVATE ${INFERX_LIB_PRIVATE_INCLUDE_DIRS})
    target_link_libraries(${_target}
      PUBLIC ${INFERX_LIB_DEPS}
      PRIVATE ${INFERX_LIB_PRIVATE_DEPS} ${INFERX_LIB_LINKOPTS})
    target_compile_definitions(${_target}
      PUBLIC ${INFERX_LIB_DEFINES}
      PRIVATE ${INFERX_LIB_PRIVATE_DEFINES})
    target_compile_options(${_target}
      PUBLIC ${INFERX_LIB_PUBLIC_COPTS}
      PRIVATE ${INFERX_LIB_COPTS})
    if(NOT INFERX_LIB_NO_WARNINGS)
      target_compile_options(${_target} PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)
    endif()
  endif()

  add_library(inferx::${INFERX_LIB_NAME} ALIAS ${_target})
endfunction()

# inferx_add_test()
#
# Declares one gtest binary plus its CTest entry, following inferx_add_library:
# the target is inferx_${NAME} and the CTest name is ${NAME}.
#
# Parameters:
#   NAME:     logical test name; target inferx_${NAME}, CTest name ${NAME}
#   SRCS:     test sources, relative to the calling directory
#   DEPS:     link dependencies beyond GTest::gtest_main, which is always
#             linked
#   TIMEOUT:  CTest TIMEOUT in seconds
#   WORKING_DIRECTORY: CTest working directory (absolute path)
#   LABELS:   CTest labels (e.g. unit, integration)
#   GPU:      the test needs libcuda; on WSL2 point LD_LIBRARY_PATH at the
#             WSL copy, the only one that can see the GPU
#
# Example:
#   inferx_add_test(
#     NAME norm_test
#     SRCS norm_test.cc
#     DEPS inferx::ops
#     LABELS unit
#     GPU
#   )
function(inferx_add_test)
  cmake_parse_arguments(INFERX_TEST
    "GPU"
    "NAME;TIMEOUT;WORKING_DIRECTORY"
    "SRCS;DEPS;LABELS"
    ${ARGN})

  if(NOT INFERX_TEST_NAME)
    message(FATAL_ERROR "inferx_add_test: NAME is required")
  endif()
  if(NOT INFERX_TEST_SRCS)
    message(FATAL_ERROR "inferx_add_test(${INFERX_TEST_NAME}): SRCS is required")
  endif()
  if(INFERX_TEST_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "inferx_add_test(${INFERX_TEST_NAME}): "
      "unknown arguments: ${INFERX_TEST_UNPARSED_ARGUMENTS}")
  endif()

  set(_target inferx_${INFERX_TEST_NAME})
  add_executable(${_target} ${INFERX_TEST_SRCS})
  target_link_libraries(${_target} PRIVATE ${INFERX_TEST_DEPS} GTest::gtest_main)
  target_compile_options(${_target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>)

  add_test(NAME ${INFERX_TEST_NAME} COMMAND ${_target})

  set(_properties "")
  if(INFERX_TEST_WORKING_DIRECTORY)
    list(APPEND _properties WORKING_DIRECTORY "${INFERX_TEST_WORKING_DIRECTORY}")
  endif()
  if(INFERX_TEST_TIMEOUT)
    list(APPEND _properties TIMEOUT ${INFERX_TEST_TIMEOUT})
  endif()
  if(INFERX_TEST_LABELS)
    list(APPEND _properties LABELS ${INFERX_TEST_LABELS})
  endif()
  if(INFERX_TEST_GPU)
    # One GPU: GPU tests must not run concurrently (context creation,
    # memory carve-out, and kernel execution collide; seen as flaky
    # sampling_test failures under ctest -j8). RESOURCE_LOCK serializes
    # them among themselves while CPU tests stay parallel.
    list(APPEND _properties RESOURCE_LOCK "gpu")
    if(EXISTS "/usr/lib/wsl/lib/libcuda.so.1")
      # WSL2 ships two libcuda copies; only the WSL one can see the GPU.
      list(APPEND _properties ENVIRONMENT "LD_LIBRARY_PATH=/usr/lib/wsl/lib")
    endif()
  endif()
  if(_properties)
    set_tests_properties(${INFERX_TEST_NAME} PROPERTIES ${_properties})
  endif()
endfunction()

# inferx_assert_not_linked()
#
# Configuration-time dependency-direction guard: fails configuration if any
# target named in FROM transitively links FORBIDDEN. Walks LINK_LIBRARIES
# and INTERFACE_LINK_LIBRARIES; non-target entries (flags, files) are
# skipped and $<LINK_ONLY:...> wrappers are unwrapped.
#
# Parameters:
#   FROM:     target names to check (may contain targets that do not exist
#             in this configuration; those are skipped)
#   FORBIDDEN: target name that must not appear in any FROM closure
function(inferx_assert_not_linked)
  cmake_parse_arguments(INFERX_ANL "" "FORBIDDEN" "FROM" ${ARGN})
  if(NOT INFERX_ANL_FORBIDDEN)
    message(FATAL_ERROR "inferx_assert_not_linked: FORBIDDEN is required")
  endif()
  if(INFERX_ANL_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "inferx_assert_not_linked: unknown arguments: "
      "${INFERX_ANL_UNPARSED_ARGUMENTS}")
  endif()

  foreach(_root IN LISTS INFERX_ANL_FROM)
    if(NOT TARGET "${_root}")
      continue()
    endif()
    set(_seen "")
    set(_stack "${_root}")
    while(_stack)
      list(POP_FRONT _stack _cur)
      if(_cur IN_LIST _seen)
        continue()
      endif()
      list(APPEND _seen "${_cur}")
      if(_cur STREQUAL "${INFERX_ANL_FORBIDDEN}")
        message(FATAL_ERROR
          "dependency direction violated: ${_root} (transitively) links "
          "${INFERX_ANL_FORBIDDEN}; the engine must not depend on the "
          "server library (docs/server_design.md §3.5)")
      endif()
      if(NOT TARGET "${_cur}")
        continue()
      endif()
      get_target_property(_libs "${_cur}" LINK_LIBRARIES)
      get_target_property(_ilibs "${_cur}" INTERFACE_LINK_LIBRARIES)
      foreach(_dep IN LISTS _libs ITEMS ${_ilibs})
        if(NOT _dep)
          continue()
        endif()
        string(REGEX REPLACE "^\\$<LINK_ONLY:(.+)>$" "\\1" _dep "${_dep}")
        if(TARGET "${_dep}")
          list(APPEND _stack "${_dep}")
        endif()
      endforeach()
    endwhile()
  endforeach()
endfunction()
