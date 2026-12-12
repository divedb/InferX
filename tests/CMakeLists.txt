include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://codeload.github.com/google/googletest/tar.gz/v1.15.2
  URL_HASH SHA256=7b42b4d6ed48810c5362c265a17faebe90dc2373c885e5216439d37927f02926
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# CPU execution and queue controls shared by engine and HTTP tests.
add_library(inferx_test_core STATIC support/test_core.cc)
target_include_directories(inferx_test_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/support)
target_link_libraries(inferx_test_core PUBLIC inferx::engine)

add_subdirectory(unit)
add_subdirectory(integration)
add_subdirectory(regression)
add_subdirectory(server)
