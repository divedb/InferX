# FindUUID.cmake — uuid for drogon on Linux.
#
# Drogon's CMakeLists calls `find_package(UUID REQUIRED)` and links
# `UUID_lib`. Prefer the real system package when present
# (`sudo apt install uuid-dev`); this module falls back to the small
# header-only shim in cmake/uuid_shim (RFC 4122 v4 over std::mt19937_64)
# when the system has no development files.
#
# Defines:
#   UUID_lib / UUID_INCLUDE_DIRS / UUID_LIBRARIES / UUID_FOUND

set(INFERX_UUID_SHIM_DIR "${CMAKE_CURRENT_LIST_DIR}/uuid_shim")

find_path(UUID_h_dir uuid.h
  PATHS /usr/include/uuid
  NO_DEFAULT_PATH)
find_library(UUID_lib_path uuid)

if(UUID_h_dir AND UUID_lib_path)
  set(UUID_FOUND TRUE)
  if(NOT TARGET UUID_lib)
    add_library(UUID_lib UNKNOWN IMPORTED)
    set_target_properties(UUID_lib PROPERTIES
      IMPORTED_LOCATION "${UUID_lib_path}"
      INTERFACE_INCLUDE_DIRECTORIES "/usr/include/uuid")
  endif()
  set(UUID_INCLUDE_DIRS "/usr/include/uuid")
  set(UUID_LIBRARIES UUID_lib)
  return()
endif()

# Fallback: header-only shim, exposed as an imported INTERFACE target
# (INTERFACE so drogon's try_compile generation needs no artifact location).
set(UUID_FOUND TRUE)

if(NOT TARGET UUID_lib)
  add_library(UUID_lib INTERFACE IMPORTED)
  set_target_properties(UUID_lib PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${INFERX_UUID_SHIM_DIR}/include")
endif()

set(UUID_INCLUDE_DIRS "${INFERX_UUID_SHIM_DIR}/include")
set(UUID_LIBRARIES UUID_lib)
