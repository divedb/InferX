/* Minimal e2fsprogs-libuuid-compatible shim (RFC 4122 v4), header-only.
 *
 * The system carries libuuid's runtime but no development package, and no
 * network is available to vendor the real one. Drogon's Linux path uses
 * only `uuid_t` and `uuid_generate()` (lib/src/Utilities.cc) and includes
 * <uuid.h> flat, matching how its FindUUID module exposes e2fsprogs'
 * /usr/include/uuid. Everything is `inline extern "C"` so the header is
 * self-contained; FindUUID.cmake exposes it as the imported INTERFACE
 * target UUID_lib.
 */
#ifndef INFERX_UUID_SHIM_UUID_H_
#define INFERX_UUID_SHIM_UUID_H_

#include <cstdio>
#include <cstring>
#include <random>

#ifdef __cplusplus
extern "C" {
#endif

typedef unsigned char uuid_t[16];

#ifdef __cplusplus
#define INFERX_UUID_INLINE inline
#else
#define INFERX_UUID_INLINE
#endif

/* Generates a random (version 4) UUID into `uu`. */
INFERX_UUID_INLINE void uuid_generate(uuid_t uu) {
  static thread_local std::mt19937_64 engine{std::random_device{}()};
  for (size_t i = 0; i < 16; i += sizeof(uint64_t)) {
    uint64_t v = engine();
    std::memcpy(uu + i, &v, sizeof(v));
  }
  /* RFC 4122 version 4: version bits 0100, variant bits 10xx. */
  uu[6] = static_cast<unsigned char>((uu[6] & 0x0f) | 0x40);
  uu[8] = static_cast<unsigned char>((uu[8] & 0x3f) | 0x80);
}

/* Formats `uu` as "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx" into `out`
 * (must hold at least 37 bytes). */
INFERX_UUID_INLINE void uuid_unparse_lower(const uuid_t uu, char* out) {
  std::snprintf(out, 37,
                "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                "%02x%02x%02x%02x%02x%02x",
                uu[0], uu[1], uu[2], uu[3], uu[4], uu[5], uu[6], uu[7],
                uu[8], uu[9], uu[10], uu[11], uu[12], uu[13], uu[14],
                uu[15]);
}

INFERX_UUID_INLINE void uuid_unparse_upper(const uuid_t uu, char* out) {
  std::snprintf(out, 37,
                "%02X%02X%02X%02X-%02X%02X-%02X%02X-%02X%02X-"
                "%02X%02X%02X%02X%02X%02X",
                uu[0], uu[1], uu[2], uu[3], uu[4], uu[5], uu[6], uu[7],
                uu[8], uu[9], uu[10], uu[11], uu[12], uu[13], uu[14],
                uu[15]);
}

INFERX_UUID_INLINE void uuid_unparse(const uuid_t uu, char* out) {
  uuid_unparse_lower(uu, out);
}

/* Parses a 36-character UUID string; returns 0 on success, -1 on error. */
INFERX_UUID_INLINE int uuid_parse(const char* in, uuid_t uu) {
  if (in == nullptr) return -1;
  unsigned int bytes[16];
  int n = std::sscanf(in,
                      "%2x%2x%2x%2x-%2x%2x-%2x%2x-%2x%2x-%2x%2x%2x%2x%2x%2x",
                      &bytes[0], &bytes[1], &bytes[2], &bytes[3], &bytes[4],
                      &bytes[5], &bytes[6], &bytes[7], &bytes[8], &bytes[9],
                      &bytes[10], &bytes[11], &bytes[12], &bytes[13],
                      &bytes[14], &bytes[15]);
  if (n != 16) return -1;
  for (int i = 0; i < 16; ++i) uu[i] = static_cast<unsigned char>(bytes[i]);
  return 0;
}

INFERX_UUID_INLINE void uuid_clear(uuid_t uu) { std::memset(uu, 0, 16); }

INFERX_UUID_INLINE int uuid_is_null(const uuid_t uu) {
  for (int i = 0; i < 16; ++i)
    if (uu[i] != 0) return 0;
  return 1;
}

INFERX_UUID_INLINE void uuid_copy(uuid_t dst, const uuid_t src) {
  std::memcpy(dst, src, 16);
}

#ifdef __cplusplus
}
#endif

#endif /* INFERX_UUID_SHIM_UUID_H_ */
