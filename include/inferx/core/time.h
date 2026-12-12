#ifndef INFERX_CORE_TIME_H_
#define INFERX_CORE_TIME_H_

#include <chrono>
#include <cstdint>

namespace inferx {

/// \brief Wall-clock seconds since the epoch (response `created`
///        fields).
inline std::int64_t NowUnixSeconds() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

}  // namespace inferx

#endif  // INFERX_CORE_TIME_H_
