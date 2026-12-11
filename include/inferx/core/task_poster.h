#ifndef INFERX_CORE_TASK_POSTER_H_
#define INFERX_CORE_TASK_POSTER_H_

#include <functional>

namespace inferx {

/// \brief Event-loop abstraction: post work (and arm timers) onto some
///        execution context without importing any framework header.
///
/// Framework-free producers (the engine's client services, the
/// tokenizer pool) use it to resume consumers on their own event loop;
/// the serving layer constructs it over the handler's coro_io loop
/// (docs/server_design.md §2). Formerly part of serving_types.h.
struct TaskPoster {
  std::function<void(std::function<void()>)> post;
  std::function<void(std::function<void()>, double delay_seconds)> post_after;
};

}  // namespace inferx

#endif  // INFERX_CORE_TASK_POSTER_H_
