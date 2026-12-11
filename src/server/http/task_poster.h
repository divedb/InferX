#ifndef INFERX_SERVER_HTTP_TASK_POSTER_H_
#define INFERX_SERVER_HTTP_TASK_POSTER_H_

#include <chrono>
#include <functional>
#include <memory>
#include <utility>

#include "asio.hpp"
#include "inferx/core/task_poster.h"
#include "ylt/coro_http/coro_http_server.hpp"

namespace inferx::server::http {

using cinatra::coro_http_request;
using cinatra::coro_http_response;
using cinatra::coro_http_connection;

/// \brief TaskPoster over the connection's coro_io executor:
///        schedule() maps to post; post_after arms an asio steady_timer
///        on the same executor (the executor's delayed schedule is
///        private, so go through its asio handle, which is public).
///        Both outlive the request (owned by the server's io_context
///        pool).
inline TaskPoster MakeTaskPoster(coro_http_connection* conn) {
  auto* executor = conn->get_executor();
  auto asio_executor = executor->get_asio_executor();
  TaskPoster poster;
  poster.post = [executor](std::function<void()> fn) {
    executor->schedule(std::move(fn));
  };
  poster.post_after = [asio_executor](std::function<void()> fn,
                                      double delay_seconds) {
    auto timer = std::make_shared<asio::steady_timer>(
        asio_executor,
        std::chrono::round<asio::steady_timer::duration>(
            std::chrono::duration<double>(delay_seconds)));
    timer->async_wait([timer, fn = std::move(fn)](const std::error_code& ec) {
      if (!ec) fn();
    });
  };
  return poster;
}

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_TASK_POSTER_H_
