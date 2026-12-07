#ifndef INFERX_SERVER_HTTP_TOKENIZE_AWAITER_H_
#define INFERX_SERVER_HTTP_TOKENIZE_AWAITER_H_

#include <coroutine>
#include <utility>
#include <vector>

#include "trantor/net/EventLoop.h"
#include "inferx/core/status.h"
#include "server/tokenizer_pool.h"
#include "inferx/tokenizer/id.h"

namespace inferx::server::http {

/// \brief Co_awaits a TokenizerPool round trip: submits the job on
///        suspension and resumes the coroutine on `loop` when a worker
///        finishes it (docs/server_design.md §4.4).
///
/// The awaiter lives in the handler coroutine's frame; the posted lambda
/// captures `this`, which stays valid until the coroutine resumes and
/// destroys the frame — exactly the resume's lifetime.
class TokenizeAwaiter {
 public:
  TokenizeAwaiter(TokenizerPool* pool, trantor::EventLoop* loop,
                  TokenizeJob job)
      : pool_(pool), loop_(loop), job_(std::move(job)) {}

  TokenizeAwaiter(const TokenizeAwaiter&) = delete;
  TokenizeAwaiter& operator=(const TokenizeAwaiter&) = delete;

  bool await_ready() const noexcept { return false; }

  bool await_suspend(std::coroutine_handle<> waiter) {
    job_.on_done = [this, loop = loop_](StatusOr<std::vector<TokenId>> result) {
      // Pool worker thread → marshal the result onto the pinned loop.
      loop->queueInLoop([this, r = std::move(result)]() mutable {
        result_ = std::move(r);
        waiter_.resume();
      });
    };
    const Status status = pool_->Submit(std::move(job_));
    if (!status.ok()) {
      result_ = std::move(status);  // Queue full: resume synchronously.
      return false;
    }
    waiter_ = waiter;
    return true;
  }

  StatusOr<std::vector<TokenId>> await_resume() { return std::move(result_); }

 private:
  TokenizerPool* pool_;
  trantor::EventLoop* loop_;
  TokenizeJob job_;
  StatusOr<std::vector<TokenId>> result_;
  std::coroutine_handle<> waiter_;
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_TOKENIZE_AWAITER_H_
