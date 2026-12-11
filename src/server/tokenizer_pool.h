#ifndef INFERX_SERVER_TOKENIZER_POOL_H_
#define INFERX_SERVER_TOKENIZER_POOL_H_

#include <coroutine>
#include <cstddef>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "absl/synchronization/mutex.h"
#include "inferx/config/model_config.h"
#include "inferx/core/status.h"
#include "inferx/core/task_poster.h"
#include "inferx/tokenizer/tokenizer.h"
#include "server/serving_types.h"

namespace inferx::server {

class TokenizerPool;

/// \brief One prompt-encoding job. Exactly one payload is populated:
///        `messages_json` for chat completions (rendered through the chat
///        template first), `text` for raw prompts.
struct EncodeJob {
  std::string text;                  ///< Raw prompt (completions).
  std::string messages_json;         ///< Chat messages array, serialized.
  ChatTemplateOptions chat_options;  ///< Template flags/tools/override.
  EncodeOptions encode_options;      ///< Special-token handling.

  /// \brief Called exactly once, ON A POOL WORKER THREAD, with the prompt
  ///        token ids. Callers must marshal back to their own execution
  ///        context (EncodeAwaitable does).
  std::function<void(StatusOr<std::vector<TokenId>>)> on_done;
};

/// \brief Bounded prompt-tokenization pool (docs/server_design.md §5).
///
/// Tokenizer instances are single-thread per instance (the Rust handle
/// keeps mutable per-call state), so each prompt worker owns a private
/// instance loaded from the same directory, and decode-side instances are
/// created lazily per calling thread.
///
/// Prompt encoding goes through the bounded queue (Submit/EncodeAsync);
/// decode is synchronous on the calling thread via
/// DecodeTokenizerForCurrentThread() because decode is fast and needs no
/// queueing.
class EncodeAwaitable;

class TokenizerPool {
 public:
  /// \brief Loads `workers` tokenizer instances from
  ///        ModelConfig::ResolvedTokenizerDir() and starts the workers.
  static StatusOr<std::unique_ptr<TokenizerPool>> Create(
      const ModelConfig& model, std::size_t workers,
      std::size_t queue_limit);

  /// \brief Test seam: builds a pool over pre-constructed instances. The
  ///        first instance also provides the metadata and serves as the
  ///        decode-side instance for every thread.
  static StatusOr<std::unique_ptr<TokenizerPool>> CreateForTest(
      std::vector<std::shared_ptr<Tokenizer>> instances,
      std::size_t queue_limit);

  ~TokenizerPool();

  TokenizerPool(const TokenizerPool&) = delete;
  TokenizerPool& operator=(const TokenizerPool&) = delete;

  /// \brief Enqueues a job. Returns ResourceExhausted synchronously when
  ///        the queue is full (mapped to 503 by the handler), or
  ///        FailedPrecondition once the pool is being destroyed.
  Status Submit(EncodeJob job);  // Any thread.

  /// \brief Coroutine facade over Submit. `co_await` suspends the calling
  ///        coroutine; the pool worker completes the job and the caller is
  ///        resumed on the event loop wrapped by \p poster.
  ///
  /// A synchronous Submit failure (queue full) resumes the caller
  /// immediately without ever suspending.
  EncodeAwaitable EncodeAsync(EncodeJob job, TaskPoster poster);

  /// \brief Decode-side tokenizer for the calling thread. Instances are
  ///        created lazily (one per thread) and cached; loading failures
  ///        are returned, not cached.
  StatusOr<std::shared_ptr<Tokenizer>> DecodeTokenizerForCurrentThread();

  /// \brief Vocabulary metadata from the primary instance (identical
  ///        across instances — same directory).
  VocabInfo vocab_info() const;

 private:
  /// Shared construction path: takes the prompt instances plus the
  /// per-thread decode-instance factory.
  static StatusOr<std::unique_ptr<TokenizerPool>> CreateForTestWithFactory(
      std::vector<std::shared_ptr<Tokenizer>> prompt_instances,
      std::function<StatusOr<std::shared_ptr<Tokenizer>>()> decode_factory,
      std::size_t queue_limit);

  TokenizerPool(std::shared_ptr<Tokenizer> primary,
                std::function<StatusOr<std::shared_ptr<Tokenizer>>()> factory,
                std::size_t queue_limit);

  void WorkerLoop(std::shared_ptr<Tokenizer> tokenizer);
  void Process(EncodeJob& job, const Tokenizer& tokenizer);
  Status EnqueueLocked(EncodeJob job) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  mutable absl::Mutex mu_;
  std::deque<EncodeJob> queue_ ABSL_GUARDED_BY(mu_);
  bool stopped_ ABSL_GUARDED_BY(mu_) = false;
  const std::size_t queue_limit_;
  std::shared_ptr<Tokenizer> primary_;
  /// Creates per-thread decode instances; on the Create() path this loads
  /// a fresh HFTokenizer, on the CreateForTest() path it hands out the
  /// shared test instance.
  std::function<StatusOr<std::shared_ptr<Tokenizer>>()> decode_factory_;
  std::vector<std::thread> workers_;
};

/// \brief The awaitable returned by TokenizerPool::EncodeAsync — the only
///        coroutine bridge in the serving stack.
///
/// await_suspend submits the job with a completion callback that stores
/// the result and re-pins the caller to the event loop wrapped by the
/// TaskPoster before resuming. The awaitable lives in the caller's
/// coroutine frame, which stays alive while suspended (Drogon keeps
/// handler coroutines alive until completion), so the worker-thread
/// callback may safely capture `this`.
class EncodeAwaitable {
 public:
  EncodeAwaitable(TokenizerPool* pool, EncodeJob job, TaskPoster poster)
      : pool_(pool), job_(std::move(job)), poster_(std::move(poster)) {}

  EncodeAwaitable(const EncodeAwaitable&) = delete;
  EncodeAwaitable& operator=(const EncodeAwaitable&) = delete;
  // async_simple's awaiter wrapper moves the awaiter by value.
  EncodeAwaitable(EncodeAwaitable&&) = default;
  EncodeAwaitable& operator=(EncodeAwaitable&&) = default;

  bool await_ready() const noexcept { return false; }

  bool await_suspend(std::coroutine_handle<> waiter);

  StatusOr<std::vector<TokenId>> await_resume() { return std::move(result_); }

 private:
  TokenizerPool* pool_;
  EncodeJob job_;
  TaskPoster poster_;
  StatusOr<std::vector<TokenId>> result_{std::vector<TokenId>{}};
};

inline bool EncodeAwaitable::await_suspend(std::coroutine_handle<> waiter) {
  job_.on_done = [this, waiter](StatusOr<std::vector<TokenId>> result) {
    result_ = std::move(result);
    poster_.post([waiter] { waiter.resume(); });
  };
  Status status = pool_->Submit(std::move(job_));
  if (!status.ok()) {
    result_ = status;
    return false;  // Never suspended; resume synchronously.
  }
  return true;
}

}  // namespace inferx::server

#endif  // INFERX_SERVER_TOKENIZER_POOL_H_
