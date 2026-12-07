#ifndef INFERX_SERVER_TOKENIZER_POOL_H_
#define INFERX_SERVER_TOKENIZER_POOL_H_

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
#include "inferx/tokenizer/tokenizer.h"

namespace inferx::server {

/// \brief One prompt-preparation job. Exactly one payload is populated:
///        `messages_json` for chat completions (rendered through the chat
///        template first), `text` for raw completions prompts.
struct TokenizeJob {
  std::string text;                  ///< Raw prompt (completions).
  std::string messages_json;         ///< Chat messages array, serialized.
  ChatTemplateOptions chat_options;  ///< Template flags/tools/override.
  EncodeOptions encode_options;      ///< Special-token handling.

  /// \brief Called exactly once, ON A POOL WORKER THREAD, with the prompt
  ///        token ids. Callers must marshal back to their own execution
  ///        context (the HTTP layer's awaiter does).
  std::function<void(StatusOr<std::vector<TokenId>>)> on_done;
};

/// \brief Bounded prompt-tokenization pool plus per-IO-loop decode
///        instances (docs/server_design.md §5.4).
///
/// HFTokenizer instances are single-thread per instance (the Rust handle
/// keeps mutable per-call state), so each prompt worker owns a private
/// instance loaded from the same directory, and one extra instance is
/// provided per Drogon IO loop for decode-side work (session drains).
///
/// Submit is non-blocking; the queue bound is
/// ServerConfig::tokenizer_queue_limit.
class TokenizerPool {
 public:
  /// \brief Loads `prompt_workers + decode_instances` tokenizer instances
  ///        from ModelConfig::ResolvedTokenizerDir() and starts the
  ///        workers.
  static StatusOr<std::unique_ptr<TokenizerPool>> Create(
      const ModelConfig& model, std::size_t prompt_workers,
      std::size_t queue_limit, std::size_t decode_instances);

  /// \brief Test seam: builds a pool over pre-constructed instances. The
  ///        first instance also provides the primary metadata.
  static StatusOr<std::unique_ptr<TokenizerPool>> CreateWithTokenizers(
      std::vector<std::shared_ptr<Tokenizer>> prompt_instances,
      std::vector<std::shared_ptr<Tokenizer>> decode_instances,
      std::size_t queue_limit);

  ~TokenizerPool();

  TokenizerPool(const TokenizerPool&) = delete;
  TokenizerPool& operator=(const TokenizerPool&) = delete;

  /// \brief Enqueues a job. Returns ResourceExhausted synchronously when
  ///        the queue is full (mapped to 503 by the handler).
  Status Submit(TokenizeJob job);  // Any thread.

  /// \brief Decode-side tokenizer for IO-loop `index` (each index gets a
  ///        distinct instance; index == drogon's getCurrentThreadIndex()).
  std::shared_ptr<Tokenizer> DecodeTokenizer(std::size_t index) const;

  /// \brief Metadata accessors from the primary instance (identical across
  ///        instances — same directory).
  std::optional<int64_t> ModelMaxLength() const;
  std::optional<TokenId> EosTokenId() const;

 private:
  TokenizerPool(std::shared_ptr<Tokenizer> primary,
                std::size_t queue_limit);
  void WorkerLoop(std::shared_ptr<Tokenizer> tokenizer);
  void Process(TokenizeJob& job, const Tokenizer& tokenizer);
  Status EnqueueLocked(TokenizeJob job) ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_);

  mutable absl::Mutex mu_;
  std::deque<TokenizeJob> queue_ ABSL_GUARDED_BY(mu_);
  bool stopped_ ABSL_GUARDED_BY(mu_) = false;
  const std::size_t queue_limit_;
  std::shared_ptr<Tokenizer> primary_;
  std::vector<std::shared_ptr<Tokenizer>> decode_;
  std::vector<std::thread> workers_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_TOKENIZER_POOL_H_
