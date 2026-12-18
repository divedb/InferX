#pragma once

#include <coroutine>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "inferx/config/model_config.h"
#include "inferx/core/task_poster.h"
#include "inferx/tokenizer/prompt.h"
#include "inferx/tokenizer/stream_detokenizer.h"
#include "inferx/tokenizer/vocab_info.h"

namespace inferx {

class TokenizerPool;
class TokenizerService;

/// Await immediately and keep the service, coroutine and event loop alive
/// until resumption. A rejected request completes inline.
class EncodeAwaitable {
 public:
  EncodeAwaitable(const EncodeAwaitable&) = delete;
  EncodeAwaitable& operator=(const EncodeAwaitable&) = delete;
  EncodeAwaitable(EncodeAwaitable&&) = default;

  bool await_ready() const noexcept { return false; }
  bool await_suspend(std::coroutine_handle<> waiter);
  StatusOr<std::vector<TokenId>> await_resume() { return std::move(result_); }

 private:
  friend class TokenizerService;
  EncodeAwaitable(TokenizerService& service, Prompt prompt, TaskPoster poster,
                  EncodeOptions options)
      : service_(service),
        prompt_(std::move(prompt)),
        poster_(std::move(poster)),
        options_(options) {}

  TokenizerService& service_;
  Prompt prompt_;
  TaskPoster poster_;
  EncodeOptions options_;
  StatusOr<std::vector<TokenId>> result_{std::vector<TokenId>{}};
};

/// Shared by inference sessions and standalone tokenization endpoints.
/// The owner stops the service after draining all clients.
class TokenizerService {
 public:
  static StatusOr<std::shared_ptr<TokenizerService>> Create(
      const ModelConfig& model, std::size_t workers, std::size_t queue_limit);
  static StatusOr<std::shared_ptr<TokenizerService>> CreateForTest(
      std::shared_ptr<Tokenizer> tokenizer, std::size_t queue_limit);

  ~TokenizerService();
  TokenizerService(const TokenizerService&) = delete;
  TokenizerService& operator=(const TokenizerService&) = delete;

  /// \brief Encodes a prompt on a pool worker and resumes the awaiting
  ///        coroutine through `poster`.
  ///
  /// `options` applies to TextPrompt; a ChatPrompt is always rendered and
  /// encoded without adding special tokens, and a TokensPrompt passes
  /// through after range validation.
  [[nodiscard]] EncodeAwaitable EncodeAsync(Prompt prompt, TaskPoster poster,
                                            EncodeOptions options = {});
  StatusOr<std::string> Decode(std::span<const TokenId> ids,
                               bool skip_special_tokens = true);
  /// Use the decoder on its creating thread for one generation session.
  StatusOr<StreamDetokenizer> CreateStreamDetokenizer();
  [[nodiscard]] VocabInfo vocab_info() const;

  /// Reject new work and drain accepted requests. Posted continuations
  /// still run on the caller's event loop.
  void RequestStop();
  void WaitStopped();

 private:
  friend class EncodeAwaitable;
  explicit TokenizerService(std::unique_ptr<TokenizerPool> pool);
  std::unique_ptr<TokenizerPool> pool_;
};

}  // namespace inferx
