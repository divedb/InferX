#ifndef INFERX_SERVER_STREAM_DETOKENIZER_H_
#define INFERX_SERVER_STREAM_DETOKENIZER_H_

#include <memory>
#include <span>
#include <string>

#include "inferx/tokenizer/id.h"
#include "inferx/tokenizer/tokenizer.h"

namespace inferx::server {

/// \brief Incremental detokenizer for streaming output
///        (docs/design_review.md §5.6): each Feed decodes one engine
///        token batch and emits only complete UTF-8 text — a trailing
///        incomplete byte sequence (a multi-byte character split across
///        deltas) stays buffered until a later batch completes it.
///
/// Special tokens are always skipped. Single-threaded: one instance is
/// owned by one session's coroutine frame.
class StreamDetokenizer {
 public:
  /// \param tokenizer The decode-side tokenizer (the pool's
  ///        DecodeTokenizerForCurrentThread instance).
  explicit StreamDetokenizer(std::shared_ptr<Tokenizer> tokenizer);

  /// \brief Decodes `tokens` and returns newly completed text — ""
  ///        when the decoded tail still ends mid-character.
  std::string Feed(std::span<const TokenId> tokens);

  /// \brief Emits the retained bytes verbatim (stream end, e.g. a
  ///        max_tokens cut mid-character); normally "".
  std::string Flush();

 private:
  std::shared_ptr<Tokenizer> tokenizer_;
  /// Decoded bytes withheld pending a complete UTF-8 boundary.
  std::string pending_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_STREAM_DETOKENIZER_H_
