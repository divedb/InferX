#ifndef INFERX_SERVER_DETOKENIZER_H_
#define INFERX_SERVER_DETOKENIZER_H_

#include <cstddef>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "inferx/tokenizer/tokenizer.h"

namespace inferx::server {

/// \brief Suffix window kept back from emission so that text split across
///        token boundaries (multibyte UTF-8, byte-level BPE piece merges)
///        stabilizes before it is sent. A multibyte character spans at most
///        4 byte-tokens; 16 covers merges with margin.
inline constexpr std::size_t kDecodeWindow = 16;

/// \brief Incremental detokenizer built only on the public Tokenizer
///        interface (docs/server_design.md §5.5).
///
/// Emits only text that is stable against future tokens: after each Push,
/// the delta is the part of Decode(tokens) that the decode of the prefix
/// without the retained suffix window already agrees on. Flush emits
/// everything, making the concatenation of all deltas plus the flushed
/// remainder exactly equal Decode(all_tokens, skip_special_tokens).
///
/// Cost: two Decode calls per Push over at most n tokens (string-building
/// dominated; bounded by max_tokens, so O(n^2) bytes worst case with a
/// small constant — measured in microseconds for typical completions).
///
/// Threading: not thread-safe; owned by a RequestSession and used only on
/// its pinned frontend loop.
class IncrementalDetokenizer {
 public:
  /// \param skip_special_tokens Passed to every Decode call; true removes
  ///                           special tokens from the output text.
  explicit IncrementalDetokenizer(bool skip_special_tokens = true)
      : skip_special_tokens_(skip_special_tokens) {}

  /// \brief Appends `tokens`; writes newly stabilized text to `delta`
  ///        (possibly empty). Uses only the supplied tokenizer.
  ///        `delta` may be null; tokens and stable text are still updated.
  void Push(absl::Span<const TokenId> tokens, const Tokenizer& tokenizer,
            std::string* delta);

  /// \brief Finalizes and returns all remaining held-back text. The
  ///        session calls this exactly once, at the terminal event.
  std::string Flush(const Tokenizer& tokenizer);

  /// \brief Text emitted so far (stable prefix only). This is the
  ///        stop-string search domain.
  const std::string& text() const noexcept { return emitted_; }

  /// \brief All tokens accepted so far.
  absl::Span<const TokenId> tokens() const noexcept {
    return absl::MakeConstSpan(tokens_);
  }

  /// \brief Number of bytes emitted so far (for output byte caps).
  std::size_t emitted_bytes() const noexcept { return emitted_.size(); }

 private:
  std::vector<TokenId> tokens_;
  std::string emitted_;
  bool skip_special_tokens_;
};

}  // namespace inferx::server

#endif  // INFERX_SERVER_DETOKENIZER_H_
