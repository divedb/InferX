#include "server/detokenizer.h"

#include <algorithm>

namespace inferx::server {

namespace {

/// Longest common prefix length of two strings.
std::size_t CommonPrefixLength(const std::string& a, const std::string& b) {
  std::size_t limit = std::min(a.size(), b.size());
  std::size_t i = 0;
  while (i < limit && a[i] == b[i]) ++i;
  return i;
}

/// \brief Largest length <= `len` that falls on a UTF-8 character
///        boundary of `s` (a multibyte char split across tokens must not
///        be emitted partially into an SSE frame).
std::size_t TruncateToUtf8Boundary(const std::string& s, std::size_t len) {
  if (len >= s.size() || len == 0) return std::min(len, s.size());
  std::size_t i = len;
  // s[len] is a continuation byte (10xxxxxx) ⇒ len splits a character;
  // a UTF-8 sequence is at most 4 bytes.
  while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80 &&
         len - i < 4) {
    --i;
  }
  return i;
}

}  // namespace

void IncrementalDetokenizer::Push(absl::Span<const TokenId> tokens,
                                  const Tokenizer& tokenizer,
                                  std::string* delta) {
  if (delta != nullptr) delta->clear();
  if (tokens.empty()) return;
  tokens_.insert(tokens_.end(), tokens.begin(), tokens.end());

  // Nothing can stabilize while the whole sequence still fits in the
  // held-back window.
  if (tokens_.size() <= kDecodeWindow) return;

  const std::size_t stable_count = tokens_.size() - kDecodeWindow;
  const std::string stable = tokenizer.Decode(
      absl::MakeConstSpan(tokens_).subspan(0, stable_count),
      skip_special_tokens_);
  const std::string full = tokenizer.Decode(absl::MakeConstSpan(tokens_),
                                            skip_special_tokens_);

  // Emit the part of `full` that `stable` already confirms: everything up
  // to their common prefix (truncated to a UTF-8 boundary so a multibyte
  // character split across tokens is never emitted partially), beyond
  // what was emitted before.
  const std::size_t confirmed =
      TruncateToUtf8Boundary(full, CommonPrefixLength(stable, full));
  if (confirmed > emitted_.size()) {
    if (delta != nullptr) {
      delta->assign(full, emitted_.size(), confirmed - emitted_.size());
    }
    emitted_.assign(full, 0, confirmed);
  }
}

std::string IncrementalDetokenizer::Flush(const Tokenizer& tokenizer) {
  const std::string full =
      tokenizer.Decode(absl::MakeConstSpan(tokens_), skip_special_tokens_);
  if (full.size() <= emitted_.size()) return std::string();
  std::string remainder(full, emitted_.size(),
                        full.size() - emitted_.size());
  emitted_ = full;
  return remainder;
}

}  // namespace inferx::server
