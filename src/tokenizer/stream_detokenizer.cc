#include "inferx/tokenizer/stream_detokenizer.h"

#include <cstddef>
#include <string_view>
#include <utility>

namespace inferx {
namespace {

/// \brief Length of the longest prefix of `bytes` that ends on a
///        complete UTF-8 character boundary.
///
/// Malformed input (a stray continuation byte, an invalid lead, a
/// continuation run with no lead byte) counts as complete: garbage
/// passes through instead of latching the stream forever.
std::size_t Utf8CompletePrefix(std::string_view bytes) {
  const auto* s = reinterpret_cast<const unsigned char*>(bytes.data());
  const std::size_t n = bytes.size();
  if (n == 0) return 0;

  // The trailing character's lead byte: back up over continuation
  // bytes (10xxxxxx) — a valid sequence has at most three.
  std::size_t lead = n - 1;
  while (lead > 0 && (s[lead] & 0xC0) == 0x80 && n - lead < 4) --lead;

  const unsigned char head = s[lead];
  std::size_t expect;
  if (head < 0x80) return n;        // ASCII last byte: complete.
  if (head < 0xC0) return n;        // Lone continuation: malformed.
  else if (head < 0xE0) expect = 2;
  else if (head < 0xF0) expect = 3;
  else if (head < 0xF8) expect = 4;
  else return n;                    // 0xF8..0xFF: invalid lead.
  return n - lead >= expect ? n : lead;
}

}  // namespace

StreamDetokenizer::StreamDetokenizer(std::shared_ptr<Tokenizer> tokenizer)
    : tokenizer_(std::move(tokenizer)) {}

std::string StreamDetokenizer::Feed(std::span<const TokenId> tokens) {
  pending_ += tokenizer_->Decode(tokens, /*skip_special_tokens=*/true);
  const std::size_t emit = Utf8CompletePrefix(pending_);
  std::string out = pending_.substr(0, emit);
  pending_.erase(0, emit);
  return out;
}

std::string StreamDetokenizer::Flush() {
  return std::exchange(pending_, std::string{});
}

}  // namespace inferx
