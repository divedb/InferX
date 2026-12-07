#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "fake_tokenizer.h"
#include "server/detokenizer.h"

namespace inferx::server {
namespace {

/// True when `s` ends on a UTF-8 character boundary (its final character
/// is complete).
bool EndsOnCharBoundary(const std::string& s) {
  if (s.empty()) return true;
  std::size_t i = s.size() - 1;
  std::size_t back = 0;
  while (back < 3 && i > 0 &&
         (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) {
    --i;
    ++back;
  }
  const unsigned char lead = static_cast<unsigned char>(s[i]);
  std::size_t length = 1;
  if ((lead & 0xE0) == 0xC0) {
    length = 2;
  } else if ((lead & 0xF0) == 0xE0) {
    length = 3;
  } else if ((lead & 0xF8) == 0xF0) {
    length = 4;
  }
  return length == back + 1;
}

std::string PushAll(IncrementalDetokenizer& detok, const Tokenizer& tokenizer,
                    const std::vector<std::vector<TokenId>>& batches) {
  std::string emitted;
  for (const auto& batch : batches) {
    std::string delta;
    detok.Push(absl::MakeConstSpan(batch), tokenizer, &delta);
    emitted += delta;
    EXPECT_TRUE(EndsOnCharBoundary(emitted))
        << "emitted text ends mid-character";
  }
  return emitted;
}

TEST(DetokenizerTest, DeltaPlusFlushEqualsFullDecode) {
  FakeTokenizer tokenizer;
  IncrementalDetokenizer detok;
  const std::vector<std::vector<TokenId>> batches = {
      {72, 101, 108}, {108, 111}, {32, 119, 111}, {114, 108, 100}};
  const std::string emitted = PushAll(detok, tokenizer, batches);
  const std::string flushed = detok.Flush(tokenizer);
  std::vector<TokenId> all;
  for (const auto& batch : batches) all.insert(all.end(), batch.begin(), batch.end());
  EXPECT_EQ(emitted + flushed, tokenizer.Decode(absl::MakeConstSpan(all)));
}

TEST(DetokenizerTest, HoldsBackWindowTokens) {
  FakeTokenizer tokenizer;
  IncrementalDetokenizer detok;
  const std::vector<TokenId> batch = {72, 101, 108, 108, 111};
  std::string delta;
  detok.Push(absl::MakeConstSpan(batch), tokenizer, &delta);
  // With 5 tokens and a 16-token window nothing may stabilize yet.
  EXPECT_TRUE(delta.empty());
  EXPECT_EQ(detok.Flush(tokenizer), "Hello");
}

TEST(DetokenizerTest, NullDeltaStillUpdatesStableText) {
  FakeTokenizer tokenizer;
  IncrementalDetokenizer detok;
  const std::vector<TokenId> tokens(kDecodeWindow + 1, 97);
  detok.Push(absl::MakeConstSpan(tokens), tokenizer, nullptr);
  EXPECT_EQ(detok.text(), "a");
  EXPECT_EQ(detok.tokens().size(), tokens.size());
  EXPECT_EQ(detok.Flush(tokenizer), std::string(kDecodeWindow, 'a'));
  EXPECT_EQ(detok.text(), std::string(tokens.size(), 'a'));
}

TEST(DetokenizerTest, NeverEmitsPartialUtf8) {
  // "好" is U+597D = E5 A5 BD; split it across two tokens.
  FakeTokenizer tokenizer({"a", std::string("\xe5\xa5", 2),
                           std::string("\xbd", 1), "b"});
  IncrementalDetokenizer detok;
  // Push enough trailing tokens to force the split pair into the stable
  // region.
  std::string emitted;
  for (int i = 0; i < 40; ++i) {
    std::vector<TokenId> batch = {0, 1, 2};  // "a" + partial bytes.
    if (i % 2 == 1) batch.push_back(3);      // "b" completes the region.
    std::string delta;
    detok.Push(absl::MakeConstSpan(batch), tokenizer, &delta);
    emitted += delta;
    // No delta may end inside the 3-byte character.
    EXPECT_TRUE(EndsOnCharBoundary(emitted));
  }
  const std::string flushed = detok.Flush(tokenizer);
  EXPECT_EQ(emitted + flushed, detok.text());
  // The full text contains the complete character.
  EXPECT_NE(detok.text().find("\xe5\xa5\xbd"), std::string::npos);
}

}  // namespace
}  // namespace inferx::server
