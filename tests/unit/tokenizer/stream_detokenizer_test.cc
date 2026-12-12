#include "inferx/tokenizer/stream_detokenizer.h"

#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "fake_tokenizer.h"

namespace inferx {
namespace {

StreamDetokenizer MakeDetokenizer(std::vector<std::string> pieces) {
  return StreamDetokenizer(
      std::make_shared<FakeTokenizer>(std::move(pieces)));
}

std::string Feed(StreamDetokenizer& detok, std::initializer_list<TokenId> ids) {
  const std::vector<TokenId> tokens(ids);
  return detok.Feed(tokens);
}

TEST(StreamDetokenizerTest, PassesCompleteTextThrough) {
  auto detok = MakeDetokenizer({"a", "b", "c"});
  EXPECT_EQ(Feed(detok, {0, 1, 2}), "abc");
  EXPECT_EQ(detok.Flush(), "");
}

TEST(StreamDetokenizerTest, HoldsMultibyteTailUntilComplete) {
  // "中" is U+4E2D = E4 B8 AD, split one byte per token.
  auto detok = MakeDetokenizer({std::string("\xe4", 1),
                                std::string("\xb8", 1),
                                std::string("\xad", 1)});
  EXPECT_EQ(Feed(detok, {0}), "");    // "\xe4": incomplete lead byte.
  EXPECT_EQ(Feed(detok, {1}), "");    // "\xe4\xb8": still incomplete.
  EXPECT_EQ(Feed(detok, {2}), "中");  // "\xad" completes the character.
  EXPECT_EQ(detok.Flush(), "");
}

TEST(StreamDetokenizerTest, EmitsCompletePrefixWhileHoldingTail) {
  auto detok = MakeDetokenizer({"ab", "\xef", "\xbc", "\x9f"});
  // "ab" is complete; "\xef\xbc" is ？ (U+FF1F) minus its last byte.
  EXPECT_EQ(Feed(detok, {0, 1, 2}), "ab");
  EXPECT_EQ(Feed(detok, {3}), "？");
  EXPECT_EQ(detok.Flush(), "");
}

TEST(StreamDetokenizerTest, FourByteCharacterSplitAcrossBatches) {
  // "😀" is U+1F600 = F0 9F 98 80, spread over four tokens.
  auto detok = MakeDetokenizer({std::string("\xf0", 1), std::string("\x9f", 1),
                                std::string("\x98", 1), std::string("\x80", 1)});
  EXPECT_EQ(Feed(detok, {0}), "");
  EXPECT_EQ(Feed(detok, {1}), "");
  EXPECT_EQ(Feed(detok, {2}), "");
  EXPECT_EQ(Feed(detok, {3}), "😀");
  EXPECT_EQ(detok.Flush(), "");
}

TEST(StreamDetokenizerTest, DeltaAndFlushConcatenateToFullDecode) {
  auto detok = MakeDetokenizer({"he", std::string("\xe4", 1),
                                std::string("\xb8", 1),
                                std::string("\xad", 1), "llo"});
  std::string out;
  out += Feed(detok, {0, 1});
  out += Feed(detok, {2});
  out += Feed(detok, {3, 4});
  out += detok.Flush();
  EXPECT_EQ(out, "he中llo");
}

TEST(StreamDetokenizerTest, MalformedBytesPassThroughWithoutLatching) {
  // A continuation byte with no lead byte is malformed: it passes
  // through verbatim instead of being retained forever.
  auto detok = MakeDetokenizer({std::string("\x80", 1), std::string("\x80", 1)});
  EXPECT_EQ(Feed(detok, {0}), "\x80");
  EXPECT_EQ(Feed(detok, {1}), "\x80");
  EXPECT_EQ(detok.Flush(), "");
}

TEST(StreamDetokenizerTest, FlushEmitsIncompleteUtf8TailExactlyOnce) {
  const std::string tail("\xe4\xb8", 2);
  auto detok = MakeDetokenizer({"a", tail});
  EXPECT_EQ(Feed(detok, {0, 1}), "a");
  EXPECT_EQ(detok.Flush(), tail);
  EXPECT_TRUE(detok.Flush().empty());
}

TEST(StreamDetokenizerTest, FlushAfterCompleteEmissionIsEmpty) {
  auto detok = MakeDetokenizer({"hi", " there"});
  EXPECT_EQ(Feed(detok, {0, 1}), "hi there");
  EXPECT_EQ(detok.Flush(), "");
}

}  // namespace
}  // namespace inferx
