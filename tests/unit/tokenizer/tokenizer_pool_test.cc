#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <memory>
#include <utility>
#include <vector>

#include "fake_tokenizer.h"
#include "tokenizer/tokenizer_pool.h"

namespace inferx {
namespace {

using ResultPromise =
    std::shared_ptr<std::promise<StatusOr<std::vector<TokenId>>>>;

ResultPromise MakePromise() {
  return std::make_shared<std::promise<StatusOr<std::vector<TokenId>>>>();
}

EncodeJob TextJob(std::string text, ResultPromise promise) {
  EncodeJob job;
  job.prompt = TextPrompt{std::move(text)};
  job.on_done = [promise](StatusOr<std::vector<TokenId>> result) {
    promise->set_value(std::move(result));
  };
  return job;
}

TEST(TokenizerPoolTest, EncodesTextJobs) {
  auto prompt = std::make_shared<FakeTokenizer>();
  auto pool = TokenizerPool::CreateForTest({prompt}, /*queue_limit=*/8);
  ASSERT_TRUE(pool.ok()) << pool.status();

  auto promise = MakePromise();
  auto future = promise->get_future();
  const Status submitted = (*pool)->Submit(TextJob("ab", promise));
  if (!submitted.ok()) promise->set_value(submitted);
  auto result = future.get();
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(result->size(), 2u);  // FakeTokenizer: one id per byte.
}

TEST(TokenizerPoolTest, ChatJobRendersTemplateWithoutSpecialTokens) {
  auto prompt = std::make_shared<FakeTokenizer>();
  auto pool = TokenizerPool::CreateForTest({prompt}, 8);
  ASSERT_TRUE(pool.ok()) << pool.status();

  auto promise = MakePromise();
  auto future = promise->get_future();
  EncodeJob job;
  job.prompt = ChatPrompt{R"([{"role":"user","content":"hi"}])"};
  job.on_done = [promise](StatusOr<std::vector<TokenId>> result) {
    promise->set_value(std::move(result));
  };
  const Status submitted = (*pool)->Submit(std::move(job));
  if (!submitted.ok()) promise->set_value(submitted);
  ASSERT_TRUE(future.get().ok());

  // The template ran with the exact messages, and the rendered prompt
  // was encoded WITHOUT adding special tokens (tokenizer.h contract).
  {
    std::lock_guard<std::mutex> lock(prompt->observations().mu);
    ASSERT_EQ(prompt->observations().templates.size(), 1u);
    EXPECT_NE(prompt->observations().templates[0].find("\"user\""),
              std::string::npos);
    ASSERT_FALSE(prompt->observations().add_special.empty());
    EXPECT_FALSE(prompt->observations().add_special.back());
  }
}

TEST(TokenizerPoolTest, TokensPromptPassesThroughWithoutEncoding) {
  auto prompt = std::make_shared<FakeTokenizer>();
  auto pool = TokenizerPool::CreateForTest({prompt}, 8);
  ASSERT_TRUE(pool.ok()) << pool.status();

  auto promise = MakePromise();
  auto future = promise->get_future();
  EncodeJob job;
  job.prompt = TokensPrompt{{1, 200, 255}};
  job.on_done = [promise](StatusOr<std::vector<TokenId>> result) {
    promise->set_value(std::move(result));
  };
  const Status submitted = (*pool)->Submit(std::move(job));
  if (!submitted.ok()) promise->set_value(submitted);
  auto result = future.get();
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, (std::vector<TokenId>{1, 200, 255}));
  // No Encode call ran: the id path skips the tokenizer.
  EXPECT_TRUE(prompt->observations().add_special.empty());
}

TEST(TokenizerPoolTest, TokensPromptRejectsOutOfRangeIds) {
  auto prompt = std::make_shared<FakeTokenizer>();  // ids 0..255.
  auto pool = TokenizerPool::CreateForTest({prompt}, 8);
  ASSERT_TRUE(pool.ok()) << pool.status();

  auto expect_rejected = [&](std::vector<TokenId> ids) {
    auto promise = MakePromise();
    auto future = promise->get_future();
    EncodeJob job;
    job.prompt = TokensPrompt{std::move(ids)};
    job.on_done = [promise](StatusOr<std::vector<TokenId>> result) {
      promise->set_value(std::move(result));
    };
    const Status submitted = (*pool)->Submit(std::move(job));
    if (!submitted.ok()) promise->set_value(submitted);
    EXPECT_EQ(future.get().status().code(),
              absl::StatusCode::kInvalidArgument);
  };
  expect_rejected({-1});
  expect_rejected({256});
  expect_rejected({});
}

TEST(TokenizerPoolTest, QueueBoundRejectsAndShutdownDrainsAcceptedJobs) {
  using namespace std::chrono_literals;
  std::promise<void> started;
  std::promise<void> release;
  auto unblock = release.get_future().share();
  auto pool = TokenizerPool::CreateForTest({std::make_shared<FakeTokenizer>()}, 1);
  ASSERT_TRUE(pool.ok()) << pool.status();

  // Hold the only worker so the capacity check cannot race a dequeue.
  EncodeJob first;
  first.prompt = TextPrompt{"a"};
  first.on_done = [&](auto result) {
    EXPECT_TRUE(result.ok());
    started.set_value();
    unblock.wait_for(5s);
  };
  ASSERT_TRUE((*pool)->Submit(std::move(first)).ok());
  ASSERT_EQ(started.get_future().wait_for(5s), std::future_status::ready);
  auto second = MakePromise();
  auto done = second->get_future();
  EXPECT_TRUE((*pool)->Submit(TextJob("b", second)).ok());
  EXPECT_EQ((*pool)->Submit(TextJob("c", MakePromise())).code(),
            absl::StatusCode::kResourceExhausted);
  release.set_value();
  pool->reset();
  ASSERT_EQ(done.wait_for(0s), std::future_status::ready);
  auto result = done.get();
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_EQ(*result, std::vector<TokenId>{98});
}

TEST(TokenizerPoolTest, DecodeUsesTheSharedTestInstance) {
  auto prompt = std::make_shared<FakeTokenizer>();
  auto pool = TokenizerPool::CreateForTest({prompt}, 8);
  ASSERT_TRUE(pool.ok()) << pool.status();

  // CreateForTest hands every thread the same decode instance.
  auto tokenizer = (*pool)->DecodeTokenizerForCurrentThread();
  ASSERT_TRUE(tokenizer.ok()) << tokenizer.status();
  EXPECT_EQ(tokenizer->get(), prompt.get());
  // Repeated calls return the cached instance.
  auto again = (*pool)->DecodeTokenizerForCurrentThread();
  ASSERT_TRUE(again.ok()) << again.status();
  EXPECT_EQ(again->get(), prompt.get());

  const std::vector<TokenId> ids{97, 98};  // bytes 'a', 'b'.
  EXPECT_EQ((*tokenizer)->Decode(ids), "ab");
}

TEST(TokenizerPoolTest, VocabInfoFromPrimary) {
  auto prompt = std::make_shared<FakeTokenizer>();
  prompt->SetEos(7);
  auto pool = TokenizerPool::CreateForTest({prompt}, 8);
  ASSERT_TRUE(pool.ok()) << pool.status();

  const VocabInfo vocab = (*pool)->vocab_info();
  EXPECT_EQ(vocab.max_token_id, prompt->MaxTokenId());
  ASSERT_TRUE(vocab.eos_token_id.has_value());
  EXPECT_EQ(*vocab.eos_token_id, TokenId{7});
  EXPECT_EQ(vocab.model_max_len, 8192);
}

}  // namespace
}  // namespace inferx
