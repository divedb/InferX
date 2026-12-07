#include <gtest/gtest.h>

#include <future>
#include <memory>
#include <utility>
#include <vector>

#include "fake_tokenizer.h"
#include "server/tokenizer_pool.h"

namespace inferx::server {
namespace {

using ResultPromise =
    std::shared_ptr<std::promise<StatusOr<std::vector<TokenId>>>>;

ResultPromise MakePromise() {
  return std::make_shared<std::promise<StatusOr<std::vector<TokenId>>>>();
}

TokenizeJob TextJob(std::string text, ResultPromise promise) {
  TokenizeJob job;
  job.text = std::move(text);
  job.on_done = [promise](StatusOr<std::vector<TokenId>> result) {
    promise->set_value(std::move(result));
  };
  return job;
}

TEST(TokenizerPoolTest, EncodesTextJobs) {
  auto prompt = std::make_shared<FakeTokenizer>();
  auto pool = TokenizerPool::CreateWithTokenizers(
      /*prompt_instances=*/{prompt}, /*decode_instances=*/{}, /*limit=*/8);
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
  auto pool = TokenizerPool::CreateWithTokenizers({prompt}, {}, 8);
  ASSERT_TRUE(pool.ok()) << pool.status();

  auto promise = MakePromise();
  auto future = promise->get_future();
  TokenizeJob job;
  job.messages_json = R"([{"role":"user","content":"hi"}])";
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

TEST(TokenizerPoolTest, QueueBoundRejects) {
  auto prompt = std::make_shared<FakeTokenizer>();
  // No gate in the fake: rely on the queue limit with a single worker —
  // submit faster than the worker can drain by using a limit of 1 and
  // two immediate submissions where the first occupies the worker.
  auto pool = TokenizerPool::CreateWithTokenizers({prompt}, {}, /*limit=*/1);
  ASSERT_TRUE(pool.ok()) << pool.status();

  // Every submission resolves its own promise, rejection included, so
  // the futures can never dangle.
  auto submit = [&](const char* text)
      -> std::future<StatusOr<std::vector<TokenId>>> {
    auto p = MakePromise();
    auto f = p->get_future();
    Status status = (*pool)->Submit(TextJob(text, p));
    if (!status.ok()) p->set_value(status);
    return f;
  };
  EXPECT_TRUE(submit("a").get().ok());
  // Fill the queue (limit 1) while the worker drains the first job, then
  // observe a rejection.
  auto second = submit("b");
  bool saw_rejection = false;
  for (int i = 0; i < 200 && !saw_rejection; ++i) {
    auto attempt = submit("c");
    if (attempt.get().status().code() ==
        absl::StatusCode::kResourceExhausted) {
      saw_rejection = true;
    }
  }
  EXPECT_TRUE(saw_rejection);
  EXPECT_TRUE(second.get().ok());
}

TEST(TokenizerPoolTest, DecodeTokenizerPerIndex) {
  auto prompt = std::make_shared<FakeTokenizer>();
  auto decode0 = std::make_shared<FakeTokenizer>();
  auto decode1 = std::make_shared<FakeTokenizer>();
  auto pool = TokenizerPool::CreateWithTokenizers(
      {prompt}, std::vector<std::shared_ptr<Tokenizer>>{decode0, decode1}, 8);
  ASSERT_TRUE(pool.ok()) << pool.status();
  EXPECT_EQ((*pool)->DecodeTokenizer(0).get(), decode0.get());
  EXPECT_EQ((*pool)->DecodeTokenizer(1).get(), decode1.get());
  // Out-of-range and zero-instance pools fall back to the primary.
  EXPECT_EQ((*pool)->DecodeTokenizer(9).get(), prompt.get());
  EXPECT_TRUE((*pool)->ModelMaxLength().has_value());
}

}  // namespace
}  // namespace inferx::server
