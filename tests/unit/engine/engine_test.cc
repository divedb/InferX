#include "inferx/engine/engine.h"

#include <gtest/gtest.h>

#include <coroutine>
#include <future>
#include <memory>
#include <utility>
#include <vector>

#include "fake_tokenizer.h"
#include "inferx/engine/engine_core.h"

namespace inferx {
namespace {

TEST(EngineTest, InvalidAssemblyFailsBeforeModelLoad) {
  EXPECT_FALSE(Engine::CreateForTest(nullptr, nullptr).ok());
  EXPECT_FALSE(Engine::Create({}, {}, {}, {}, {}, 0, 1).ok());
  EXPECT_FALSE(Engine::Create({}, {}, {}, {}, {}, 1, 0).ok());
}

TEST(EngineTest, TokenizerOnlyDrainsAcceptedWorkAndRejectsNewJobs) {
  auto tokenizer = std::make_shared<FakeTokenizer>();
  tokenizer->SetEos(3);
  auto pool = TokenizerPool::CreateForTest({tokenizer}, 8);
  ASSERT_TRUE(pool.ok());
  auto created = Engine::CreateForTest(std::move(*pool), nullptr);
  ASSERT_TRUE(created.ok()) << created.status();
  auto engine = std::move(*created);
  EXPECT_FALSE(engine->HasInference());
  EXPECT_EQ(engine->vocab_info().eos_token_id, 3);
  EXPECT_EQ(engine->vocab_info().model_max_len, 8192);

  std::promise<std::function<void()>> ready;
  TaskPoster poster;
  poster.post = [&](auto resume) { ready.set_value(std::move(resume)); };
  EncodeJob job;
  job.text = "ab";
  auto pending = engine->EncodeAsync(std::move(job), poster);
  ASSERT_TRUE(pending.await_suspend(std::noop_coroutine()));
  auto resume = ready.get_future().get();
  resume();
  auto ids = pending.await_resume();
  ASSERT_TRUE(ids.ok());
  EXPECT_EQ(*ids, (std::vector<TokenId>{97, 98}));
  auto text = engine->Decode(*ids);
  ASSERT_TRUE(text.ok());
  EXPECT_EQ(*text, "ab");

  EncodeJob queued;
  queued.text = "ab";
  TaskPoster inline_poster;
  inline_poster.post = [](auto resume) { resume(); };
  auto accepted = engine->EncodeAsync(std::move(queued), inline_poster);
  ASSERT_TRUE(accepted.await_suspend(std::noop_coroutine()));
  engine->RequestStop();
  engine->RequestStop();
  engine->WaitStopped();
  engine->WaitStopped();
  EXPECT_TRUE(accepted.await_resume().ok());
  auto rejected = engine->EncodeAsync({}, poster);
  ASSERT_FALSE(rejected.await_suspend(std::noop_coroutine()));
  EXPECT_FALSE(rejected.await_resume().ok());
  EXPECT_FALSE(engine->Decode(*ids).ok());
}

TEST(EngineTest, CoreSupportsInferenceAndForwardsFailure) {
  auto pool = TokenizerPool::CreateForTest({std::make_shared<FakeTokenizer>()}, 1);
  ASSERT_TRUE(pool.ok());
  auto core = EngineCore::CreateForTest();
  auto* raw = core.get();
  auto created = Engine::CreateForTest(std::move(*pool), std::move(core));
  ASSERT_TRUE(created.ok());
  auto engine = std::move(*created);
  EXPECT_TRUE(engine->HasInference());
  Status failure;
  engine->SetFailureHook([&](Status s) { failure = std::move(s); });
  raw->FireFailureHookForTest(InternalError("failure"));
  EXPECT_EQ(failure, InternalError("failure"));
  engine->RequestStop();
  engine->WaitStopped();
}

}  // namespace
}  // namespace inferx
