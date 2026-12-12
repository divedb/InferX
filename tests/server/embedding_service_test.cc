#include <gtest/gtest.h>

#include "fake_tokenizer.h"
#include "server/embedding_service.h"
#include "session_test_support.h"

namespace inferx::server {
namespace {

using test::ManualPoster;
using test::PausedEngine;

TEST(EmbeddingServiceTest, CancelBeforeAndDuringSubmission) {
  for (bool early : {true, false}) {
    SCOPED_TRACE(early ? "before encode resumes" : "inside Submit");
    ManualPoster poster;
    auto pool = TokenizerPool::CreateForTest({std::make_shared<FakeTokenizer>()}, 8);
    ASSERT_TRUE(pool.ok());
    auto vocab = (*pool)->vocab_info();
    auto engine = std::make_shared<PausedEngine>();
    EmbeddingService service{{std::move(*pool), engine, vocab}};
    auto stream = service.StartSession(EmbeddingInput{"ab"}, poster.poster());
    ASSERT_TRUE(poster.WaitForPost());
    if (early) {
      stream.Cancel();
    } else {
      engine->on_submit = [&] { stream.Cancel(); };
    }
    poster.Drain();
    EXPECT_EQ(engine->submitted, early ? 0u : 1u);
    if (!early) {
      EXPECT_TRUE(engine->cancelled->load());
      StreamEvent aborted;
      aborted.terminal = true;
      aborted.reason = FinishReason::kAborted;
      engine->producer.Push(std::move(aborted));
      poster.Drain();
    }
    ASSERT_TRUE(stream.Next().await_ready());
    auto terminal = stream.Next().await_resume();
    ASSERT_TRUE(terminal);
    EXPECT_EQ(terminal->error.code(), absl::StatusCode::kCancelled);
    EXPECT_TRUE(stream.finished());
  }
}

}  // namespace
}  // namespace inferx::server
