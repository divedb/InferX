#include "inferx/engine/session_types.h"

#include <utility>

#include "gtest/gtest.h"

namespace inferx {
namespace {

TEST(SessionTypesTest, OnlyTerminalEndsGeneration) {
  EventStreamProducer<CompletionEvent> producer{TaskPoster{}};
  CompletionStream stream = producer.MakeStream();
  using Kind = CompletionEvent::Kind;
  for (Kind kind : {Kind::kStarted, Kind::kTextDelta, Kind::kTerminal}) {
    CompletionEvent event;
    event.kind = kind;
    producer.Push(std::move(event));
    auto next = stream.Next();
    ASSERT_TRUE(next.await_ready());
    auto result = next.await_resume();
    ASSERT_TRUE(result);
    EXPECT_EQ(result->kind, kind);
    EXPECT_EQ(stream.finished(), kind == Kind::kTerminal);
  }
  producer.Push(CompletionEvent{});
  EXPECT_FALSE(stream.Next().await_resume());
}

TEST(SessionTypesTest, EmbeddingFailureIsASingleTerminal) {
  EventStreamProducer<EmbeddingEvent> producer{TaskPoster{}};
  EmbeddingStream stream = producer.MakeStream();
  EmbeddingEvent failure;
  failure.failure = SessionFailurePhase::kEncode;
  failure.error = InvalidArgumentError("invalid input");
  producer.Push(std::move(failure));
  producer.Push(EmbeddingEvent{});
  auto result = stream.Next().await_resume();
  ASSERT_TRUE(result);
  EXPECT_EQ(result->failure, SessionFailurePhase::kEncode);
  EXPECT_TRUE(stream.finished());
  EXPECT_FALSE(stream.Next().await_resume());
}

}  // namespace
}  // namespace inferx
