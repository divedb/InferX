#include <gtest/gtest.h>

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "fake_tokenizer.h"
#include "inferx/engine/engine.h"
#include "inferx/engine/engine_core.h"
#include "session_test_support.h"

namespace inferx {
namespace {

using test::ManualPoster;
using test::MakeEngine;
using test::PausedSession;

GenerationInput PlainPrompt(std::string prompt) {
  GenerationInput request;
  request.prompt = TextPrompt{std::move(prompt)};
  return request;
}

/// Everything the test observes from one session.
struct SessionOutcome {
  bool got_started = false;
  RequestId request_id = 0;
  std::int64_t created = 0;
  std::string text;
  CompletionEvent terminal;
  bool saw_terminal = false;
};

SessionOutcome RunSession(Engine& engine, GenerationInput input,
                          ManualPoster* poster) {
  SessionOutcome out;
  auto stream = engine.Generate(std::move(input), poster->poster());
  while (!stream.finished()) {
    if (!stream.Next().await_ready()) {
      if (!poster->WaitForPost()) {
        ADD_FAILURE() << "session did not complete";
        break;
      }
      poster->Drain();
      continue;
    }
    auto event = stream.Next().await_resume();
    if (!event) break;
    switch (event->kind) {
      case CompletionEvent::Kind::kStarted:
        EXPECT_FALSE(out.got_started);
        out.got_started = true;
        out.request_id = event->request_id;
        out.created = event->created;
        break;
      case CompletionEvent::Kind::kTextDelta:
        EXPECT_TRUE(out.got_started);
        out.text.append(event->text_delta);
        break;
      case CompletionEvent::Kind::kTerminal:
        EXPECT_EQ(event->request_id, out.request_id);
        EXPECT_EQ(event->created, out.created);
        out.terminal = std::move(*event);
        out.saw_terminal = true;
        break;
    }
  }
  EXPECT_TRUE(out.saw_terminal);
  return out;
}

TEST(EngineGenerationTest, DecoderFailureCancelsBeforeStarted) {
  ManualPoster poster;
  PausedSession session;
  auto stream = session.engine->Generate(PlainPrompt("ab"), poster.poster());
  ASSERT_TRUE(poster.WaitForPost());
  session.tokenizers->RequestStop();
  poster.Drain();
  session.DrainCommands();
  EXPECT_TRUE(session.cancelled);
  ASSERT_TRUE(stream.Next().await_ready());
  auto terminal = stream.Next().await_resume();
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->kind, CompletionEvent::Kind::kTerminal);
  EXPECT_EQ(terminal->failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(terminal->error.code(), absl::StatusCode::kFailedPrecondition);
}

TEST(EngineGenerationTest, CancellationBeforeEncodeResumesSkipsSubmission) {
  ManualPoster poster;
  PausedSession session;
  auto stream = session.engine->Generate(PlainPrompt("ab"), poster.poster());
  ASSERT_TRUE(poster.WaitForPost());
  stream.Cancel();
  poster.Drain();

  session.DrainCommands();
  EXPECT_EQ(session.submitted, 0u);
  ASSERT_TRUE(stream.Next().await_ready());
  auto terminal = stream.Next().await_resume();
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->kind, CompletionEvent::Kind::kTerminal);
  EXPECT_EQ(terminal->reason, FinishReason::kAborted);
  EXPECT_TRUE(stream.finished());
}

TEST(EngineGenerationTest, CancellationWhileQueuedOrAfterFirstBatch) {
  for (bool while_queued : {true, false}) {
    SCOPED_TRACE(while_queued ? "while queued" : "after first batch");
    ManualPoster poster;
    PausedSession session;
    auto stream = session.engine->Generate(PlainPrompt("ab"), poster.poster());
    ASSERT_TRUE(poster.WaitForPost());
    poster.Drain();

    if (while_queued) stream.Cancel();
    session.DrainCommands();
    ASSERT_EQ(session.submitted, 1u);
    ASSERT_TRUE(stream.Next().await_ready());
    auto started = stream.Next().await_resume();
    ASSERT_TRUE(started);
    EXPECT_EQ(started->kind, CompletionEvent::Kind::kStarted);
    EXPECT_EQ(session.cancelled, while_queued);
    EXPECT_FALSE(stream.Next().await_ready());

    if (!while_queued) {
      StreamEvent batch;
      batch.tokens = {97, 98};
      session.producer.Push(std::move(batch));
      poster.Drain();
      ASSERT_TRUE(stream.Next().await_ready());
      auto delta = stream.Next().await_resume();
      ASSERT_TRUE(delta);
      EXPECT_EQ(delta->kind, CompletionEvent::Kind::kTextDelta);
      EXPECT_EQ(delta->text_delta, "ab");
      stream.Cancel();
    }
    session.DrainCommands();
    EXPECT_TRUE(session.cancelled);
    EXPECT_FALSE(stream.Next().await_ready());

    StreamEvent aborted;
    aborted.terminal = true;
    aborted.reason = FinishReason::kAborted;
    aborted.num_prompt_tokens = 2;
    session.producer.Push(std::move(aborted));
    poster.Drain();
    ASSERT_TRUE(stream.Next().await_ready());
    auto terminal = stream.Next().await_resume();
    ASSERT_TRUE(terminal);
    EXPECT_EQ(terminal->kind, CompletionEvent::Kind::kTerminal);
    EXPECT_EQ(terminal->reason, FinishReason::kAborted);
    EXPECT_EQ(terminal->completion_tokens, while_queued ? 0u : 2u);
    EXPECT_TRUE(stream.finished());
  }
}

TEST(EngineGenerationTest, HappyPathDeliversStartedDeltaTerminal) {
  auto session = MakeEngine();
  ManualPoster poster;

  SessionOutcome outcome = RunSession(*session, PlainPrompt("ab"), &poster);

  EXPECT_TRUE(outcome.got_started);
  EXPECT_GT(outcome.request_id, RequestId{0});
  EXPECT_GT(outcome.created, 0);
  EXPECT_EQ(outcome.text, "ab");
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.kind, CompletionEvent::Kind::kTerminal);
  EXPECT_EQ(outcome.terminal.reason, FinishReason::kStopped);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kNone);
  EXPECT_TRUE(outcome.terminal.error.ok());
  EXPECT_EQ(outcome.terminal.prompt_tokens, 2u);
  EXPECT_EQ(outcome.terminal.completion_tokens, 2u);
}

TEST(EngineGenerationTest, FullEncodeQueueFailsBeforeSubmission) {
  PausedSession session{0};
  ManualPoster poster;

  auto outcome = RunSession(*session.engine, PlainPrompt("ab"), &poster);
  EXPECT_FALSE(outcome.got_started);
  session.DrainCommands();
  EXPECT_EQ(session.submitted, 0u);
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kEncode);
  EXPECT_EQ(outcome.terminal.error.code(), absl::StatusCode::kResourceExhausted);
}

TEST(EngineGenerationTest, EngineFailureSurfacesAsTerminal) {
  auto session = MakeEngine(test::MakeCore(UnimplementedError("executor failed")));
  ManualPoster poster;

  SessionOutcome outcome = RunSession(*session, PlainPrompt("ab"), &poster);

  EXPECT_TRUE(outcome.got_started);
  EXPECT_TRUE(outcome.text.empty());
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(outcome.terminal.error.code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(outcome.terminal.error.message(), "executor failed");
}

TEST(EngineGenerationTest, ChatAndPlainTextUseDifferentSpecialTokenOptions) {
  ManualPoster poster;
  auto tokenizer = std::make_shared<FakeTokenizer>();
  auto engine = MakeEngine(test::MakeCore(), 8, tokenizer);
  auto plain = RunSession(*engine, PlainPrompt("ab"), &poster);
  GenerationInput input;
  const std::string messages = R"([{"role":"user","content":"Hello"}])";
  input.prompt = ChatPrompt{messages};
  auto chat = RunSession(*engine, input, &poster);
  EXPECT_TRUE(chat.got_started);
  EXPECT_NE(chat.request_id, plain.request_id);
  EXPECT_EQ(chat.text, "ab");
  EXPECT_EQ(chat.terminal.prompt_tokens, messages.size() + 8);
  auto& observed = tokenizer->observations();
  std::lock_guard lock(observed.mu);
  EXPECT_EQ(observed.templates, std::vector<std::string>{messages});
  EXPECT_EQ(observed.add_special, (std::vector<bool>{true, false}));
}

TEST(EngineGenerationTest, RejectsInvalidInputsBeforeSubmission) {
  ManualPoster poster;
  PausedSession session;
  auto reject = [&](GenerationInput input) {
    auto result = RunSession(*session.engine, std::move(input), &poster);
    EXPECT_FALSE(result.got_started);
    EXPECT_EQ(result.terminal.error.code(), absl::StatusCode::kInvalidArgument);
  };
  reject({});
  GenerationInput empty_chat;
  empty_chat.prompt = ChatPrompt{};
  reject(empty_chat);
  GenerationInput conflicting;
  ChatPrompt chat{"[]"};
  chat.options.continue_final_message = true;
  conflicting.prompt = std::move(chat);
  reject(conflicting);
  auto invalid = PlainPrompt("ab");
  invalid.sampling.max_tokens = 0;
  reject(invalid);
  invalid = PlainPrompt("ab");
  invalid.sampling.allowed_token_ids = {256};
  reject(invalid);
  invalid = PlainPrompt("ab");
  invalid.sampling.stop_token_ids = {256};
  reject(invalid);
  invalid = PlainPrompt("ab");
  invalid.sampling.logit_bias[256] = 1;
  reject(invalid);
  auto stream = session.engine->Generate(PlainPrompt("ab"), {});
  ASSERT_TRUE(stream.Next().await_ready());
  EXPECT_EQ(stream.Next().await_resume()->error.code(),
            absl::StatusCode::kInvalidArgument);
  session.DrainCommands();
  EXPECT_EQ(session.submitted, 0u);
}

TEST(EngineGenerationTest, SubmissionRefusalIsTheFirstAndOnlyEvent) {
  ManualPoster poster;
  EngineCommandQueue* queue;
  auto engine = MakeEngine(test::ManualCore(queue, 0));
  auto result = RunSession(*engine, PlainPrompt("ab"), &poster);
  EXPECT_FALSE(result.got_started);
  EXPECT_EQ(result.terminal.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(result.terminal.error.code(), absl::StatusCode::kResourceExhausted);
}

TEST(EngineGenerationTest, StoppedEngineFailsWithoutStarted) {
  ManualPoster poster;
  auto engine = MakeEngine();
  engine->RequestStop();
  auto result = RunSession(*engine, PlainPrompt("ab"), &poster);
  EXPECT_FALSE(result.got_started);
  EXPECT_EQ(result.terminal.error.code(), absl::StatusCode::kFailedPrecondition);
}

TEST(EngineGenerationTest, AcceptsExactContextLimitAndRejectsOneMoreToken) {
  ManualPoster poster;
  auto engine = MakeEngine();
  auto input = PlainPrompt("ab");
  input.sampling.max_tokens = 8190;
  auto exact = RunSession(*engine, input, &poster);
  EXPECT_TRUE(exact.got_started);
  EXPECT_TRUE(exact.terminal.error.ok());
  ++input.sampling.max_tokens;
  auto over = RunSession(*engine, input, &poster);
  EXPECT_FALSE(over.got_started);
  EXPECT_EQ(over.terminal.failure, SessionFailurePhase::kContextLength);
  EXPECT_EQ(over.terminal.error.code(), absl::StatusCode::kInvalidArgument);
}

TEST(EngineGenerationTest, EmptyOutputAndSplitUtf8WithTrailingFlush) {
  for (bool empty : {true, false}) {
    ManualPoster poster;
    PausedSession session;
    auto stream = session.engine->Generate(PlainPrompt("ab"), poster.poster());
    ASSERT_TRUE(poster.WaitForPost());
    poster.Drain();
    ASSERT_TRUE(stream.Next().await_ready());
    ASSERT_EQ(stream.Next().await_resume()->kind, CompletionEvent::Kind::kStarted);
    session.DrainCommands();
    if (!empty) {
      // The euro sign spans two batches. The final lead byte needs Flush.
      StreamEvent first;
      first.tokens = {97, 0xe2};
      session.producer.Push(std::move(first));
      StreamEvent second;
      second.tokens = {0x82, 0xac, 0xe2};
      session.producer.Push(std::move(second));
    }
    StreamEvent done;
    done.terminal = true;
    done.reason = FinishReason::kLengthCapped;
    session.producer.Push(std::move(done));
    poster.Drain();
    std::vector<std::string> deltas;
    while (!stream.finished()) {
      ASSERT_TRUE(stream.Next().await_ready());
      auto event = stream.Next().await_resume();
      ASSERT_TRUE(event);
      if (event->kind == CompletionEvent::Kind::kTextDelta) {
        deltas.push_back(event->text_delta);
      } else {
        EXPECT_EQ(event->kind, CompletionEvent::Kind::kTerminal);
        EXPECT_EQ(event->completion_tokens, empty ? 0u : 5u);
        EXPECT_EQ(event->reason, FinishReason::kLengthCapped);
      }
    }
    if (empty) {
      EXPECT_TRUE(deltas.empty());
    } else {
      EXPECT_EQ(deltas, (std::vector<std::string>{"a", "€", "\xe2"}));
    }
  }
}

TEST(EngineGenerationTest, DroppingStreamAbortsLiveBackend) {
  ManualPoster poster;
  PausedSession session;
  {
    auto stream = session.engine->Generate(PlainPrompt("ab"), poster.poster());
    ASSERT_TRUE(poster.WaitForPost());
    poster.Drain();
    ASSERT_TRUE(stream.Next().await_ready());
    ASSERT_EQ(stream.Next().await_resume()->kind, CompletionEvent::Kind::kStarted);
  }
  session.DrainCommands();
  EXPECT_TRUE(session.cancelled);
  StreamEvent done;
  done.terminal = true;
  done.reason = FinishReason::kAborted;
  session.producer.Push(std::move(done));
  poster.Drain();
}

}  // namespace
}  // namespace inferx
