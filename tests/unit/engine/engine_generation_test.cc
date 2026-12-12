#include <gtest/gtest.h>

#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "fake_engine.h"
#include "fake_tokenizer.h"
#include "inferx/engine/engine.h"
#include "inferx/engine/engine_core.h"
#include "session_test_support.h"

namespace inferx {
namespace {

using test::ManualPoster;
using test::PausedEngine;

std::unique_ptr<Engine> MakeEngine(
    std::unique_ptr<InferenceService> backend =
        std::make_unique<FakeInferenceService>(std::vector<TokenId>{97, 98}),
    std::size_t limit = 8,
    std::shared_ptr<Tokenizer> tokenizer = std::make_shared<FakeTokenizer>()) {
  auto pool = TokenizerPool::CreateForTest({std::move(tokenizer)}, limit);
  return Engine::CreateForTest(std::move(pool).value(), std::move(backend)).value();
}

struct PausedSession {
  explicit PausedSession(std::size_t limit = 8) {
    auto fake = std::make_unique<PausedEngine>();
    backend = fake.get();
    engine = MakeEngine(std::move(fake), limit);
  }

  PausedEngine* backend;
  std::unique_ptr<Engine> engine;
};

GenerationInput PlainPrompt(std::string prompt) {
  GenerationInput request;
  request.prompt = std::move(prompt);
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
  // Shut down after encoding, just before lazy decoder initialization.
  session.backend->on_submit = [&] { session.engine->RequestStop(); };
  auto outcome = RunSession(*session.engine, PlainPrompt("ab"), &poster);
  EXPECT_TRUE(session.backend->cancelled->load());
  EXPECT_FALSE(outcome.got_started);
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(outcome.terminal.error.code(), absl::StatusCode::kFailedPrecondition);
}

TEST(EngineGenerationTest, CancellationBeforeEncodeResumesSkipsSubmission) {
  ManualPoster poster;
  PausedSession session;
  auto stream = session.engine->Generate(PlainPrompt("ab"), poster.poster());
  ASSERT_TRUE(poster.WaitForPost());
  stream.Cancel();
  poster.Drain();

  EXPECT_EQ(session.backend->submitted, 0u);
  ASSERT_TRUE(stream.Next().await_ready());
  auto terminal = stream.Next().await_resume();
  ASSERT_TRUE(terminal);
  EXPECT_EQ(terminal->kind, CompletionEvent::Kind::kTerminal);
  EXPECT_EQ(terminal->reason, FinishReason::kAborted);
  EXPECT_TRUE(stream.finished());
}

TEST(EngineGenerationTest, CancellationDuringSubmitOrAfterFirstBatch) {
  for (bool during_submit : {true, false}) {
    SCOPED_TRACE(during_submit ? "inside Submit" : "after first batch");
    ManualPoster poster;
    PausedSession session;
    auto stream = session.engine->Generate(PlainPrompt("ab"), poster.poster());
    if (during_submit) session.backend->on_submit = [&] { stream.Cancel(); };
    ASSERT_TRUE(poster.WaitForPost());
    poster.Drain();

    ASSERT_EQ(session.backend->submitted, 1u);
    ASSERT_TRUE(stream.Next().await_ready());
    auto started = stream.Next().await_resume();
    ASSERT_TRUE(started);
    EXPECT_EQ(started->kind, CompletionEvent::Kind::kStarted);
    EXPECT_EQ(session.backend->cancelled->load(), during_submit);
    EXPECT_FALSE(stream.Next().await_ready());

    if (!during_submit) {
      StreamEvent batch;
      batch.tokens = {97, 98};
      session.backend->producer.Push(std::move(batch));
      poster.Drain();
      ASSERT_TRUE(stream.Next().await_ready());
      auto delta = stream.Next().await_resume();
      ASSERT_TRUE(delta);
      EXPECT_EQ(delta->kind, CompletionEvent::Kind::kTextDelta);
      EXPECT_EQ(delta->text_delta, "ab");
      stream.Cancel();
    }
    EXPECT_TRUE(session.backend->cancelled->load());
    EXPECT_FALSE(stream.Next().await_ready());

    StreamEvent aborted;
    aborted.terminal = true;
    aborted.reason = FinishReason::kAborted;
    aborted.num_prompt_tokens = 2;
    session.backend->producer.Push(std::move(aborted));
    poster.Drain();
    ASSERT_TRUE(stream.Next().await_ready());
    auto terminal = stream.Next().await_resume();
    ASSERT_TRUE(terminal);
    EXPECT_EQ(terminal->kind, CompletionEvent::Kind::kTerminal);
    EXPECT_EQ(terminal->reason, FinishReason::kAborted);
    EXPECT_EQ(terminal->completion_tokens, during_submit ? 0u : 2u);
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
  EXPECT_EQ(session.backend->submitted, 0u);
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kEncode);
  EXPECT_EQ(outcome.terminal.error.code(), absl::StatusCode::kResourceExhausted);
}

TEST(EngineGenerationTest, EngineFailureSurfacesAsTerminal) {
  auto session = MakeEngine(EngineCore::CreateForTest());
  ManualPoster poster;

  SessionOutcome outcome = RunSession(*session, PlainPrompt("ab"), &poster);

  EXPECT_TRUE(outcome.got_started);  // Submit succeeded (stub stream).
  EXPECT_TRUE(outcome.text.empty());
  ASSERT_TRUE(outcome.saw_terminal);
  EXPECT_EQ(outcome.terminal.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(outcome.terminal.error.code(),
            absl::StatusCode::kUnimplemented);
  EXPECT_EQ(outcome.terminal.prompt_tokens, 2u);
}

TEST(EngineGenerationTest, ChatAndPlainTextUseDifferentSpecialTokenOptions) {
  ManualPoster poster;
  auto tokenizer = std::make_shared<FakeTokenizer>();
  auto engine = MakeEngine(std::make_unique<FakeInferenceService>(
                               std::vector<TokenId>{97, 98}), 8, tokenizer);
  auto plain = RunSession(*engine, PlainPrompt("ab"), &poster);
  GenerationInput input;
  input.messages_json = R"([{"role":"user","content":"Hello"}])";
  auto chat = RunSession(*engine, input, &poster);
  EXPECT_TRUE(chat.got_started);
  EXPECT_NE(chat.request_id, plain.request_id);
  EXPECT_EQ(chat.text, "ab");
  EXPECT_EQ(chat.terminal.prompt_tokens, input.messages_json.size() + 8);
  auto& observed = tokenizer->observations();
  std::lock_guard lock(observed.mu);
  EXPECT_EQ(observed.templates, std::vector<std::string>{input.messages_json});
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
  auto both = PlainPrompt("ab");
  both.messages_json = "[]";
  reject(both);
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
  EXPECT_EQ(session.backend->submitted, 0u);
}

TEST(EngineGenerationTest, SubmissionRefusalIsTheFirstAndOnlyEvent) {
  class RefusingBackend final : public FakeInferenceService {
   public:
    RefusingBackend() : FakeInferenceService({}) {}
    StatusOr<RequestStream> Submit(Request, TaskPoster) override {
      return ResourceExhaustedError("queue full");
    }
  };
  ManualPoster poster;
  auto engine = MakeEngine(std::make_unique<RefusingBackend>());
  auto result = RunSession(*engine, PlainPrompt("ab"), &poster);
  EXPECT_FALSE(result.got_started);
  EXPECT_EQ(result.terminal.failure, SessionFailurePhase::kEngine);
  EXPECT_EQ(result.terminal.error.code(), absl::StatusCode::kResourceExhausted);
}

TEST(EngineGenerationTest, TokenizerOnlyFailsWithoutStarted) {
  ManualPoster poster;
  auto engine = MakeEngine(nullptr);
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
    if (!empty) {
      // The euro sign spans two batches. The final lead byte needs Flush.
      StreamEvent first;
      first.tokens = {97, 0xe2};
      session.backend->producer.Push(std::move(first));
      StreamEvent second;
      second.tokens = {0x82, 0xac, 0xe2};
      session.backend->producer.Push(std::move(second));
    }
    StreamEvent done;
    done.terminal = true;
    done.reason = FinishReason::kLengthCapped;
    session.backend->producer.Push(std::move(done));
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
  EXPECT_TRUE(session.backend->cancelled->load());
  StreamEvent done;
  done.terminal = true;
  done.reason = FinishReason::kAborted;
  session.backend->producer.Push(std::move(done));
  poster.Drain();
}

}  // namespace
}  // namespace inferx
