#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "fake_tokenizer.h"
#include "server/request_session.h"

namespace inferx::server {
namespace {

/// Records everything the sink receives.
class RecordingSink final : public SessionSink {
 public:
  bool OnTextDelta(absl::string_view delta) override {
    text_.append(delta.data(), delta.size());
    ++deltas_;
    return alive_;
  }
  void OnTerminal(const SessionTerminal& terminal) override {
    terminal_ = terminal;
    ++terminals_;
  }
  const std::string& text() const { return text_; }
  const SessionTerminal& terminal() const { return terminal_; }
  int deltas() const { return deltas_; }
  int terminals() const { return terminals_; }
  void Kill() { alive_ = false; }

 private:
  std::string text_;
  SessionTerminal terminal_;
  int deltas_ = 0;
  int terminals_ = 0;
  bool alive_ = true;
};

/// Drain behavior control: inline drains (the test thread acts as the
/// pinned loop on every notify) or manual (events accumulate until the
/// test calls Drain explicitly).
enum class Dispatch { kInline, kManual };

struct Fixture {
  std::shared_ptr<FakeTokenizer> tokenizer =
      std::make_shared<FakeTokenizer>();
  std::shared_ptr<RecordingSink> sink = std::make_shared<RecordingSink>();
  std::atomic<int> aborts{0};

  std::shared_ptr<RequestSession> MakeSession(
      Dispatch dispatch = Dispatch::kInline, bool streaming = true,
      std::vector<std::string> stops = {}, std::size_t pending_bound = 1024,
      std::size_t byte_bound = 1 << 20) {
    auto session = RequestSession::Create(
        SessionKind::kChat, streaming, /*id=*/7, std::move(stops),
        pending_bound, byte_bound, /*max_write_batch=*/4096, tokenizer);
    if (dispatch == Dispatch::kInline) {
      session->SetDispatcher([weak = session->weak_from_this()] {
        if (auto locked = weak.lock()) locked->Drain();
      });
    } else {
      session->SetDispatcher([] {});
    }
    session->SetAbortHook([this](RequestId) { aborts.fetch_add(1); });
    if (streaming) session->SetSink(sink);
    return session;
  }
};

SessionResult MakeFinish(FinishReason reason,
                         std::vector<TokenId> output_tokens,
                         int prompt_tokens = 3) {
  SessionResult result;
  result.reason = reason;
  result.output_tokens = std::move(output_tokens);
  result.num_prompt_tokens = prompt_tokens;
  return result;
}

std::vector<TokenId> Repeat(TokenId id, std::size_t count) {
  return std::vector<TokenId>(count, id);
}

TEST(RequestSessionTest, StreamsTokensThenFinishes) {
  Fixture fx;
  auto session = fx.MakeSession();
  // 43 tokens: 40 'a' (97) then "Hi!" — the first 24 become stable text
  // during streaming; the window flushes at the terminal.
  std::vector<TokenId> all = Repeat(97, 40);
  all.push_back(72);
  all.push_back(105);
  all.push_back(33);
  EXPECT_TRUE(session->NotifyTokens(absl::MakeConstSpan(all)));
  EXPECT_GT(fx.sink->deltas(), 0);
  EXPECT_NE(fx.sink->text().find("a"), std::string::npos);

  session->NotifyFinished(MakeFinish(FinishReason::kStopped, all));
  EXPECT_EQ(fx.sink->terminals(), 1);
  EXPECT_TRUE(fx.sink->terminal().error.ok());
  EXPECT_EQ(fx.sink->terminal().text, fx.tokenizer->Decode(absl::MakeConstSpan(all)));
  EXPECT_EQ(fx.sink->terminal().completion_tokens,
            static_cast<std::uint32_t>(all.size()));
  EXPECT_EQ(fx.sink->terminal().prompt_tokens, 3u);
  EXPECT_TRUE(session->finished());
}

TEST(RequestSessionTest, NonStreamingDeliversTerminalOnly) {
  Fixture fx;
  auto session = fx.MakeSession(Dispatch::kInline, /*streaming=*/false);
  const std::vector<TokenId> output = {72, 105, 33};
  // Token notifications are accepted but never streamed for
  // non-streaming sessions.
  EXPECT_TRUE(session->NotifyTokens(absl::MakeConstSpan(output)));
  session->NotifyFinished(MakeFinish(FinishReason::kLengthCapped, output));
  EXPECT_EQ(fx.sink->terminals(), 0);  // No sink installed.
  EXPECT_TRUE(session->finished());
  EXPECT_EQ(session->AwaitFinish().await_ready(), true);
  SessionTerminal terminal = RequestSession::FinishAwaiter(*session).await_resume();
  EXPECT_EQ(terminal.text, "Hi!");
  EXPECT_EQ(terminal.reason, FinishReason::kLengthCapped);
  EXPECT_EQ(terminal.completion_tokens, 3u);
}

TEST(RequestSessionTest, NonStreamingDecodesBeyondWindowWithAndWithoutStops) {
  for (bool with_stop : {false, true}) {
    SCOPED_TRACE(with_stop);
    Fixture fx;
    auto session = fx.MakeSession(
        Dispatch::kManual, /*streaming=*/false,
        with_stop ? std::vector<std::string>{"STOP"}
                  : std::vector<std::string>{});
    const std::string full = std::string(kDecodeWindow + 1, 'a') + "STOPtail";
    const std::vector<TokenId> output(full.begin(), full.end());
    session->NotifyFinished(MakeFinish(FinishReason::kStopped, output));
    session->Drain();
    ASSERT_TRUE(session->finished());
    const auto terminal = session->AwaitFinish().await_resume();
    EXPECT_TRUE(terminal.error.ok());
    EXPECT_EQ(terminal.text,
              with_stop ? std::string(kDecodeWindow + 1, 'a') : full);
    EXPECT_EQ(terminal.completion_tokens, output.size());
    EXPECT_EQ(terminal.prompt_tokens, 3u);
  }
}

TEST(RequestSessionTest, CancelIsExactlyOnceAndAborts) {
  Fixture fx;
  auto session = fx.MakeSession();
  EXPECT_TRUE(session->NotifyTokens(absl::MakeConstSpan(Repeat(97, 30))));
  session->Cancel(SessionCancelReason::kRequestTimeout);
  ASSERT_EQ(fx.sink->terminals(), 1);
  EXPECT_EQ(fx.sink->terminal().reason, FinishReason::kAborted);
  EXPECT_EQ(fx.sink->terminal().error.code(),
            absl::StatusCode::kDeadlineExceeded);
  EXPECT_GE(fx.aborts.load(), 1);

  // A late engine finish is dropped: still exactly one terminal.
  session->NotifyFinished(MakeFinish(FinishReason::kStopped, Repeat(97, 30)));
  EXPECT_EQ(fx.sink->terminals(), 1);
}

TEST(RequestSessionTest, PendingBoundSignalsSlowClient) {
  Fixture fx;
  auto session = fx.MakeSession(Dispatch::kManual, /*streaming=*/true, {},
                                /*pending_bound=*/4);
  EXPECT_TRUE(session->NotifyTokens(absl::MakeConstSpan(Repeat(97, 3))));
  EXPECT_EQ(session->pending_tokens(), 3u);
  // 3 buffered + 2 incoming exceeds the bound: the session wants an abort.
  EXPECT_FALSE(session->NotifyTokens(absl::MakeConstSpan(Repeat(97, 2))));
  session->Drain();  // Manual loop delivers the synthesized terminal.
  EXPECT_EQ(fx.sink->terminals(), 1);
  EXPECT_EQ(fx.sink->terminal().error.code(), absl::StatusCode::kCancelled);
  EXPECT_GE(fx.aborts.load(), 1);
}

TEST(RequestSessionTest, StopStringSynthesizesStop) {
  Fixture fx;
  auto session = fx.MakeSession(Dispatch::kInline, /*streaming=*/true,
                                /*stops=*/{"STOP"});
  std::vector<TokenId> all = Repeat(97, 20);
  all.push_back(83);  // S
  all.push_back(84);  // T
  all.push_back(79);  // O
  all.push_back(80);  // P
  // Window beyond the stop so it stabilizes in one drain.
  for (TokenId b : Repeat(98, 16)) all.push_back(b);
  EXPECT_TRUE(session->NotifyTokens(absl::MakeConstSpan(all)));
  ASSERT_EQ(fx.sink->terminals(), 1);
  EXPECT_EQ(fx.sink->terminal().reason, FinishReason::kStopped);
  EXPECT_EQ(fx.sink->terminal().text, std::string(20, 'a'));  // Truncated.
  EXPECT_EQ(fx.sink->text().find("STOP"), std::string::npos);
  EXPECT_GE(fx.aborts.load(), 1);  // Engine request aborted.
}

TEST(RequestSessionTest, ByteCapFinishesLengthCapped) {
  Fixture fx;
  auto session = fx.MakeSession(Dispatch::kInline, /*streaming=*/true, {},
                                /*pending_bound=*/1024, /*byte_bound=*/10);
  EXPECT_TRUE(session->NotifyTokens(absl::MakeConstSpan(Repeat(97, 30))));
  ASSERT_EQ(fx.sink->terminals(), 1);
  EXPECT_EQ(fx.sink->terminal().reason, FinishReason::kLengthCapped);
  EXPECT_EQ(fx.sink->text().size(), 10u);
}

TEST(RequestSessionTest, DeadSinkCancels) {
  Fixture fx;
  auto session = fx.MakeSession();
  fx.sink->Kill();
  EXPECT_TRUE(session->NotifyTokens(absl::MakeConstSpan(Repeat(97, 30))));
  // Drain ran inline; the failed write cancelled the session.
  EXPECT_GE(fx.aborts.load(), 1);
  EXPECT_TRUE(session->finished());
}

}  // namespace
}  // namespace inferx::server
