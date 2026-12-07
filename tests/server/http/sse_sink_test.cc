#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <utility>

#include "drogon/HttpResponse.h"
#include "server/http/sse_sink.h"
#include "trantor/net/AsyncStream.h"

namespace inferx::server::http {
namespace {

/// \brief Records transport writes into test-owned storage: the sink's
///        Close() destroys the ResponseStream (and with it this object),
///        so observations must outlive the stream.
struct TransportLog {
  std::string sent;
  bool closed = false;
  bool alive = true;
};

class FakeAsyncStream final : public trantor::AsyncStream {
 public:
  explicit FakeAsyncStream(TransportLog* log) : log_(log) {}

  bool send(const char* data, size_t len) override {
    if (!log_->alive) return false;
    log_->sent.append(data, len);
    return true;
  }
  void close() override { log_->closed = true; }

 private:
  TransportLog* log_;
};

drogon::ResponseStreamPtr MakeStream(TransportLog* log) {
  return std::make_unique<drogon::ResponseStream>(
      trantor::AsyncStreamPtr(new FakeAsyncStream(log)));
}

SessionTerminal OkTerminal(FinishReason reason = FinishReason::kStopped) {
  SessionTerminal terminal;
  terminal.reason = reason;
  return terminal;
}

struct FrameBuilders {
  std::string deltas;   ///< Delta payloads, concatenated.
  std::string finals;   ///< One char per final-frame build.
  std::string errors;   ///< Status messages per error-frame build.
};

SseSink MakeSink(FrameBuilders* frames, bool keep_alive = false) {
  return SseSink(
      [frames](absl::string_view delta) {
        frames->deltas.append(delta);
        return std::string(delta);
      },
      [frames](const SessionTerminal&) {
        frames->finals.append("F");
        return std::string("final");
      },
      /*usage_frame=*/nullptr,
      [frames](const Status& status) {
        frames->errors.append(status.message());
        return std::string("error:");
      },
      keep_alive);
}

TEST(SseSinkTest, BuffersUntilAttachThenFlushes) {
  FrameBuilders frames;
  TransportLog log;
  auto sink = std::make_shared<SseSink>(MakeSink(&frames));
  sink->OnTextDelta("he");
  sink->OnTextDelta("llo");
  EXPECT_EQ(frames.deltas, "hello");

  sink->Attach(MakeStream(&log));
  // Each buffered delta flushed as its own SSE frame.
  EXPECT_NE(log.sent.find("data: he\n\n"), std::string::npos);
  EXPECT_NE(log.sent.find("data: llo\n\n"), std::string::npos);

  sink->OnTerminal(OkTerminal());
  EXPECT_EQ(frames.finals, "F");
  EXPECT_NE(log.sent.find("data: final\n\n"), std::string::npos);
  EXPECT_NE(log.sent.find("data: [DONE]\n\n"), std::string::npos);
  EXPECT_TRUE(log.closed);
}

TEST(SseSinkTest, TerminalBeforeAttachBuffersCompleteStream) {
  FrameBuilders frames;
  TransportLog log;
  auto sink = std::make_shared<SseSink>(MakeSink(&frames));
  sink->OnTerminal(OkTerminal(FinishReason::kLengthCapped));

  sink->Attach(MakeStream(&log));
  EXPECT_NE(log.sent.find("data: final\n\n"), std::string::npos);
  EXPECT_NE(log.sent.find("data: [DONE]\n\n"), std::string::npos);
  EXPECT_TRUE(log.closed);  // Attach closes a finished stream.
}

TEST(SseSinkTest, KeepAliveCommentOnAttach) {
  FrameBuilders frames;
  TransportLog log;
  auto sink = std::make_shared<SseSink>(MakeSink(&frames,
                                                 /*keep_alive=*/true));
  sink->Attach(MakeStream(&log));
  EXPECT_NE(log.sent.find(": keep-alive\n\n"), std::string::npos);
}

TEST(SseSinkTest, DeadStreamFailsWritesAndStillCloses) {
  FrameBuilders frames;
  TransportLog log;
  log.alive = false;
  auto sink = std::make_shared<SseSink>(MakeSink(&frames));
  sink->Attach(MakeStream(&log));

  EXPECT_FALSE(sink->OnTextDelta("x"));  // Client gone.
  sink->OnTerminal(OkTerminal());
  EXPECT_TRUE(log.closed);  // close() still attempted.
}

TEST(SseSinkTest, ErrorTerminalWritesErrorFrame) {
  FrameBuilders frames;
  TransportLog log;
  auto sink = std::make_shared<SseSink>(MakeSink(&frames));
  sink->Attach(MakeStream(&log));

  SessionTerminal terminal;
  terminal.error = absl::DeadlineExceededError("request_timeout");
  sink->OnTerminal(terminal);

  EXPECT_EQ(frames.finals, "");                  // No success frame.
  EXPECT_EQ(frames.errors, "request_timeout");   // Error builder ran.
  EXPECT_NE(log.sent.find("data: error:\n\n"), std::string::npos);
  EXPECT_NE(log.sent.find("data: [DONE]\n\n"), std::string::npos);
  EXPECT_TRUE(log.closed);
}

}  // namespace
}  // namespace inferx::server::http
