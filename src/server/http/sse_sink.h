#ifndef INFERX_SERVER_HTTP_SSE_SINK_H_
#define INFERX_SERVER_HTTP_SSE_SINK_H_

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "absl/types/span.h"
#include "drogon/HttpResponse.h"
#include "inferx/core/status.h"
#include "server/request_session.h"

namespace inferx::server::http {

/// \brief Streaming sink: owns the Drogon ResponseStream after headers
///        flush (docs/server_design.md §5.7).
///
/// Frames are produced by injected builders (one JSON payload each); the
/// sink adds the SSE `data:` framing and, after Attach, writes through
/// ResponseStream::send (thread-safe; returns false once the client is
/// gone). Frames written before Attach (a tiny prompt can finish before
/// Drogon flushes headers) are buffered and flushed on attach — Attach
/// and Drain both run on the pinned loop, so the handoff is race-free.
class SseSink : public SessionSink {
 public:
  /// \param delta_frame  JSON payload for a text delta.
  /// \param final_frame  JSON payload for the terminal choice chunk.
  /// \param usage_frame  Optional usage-only chunk (include_usage);
  ///                     null when not requested.
  /// \param error_frame  JSON payload for an in-stream error event.
  /// \param keep_alive   Emit a `: keep-alive` comment on attach
  ///                     (sse_early_headers).
  SseSink(
      std::function<std::string(absl::string_view)> delta_frame,
      std::function<std::string(const SessionTerminal&)> final_frame,
      std::function<std::string(const SessionTerminal&)> usage_frame,
      std::function<std::string(const Status&)> error_frame, bool keep_alive);

  /// \brief Takes ownership of the live stream. Pinned loop only; called
  ///        from the newAsyncStreamResponse callback.
  void Attach(drogon::ResponseStreamPtr stream);

  bool OnTextDelta(absl::string_view delta) override;
  void OnTerminal(const SessionTerminal& terminal) override;

 private:
  /// Writes one complete SSE frame payload. Returns false when dead.
  bool WriteFrame(const std::string& payload);
  bool WriteRaw(const std::string& data);
  /// Attached-only write without the closed_ guard (Attach flushes
  /// frames buffered before Close()).
  bool WriteThrough(const std::string& data);
  void Close();

  std::function<std::string(absl::string_view)> delta_frame_;
  std::function<std::string(const SessionTerminal&)> final_frame_;
  std::function<std::string(const SessionTerminal&)> usage_frame_;
  std::function<std::string(const Status&)> error_frame_;
  drogon::ResponseStreamPtr stream_;
  bool attached_ = false;
  bool dead_ = false;
  bool closed_ = false;
  std::vector<std::string> pending_;  // Frames buffered before Attach.
};

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_SSE_SINK_H_
