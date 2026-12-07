#include "http/sse_sink.h"

#include <utility>

namespace inferx::server::http {

SseSink::SseSink(
    std::function<std::string(absl::string_view)> delta_frame,
    std::function<std::string(const SessionTerminal&)> final_frame,
    std::function<std::string(const SessionTerminal&)> usage_frame,
    std::function<std::string(const Status&)> error_frame, bool keep_alive)
    : delta_frame_(std::move(delta_frame)),
      final_frame_(std::move(final_frame)),
      usage_frame_(std::move(usage_frame)),
      error_frame_(std::move(error_frame)) {
  if (keep_alive) {
    pending_.push_back(": keep-alive\n\n");
  }
}

void SseSink::Attach(drogon::ResponseStreamPtr stream) {
  stream_ = std::move(stream);
  attached_ = true;
  // Buffered frames (including a whole terminal sequence from a request
  // that finished before headers flushed) predate Close(); flush them
  // without the closed_ guard, which only rejects post-close writes.
  for (auto& frame : pending_) {
    if (!WriteThrough(frame)) break;
  }
  pending_.clear();
  if (closed_ || dead_) Close();
}

bool SseSink::OnTextDelta(absl::string_view delta) {
  if (dead_ || delta.empty() || delta_frame_ == nullptr) {
    return !dead_;
  }
  return WriteFrame(delta_frame_(delta));
}

void SseSink::OnTerminal(const SessionTerminal& terminal) {
  if (dead_) {
    Close();
    return;
  }
  if (!terminal.error.ok()) {
    if (error_frame_ != nullptr) {
      WriteFrame(error_frame_(terminal.error));
    }
  } else {
    if (final_frame_ != nullptr) WriteFrame(final_frame_(terminal));
    if (usage_frame_ != nullptr) WriteFrame(usage_frame_(terminal));
  }
  WriteRaw("data: [DONE]\n\n");
  Close();
}

bool SseSink::WriteFrame(const std::string& payload) {
  return WriteRaw("data: " + payload + "\n\n");
}

bool SseSink::WriteRaw(const std::string& data) {
  if (closed_ || dead_) {
    dead_ = true;
    return false;
  }
  if (!attached_) {
    pending_.push_back(data);
    return true;
  }
  return WriteThrough(data);
}

bool SseSink::WriteThrough(const std::string& data) {
  if (stream_ == nullptr) {
    dead_ = true;
    return false;
  }
  if (!stream_->send(data)) {
    dead_ = true;
    return false;
  }
  return true;
}

void SseSink::Close() {
  closed_ = true;
  if (attached_ && stream_) {
    stream_->close();
    stream_.reset();
  }
}

}  // namespace inferx::server::http
