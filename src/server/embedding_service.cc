#include "server/embedding_service.h"

#include <memory>
#include <utility>
#include <vector>

#include "async_simple/coro/Lazy.h"
#include "inferx/engine/request_stream.h"
#include "server/serving_types.h"

namespace inferx::server {

namespace {

void FailSession(EventStreamProducer<EmbeddingEvent>& producer,
                  SessionFailurePhase phase, Status error) {
  EmbeddingEvent event;
  event.failure = phase;
  event.error = std::move(error);
  producer.Push(std::move(event));
}

async_simple::coro::Lazy<void> RunSession(
    EmbeddingService::Deps deps, EmbeddingInput request,
    EventStreamProducer<EmbeddingEvent> producer, TaskPoster poster) {
  // 1. Encode.
  EncodeJob job;
  job.text = std::move(request.prompt);
  auto prompt_tokens = co_await deps.tokenizers->EncodeAsync(std::move(job),
                                                             poster);
  if (producer.CancellationRequested()) {
    FailSession(producer, SessionFailurePhase::kEngine,
                absl::CancelledError("embedding cancelled before submission"));
    co_return;
  }
  if (!prompt_tokens.ok()) {
    FailSession(producer, SessionFailurePhase::kEncode,
                prompt_tokens.status());
    co_return;
  }

  // 2. Submit. Embedding inference (a prompt-only forward that fills
  //    the terminal's embedding vector) is not implemented in the
  //    engine yet: bound the wasted generation to one token and fail
  //    the session honestly at the terminal below.
  const RequestId id = deps.engine->AllocateId();
  const std::int64_t created = NowUnixSeconds();
  sampling::SamplingParams params;
  params.max_tokens = 1;
  auto submitted = deps.engine->Submit(
      Request{id, std::move(*prompt_tokens), std::move(params)}, poster);
  if (!submitted.ok()) {
    FailSession(producer, SessionFailurePhase::kEngine,
                submitted.status());
    co_return;
  }
  auto engine = std::make_shared<RequestStream>(std::move(*submitted));

  // Also forwards cancellation that raced with Submit.
  producer.SetAbortHook([engine] { engine->Cancel(); });

  // 3. Consume to the terminal: one event carries the vector.
  EmbeddingEvent event;
  event.request_id = id;
  event.created = created;
  bool terminal_seen = false;
  while (auto engine_event = co_await engine->Next()) {
    if (engine_event->terminal) {
      terminal_seen = true;
      event.embedding = std::move(engine_event->embedding);
      event.prompt_tokens =
          static_cast<std::uint32_t>(engine_event->num_prompt_tokens);
      if (engine_event->reason == FinishReason::kAborted) {
        event.failure = SessionFailurePhase::kEngine;
        event.error = absl::CancelledError("embedding cancelled");
      } else if (!engine_event->error.ok()) {
        event.failure = SessionFailurePhase::kEngine;
        event.error = engine_event->error;
      }
      break;
    }
    // Embeddings emit no deltas; trailing batches are ignored.
  }
  if (terminal_seen && event.failure == SessionFailurePhase::kNone &&
      event.embedding.empty()) {
    // The engine ran the request as a generation and produced no
    // vector: fail honestly instead of answering 200 with empty data.
    event.failure = SessionFailurePhase::kEngine;
    event.error = UnimplementedError(
        "embedding inference is not supported by this engine yet");
  }
  producer.Push(std::move(event));
}

}  // namespace

EmbeddingService::EmbeddingService(Deps deps) : deps_(std::move(deps)) {}

EmbeddingStream EmbeddingService::StartSession(EmbeddingInput request,
                                               TaskPoster poster) {
  EventStreamProducer<EmbeddingEvent> producer{poster};
  EmbeddingStream stream = producer.MakeStream();
  RunSession(deps_, std::move(request), std::move(producer), poster)
      .start([](async_simple::Try<void>) {});
  return stream;
}

}  // namespace inferx::server
