#include "server/embedding_service.h"

#include <atomic>
#include <memory>
#include <utility>
#include <vector>

#include "inferx/core/logging.h"
#include "inferx/engine/request_stream.h"

namespace inferx::server {

namespace {

struct CancelFlag {
  std::atomic<bool> requested{false};
};

void FailSession(EventStreamProducer<EmbeddingEvent>& producer,
                  SessionFailurePhase phase, Status error) {
  EmbeddingEvent event;
  event.failure = phase;
  event.error = std::move(error);
  producer.Push(std::move(event));
}

/// \brief One embedding session: admission → encode → submit →
///        terminal. The frame IS the session (the admission slot lives
///        here for the whole request).
async_simple::coro::Lazy<void> RunSession(
    EmbeddingService::Deps deps, EmbeddingRequest request,
    EventStreamProducer<EmbeddingEvent> producer, TaskPoster poster,
    std::shared_ptr<CancelFlag> cancelled) {
  // 1. Admit.
  ServerState::Guard guard(*deps.state, /*gated=*/true);
  if (!guard.admitted()) {
    FailSession(producer, SessionFailurePhase::kAdmission,
                ResourceExhaustedError("server overloaded"));
    co_return;
  }

  // 2. Encode.
  EncodeJob job;
  job.text = std::move(request.prompt);
  auto prompt_tokens = co_await deps.tokenizers->EncodeAsync(std::move(job),
                                                             poster);
  if (!prompt_tokens.ok()) {
    FailSession(producer, SessionFailurePhase::kEncode,
                prompt_tokens.status());
    co_return;
  }

  // 3. Submit. Embedding inference (a prompt-only forward that fills
  //    the terminal's embedding vector) is not implemented in the
  //    engine yet: bound the wasted generation to one token and fail
  //    the session honestly at the terminal below.
  const RequestId id = deps.engine->AllocateId();
  const std::int64_t created = NowUnixSeconds();
  GenerateRequest generate;
  generate.id = id;
  generate.prompt_tokens = std::move(*prompt_tokens);
  generate.sampling.max_tokens = 1;
  auto submitted = deps.engine->Submit(std::move(generate), poster);
  if (!submitted.ok()) {
    FailSession(producer, SessionFailurePhase::kEngine,
                submitted.status());
    co_return;
  }
  auto engine = std::make_shared<RequestStream>(std::move(*submitted));

  producer.SetAbortHook([cancelled, engine] {
    cancelled->requested.store(true, std::memory_order_relaxed);
    engine->Cancel();
  });
  if (cancelled->requested.load(std::memory_order_relaxed)) {
    engine->Cancel();
  }

  // 4. Consume to the terminal: one event carries the vector.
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
      if (!engine_event->error.ok()) {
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

EmbeddingService::EmbeddingService(Deps deps) : deps_(deps) {}

EmbeddingStream EmbeddingService::StartSession(EmbeddingRequest request,
                                               TaskPoster poster) {
  EventStreamProducer<EmbeddingEvent> producer{poster};
  EmbeddingStream stream = producer.MakeStream();
  auto cancelled = std::make_shared<CancelFlag>();
  producer.SetAbortHook(
      [cancelled] { cancelled->requested.store(true, std::memory_order_relaxed); });
  RunSession(deps_, std::move(request), std::move(producer), poster,
             std::move(cancelled))
      .start([](async_simple::Try<void>) {});
  return stream;
}

}  // namespace inferx::server
