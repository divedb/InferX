#include "inferx/engine/engine.h"

#include <utility>

#include "async_simple/coro/Lazy.h"
#include "engine/session_resources.h"

namespace inferx {
namespace {

void FailSession(EventStreamProducer<EmbeddingEvent>& producer,
                  SessionFailurePhase phase, Status error) {
  EmbeddingEvent event;
  event.failure = phase;
  event.error = std::move(error);
  producer.Push(std::move(event));
}

async_simple::coro::Lazy<void> RunSession(
    std::shared_ptr<SessionResources> deps, EmbeddingInput request,
    EventStreamProducer<EmbeddingEvent> producer, TaskPoster poster) {
  if (!deps->core) {
    FailSession(producer, SessionFailurePhase::kEngine,
                FailedPreconditionError("inference backend is unavailable"));
    co_return;
  }
  if (!poster.post) {
    FailSession(producer, SessionFailurePhase::kEncode,
                InvalidArgumentError("embedding requires a task poster"));
    co_return;
  }

  // 1. Encode.
  EncodeJob job;
  job.text = std::move(request.prompt);
  auto prompt_tokens = co_await deps->tokenizers->EncodeAsync(std::move(job),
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

  // Preserve the existing one-token submission until the backend supports
  // prompt-only embedding inference.
  sampling::SamplingParams params;
  params.max_tokens = 1;
  auto submitted = deps->Submit(std::move(*prompt_tokens), std::move(params),
                               std::move(poster), producer);
  if (!submitted.ok()) {
    FailSession(producer, SessionFailurePhase::kEngine, submitted.status());
    co_return;
  }

  // Ignore generated batches. Only the terminal can carry an embedding.
  while (auto result = co_await submitted->tokens->Next()) {
    if (!result->terminal) continue;
    EmbeddingEvent event;
    event.request_id = submitted->id;
    event.created = submitted->created;
    event.prompt_tokens = static_cast<std::uint32_t>(result->num_prompt_tokens);
    if (result->reason == FinishReason::kAborted) {
      event.error = absl::CancelledError("embedding cancelled");
    } else if (!result->error.ok()) {
      event.error = std::move(result->error);
    } else if (result->embedding.empty()) {
      event.error = UnimplementedError(
          "embedding inference is not supported by this engine yet");
    } else {
      event.embedding = std::move(result->embedding);
    }
    if (!event.error.ok()) event.failure = SessionFailurePhase::kEngine;
    producer.Push(std::move(event));
    co_return;
  }
  FailSession(producer, SessionFailurePhase::kEngine,
              InternalError("embedding stream ended without a terminal event"));
}

}  // namespace

EmbeddingStream Engine::Embed(EmbeddingInput input, TaskPoster poster) {
  EventStreamProducer<EmbeddingEvent> producer{poster};
  auto stream = producer.MakeStream();
  RunSession(resources_, std::move(input), producer, std::move(poster))
      .start([producer](async_simple::Try<void> result) mutable {
        if (result.hasError()) {
          FailSession(producer, SessionFailurePhase::kEngine,
                      InternalError("embedding session failed unexpectedly"));
        }
      });
  return stream;
}

}  // namespace inferx
