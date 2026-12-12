#include "server/completion_service.h"

#include <atomic>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "inferx/core/logging.h"
#include "inferx/engine/request_stream.h"
#include "server/stream_detokenizer.h"

namespace inferx::server {

namespace {

/// Consumer cancellation state, shared between the early abort hook
/// (installed before the session spawns) and the session coroutine
/// (which bridges it to the engine once submitted).
struct CancelFlag {
  std::atomic<bool> requested{false};
};

void FailSession(EventStreamProducer<CompletionEvent>& producer,
                  SessionFailurePhase phase, Status error) {
  CompletionEvent event;
  event.kind = CompletionEvent::Kind::kTerminal;
  event.failure = phase;
  event.error = std::move(error);
  producer.Push(std::move(event));
}

/// \brief One generation session: admission → encode → context check →
///        submit → token pump. This coroutine's frame IS the session —
///        the admission slot (Guard) lives here for the whole
///        generation and releases when the frame unwinds.
async_simple::coro::Lazy<void> RunSession(
    CompletionService::Deps deps, CompletionRequest request,
    EventStreamProducer<CompletionEvent> producer, TaskPoster poster,
    std::shared_ptr<CancelFlag> cancelled) {
  // 1. Admit (drain-aware slot, held for the whole session).
  ServerState::Guard guard(*deps.state, /*gated=*/true);
  if (!guard.admitted()) {
    FailSession(producer, SessionFailurePhase::kAdmission,
                ResourceExhaustedError("server overloaded"));
    co_return;
  }

  // 2. Encode: chat renders the template (no special tokens), plain
  //    prompts add them. Suspends until a pool worker finishes.
  EncodeJob job;
  if (!request.messages_json.empty()) {
    job.messages_json = std::move(request.messages_json);
    job.chat_options = std::move(request.chat_options);
  } else {
    job.text = std::move(request.prompt);
  }
  auto prompt_tokens = co_await deps.tokenizers->EncodeAsync(std::move(job),
                                                             poster);
  if (!prompt_tokens.ok()) {
    FailSession(producer, SessionFailurePhase::kEncode,
                prompt_tokens.status());
    co_return;
  }

  // 3. Context-length check.
  if (deps.vocab.model_max_len > 0) {
    const std::int64_t needed =
        static_cast<std::int64_t>(prompt_tokens->size()) +
        static_cast<std::int64_t>(request.sampling.max_tokens);
    if (needed > deps.vocab.model_max_len) {
      FailSession(
          producer, SessionFailurePhase::kContextLength,
          InvalidArgumentError("prompt (", prompt_tokens->size(),
                               " tokens) + max_tokens (",
                               request.sampling.max_tokens,
                               ") exceeds the model context length (",
                               deps.vocab.model_max_len, ")"));
      co_return;
    }
  }

  // 4. Submit to the engine.
  const RequestId id = deps.engine->AllocateId();
  const std::int64_t created = NowUnixSeconds();
  auto submitted = deps.engine->Submit(
      GenerateRequest{.id = id,
                      .prompt_tokens = std::move(*prompt_tokens),
                      .sampling = request.sampling},
      poster);
  if (!submitted.ok()) {
    FailSession(producer, SessionFailurePhase::kEngine,
                submitted.status());
    co_return;
  }
  auto engine = std::make_shared<RequestStream>(std::move(*submitted));

  // Bridge consumer cancellation to the engine (the early hook only
  // set the flag; a consumer dropped during the prologue is caught up
  // here).
  producer.SetAbortHook([cancelled, engine] {
    cancelled->requested.store(true, std::memory_order_relaxed);
    engine->Cancel();
  });
  if (cancelled->requested.load(std::memory_order_relaxed)) {
    engine->Cancel();
  }

  // 5. Started: the handler may commit streaming headers now.
  CompletionEvent started;
  started.kind = CompletionEvent::Kind::kStarted;
  started.request_id = id;
  started.created = created;
  producer.Push(std::move(started));

  // 6. Pump: token batches → incrementally detokenized deltas; terminal
  //    → usage. The session's StreamDetokenizer lives in this frame and
  //    holds split UTF-8 tails across batches (docs/design_review.md
  //    §5.6).
  std::uint32_t completion_tokens = 0;
  std::optional<StreamDetokenizer> detok;
  if (auto tokenizer = deps.tokenizers->DecodeTokenizerForCurrentThread();
      tokenizer.ok()) {
    detok.emplace(std::move(*tokenizer));
  } else {
    INFERX_LOG(ERROR) << "decode tokenizer unavailable: "
                      << tokenizer.status();
  }
  while (auto engine_event = co_await engine->Next()) {
    if (engine_event->terminal) {
      if (detok) {
        // A max_tokens cut may leave a mid-character tail: emit the
        // decoded bytes rather than dropping them.
        if (std::string tail = detok->Flush(); !tail.empty()) {
          CompletionEvent tail_delta;
          tail_delta.kind = CompletionEvent::Kind::kTextDelta;
          tail_delta.text_delta = std::move(tail);
          producer.Push(std::move(tail_delta));
        }
      }
      CompletionEvent done;
      done.kind = CompletionEvent::Kind::kTerminal;
      done.request_id = id;
      done.created = created;
      done.reason = engine_event->reason;
      done.prompt_tokens =
          static_cast<std::uint32_t>(engine_event->num_prompt_tokens);
      done.completion_tokens = completion_tokens;
      if (!engine_event->error.ok()) {
        done.failure = SessionFailurePhase::kEngine;
        done.error = engine_event->error;
      }
      producer.Push(std::move(done));
      break;
    }
    completion_tokens +=
        static_cast<std::uint32_t>(engine_event->tokens.size());
    CompletionEvent delta;
    delta.kind = CompletionEvent::Kind::kTextDelta;
    delta.text_delta = detok ? detok->Feed(engine_event->tokens) : "";
    producer.Push(std::move(delta));
  }
  // The admission slot releases when this frame unwinds.
}

}  // namespace

CompletionService::CompletionService(Deps deps) : deps_(deps) {}

CompletionStream CompletionService::StartSession(CompletionRequest request,
                                                 TaskPoster poster) {
  EventStreamProducer<CompletionEvent> producer{poster};
  CompletionStream stream = producer.MakeStream();
  // Early cancellation: a consumer dropped before the engine exists
  // still stops the session after submit (the flag is checked there).
  auto cancelled = std::make_shared<CancelFlag>();
  producer.SetAbortHook(
      [cancelled] { cancelled->requested.store(true, std::memory_order_relaxed); });
  RunSession(deps_, std::move(request), std::move(producer), poster,
             std::move(cancelled))
      .start([](async_simple::Try<void>) {});
  return stream;
}

}  // namespace inferx::server
