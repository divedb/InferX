#include "server/completion_service.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "async_simple/coro/Lazy.h"
#include "inferx/core/logging.h"
#include "inferx/engine/request_stream.h"
#include "inferx/tokenizer/stream_detokenizer.h"
#include "server/serving_types.h"

namespace inferx::server {

namespace {

void FailSession(EventStreamProducer<CompletionEvent>& producer,
                  SessionFailurePhase phase, Status error) {
  CompletionEvent event;
  event.kind = CompletionEvent::Kind::kTerminal;
  event.failure = phase;
  event.error = std::move(error);
  producer.Push(std::move(event));
}

async_simple::coro::Lazy<void> RunSession(
    CompletionService::Deps deps, GenerationInput request,
    EventStreamProducer<CompletionEvent> producer, TaskPoster poster) {
  // 1. Encode: chat renders the template (no special tokens), plain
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
  if (producer.CancellationRequested()) {
    CompletionEvent aborted;
    aborted.kind = CompletionEvent::Kind::kTerminal;
    aborted.reason = FinishReason::kAborted;
    producer.Push(std::move(aborted));
    co_return;
  }
  if (!prompt_tokens.ok()) {
    FailSession(producer, SessionFailurePhase::kEncode,
                prompt_tokens.status());
    co_return;
  }

  // 2. Context-length check.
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

  // 3. Submit to the engine.
  const RequestId id = deps.engine->AllocateId();
  const std::int64_t created = NowUnixSeconds();
  auto submitted = deps.engine->Submit(
      Request{id, std::move(*prompt_tokens), std::move(request.sampling)},
      poster);
  if (!submitted.ok()) {
    FailSession(producer, SessionFailurePhase::kEngine,
                submitted.status());
    co_return;
  }
  auto engine = std::make_shared<RequestStream>(std::move(*submitted));

  // Also forwards cancellation that raced with Submit.
  producer.SetAbortHook([engine] { engine->Cancel(); });

  // 4. Started: the handler may commit streaming headers now.
  CompletionEvent started;
  started.kind = CompletionEvent::Kind::kStarted;
  started.request_id = id;
  started.created = created;
  producer.Push(std::move(started));

  // 5. Pump: token batches → incrementally detokenized deltas; terminal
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
}

}  // namespace

CompletionService::CompletionService(Deps deps) : deps_(std::move(deps)) {}

CompletionStream CompletionService::StartSession(GenerationInput request,
                                                 TaskPoster poster) {
  EventStreamProducer<CompletionEvent> producer{poster};
  CompletionStream stream = producer.MakeStream();
  RunSession(deps_, std::move(request), std::move(producer), poster)
      .start([](async_simple::Try<void>) {});
  return stream;
}

}  // namespace inferx::server
