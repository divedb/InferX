#include "inferx/engine/engine.h"

#include <memory>
#include <utility>

#include "async_simple/coro/Lazy.h"
#include "engine/session_resources.h"
#include "inferx/core/time.h"
#include "inferx/engine/request_stream.h"
#include "inferx/tokenizer/stream_detokenizer.h"

namespace inferx {
namespace {

Status ValidateInput(const GenerationInput& input, TokenId max_id) {
  if (input.prompt.empty() == input.messages_json.empty()) {
    return InvalidArgumentError("provide exactly one of prompt and messages_json");
  }
  if (!input.messages_json.empty() && input.chat_options.continue_final_message &&
      input.chat_options.add_generation_prompt) {
    return InvalidArgumentError("cannot continue a message and add a generation prompt");
  }
  const auto& sampling = input.sampling;
  INFERX_RETURN_IF_ERROR(sampling.Validate());
  for (TokenId id : sampling.stop_token_ids) {
    if (id > max_id) return InvalidArgumentError("stop token outside vocabulary");
  }
  for (TokenId id : sampling.allowed_token_ids) {
    if (id > max_id) return InvalidArgumentError("allowed token outside vocabulary");
  }
  for (const auto& [id, bias] : sampling.logit_bias) {
    if (id > max_id) return InvalidArgumentError("logit bias outside vocabulary");
  }
  return OkStatus();
}

void FailSession(EventStreamProducer<CompletionEvent>& producer,
                  SessionFailurePhase phase, Status error) {
  CompletionEvent event;
  event.kind = CompletionEvent::Kind::kTerminal;
  event.failure = phase;
  event.error = std::move(error);
  producer.Push(std::move(event));
}

async_simple::coro::Lazy<void> RunSession(
    SessionResources deps, GenerationInput request,
    EventStreamProducer<CompletionEvent> producer, TaskPoster poster) {
  if (!deps.engine) {
    FailSession(producer, SessionFailurePhase::kEngine,
                FailedPreconditionError("inference backend is unavailable"));
    co_return;
  }
  if (!poster.post) {
    FailSession(producer, SessionFailurePhase::kEncode,
                InvalidArgumentError("generation requires a task poster"));
    co_return;
  }
  if (auto status = ValidateInput(request, deps.vocab.max_token_id);
      !status.ok()) {
    FailSession(producer, SessionFailurePhase::kEncode, std::move(status));
    co_return;
  }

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

  if (prompt_tokens->empty()) {
    FailSession(producer, SessionFailurePhase::kEncode,
                InvalidArgumentError("prompt encoded to zero tokens"));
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
  auto tokens = std::make_shared<RequestStream>(std::move(*submitted));

  // Also forwards cancellation that raced with Submit.
  producer.SetAbortHook([tokens] { tokens->Cancel(); });

  // A failed decoder must produce a terminal error before kStarted.
  auto tokenizer = deps.tokenizers->DecodeTokenizerForCurrentThread();
  if (!tokenizer.ok()) {
    tokens->Cancel();
    FailSession(producer, SessionFailurePhase::kEngine, tokenizer.status());
    co_return;
  }
  StreamDetokenizer detok(std::move(*tokenizer));

  // The caller can now consume text deltas.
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
  while (auto engine_event = co_await tokens->Next()) {
    if (engine_event->terminal) {
      // A token limit can leave a partial UTF-8 character.
      if (std::string tail = detok.Flush(); !tail.empty()) {
        CompletionEvent tail_delta;
        tail_delta.kind = CompletionEvent::Kind::kTextDelta;
        tail_delta.text_delta = std::move(tail);
        producer.Push(std::move(tail_delta));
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
    delta.text_delta = detok.Feed(engine_event->tokens);
    producer.Push(std::move(delta));
  }
}

}  // namespace

CompletionStream Engine::Generate(GenerationInput input, TaskPoster poster) {
  EventStreamProducer<CompletionEvent> producer{poster};
  auto stream = producer.MakeStream();
  RunSession(SessionResources::From(*this), std::move(input), producer,
             std::move(poster))
      .start([producer](async_simple::Try<void> result) mutable {
        if (result.hasError()) {
          FailSession(producer, SessionFailurePhase::kEngine,
                      InternalError("generation session failed unexpectedly"));
        }
      });
  return stream;
}

}  // namespace inferx
