#pragma once

#include <ostream>
#include <string>
#include <utility>

#include "async_simple/coro/Lazy.h"
#include "async_simple/coro/SyncAwait.h"
#include "async_simple/executors/SimpleExecutor.h"
#include "inferx/engine/engine.h"

namespace inferx::example {

inline async_simple::coro::Lazy<Status> Generate(
    Engine& engine, std::string prompt, TaskPoster poster, std::ostream& out) {
  GenerationInput input;
  input.prompt = TextPrompt{std::move(prompt)};
  input.sampling.temperature = 0;
  input.sampling.max_tokens = 32;

  auto stream = engine.Generate(std::move(input), std::move(poster));
  while (auto event = co_await stream.Next()) {
    if (event->kind == CompletionEvent::Kind::kTextDelta) {
      out << event->text_delta << std::flush;
    } else if (event->kind == CompletionEvent::Kind::kTerminal) {
      if (event->reason == FinishReason::kAborted) {
        co_return absl::CancelledError("Generation aborted");
      }
      co_return event->error;
    }
  }
  co_return InternalError("Generation ended without a terminal event");
}

inline Status Run(Engine& engine, std::string prompt, std::ostream& out) {
  // Start and resume the coroutine on the same thread. Only the caller blocks.
  async_simple::executors::SimpleExecutor loop(1);
  TaskPoster poster;
  poster.post = [&loop](auto task) { loop.schedule(std::move(task)); };
  return async_simple::coro::syncAwait(
      Generate(engine, std::move(prompt), std::move(poster), out), &loop);
}

}  // namespace inferx::example
