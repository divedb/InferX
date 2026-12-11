#include "http/embedding_handler.h"

#include <utility>

#include "absl/strings/str_cat.h"

#include "http/openai_format.h"
#include "http/respond.h"
#include "http/task_poster.h"
#include "server/engine_core.h"
#include "server/server_state.h"
#include "server/serving_types.h"
#include "server/tokenizer_pool.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

EmbeddingHttpHandler::EmbeddingHttpHandler(TokenizerPool* tokenizers,
                                           EngineCore* engine,
                                           ServerState* state,
                                           std::string served_model_name)
    : tokenizers_(tokenizers),
      engine_(engine),
      state_(state),
      served_model_name_(std::move(served_model_name)) {}

async_simple::coro::Lazy<void> EmbeddingHttpHandler::Handle(
    coro_http_request& request, coro_http_response& response) {
  if (engine_ == nullptr) {
    SetJson(response, cin::status_type::not_found,
            openai::ErrorBody("embeddings not supported by this model",
                              "invalid_request_error", ""));
    co_return;
  }
  auto rpc = openai::ParseEmbeddingRequest(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }
  ServerState::Guard guard(*state_, /*gated=*/true);
  if (!guard.admitted()) {
    SetOverloaded(response);
    co_return;
  }

  EncodeJob job;
  job.text = std::move(rpc->input);
  TaskPoster poster = MakeTaskPoster(request.get_conn());
  auto prompt_tokens = co_await tokenizers_->EncodeAsync(std::move(job),
                                                         poster);
  if (!prompt_tokens.ok()) {
    SetError(response, EncodeErrorStatus(prompt_tokens.status()),
             prompt_tokens.status());
    co_return;
  }

  const RequestId id = engine_->AllocateId();
  const RequestMeta meta{
      .id = absl::StrCat("embd-", id),
      .model = rpc->model.empty() ? served_model_name_ : rpc->model,
      .created = NowUnixSeconds(),
  };
  auto stream = engine_->Submit(Request(id, std::move(*prompt_tokens)),
                                poster);
  if (!stream.ok()) {
    SetError(response, HttpCodeFor(stream.status()), stream.status());
    co_return;
  }

  Status error = OkStatus();
  EmbeddingResult result;
  while (auto event = co_await stream->Next()) {
    if (event->terminal) {
      error = event->error;
      result.embedding = std::move(event->embedding);
      result.prompt_tokens =
          static_cast<std::uint32_t>(event->num_prompt_tokens);
      break;
    }
  }
  if (!error.ok()) {
    SetError(response, HttpCodeFor(error), error);
    co_return;
  }
  SetJson(response, cin::status_type::ok,
          openai::FormatEmbeddingResponse(result, meta));
  co_return;
}

}  // namespace inferx::server::http
