#include "http/tokenize_handler.h"

#include <utility>

#include "inferx/core/logging.h"

#include "http/openai_format.h"
#include "http/respond.h"
#include "http/task_poster.h"
#include "server/server_state.h"
#include "server/serving_types.h"
#include "inferx/engine/engine.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

TokenizeHttpHandler::TokenizeHttpHandler(Engine* engine,
                                         ServerState* state)
    : engine_(engine), state_(state) {}

async_simple::coro::Lazy<void> TokenizeHttpHandler::Handle(
    coro_http_request& request, coro_http_response& response) {
  auto rpc = openai::ParseTokenizeRequest(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }
  ServerState::Guard guard(*state_, /*gated=*/false);
  if (!guard.admitted()) {
    SetOverloaded(response);
    co_return;
  }

  EncodeJob job;
  job.text = std::move(rpc->text);
  job.messages_json = std::move(rpc->messages_json);
  job.encode_options.add_special_tokens = rpc->add_special_tokens;
  TaskPoster poster = MakeTaskPoster(request.get_conn());
  auto tokens = co_await engine_->EncodeAsync(std::move(job), poster);
  if (state_->cancellation().stop_requested()) {
    SetOverloaded(response);
    co_return;
  }
  if (!tokens.ok()) {
    SetError(response, EncodeErrorStatus(tokens.status()), tokens.status());
    co_return;
  }

  TokenizeResult result;
  result.tokens = std::move(*tokens);
  result.count = static_cast<std::uint32_t>(result.tokens.size());
  const std::string json = openai::FormatTokenizeResponse(result);
  INFERX_LOG(INFO) << "tokenize response body: " << json;
  SetJson(response, cin::status_type::ok, json);
  co_return;
}

}  // namespace inferx::server::http
