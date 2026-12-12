#include "http/detokenize_handler.h"

#include <utility>

#include "http/openai_format.h"
#include "http/respond.h"
#include "server/serving_types.h"
#include "inferx/tokenizer/tokenizer_service.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

DetokenizeHttpHandler::DetokenizeHttpHandler(TokenizerService& tokenizer, ServerState& state)
    : tokenizer_(tokenizer), state_(state) {}

async_simple::coro::Lazy<void> DetokenizeHttpHandler::Handle(
    coro_http_request& request, coro_http_response& response) {
  auto rpc = openai::ParseDetokenizeRequest(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }
  ServerState::Guard guard(state_, /*gated=*/false);
  if (!guard.admitted()) {
    SetOverloaded(response);
    co_return;
  }
  auto text = tokenizer_.Decode(rpc->tokens);
  if (!text.ok()) {
    SetError(response, cin::status_type::internal_server_error, text.status());
    co_return;
  }
  DetokenizeResult result;
  result.text = std::move(*text);
  SetJson(response, cin::status_type::ok,
          openai::FormatDetokenizeResponse(result));
  co_return;
}

}  // namespace inferx::server::http
