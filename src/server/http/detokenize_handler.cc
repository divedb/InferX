#include "http/detokenize_handler.h"

#include "http/openai_format.h"
#include "http/respond.h"
#include "server/serving_types.h"
#include "inferx/tokenizer/tokenizer_pool.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

DetokenizeHttpHandler::DetokenizeHttpHandler(TokenizerPool* tokenizers)
    : tokenizers_(tokenizers) {}

async_simple::coro::Lazy<void> DetokenizeHttpHandler::Handle(
    coro_http_request& request, coro_http_response& response) {
  auto rpc = openai::ParseDetokenizeRequest(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }
  auto tokenizer = tokenizers_->DecodeTokenizerForCurrentThread();
  if (!tokenizer.ok()) {
    SetError(response, cin::status_type::internal_server_error,
             tokenizer.status());
    co_return;
  }
  DetokenizeResult result;
  result.text =
      (*tokenizer)->Decode(rpc->tokens, /*skip_special_tokens=*/true);
  SetJson(response, cin::status_type::ok,
          openai::FormatDetokenizeResponse(result));
  co_return;
}

}  // namespace inferx::server::http
