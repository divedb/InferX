#include "http/embedding_handler.h"

#include <utility>

#include "absl/strings/str_cat.h"

#include "http/openai_format.h"
#include "http/respond.h"
#include "http/task_poster.h"
#include "server/serving_types.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

EmbeddingHttpHandler::EmbeddingHttpHandler(ServerState& state,
                                           Engine& engine,
                                           std::string served_model_name)
    : state_(state),
      engine_(engine),
      served_model_name_(std::move(served_model_name)) {}

async_simple::coro::Lazy<void> EmbeddingHttpHandler::Handle(
    coro_http_request& request, coro_http_response& response) {
  auto rpc = openai::ParseEmbeddingRequest(request.get_body());
  if (!rpc.ok()) {
    SetError(response, cin::status_type::bad_request, rpc.status());
    co_return;
  }

  ServerState::Guard guard(state_, /*gated=*/true);
  if (!guard.admitted()) {
    SetOverloaded(response);
    co_return;
  }

  EmbeddingInput embedding;
  embedding.prompt = TextPrompt{std::move(rpc->input)};
  TaskPoster poster = MakeTaskPoster(request.get_conn());
  EmbeddingStream stream = engine_.Embed(std::move(embedding), poster);

  std::stop_callback cancel(state_.cancellation(), [&stream] { stream.Cancel(); });

  // The session's single event: the vector, or the mapped failure.
  auto event = co_await stream.Next();
  if (!event || event->failure != SessionFailurePhase::kNone) {
    Status error = event ? event->error
                         : InternalError("session ended without an event");
    RespondSessionFailure(response,
                          event ? event->failure
                                : SessionFailurePhase::kEngine,
                          error);
    co_return;
  }

  RequestMeta meta{
      .id = absl::StrCat("embd-", event->request_id),
      .model = rpc->model.empty() ? served_model_name_ : rpc->model,
      .created = event->created,
  };
  EmbeddingResult result;
  result.embedding = std::move(event->embedding);
  result.prompt_tokens = event->prompt_tokens;
  SetJson(response, cin::status_type::ok,
          openai::FormatEmbeddingResponse(result, meta));
  co_return;
}

}  // namespace inferx::server::http
