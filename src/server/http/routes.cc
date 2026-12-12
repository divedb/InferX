#include "http/routes.h"

#include <memory>
#include <utility>

#include "http/completion_handler.h"
#include "http/detokenize_handler.h"
#include "http/embedding_handler.h"
#include "http/system_handler.h"
#include "http/tokenize_handler.h"
#include "server/serving_types.h"
#include "inferx/tokenizer/tokenizer_pool.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

Router BuildRoutes(const HandlerDeps& deps) {
  Router routes;
  const VocabInfo vocab = deps.tokenizers->vocab_info();

  // Inference endpoints exist only with an engine behind them;
  // otherwise the routes are absent (404) — an honest answer for a
  // server without that capability (decision F). The handlers are pure
  // protocol adapters; the session logic lives in the services.
  if (deps.engine != nullptr) {
    CompletionService completion_service{CompletionService::Deps{
        deps.tokenizers, deps.engine, vocab}};
    CompletionSettings settings{deps.served_model_name,
                                deps.default_sampling, vocab,
                                deps.default_completion_max_tokens};

    routes.Add(cin::http_method::POST, "/v1/chat/completions",
               /*require_auth=*/true,
               std::make_unique<ChatCompletionsHttpHandler>(
                   *deps.state, completion_service, settings));

    routes.Add(cin::http_method::POST, "/v1/completions",
               /*require_auth=*/true,
               std::make_unique<TextCompletionsHttpHandler>(
                   *deps.state, completion_service, settings));

    EmbeddingService embedding_service{EmbeddingService::Deps{
        deps.tokenizers, deps.engine}};
    routes.Add(cin::http_method::POST, "/v1/embeddings",
               /*require_auth=*/true,
               std::make_unique<EmbeddingHttpHandler>(
                   *deps.state, embedding_service, deps.served_model_name));
  }

  // ---- POST /v1/... --------------------------------------------------

  routes.Add(cin::http_method::POST, "/v1/tokenize", /*require_auth=*/true,
             std::make_unique<TokenizeHttpHandler>(deps.tokenizers,
                                                   deps.state));

  routes.Add(cin::http_method::POST, "/v1/detokenize",
             /*require_auth=*/true,
             std::make_unique<DetokenizeHttpHandler>(deps.tokenizers));

  // ---- GET -----------------------------------------------------------

  routes.Add(cin::http_method::GET, "/v1/models", /*require_auth=*/true,
             std::make_unique<ModelsHttpHandler>(deps.served_model_name));

  // /health stays open for probes.
  routes.Add(cin::http_method::GET, "/health", /*require_auth=*/false,
             std::make_unique<HealthHttpHandler>(deps.state));

  routes.Add(cin::http_method::GET, "/metrics", /*require_auth=*/true,
             std::make_unique<MetricsHttpHandler>(deps.state));

  return routes;
}

}  // namespace inferx::server::http
