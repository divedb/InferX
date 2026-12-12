#include "http/routes.h"

#include <memory>
#include <utility>

#include "http/completion_handler.h"
#include "http/detokenize_handler.h"
#include "http/embedding_handler.h"
#include "http/system_handler.h"
#include "http/tokenize_handler.h"
#include "inferx/engine/engine.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

Router BuildRoutes(const HandlerDeps& deps) {
  Router routes;
  const VocabInfo vocab = deps.engine->vocab_info();

  // Tokenizer-only deployments leave the inference routes unregistered.
  if (deps.engine->HasInference()) {
    CompletionSettings settings{deps.served_model_name,
                                deps.default_sampling, vocab,
                                deps.default_completion_max_tokens};

    routes.Add(cin::http_method::POST, "/v1/chat/completions",
               /*require_auth=*/true,
               std::make_unique<ChatCompletionsHttpHandler>(
                   *deps.state, *deps.engine, settings));

    routes.Add(cin::http_method::POST, "/v1/completions",
               /*require_auth=*/true,
               std::make_unique<TextCompletionsHttpHandler>(
                   *deps.state, *deps.engine, settings));

    EmbeddingService embedding_service{SessionResources::From(*deps.engine)};
    routes.Add(cin::http_method::POST, "/v1/embeddings",
               /*require_auth=*/true,
               std::make_unique<EmbeddingHttpHandler>(
                   *deps.state, embedding_service, deps.served_model_name));
  }

  // ---- POST /v1/... --------------------------------------------------

  routes.Add(cin::http_method::POST, "/v1/tokenize", /*require_auth=*/true,
             std::make_unique<TokenizeHttpHandler>(deps.engine,
                                                   deps.state));

  routes.Add(cin::http_method::POST, "/v1/detokenize",
             /*require_auth=*/true,
             std::make_unique<DetokenizeHttpHandler>(deps.engine));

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
