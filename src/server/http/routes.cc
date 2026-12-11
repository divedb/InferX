#include "http/routes.h"

#include <memory>
#include <utility>

#include "http/completion_handler.h"
#include "http/detokenize_handler.h"
#include "http/embedding_handler.h"
#include "http/system_handler.h"
#include "http/tokenize_handler.h"
#include "server/serving_types.h"
#include "server/tokenizer_pool.h"

namespace inferx::server::http {

namespace cin = ::cinatra;

Router BuildRoutes(const HandlerDeps& deps) {
  Router routes;
  const VocabInfo vocab = deps.tokenizers->vocab_info();

  // Inference endpoints exist only with an engine behind them;
  // otherwise the routes are absent (404) — an honest answer for a
  // server without that capability (decision F).
  if (deps.engine != nullptr) {
    // Chat and text completions share the flow (and thus the deps).
    CompletionDeps completion;
    completion.state = deps.state;
    completion.tokenizers = deps.tokenizers;
    completion.engine = deps.engine;
    completion.served_model_name = deps.served_model_name;
    completion.default_sampling = deps.default_sampling;
    completion.vocab = vocab;
    completion.default_completion_max_tokens =
        deps.default_completion_max_tokens;

    routes.Add(cin::http_method::POST, "/v1/chat/completions",
               /*require_auth=*/true,
               std::make_unique<ChatCompletionsHttpHandler>(completion));

    routes.Add(cin::http_method::POST, "/v1/completions",
               /*require_auth=*/true,
               std::make_unique<TextCompletionsHttpHandler>(
                   std::move(completion)));

    routes.Add(cin::http_method::POST, "/v1/embeddings",
               /*require_auth=*/true,
               std::make_unique<EmbeddingHttpHandler>(
                   deps.tokenizers, deps.engine, deps.state,
                   deps.served_model_name));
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
