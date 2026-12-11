#ifndef INFERX_SERVER_HTTP_ROUTES_H_
#define INFERX_SERVER_HTTP_ROUTES_H_

#include <cstdint>
#include <string>

#include "inferx/sampling/sampling_params.h"
#include "router.h"

namespace inferx {

class InferenceService;

}  // namespace inferx

namespace inferx::server {

class TokenizerPool;
class ServerState;

}  // namespace inferx::server

namespace inferx::server::http {

/// \brief Everything BuildRoutes needs to construct the endpoint
///        handlers: the collaborators each of them requires, gathered
///        by the composition root.
struct HandlerDeps {
  /// Prompt-encode pool plus per-thread decode (must be non-null).
  TokenizerPool* tokenizers = nullptr;
  /// Inference service; null → the completion/embedding routes are not
  /// registered (404) while tokenize/models/health keep serving.
  InferenceService* engine = nullptr;
  /// Drain phase + in-flight accounting (must be non-null).
  ServerState* state = nullptr;
  /// Name reported by /v1/models and responses.
  std::string served_model_name;
  /// Request sampling defaults merged over the checkpoint's
  /// generation config.
  sampling::SamplingParams default_sampling;
  /// Completions max_tokens default (ServerConfig field of the same
  /// name).
  std::uint32_t default_completion_max_tokens = 16;
};

/// \brief The standard route table: constructs every endpoint handler
///        with its narrow dependencies and registers it — every /v1
///        endpoint and /metrics behind bearer auth, /health open for
///        probes. The returned Router owns the handlers; the
///        composition root hands it to HttpServer
///        (docs/server_design.md §12.2).
Router BuildRoutes(const HandlerDeps& deps);

}  // namespace inferx::server::http

#endif  // INFERX_SERVER_HTTP_ROUTES_H_
