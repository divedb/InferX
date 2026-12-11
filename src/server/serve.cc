#include "inferx/server/serve.h"

#include <memory>
#include <utility>

#include "inferx/core/logging.h"
#include "server/engine_core.h"
#include "server/http/http_server.h"
#include "server/http/routes.h"
#include "server/server_state.h"
#include "server/tokenizer_pool.h"

namespace inferx {

Status ServeConfig::Validate() const {
  INFERX_RETURN_IF_ERROR(server.Validate());
  INFERX_RETURN_IF_ERROR(model.device.Validate());
  INFERX_RETURN_IF_ERROR(cache.Validate());
  INFERX_RETURN_IF_ERROR(parallel.Validate());
  INFERX_RETURN_IF_ERROR(default_sampling.Validate());

  return OkStatus();
}

Status RunServe(const ServeConfig& config) {
  INFERX_RETURN_IF_ERROR(config.Validate());
  INFERX_LOG(INFO) << "inferx serve: model=" << config.model.model_dir
                   << " served_as=" << config.model.ServedName();

  // Construction order (docs/server_design.md §10); teardown in
  // reverse. (Step 4 of the refactor moves this assembly into
  // ServerStack; until then RunServe is the composition root.)
  //
  // 1. Tokenizer pool: prompt-encode workers plus per-IO-thread decode
  //    instances, all loaded from the resolved tokenizer directory.
  INFERX_ASSIGN_OR_RETURN(
      auto tokenizers, server::TokenizerPool::Create(config.model, config.server.tokenizer_workers,
                                                     config.server.tokenizer_queue_limit));

  // 2. Engine core. The engine integration is still pending; until
  //    EngineCore::Create lands, completion/embedding routes answer
  //    503/404 while tokenize/detokenize/models/health serve normally.
  //      INFERX_ASSIGN_OR_RETURN(auto engine, EngineCore::Create(
  //          config.model, config.cache, config.scheduler,
  //          config.execution, config.parallel));
  //      engine->SetFailureHook([&server] { server.RequestShutdown(); });
  server::EngineCore* engine = nullptr;

  // 3. Shared serving state: drain phase plus in-flight accounting,
  //    shared by the handlers (admission) and the frontend (drain).
  server::ServerState state{config.server.max_inflight_requests};

  // 4. Route table: BuildRoutes constructs every endpoint handler with
  //    its narrow dependencies; the Router owns them (Step 2 — the
  //    composition root no longer sees individual handler classes).
  server::http::HandlerDeps deps;
  deps.tokenizers = tokenizers.get();
  deps.engine = engine;
  deps.state = &state;
  deps.served_model_name = config.model.ServedName();
  deps.default_sampling = config.default_sampling;
  deps.default_completion_max_tokens =
      config.server.default_completion_max_tokens;
  server::http::Router router = server::http::BuildRoutes(deps);

  // 5. HTTP frontend: transport configuration plus route mounting;
  //    Run() installs signal handlers and blocks until a graceful
  //    drain finishes.
  server::http::HttpServer http_server(config.server, std::move(router),
                                       state);
  INFERX_RETURN_IF_ERROR(http_server.Run());

  // 6. Engine teardown (once the engine exists): RequestStop →
  //    WaitStopped, then the pools and frontend unwind in reverse order.
  return OkStatus();
}

}  // namespace inferx
