#include "inferx/server/serve.h"

#include <memory>
#include <utility>

#include "inferx/core/logging.h"
#include "server/engine_core.h"
#include "server/server_context.h"
#include "server/tokenizer_pool.h"
#include "server/http/http_server.h"

namespace inferx {

using server::AttachServerContextInstance;
using server::EngineCore;
using server::ServerContext;
using server::TokenizerPool;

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

  // Construction order (docs/server_design.md §6.1); teardown in reverse.
  // 1. Tokenizers: prompt pool + one decode instance per IO loop.
  INFERX_ASSIGN_OR_RETURN(
      auto tokenizers,
      TokenizerPool::Create(config.model, config.server.tokenizer_workers,
                            config.server.tokenizer_queue_limit,
                            config.server.io_threads));

  // 2. Effective context length: explicit flag over tokenizer metadata.
  std::int64_t max_len = config.model.max_model_len;
  if (max_len <= 0) {
    max_len = tokenizers->ModelMaxLength().value_or(32768);
  }

  // 3. Context first (the engine's failure hook reports through it),
  //    then the engine — synchronous model load/profile/warm-up.
  ServerContext context;
  context.config = config.server;
  context.default_sampling = config.default_sampling;
  context.served_model_name = config.model.ServedName();
  context.model_max_len = max_len;
  context.tokenizers = tokenizers.get();
  INFERX_ASSIGN_OR_RETURN(
      auto engine,
      EngineCore::Create(config.model, config.cache, config.scheduler,
                         config.execution, config.parallel, &context));
  context.engine = engine.get();
  context.begin_shutdown = [&context] {
    server::http::HttpServer::BeginShutdown(context);
  };

  // 4. HTTP frontend: configure, install the context, run until quit().
  INFERX_RETURN_IF_ERROR(server::http::HttpServer::Configure(context));
  AttachServerContextInstance(&context);
  server::http::HttpServer::Run();  // Blocks (§6.1 stage 4 → §8 stage 5).

  // 5. Teardown in reverse: the shutdown sequence already stopped the
  //    engine thread (RequestStop + WaitStopped); these are idempotent.
  engine->RequestStop();
  engine->WaitStopped();
  AttachServerContextInstance(nullptr);
  INFERX_LOG(INFO) << "inferx serve: stopped";
  
  return OkStatus();
}

}  // namespace inferx
