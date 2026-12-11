#include "server/server_stack.h"

#include <memory>
#include <utility>

#include "inferx/core/logging.h"
#include "inferx/engine/engine_core.h"
#include "server/http/http_server.h"
#include "server/http/routes.h"
#include "server/server_state.h"
#include "server/tokenizer_pool.h"

namespace inferx::server {

class ServerStack::Impl {
 public:
  Impl(const ServeConfig& config, std::unique_ptr<TokenizerPool> tokenizers,
       std::unique_ptr<EngineCore> engine);

  Status Run();
  void RequestShutdown();

 private:
  // Declaration order is construction order; destruction runs in
  // reverse: the frontend first (drains and stops the IO loop), then
  // the shared state, the engine, and finally the tokenizer pool.
  const ServeConfig config_;
  std::unique_ptr<TokenizerPool> tokenizers_;
  std::unique_ptr<EngineCore> engine_;
  ServerState state_;
  std::unique_ptr<http::HttpServer> http_server_;
};

ServerStack::Impl::Impl(const ServeConfig& config,
                        std::unique_ptr<TokenizerPool> tokenizers,
                        std::unique_ptr<EngineCore> engine)
    : config_(config),
      tokenizers_(std::move(tokenizers)),
      engine_(std::move(engine)),
      state_(config_.server.max_inflight_requests) {
  http::HandlerDeps deps;
  deps.tokenizers = tokenizers_.get();
  deps.engine = engine_.get();  // Null → completion routes unregistered.
  deps.state = &state_;
  deps.served_model_name = config_.model.ServedName();
  deps.default_sampling = config_.default_sampling;
  deps.default_completion_max_tokens =
      config_.server.default_completion_max_tokens;
  http_server_ = std::make_unique<http::HttpServer>(
      config_.server, http::BuildRoutes(deps), state_);

  // Engine failure → frontend drain: the engine thread invokes this
  // once on a fatal error; RequestShutdown rejects new work, waits for
  // in-flight requests, and stops the accept loop. The engine must be
  // stopped (RequestStop/WaitStopped in Run) before the stack unwinds,
  // so the hook never races teardown.
  if (engine_) {
    engine_->SetFailureHook([this](Status status) {
      INFERX_LOG(ERROR) << "engine failure; draining the frontend: "
                        << status;
      RequestShutdown();
    });
  }
}

Status ServerStack::Impl::Run() {
  INFERX_RETURN_IF_ERROR(http_server_->Run());
  // Frontend drained: stop the engine loop and join its thread before
  // the components unwind in reverse construction order (§9 Phase 4).
  if (engine_) {
    engine_->RequestStop();
    engine_->WaitStopped();
  }
  return OkStatus();
}

void ServerStack::Impl::RequestShutdown() {
  http_server_->RequestShutdown();
}

StatusOr<std::unique_ptr<ServerStack>> ServerStack::Create(
    const ServeConfig& config) {
  INFERX_RETURN_IF_ERROR(config.Validate());
  INFERX_LOG(INFO) << "inferx serve: model=" << config.model.model_dir
                   << " served_as=" << config.model.ServedName();

  // 1. Tokenizer pool: prompt-encode workers plus per-IO-thread decode
  //    instances, all loaded from the resolved tokenizer directory.
  INFERX_ASSIGN_OR_RETURN(
      auto tokenizers,
      TokenizerPool::Create(config.model, config.server.tokenizer_workers,
                            config.server.tokenizer_queue_limit));

  // 2. Engine core. The engine integration is still pending (§13,
  //    Step 5); until EngineCore::Create lands, completion/embedding
  //    routes answer 404 while tokenize/detokenize/models/health serve
  //    normally.
  //      INFERX_ASSIGN_OR_RETURN(auto engine, EngineCore::Create(
  //          config.model, config.cache, config.scheduler,
  //          config.execution, config.parallel));
  std::unique_ptr<EngineCore> engine;

  return CreateForTest(config, std::move(tokenizers), std::move(engine));
}

StatusOr<std::unique_ptr<ServerStack>> ServerStack::CreateForTest(
    const ServeConfig& config, std::unique_ptr<TokenizerPool> tokenizers,
    std::unique_ptr<EngineCore> engine) {
  if (tokenizers == nullptr) {
    return InvalidArgumentError("ServerStack: tokenizer pool is required");
  }
  return StatusOr<std::unique_ptr<ServerStack>>(std::unique_ptr<ServerStack>(
      new ServerStack(config, std::move(tokenizers), std::move(engine))));
}

ServerStack::ServerStack(const ServeConfig& config,
                         std::unique_ptr<TokenizerPool> tokenizers,
                         std::unique_ptr<EngineCore> engine)
    : impl_(std::make_unique<Impl>(config, std::move(tokenizers),
                                   std::move(engine))) {}

ServerStack::~ServerStack() = default;

Status ServerStack::Run() { return impl_->Run(); }

void ServerStack::RequestShutdown() { impl_->RequestShutdown(); }

}  // namespace inferx::server
