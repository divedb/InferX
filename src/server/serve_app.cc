#include "server/serve_app.h"

#include <memory>
#include <utility>

#include "inferx/core/logging.h"
#include "inferx/engine/engine.h"
#include "server/http/http_server.h"
#include "server/http/routes.h"
#include "server/server_state.h"

namespace inferx::server {

class ServeApp::Impl {
 public:
  Impl(const ServeConfig& config, std::shared_ptr<TokenizerService> tokenizer,
       std::unique_ptr<Engine> engine);
  ~Impl() { StopServices(); }

  Status Run();
  void Shutdown();

 private:
  void StopServices() {
    tokenizer_->RequestStop();
    if (engine_) engine_->RequestStop();
    tokenizer_->WaitStopped();
    if (engine_) {
      engine_->WaitStopped();
      engine_->SetFailureHook({});
    }
  }

  std::shared_ptr<TokenizerService> tokenizer_;
  std::unique_ptr<Engine> engine_;
  ServerState state_;
  std::unique_ptr<http::HttpServer> http_server_;
};

ServeApp::Impl::Impl(const ServeConfig& config,
                     std::shared_ptr<TokenizerService> tokenizer,
                     std::unique_ptr<Engine> engine)
    : tokenizer_(std::move(tokenizer)),
      engine_(std::move(engine)),
      state_(config.server.max_inflight_requests) {
  http::HandlerDeps deps{*tokenizer_};
  deps.engine = engine_.get();
  deps.state = &state_;
  deps.served_model_name = config.model.ServedName();
  deps.default_sampling = config.default_sampling;
  deps.default_completion_max_tokens = config.server.default_completion_max_tokens;
  http_server_ = std::make_unique<http::HttpServer>(config.server, http::BuildRoutes(deps), state_);

  // StopServices joins the loop before the captured frontend is destroyed.
  if (engine_) {
    engine_->SetFailureHook([this](Status status) {
      INFERX_LOG(ERROR) << "engine failure; draining the frontend: " << status;
      Shutdown();
    });
  }
}

Status ServeApp::Impl::Run() {
  Status status = http_server_->Run();
  StopServices();
  return status;
}

void ServeApp::Impl::Shutdown() { http_server_->Shutdown(); }

StatusOr<std::unique_ptr<ServeApp>> ServeApp::Create(const ServeConfig& config) {
  INFERX_RETURN_IF_ERROR(config.Validate());
  INFERX_LOG(INFO) << "inferx serve: model=" << config.model.model_dir
                   << " served_as=" << config.model.ServedName();

  INFERX_ASSIGN_OR_RETURN(
      auto tokenizer, TokenizerService::Create(config.model, config.server.tokenizer_workers,
                                               config.server.tokenizer_queue_limit));
  INFERX_ASSIGN_OR_RETURN(
      auto engine, Engine::Create(config.model, config.cache, config.scheduler,
                                  config.execution, config.parallel, tokenizer));
  return std::unique_ptr<ServeApp>(
      new ServeApp(config, std::move(tokenizer), std::move(engine)));
}

StatusOr<std::unique_ptr<ServeApp>> ServeApp::CreateForTest(
    const ServeConfig& config, std::shared_ptr<TokenizerService> tokenizer,
    std::unique_ptr<EngineCore> backend) {
  if (!tokenizer) return InvalidArgumentError("ServeApp requires a tokenizer service");
  INFERX_RETURN_IF_ERROR(config.server.Validate());
  std::unique_ptr<Engine> engine;
  if (backend) {
    INFERX_ASSIGN_OR_RETURN(engine, Engine::CreateForTest(tokenizer, std::move(backend)));
  }
  return std::unique_ptr<ServeApp>(
      new ServeApp(config, std::move(tokenizer), std::move(engine)));
}

ServeApp::ServeApp(const ServeConfig& config, std::shared_ptr<TokenizerService> tokenizer,
                   std::unique_ptr<Engine> engine)
    : impl_(std::make_unique<Impl>(config, std::move(tokenizer), std::move(engine))) {}

ServeApp::~ServeApp() = default;

Status ServeApp::Run() { return impl_->Run(); }

void ServeApp::Shutdown() { impl_->Shutdown(); }

}  // namespace inferx::server
