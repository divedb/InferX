#include "server/serve_app.h"

#include <memory>
#include <utility>

#include "inferx/core/logging.h"
#include "inferx/engine/engine.h"
#include "inferx/engine/engine_core.h"
#include "server/http/http_server.h"
#include "server/http/routes.h"
#include "server/server_state.h"
#include "inferx/tokenizer/tokenizer_pool.h"

namespace inferx::server {

class ServeApp::Impl {
 public:
  Impl(const ServeConfig& config, std::unique_ptr<Engine> engine);
  ~Impl() { StopEngine(); }

  Status Run();
  void RequestShutdown();

 private:
  void StopEngine() {
    engine_->RequestStop();
    engine_->WaitStopped();
  }

  std::unique_ptr<Engine> engine_;
  ServerState state_;
  std::unique_ptr<http::HttpServer> http_server_;
};

ServeApp::Impl::Impl(const ServeConfig& config, std::unique_ptr<Engine> engine)
    : engine_(std::move(engine)),
      state_(config.server.max_inflight_requests) {
  http::HandlerDeps deps;
  deps.engine = engine_.get();
  deps.state = &state_;
  deps.served_model_name = config.model.ServedName();
  deps.default_sampling = config.default_sampling;
  deps.default_completion_max_tokens =
      config.server.default_completion_max_tokens;
  http_server_ = std::make_unique<http::HttpServer>(
      config.server, http::BuildRoutes(deps), state_);

  // StopEngine joins the loop before the captured frontend is destroyed.
  engine_->SetFailureHook([this](Status status) {
    INFERX_LOG(ERROR) << "engine failure; draining the frontend: " << status;
    RequestShutdown();
  });
}

Status ServeApp::Impl::Run() {
  Status status = http_server_->Run();
  StopEngine();
  return status;
}

void ServeApp::Impl::RequestShutdown() {
  http_server_->Shutdown();
}

StatusOr<std::unique_ptr<ServeApp>> ServeApp::Create(
    const ServeConfig& config) {
  INFERX_RETURN_IF_ERROR(config.Validate());
  INFERX_LOG(INFO) << "inferx serve: model=" << config.model.model_dir
                   << " served_as=" << config.model.ServedName();

  INFERX_ASSIGN_OR_RETURN(
      auto engine, Engine::Create(config.model, config.cache, config.scheduler,
                                  config.execution, config.parallel,
                                  config.server.tokenizer_workers,
                                  config.server.tokenizer_queue_limit));
  return std::unique_ptr<ServeApp>(new ServeApp(config, std::move(engine)));
}

StatusOr<std::unique_ptr<ServeApp>> ServeApp::CreateForTest(
    const ServeConfig& config, std::unique_ptr<TokenizerPool> tokenizers,
    std::unique_ptr<EngineCore> engine) {
  INFERX_ASSIGN_OR_RETURN(
      auto test_engine,
      Engine::CreateForTest(std::move(tokenizers), std::move(engine)));
  return std::unique_ptr<ServeApp>(new ServeApp(config, std::move(test_engine)));
}

ServeApp::ServeApp(const ServeConfig& config, std::unique_ptr<Engine> engine)
    : impl_(std::make_unique<Impl>(config, std::move(engine))) {}

ServeApp::~ServeApp() = default;

Status ServeApp::Run() { return impl_->Run(); }

void ServeApp::RequestShutdown() { impl_->RequestShutdown(); }

}  // namespace inferx::server
