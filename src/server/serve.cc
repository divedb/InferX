#include "inferx/server/serve.h"

#include <memory>
#include <utility>

#include "server/serve_app.h"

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
  // The assembly lives in ServeApp (docs/server_design.md §10):
  // validation, construction order, the engine failure hook, and
  // reverse teardown.
  INFERX_ASSIGN_OR_RETURN(auto app, server::ServeApp::Create(config));
  return app->Run();
}

}  // namespace inferx
