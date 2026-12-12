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
  INFERX_ASSIGN_OR_RETURN(auto app, server::ServeApp::Create(config));

  return app->Run();
}

}  // namespace inferx
