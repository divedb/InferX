#include "server/server_context.h"

namespace inferx::server {

ServerContext* ServerContext::instance_ = nullptr;

ServerContext* AttachServerContextInstance(ServerContext* context) {
  ServerContext* previous = ServerContext::instance_;
  ServerContext::instance_ = context;
  return previous;
}

}  // namespace inferx::server
