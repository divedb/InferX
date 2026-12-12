#include "server/server_state.h"

namespace inferx::server {

ServerState::ServerState(std::size_t max_inflight_requests)
    : max_inflight_requests_(max_inflight_requests) {}

void ServerState::BeginDrain() {
  std::lock_guard lock(mu_);
  draining_ = true;
}

bool ServerState::draining() const {
  std::lock_guard lock(mu_);
  return draining_;
}

std::size_t ServerState::inflight() const {
  std::lock_guard lock(mu_);
  return inflight_;
}

ServerState::Guard::Guard(ServerState& state, bool gated) : state_(state) {
  std::lock_guard lock(state_.mu_);
  if (state_.draining_) return;
  if (gated && state_.inflight_ >= state_.max_inflight_requests_) return;
  ++state_.inflight_;
  admitted_ = true;
}

ServerState::Guard::~Guard() {
  if (!admitted_) return;
  std::lock_guard lock(state_.mu_);
  --state_.inflight_;
}

}  // namespace inferx::server
