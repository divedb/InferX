#include "server/server_state.h"

namespace inferx::server {

ServerState::ServerState(std::size_t max_inflight_requests)
    : max_inflight_requests_(max_inflight_requests) {}

void ServerState::BeginDrain() {
  std::lock_guard lock(mu_);
  draining_ = true;
}

void ServerState::WaitForDrain(std::chrono::steady_clock::duration timeout) {
  std::unique_lock lock(mu_);
  auto empty = [this] { return inflight_ == 0; };
  if (drained_.wait_for(lock, timeout, empty)) return;
  // Callbacks can complete guards. Never run them under the admission lock.
  lock.unlock();
  cancel_.request_stop();
  lock.lock();
  drained_.wait(lock, empty);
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
  if (--state_.inflight_ == 0 && state_.draining_) state_.drained_.notify_all();
}

}  // namespace inferx::server
